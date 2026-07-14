use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde::Deserialize;
use tauri::{AppHandle, Emitter, Manager};
use tauri_plugin_shell::process::CommandEvent;
use tauri_plugin_shell::ShellExt;

use crate::state::{AppState, BackendInfo, ShutdownFlag};

/// Max consecutive restart attempts before giving up and emitting
/// `backend-failed` (SPEC §6: backoff 1s, 2s, 4s, 8s, 16s, max 5 attempts).
const MAX_RESTART_ATTEMPTS: u32 = 5;

const READY_PREFIX: &str = "SOTTOVOCE_READY ";

#[derive(Debug, Deserialize)]
struct ReadyPayload {
    port: u16,
    token: String,
}

/// Parses a single sidecar stdout line looking for the READY marker:
/// `SOTTOVOCE_READY {"port": N, "token": "..."}`.
///
/// Only an exact-prefix match followed by valid JSON with both fields
/// parses; log noise, garbage, or a line merely *containing* the prefix
/// somewhere other than the start is rejected.
pub fn parse_ready_line(line: &str) -> Option<(u16, String)> {
    let trimmed = line.trim_end_matches(['\r', '\n']);
    let json_part = trimmed.strip_prefix(READY_PREFIX)?;
    let payload: ReadyPayload = serde_json::from_str(json_part).ok()?;
    Some((payload.port, payload.token))
}

/// Spawns the `sottovoce-daemon` sidecar (the PyInstaller-built backend
/// daemon, launched via the `binaries/sottovoce-daemon` externalBin shell
/// launcher -- named distinctly from the app's own main binary
/// (`mainBinaryName: "sottovoce"`) so the two don't collide at
/// `Contents/MacOS/` when bundled) and starts the self-perpetuating
/// stdout/stderr/exit event loop (SPEC §6).
///
/// Returns `Err` only if the sidecar `Command` itself cannot be resolved
/// (a build/capability misconfiguration). A failure to actually start the
/// process (e.g. `backend/dist` not built yet in dev) is handled internally
/// via the restart backoff below -- the app must stay alive either way.
pub fn spawn_sidecar(app: &AppHandle) -> anyhow::Result<()> {
    // Fails fast only on a genuine misconfiguration (unknown sidecar key);
    // does not attempt to start the process yet.
    app.shell().sidecar("sottovoce-daemon")?;
    reap_orphaned_daemon(app);
    attempt_spawn(app.clone(), Arc::new(AtomicU32::new(0)));
    Ok(())
}

/// Path to the pidfile recording the currently-spawned daemon's PID, under the
/// app's support dir (`~/Library/Application Support/SottoVoce/daemon.pid`).
fn pid_file_path(app: &AppHandle) -> Option<PathBuf> {
    app.path().home_dir().ok().map(|home| {
        home.join("Library")
            .join("Application Support")
            .join("SottoVoce")
            .join("daemon.pid")
    })
}

/// Records `pid` as the live daemon in the pidfile (creating the support dir if
/// needed) so the next launch/restart can reap it precisely.
fn write_pid_file(app: &AppHandle, pid: u32) {
    let Some(path) = pid_file_path(app) else {
        eprintln!("[sottovoce] could not resolve pidfile path; skipping pid record");
        return;
    };
    if let Some(dir) = path.parent() {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("[sottovoce] could not create support dir for pidfile: {err}");
            return;
        }
    }
    if let Err(err) = fs::write(&path, pid.to_string()) {
        eprintln!("[sottovoce] could not write pidfile: {err}");
    }
}

/// Parses a pidfile body into a PID. Rejects empty/garbage input and the
/// reserved PIDs 0 and 1 (never signal the kernel or `launchd`).
fn parse_pid(contents: &str) -> Option<u32> {
    let pid: u32 = contents.trim().parse().ok()?;
    if pid <= 1 {
        return None;
    }
    Some(pid)
}

/// True if a `/bin/ps -o command=` line belongs to our sidecar daemon.
///
/// Both the bundled (`.../sidecar-dist/sottovoce/sottovoce`) and dev
/// (`.../backend/dist/sottovoce/sottovoce`) launchers exec a binary at
/// `.../sottovoce/sottovoce`, so that path segment is the discriminator. The
/// match is case-sensitive so it never hits the app's own main binary
/// (`SottoVoce.app/Contents/MacOS/sottovoce` -- capitalized `SottoVoce`, and no
/// `sottovoce/sottovoce` segment) nor an unrelated process.
fn ps_output_is_our_daemon(command: &str) -> bool {
    command.contains("sottovoce/sottovoce")
}

/// The command line of a running PID via `/bin/ps -o command= -p <pid>`, or
/// `None` if the PID is not currently running.
fn process_command_line(pid: u32) -> Option<String> {
    let output = std::process::Command::new("/bin/ps")
        .args(["-o", "command=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if line.is_empty() {
        None
    } else {
        Some(line)
    }
}

/// True if `pid` is currently running *and* is our sidecar daemon binary.
fn pid_is_our_daemon(pid: u32) -> bool {
    process_command_line(pid).is_some_and(|cmd| ps_output_is_our_daemon(&cmd))
}

/// Sends signal `signal` (e.g. `"TERM"`, `"KILL"`) to `pid` via `/bin/kill`.
fn send_signal(pid: u32, signal: &str) {
    let _ = std::process::Command::new("/bin/kill")
        .args([format!("-{signal}"), pid.to_string()])
        .status();
}

/// Polls up to `tenths` × 100 ms for `pid` to stop being our daemon; returns
/// `true` as soon as it has exited (or its PID was reused by something else).
fn wait_for_daemon_exit(pid: u32, tenths: u32) -> bool {
    for _ in 0..tenths {
        std::thread::sleep(Duration::from_millis(100));
        if !pid_is_our_daemon(pid) {
            return true;
        }
    }
    false
}

/// Kill the daemon left behind by a previous run before starting a new one.
///
/// The daemon has its own parent-death watchdog, but that only fires after its
/// poll interval -- and a daemon orphaned by an app crash may already be
/// holding ~5 GB of models. Two of them on a 16 GB machine thrash swap badly
/// enough that neither finishes loading, which presents as "Start does
/// nothing".
///
/// Reaping is pidfile-based rather than a `pkill -f` substring sweep: `pkill`
/// would also SIGTERM a *second app instance's* healthy daemon and any
/// unrelated process (editor/`lldb`/`tail`) whose argv merely contains the
/// path, and never matched in dev. Here we read the PID recorded on our last
/// spawn, verify via `/bin/ps` that the PID is *actually* our sidecar binary
/// (guarding against PID reuse) before signalling, wait for it to exit, SIGKILL
/// as a fallback so the new spawn never overlaps a live 5 GB daemon, then
/// remove the pidfile.
fn reap_orphaned_daemon(app: &AppHandle) {
    let Some(pid_path) = pid_file_path(app) else {
        return;
    };
    let contents = match fs::read_to_string(&pid_path) {
        Ok(contents) => contents,
        // No pidfile -> nothing recorded to reap.
        Err(_) => return,
    };
    let Some(pid) = parse_pid(&contents) else {
        let _ = fs::remove_file(&pid_path);
        return;
    };

    if pid_is_our_daemon(pid) {
        eprintln!("[sottovoce] reaping stale daemon (pid {pid}) from a previous run");
        send_signal(pid, "TERM");
        if !wait_for_daemon_exit(pid, 30) {
            eprintln!("[sottovoce] stale daemon (pid {pid}) ignored SIGTERM; sending SIGKILL");
            send_signal(pid, "KILL");
            let _ = wait_for_daemon_exit(pid, 10);
        }
    }
    let _ = fs::remove_file(&pid_path);
}

fn attempt_spawn(app: AppHandle, attempt: Arc<AtomicU32>) {
    if is_shutting_down(&app) {
        return;
    }

    // Reserve this instance's generation and drop any still-tracked child
    // before spawning. This guarantees we never hold two ~5 GB daemons, and --
    // because the generation moved -- the killed child's own `Terminated` event
    // is recognized as superseded (see the match below) instead of triggering
    // a second restart.
    let generation = bump_generation(&app);
    kill_tracked_child(&app);

    let command = match app.shell().sidecar("sottovoce-daemon") {
        Ok(cmd) => cmd.args(["--log-level", "INFO"]),
        Err(err) => {
            eprintln!("sottovoce: sidecar resolution failed: {err}");
            schedule_restart(app, attempt);
            return;
        }
    };

    match command.spawn() {
        Ok((mut rx, child)) => {
            write_pid_file(&app, child.pid());
            if let Some(state) = app.try_state::<AppState>() {
                *state.child.lock().unwrap() = Some(child);
            }

            let app_task = app.clone();
            let attempt_task = attempt.clone();
            tauri::async_runtime::spawn(async move {
                while let Some(event) = rx.recv().await {
                    match event {
                        CommandEvent::Stdout(bytes) => {
                            let line = String::from_utf8_lossy(&bytes);
                            if let Some((port, token)) = parse_ready_line(&line) {
                                // A successful READY resets the backoff
                                // counter so a later, unrelated crash gets
                                // its own full 5-attempt budget.
                                attempt_task.store(0, Ordering::SeqCst);
                                let info = BackendInfo { port, token };
                                if let Some(state) = app_task.try_state::<AppState>() {
                                    *state.backend.lock().unwrap() = Some(info.clone());
                                }
                                let _ = app_task.emit("backend-ready", info);
                            }
                        }
                        CommandEvent::Stderr(bytes) => {
                            eprintln!(
                                "sottovoce sidecar stderr: {}",
                                String::from_utf8_lossy(&bytes)
                            );
                        }
                        CommandEvent::Terminated(payload) => {
                            eprintln!("sottovoce sidecar terminated: {payload:?}");
                            // Superseded == a newer spawn or manual restart
                            // already bumped the generation past ours, so a
                            // replacement is already tracked (or a backoff timer
                            // for it is in flight) -- this event must neither
                            // clear that replacement nor restart again.
                            let superseded = generation != current_generation(&app_task);
                            match decide_termination_action(superseded, is_shutting_down(&app_task))
                            {
                                TerminationAction::Ignore => {}
                                TerminationAction::ClearOnly => {
                                    clear_backend_state(&app_task);
                                }
                                TerminationAction::ClearAndRestart => {
                                    clear_backend_state(&app_task);
                                    schedule_restart(app_task.clone(), attempt_task.clone());
                                }
                            }
                            break;
                        }
                        _ => {}
                    }
                }
            });
        }
        Err(err) => {
            eprintln!("sottovoce: failed to spawn sidecar: {err}");
            schedule_restart(app, attempt);
        }
    }
}

fn is_shutting_down(app: &AppHandle) -> bool {
    app.try_state::<ShutdownFlag>()
        .map(|flag| flag.0.load(Ordering::SeqCst))
        .unwrap_or(false)
}

/// Bumps and returns the backend generation counter. Each spawn attempt (and
/// each manual `restart_backend`) advances it; a spawned child captures the
/// value it was born with and later compares against the live counter to tell
/// whether it is still the current backend or has been superseded.
fn bump_generation(app: &AppHandle) -> u64 {
    app.try_state::<AppState>()
        .map(|state| state.generation.fetch_add(1, Ordering::SeqCst) + 1)
        .unwrap_or(0)
}

/// Reads the current backend generation counter (see `bump_generation`).
fn current_generation(app: &AppHandle) -> u64 {
    app.try_state::<AppState>()
        .map(|state| state.generation.load(Ordering::SeqCst))
        .unwrap_or(0)
}

/// Kills and drops any child currently tracked in `AppState`, so a fresh spawn
/// never leaves an earlier daemon running untracked.
fn kill_tracked_child(app: &AppHandle) {
    if let Some(state) = app.try_state::<AppState>() {
        if let Some(child) = state.child.lock().unwrap().take() {
            let _ = child.kill();
        }
    }
}

fn clear_backend_state(app: &AppHandle) {
    if let Some(state) = app.try_state::<AppState>() {
        *state.backend.lock().unwrap() = None;
        state.child.lock().unwrap().take();
    }
}

/// What a sidecar `CommandEvent::Terminated` event should do, given whether
/// this child has been *superseded* (a newer spawn or manual `restart_backend`
/// already bumped the generation past the one this child was born with) and
/// whether the app is currently shutting down. Pure decision logic, extracted
/// so the supersede-vs-shutdown-vs-crash priority is unit-testable without
/// spinning up a real `AppHandle`/process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminationAction {
    /// This child was superseded: a newer generation is already tracked (or a
    /// backoff timer for it is in flight). The replacement owns `AppState` --
    /// do nothing further here so we neither clear the newer child nor spawn
    /// yet another one.
    Ignore,
    /// Expected termination from app shutdown
    /// (`RunEvent::ExitRequested`). Clear `AppState`; never restart.
    ClearOnly,
    /// Unexpected exit of the *current* backend outside of a shutdown (crash,
    /// dev sidecar binary missing, etc). Clear `AppState` and schedule a
    /// backoff restart.
    ClearAndRestart,
}

pub fn decide_termination_action(superseded: bool, is_shutting_down: bool) -> TerminationAction {
    if superseded {
        // A newer generation already replaced this child (manual restart, or an
        // `attempt_spawn` that killed it first). The replacement owns state --
        // touching it here would clobber the newer child or double-spawn.
        TerminationAction::Ignore
    } else if is_shutting_down {
        TerminationAction::ClearOnly
    } else {
        TerminationAction::ClearAndRestart
    }
}

fn schedule_restart(app: AppHandle, attempt: Arc<AtomicU32>) {
    let next_attempt = attempt.fetch_add(1, Ordering::SeqCst) + 1;
    if next_attempt > MAX_RESTART_ATTEMPTS {
        eprintln!("sottovoce: giving up after {next_attempt} failed restart attempts");
        let _ = app.emit("backend-failed", ());
        return;
    }
    let delay = Duration::from_secs(1u64 << (next_attempt - 1)); // 1,2,4,8,16s
                                                                 // Capture the generation this backoff belongs to. If anything else spawns a
                                                                 // backend before the timer fires -- a manual `restart_backend` during the
                                                                 // backoff window (even while `child` is None), or another attempt -- the
                                                                 // generation moves and this timer aborts rather than spawning a duplicate,
                                                                 // untracked daemon.
    let generation = current_generation(&app);
    std::thread::spawn(move || {
        std::thread::sleep(delay);
        if current_generation(&app) != generation {
            eprintln!("sottovoce: backoff restart superseded by a newer backend; aborting");
            return;
        }
        attempt_spawn(app, attempt);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_valid_ready_line() {
        let line = r#"SOTTOVOCE_READY {"port": 54321, "token": "abc123"}"#;
        assert_eq!(parse_ready_line(line), Some((54321, "abc123".to_string())));
    }

    #[test]
    fn parses_a_valid_ready_line_with_trailing_newline() {
        let line = "SOTTOVOCE_READY {\"port\": 1, \"token\": \"x\"}\n";
        assert_eq!(parse_ready_line(line), Some((1, "x".to_string())));
    }

    #[test]
    fn rejects_garbage() {
        assert_eq!(parse_ready_line("not even close"), None);
        assert_eq!(parse_ready_line(""), None);
        assert_eq!(parse_ready_line("SOTTOVOCE_READY"), None);
        assert_eq!(parse_ready_line("SOTTOVOCE_READY "), None);
    }

    #[test]
    fn rejects_json_missing_fields() {
        assert_eq!(parse_ready_line(r#"SOTTOVOCE_READY {"port": 1}"#), None);
        assert_eq!(parse_ready_line(r#"SOTTOVOCE_READY {"token": "x"}"#), None);
        assert_eq!(parse_ready_line("SOTTOVOCE_READY {}"), None);
        assert_eq!(
            parse_ready_line(r#"SOTTOVOCE_READY {"port": "not-a-number", "token": "x"}"#),
            None
        );
    }

    #[test]
    fn parses_a_token_with_special_characters() {
        let line = r#"SOTTOVOCE_READY {"port": 8080, "token": "a-b_c.d/e+f=g!"}"#;
        assert_eq!(
            parse_ready_line(line),
            Some((8080, "a-b_c.d/e+f=g!".to_string()))
        );
    }

    #[test]
    fn rejects_lines_with_surrounding_log_noise() {
        // Only an exact-prefix match at the start of the line parses --
        // a logger that prepends a timestamp must not accidentally match.
        let line = r#"2026-01-01 12:00:00 INFO SOTTOVOCE_READY {"port": 1, "token": "x"}"#;
        assert_eq!(parse_ready_line(line), None);
    }

    #[test]
    fn rejects_trailing_garbage_after_the_json_object() {
        let line = r#"SOTTOVOCE_READY {"port": 1, "token": "x"} extra"#;
        assert_eq!(parse_ready_line(line), None);
    }

    #[test]
    fn rejects_a_truncated_split_json_line() {
        // A line chunk boundary lands mid-JSON (e.g. the stdout pipe
        // flushed before the writer finished the object) -- must not
        // panic and must not parse.
        assert_eq!(
            parse_ready_line(r#"SOTTOVOCE_READY {"port": 1, "token":"#),
            None
        );
        assert_eq!(parse_ready_line(r#"SOTTOVOCE_READY {"port":"#), None);
        assert_eq!(parse_ready_line("SOTTOVOCE_READY {"), None);
    }

    #[test]
    fn decides_ignore_when_superseded_regardless_of_shutdown() {
        assert_eq!(
            decide_termination_action(true, false),
            TerminationAction::Ignore
        );
        assert_eq!(
            decide_termination_action(true, true),
            TerminationAction::Ignore
        );
    }

    #[test]
    fn decides_clear_only_when_shutting_down_and_not_superseded() {
        assert_eq!(
            decide_termination_action(false, true),
            TerminationAction::ClearOnly
        );
    }

    #[test]
    fn decides_clear_and_restart_on_an_unexpected_exit() {
        assert_eq!(
            decide_termination_action(false, false),
            TerminationAction::ClearAndRestart
        );
    }

    #[test]
    fn parses_a_valid_pidfile_body() {
        assert_eq!(parse_pid("4321"), Some(4321));
        assert_eq!(parse_pid("4321\n"), Some(4321));
        assert_eq!(parse_pid("  4321  \n"), Some(4321));
    }

    #[test]
    fn rejects_bad_or_reserved_pids() {
        // Garbage / empty never parse.
        assert_eq!(parse_pid(""), None);
        assert_eq!(parse_pid("   "), None);
        assert_eq!(parse_pid("not-a-pid"), None);
        assert_eq!(parse_pid("12x"), None);
        assert_eq!(parse_pid("-5"), None);
        // Reserved PIDs 0 (kernel) and 1 (launchd) must never be signalled.
        assert_eq!(parse_pid("0"), None);
        assert_eq!(parse_pid("1"), None);
    }

    #[test]
    fn write_then_parse_pid_roundtrips() {
        // Mirrors what write_pid_file writes (pid.to_string()) feeding parse_pid.
        let pid: u32 = 90210;
        assert_eq!(parse_pid(&pid.to_string()), Some(pid));
    }

    #[test]
    fn ps_output_matches_our_daemon_paths() {
        // Bundled launcher target.
        assert!(ps_output_is_our_daemon(
            "/Applications/SottoVoce.app/Contents/Resources/sidecar-dist/sottovoce/sottovoce --log-level INFO"
        ));
        // Dev launcher target.
        assert!(ps_output_is_our_daemon(
            "/Users/dev/work/voicetotext/backend/dist/sottovoce/sottovoce --log-level INFO"
        ));
    }

    #[test]
    fn ps_output_rejects_non_daemon_processes() {
        // The app's own main binary must never be matched (capital SottoVoce,
        // no `sottovoce/sottovoce` segment).
        assert!(!ps_output_is_our_daemon(
            "/Applications/SottoVoce.app/Contents/MacOS/sottovoce"
        ));
        // Unrelated processes with the path merely mentioned elsewhere.
        assert!(!ps_output_is_our_daemon(
            "/usr/bin/tail -f /var/log/system.log"
        ));
        assert!(!ps_output_is_our_daemon("/opt/homebrew/bin/brew list"));
        assert!(!ps_output_is_our_daemon(""));
    }
}
