use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde::Deserialize;
use tauri::{AppHandle, Emitter, Manager};
use tauri_plugin_shell::process::CommandEvent;
use tauri_plugin_shell::ShellExt;

use crate::state::{AppState, BackendInfo, RestartFlag, ShutdownFlag};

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
    reap_orphaned_daemons();
    attempt_spawn(app.clone(), Arc::new(AtomicU32::new(0)));
    Ok(())
}

/// Kill any daemon left behind by a previous run before starting a new one.
///
/// The daemon has its own parent-death watchdog, but that only fires after its
/// poll interval -- and a daemon orphaned by an app crash may already be
/// holding ~5 GB of models. Two of them on a 16 GB machine thrash swap badly
/// enough that neither finishes loading, which presents as "Start does
/// nothing". Matching on the full binary path keeps this from touching any
/// process that is not our own sidecar.
fn reap_orphaned_daemons() {
    let pattern = "sidecar-dist/sottovoce/sottovoce";
    match std::process::Command::new("/usr/bin/pkill")
        .args(["-f", pattern])
        .status()
    {
        // 0 = killed something, 1 = nothing matched; both are fine.
        Ok(status) => {
            if status.code() == Some(0) {
                eprintln!("[sottovoce] reaped an orphaned daemon from a previous run");
            }
        }
        Err(err) => eprintln!("[sottovoce] could not check for orphaned daemons: {err}"),
    }
}

fn attempt_spawn(app: AppHandle, attempt: Arc<AtomicU32>) {
    if is_shutting_down(&app) {
        return;
    }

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
                            let was_manual_restart = take_restart_flag(&app_task);
                            match decide_termination_action(
                                was_manual_restart,
                                is_shutting_down(&app_task),
                            ) {
                                TerminationAction::Ignore => {
                                    // Expected: `restart_backend` already
                                    // killed this child and spawned (and
                                    // stored in AppState) its replacement.
                                    // Touching AppState here would clobber
                                    // that replacement.
                                }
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

/// Atomically reads-and-clears the restart-in-progress flag set by
/// `commands::restart_backend`. Returns `true` at most once per manual
/// restart -- exactly the `Terminated` event for the child that command
/// killed consumes it.
fn take_restart_flag(app: &AppHandle) -> bool {
    app.try_state::<RestartFlag>()
        .map(|flag| flag.0.swap(false, Ordering::SeqCst))
        .unwrap_or(false)
}

fn clear_backend_state(app: &AppHandle) {
    if let Some(state) = app.try_state::<AppState>() {
        *state.backend.lock().unwrap() = None;
        state.child.lock().unwrap().take();
    }
}

/// What a sidecar `CommandEvent::Terminated` event should do, given whether
/// this termination was caused by a user-initiated `restart_backend` call
/// and whether the app is currently shutting down. Pure decision logic,
/// extracted so the restart-vs-shutdown-vs-crash priority is unit-testable
/// without spinning up a real `AppHandle`/process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminationAction {
    /// Expected termination from a user-initiated `restart_backend` call.
    /// `AppState` was already updated by that command (killed the old
    /// child, stored the new one) -- do nothing further here.
    Ignore,
    /// Expected termination from app shutdown
    /// (`RunEvent::ExitRequested`). Clear `AppState`; never restart.
    ClearOnly,
    /// Unexpected exit outside of a shutdown or manual restart (crash,
    /// dev sidecar binary missing, etc). Clear `AppState` and schedule a
    /// backoff restart.
    ClearAndRestart,
}

pub fn decide_termination_action(
    was_manual_restart: bool,
    is_shutting_down: bool,
) -> TerminationAction {
    if was_manual_restart {
        // Takes priority even if a shutdown raced in concurrently: the
        // replacement child `restart_backend` already spawned is what
        // `RunEvent::ExitRequested`'s own kill logic needs to find intact
        // in `AppState.child`.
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
    std::thread::spawn(move || {
        std::thread::sleep(delay);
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
    fn decides_ignore_when_manual_restart_regardless_of_shutdown() {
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
    fn decides_clear_only_when_shutting_down_without_manual_restart() {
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
}
