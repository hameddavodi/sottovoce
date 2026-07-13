use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::Ordering;

use serde_json::Value;
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_dialog::DialogExt;
use tauri_plugin_shell::process::CommandEvent;
use tauri_plugin_shell::ShellExt;

use crate::permissions;
use crate::sidecar;
use crate::state::{AppState, BackendInfo, RestartFlag};

/// System Settings deep-link to the microphone privacy pane -- Apple's
/// documented `x-apple.systempreferences` URL scheme for this pane (see
/// `open_mic_settings`).
const MIC_SETTINGS_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone";

/// `~/Library/Application Support/SottoVoce/glossary.json` -- must
/// byte-match the backend's `glossary_path()` (SPEC §6, ADR-8).
fn glossary_path(app: &AppHandle) -> Result<PathBuf, String> {
    let home = app.path().home_dir().map_err(|e| e.to_string())?;
    Ok(home
        .join("Library")
        .join("Application Support")
        .join("SottoVoce")
        .join("glossary.json"))
}

#[tauri::command]
pub fn get_backend_info(state: State<'_, AppState>) -> Option<BackendInfo> {
    state.backend.lock().unwrap().clone()
}

#[tauri::command]
pub fn set_click_through(app: AppHandle, enabled: bool) -> Result<(), String> {
    let window = app
        .get_webview_window("overlay")
        .ok_or_else(|| "overlay window not found".to_string())?;
    window
        .set_ignore_cursor_events(enabled)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn load_glossary(app: AppHandle) -> Result<String, String> {
    let path = glossary_path(&app)?;
    match fs::read_to_string(&path) {
        Ok(contents) => Ok(contents),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(err) => Err(err.to_string()),
    }
}

#[tauri::command]
pub fn save_glossary(app: AppHandle, json: String) -> Result<(), String> {
    serde_json::from_str::<Value>(&json).map_err(|e| format!("invalid glossary JSON: {e}"))?;

    let path = glossary_path(&app)?;
    let dir = path
        .parent()
        .ok_or_else(|| "glossary path has no parent directory".to_string())?;
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;

    // Atomic write: write to a temp file in the same directory, then rename.
    let tmp_path = dir.join(".glossary.json.tmp");
    {
        let mut tmp_file = fs::File::create(&tmp_path).map_err(|e| e.to_string())?;
        tmp_file
            .write_all(json.as_bytes())
            .map_err(|e| e.to_string())?;
        tmp_file.sync_all().map_err(|e| e.to_string())?;
    }
    fs::rename(&tmp_path, &path).map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
pub fn export_transcript(
    app: AppHandle,
    content: String,
    format: String,
) -> Result<Option<String>, String> {
    let extension = match format.as_str() {
        "srt" => "srt",
        "txt" => "txt",
        other => return Err(format!("unsupported export format: {other}")),
    };

    let chosen = app
        .dialog()
        .file()
        .add_filter(format.to_uppercase(), &[extension])
        .set_file_name(format!("transcript.{extension}"))
        .blocking_save_file();

    let Some(chosen) = chosen else {
        return Ok(None);
    };
    let path = chosen.into_path().map_err(|e| e.to_string())?;
    fs::write(&path, content).map_err(|e| e.to_string())?;
    Ok(Some(path.to_string_lossy().into_owned()))
}

#[tauri::command]
pub fn install_blackhole(app: AppHandle) -> Result<(), String> {
    // BlackHole is an audio *driver*: its cask runs a pkg installer that needs
    // an admin password. brew asks for it on a TTY, and a GUI-spawned brew has
    // none -- it just stalls with no prompt and no output, which is exactly how
    // the in-app installer failed. So hand the install to Terminal, where the
    // user can authenticate and watch it run. (BlackHole is GPLv3; ADR-10 keeps
    // us installing it rather than bundling it.)
    let script = "tell application \"Terminal\"\n\
                  activate\n\
                  do script \"/opt/homebrew/bin/brew install --cask blackhole-2ch\"\n\
                  end tell";
    let (mut rx, child) = app
        .shell()
        .command("/usr/bin/osascript")
        .args(["-e", script])
        .spawn()
        .map_err(|e| e.to_string())?;

    let _ = app.emit(
        "blackhole-install-output",
        "Opening Terminal to install BlackHole — it will ask for your Mac password.\n\
         When it finishes, come back here and press \"Re-check audio devices\".\n"
            .to_string(),
    );

    tauri::async_runtime::spawn(async move {
        // Keep the child alive for the life of this task; dropping it
        // early must not tear down the still-running brew process.
        let _child = child;
        let mut success = false;

        // Stdout/Stderr/Terminated all arrive on this one ordered
        // channel, so emitting output lines as they're received and only
        // emitting "done" once `Terminated` arrives guarantees every
        // output line lands before the done event, with no separate
        // reader threads to race against a wait()-based completion check.
        while let Some(event) = rx.recv().await {
            match event {
                CommandEvent::Stdout(bytes) | CommandEvent::Stderr(bytes) => {
                    let line = String::from_utf8_lossy(&bytes).to_string();
                    let _ = app.emit("blackhole-install-output", line);
                }
                CommandEvent::Error(err) => {
                    let _ = app.emit("blackhole-install-output", format!("brew error: {err}"));
                }
                CommandEvent::Terminated(payload) => {
                    success = payload.code == Some(0);
                    break;
                }
                _ => {}
            }
        }

        let _ = app.emit("blackhole-install-done", success);
    });

    Ok(())
}

#[tauri::command]
pub fn restart_backend(app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    // Signal the sidecar event loop that the imminent `Terminated` event
    // is expected (see `sidecar::decide_termination_action`) *before*
    // killing the child, so it never races the automatic backoff-restart
    // path into spawning a second, untracked backend.
    if let Some(flag) = app.try_state::<RestartFlag>() {
        flag.0.store(true, Ordering::SeqCst);
    }
    if let Some(child) = state.child.lock().unwrap().take() {
        let _ = child.kill();
    }
    *state.backend.lock().unwrap() = None;
    sidecar::spawn_sidecar(&app).map_err(|e| e.to_string())
}

/// Current cached microphone authorization status (SPEC: see
/// `permissions::microphone_status` for the "authorized" / "denied" /
/// "restricted" / "not_determined" contract) -- polled by the Onboarding
/// audio step on mount and via its "Re-check" button.
#[tauri::command]
pub fn microphone_status() -> String {
    permissions::microphone_status().to_string()
}

/// Opens System Settings directly to the Microphone privacy pane, for the
/// "denied" case surfaced in the Onboarding audio step -- macOS never
/// re-prompts once a user has denied access, so this is the only way back in.
#[tauri::command]
pub fn open_mic_settings() -> Result<(), String> {
    std::process::Command::new("/usr/bin/open")
        .arg(MIC_SETTINGS_URL)
        .spawn()
        .map(|_| ())
        .map_err(|e| e.to_string())
}
