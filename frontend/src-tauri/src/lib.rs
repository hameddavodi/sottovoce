mod commands;
mod permissions;
mod sidecar;
mod state;
mod tray;

use std::sync::atomic::{AtomicBool, Ordering};

use tauri::Manager;

use state::{AppState, ShutdownFlag};

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .plugin(tauri_plugin_store::Builder::new().build())
        .manage(AppState::new())
        .manage(ShutdownFlag(AtomicBool::new(false)))
        .invoke_handler(tauri::generate_handler![
            commands::get_backend_info,
            commands::set_click_through,
            commands::load_glossary,
            commands::save_glossary,
            commands::export_transcript,
            commands::install_blackhole,
            commands::check_blackhole_installed,
            commands::restart_backend,
            commands::microphone_status,
            commands::open_mic_settings,
            commands::open_system_audio_settings,
        ])
        .setup(|app| {
            #[cfg(target_os = "macos")]
            app.set_activation_policy(tauri::ActivationPolicy::Accessory);

            // Must run before `spawn_sidecar`: this is what makes the mic
            // permission prompt appear at all (attributed to this app), and
            // the sidecar's `ffmpeg` needs the resulting TCC grant to
            // already exist by the time it tries to capture audio.
            permissions::request_microphone_access();

            let handle = app.handle().clone();
            tray::build_tray(&handle)?;
            sidecar::spawn_sidecar(&handle)?;

            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building the SottoVoce application");

    app.run(|app_handle, event| {
        if let tauri::RunEvent::ExitRequested { .. } = event {
            if let Some(flag) = app_handle.try_state::<ShutdownFlag>() {
                flag.0.store(true, Ordering::SeqCst);
            }
            if let Some(state) = app_handle.try_state::<AppState>() {
                if let Some(child) = state.child.lock().unwrap().take() {
                    let _ = child.kill();
                }
            }
        }
    });
}
