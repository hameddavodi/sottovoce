use tauri::menu::{Menu, MenuItem};
use tauri::tray::TrayIconBuilder;
use tauri::{AppHandle, Emitter, Manager};

/// Raw bytes of the generated tray icon (`icons/icon.png`, template-rendered
/// on macOS via `icon_as_template(true)` for automatic light/dark menu bar
/// adaptation). Requires the `image-png` Cargo feature (Cargo.toml).
const TRAY_ICON_BYTES: &[u8] = include_bytes!("../icons/icon.png");

pub fn build_tray(app: &AppHandle) -> tauri::Result<()> {
    let toggle_run = MenuItem::with_id(
        app,
        "toggle_run",
        "Start/Stop Subtitles",
        true,
        None::<&str>,
    )?;
    let show_overlay = MenuItem::with_id(app, "show_overlay", "Show Overlay", true, None::<&str>)?;
    let show_main = MenuItem::with_id(app, "show_main", "Settings…", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&toggle_run, &show_overlay, &show_main, &quit])?;

    let icon = tauri::image::Image::from_bytes(TRAY_ICON_BYTES)?;

    TrayIconBuilder::new()
        .icon(icon)
        .icon_as_template(true)
        .menu(&menu)
        .tooltip("SottoVoce")
        .on_menu_event(|app, event| match event.id.as_ref() {
            "toggle_run" => {
                let _ = app.emit("tray-toggle-run", ());
            }
            "show_overlay" => {
                if let Some(window) = app.get_webview_window("overlay") {
                    let is_visible = window.is_visible().unwrap_or(false);
                    let _ = if is_visible {
                        window.hide()
                    } else {
                        window.show()
                    };
                }
            }
            "show_main" => {
                if let Some(window) = app.get_webview_window("main") {
                    let _ = window.show();
                    let _ = window.set_focus();
                }
            }
            "quit" => app.exit(0),
            _ => {}
        })
        .build(app)?;

    Ok(())
}
