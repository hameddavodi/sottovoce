use std::sync::atomic::AtomicBool;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use tauri_plugin_shell::process::CommandChild;

/// Port + auth token the sidecar printed on its `SOTTOVOCE_READY` stdout
/// line (see `sidecar::parse_ready_line`). Mirrors the frontend's
/// `get_backend_info` return shape verbatim (SPEC §6).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendInfo {
    pub port: u16,
    pub token: String,
}

/// Managed app state (SPEC §6, exact shape).
pub struct AppState {
    pub backend: Mutex<Option<BackendInfo>>,
    pub child: Mutex<Option<CommandChild>>,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            backend: Mutex::new(None),
            child: Mutex::new(None),
        }
    }
}

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}

/// Separate managed flag (not part of `AppState`'s SPEC-mandated shape)
/// consulted by `sidecar.rs` so a `RunEvent::ExitRequested` in-flight
/// shutdown does not race with the restart-backoff loop.
pub struct ShutdownFlag(pub AtomicBool);

/// Separate managed flag set by `commands::restart_backend` before it kills
/// the current child, and consumed by the sidecar event loop's
/// `CommandEvent::Terminated` handler so a user-initiated restart doesn't
/// *also* trigger the automatic backoff-restart path -- see
/// `sidecar::decide_termination_action`. Without this, a manual restart
/// races the supervisor loop: both `restart_backend`'s explicit
/// `spawn_sidecar` call and the `Terminated` handler's `schedule_restart`
/// would spawn a new child, orphaning one of them (a full second MLX
/// daemon + mic capture, never killed).
pub struct RestartFlag(pub AtomicBool);
