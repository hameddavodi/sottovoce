use std::sync::atomic::{AtomicBool, AtomicU64};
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

/// Managed app state (SPEC §6 shape: `backend` + `child`), plus a monotonic
/// `generation` counter added for the restart-race fix. Every spawn attempt and
/// every manual `restart_backend` bumps `generation`; a spawned child remembers
/// the value it was born with and compares against the live counter to tell
/// whether it is still the current backend or has been superseded -- replacing
/// the old single-bool restart flag that could not distinguish rapid or
/// racing restarts (see `sidecar::decide_termination_action`).
pub struct AppState {
    pub backend: Mutex<Option<BackendInfo>>,
    pub child: Mutex<Option<CommandChild>>,
    pub generation: AtomicU64,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            backend: Mutex::new(None),
            child: Mutex::new(None),
            generation: AtomicU64::new(0),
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
