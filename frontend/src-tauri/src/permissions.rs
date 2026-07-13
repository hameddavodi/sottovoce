//! macOS microphone authorization (AVFoundation).
//!
//! Root cause of "capture silently yields nothing": nothing in the app ever
//! asked macOS for microphone access, so no TCC prompt ever appeared for
//! *any* process in this app's chain -- not for `it.sottovoce.app`, and
//! (since a spawned child inherits its parent's TCC attribution) not for the
//! sidecar or the `ffmpeg` it shells out to either. `NSMicrophoneUsageDescription`
//! being present in Info.plist is necessary but not sufficient; something has
//! to actually call into AVFoundation to trigger the system prompt.
//!
//! `request_microphone_access` does exactly that, attributed to this app
//! bundle, so the prompt appears (or the existing grant is reused) before
//! the sidecar -- and therefore `ffmpeg` -- ever starts. All `objc2`/AVFoundation
//! unsafety is confined to this module.

#[cfg(target_os = "macos")]
mod macos {
    use std::sync::atomic::{AtomicU8, Ordering};

    use block2::RcBlock;
    use objc2::runtime::Bool;
    use objc2_av_foundation::{AVAuthorizationStatus, AVCaptureDevice};

    const NOT_DETERMINED: u8 = 0;
    const RESTRICTED: u8 = 1;
    const DENIED: u8 = 2;
    const AUTHORIZED: u8 = 3;

    /// Last-observed authorization status, updated synchronously by
    /// `request_microphone_access`'s own status check and, later, by its
    /// fire-and-forget completion handler. Cached here (rather than
    /// re-querying AVFoundation) so the `microphone_status` Tauri command
    /// can stay a cheap, synchronous, non-`unsafe` read.
    static LAST_STATUS: AtomicU8 = AtomicU8::new(NOT_DETERMINED);

    fn status_label(code: u8) -> &'static str {
        match code {
            AUTHORIZED => "authorized",
            DENIED => "denied",
            RESTRICTED => "restricted",
            _ => "not_determined",
        }
    }

    fn encode_status(status: AVAuthorizationStatus) -> u8 {
        match status {
            AVAuthorizationStatus::Authorized => AUTHORIZED,
            AVAuthorizationStatus::Denied => DENIED,
            AVAuthorizationStatus::Restricted => RESTRICTED,
            // `AVAuthorizationStatus::NotDetermined`, or any value Apple adds
            // in a future SDK that this crate doesn't know about yet.
            _ => NOT_DETERMINED,
        }
    }

    fn record_status(code: u8) {
        LAST_STATUS.store(code, Ordering::SeqCst);
        eprintln!(
            "[sottovoce] microphone authorization: {}",
            status_label(code)
        );
    }

    /// Requests microphone access from macOS via AVFoundation.
    ///
    /// Must run before `sidecar::spawn_sidecar`: the TCC prompt this
    /// triggers is attributed to *this* process (`it.sottovoce.app`), and
    /// the sidecar/`ffmpeg` it later spawns inherit that grant rather than
    /// ever being asked for one directly. Fire-and-forget -- does not block
    /// the calling thread (this runs on the main thread, during Tauri's
    /// `setup()`) waiting for the user to answer the system dialog.
    ///
    /// Never panics: any unexpected AVFoundation state degrades to logging
    /// and leaving the cached status as "not_determined" rather than
    /// crashing the app.
    pub fn request_microphone_access() {
        // SAFETY: `AVMediaTypeAudio` is a constant NSString provided by the
        // AVFoundation framework on every macOS version this app supports
        // (minimum 14.0, per tauri.conf.json); reading it does not by
        // itself call into Objective-C.
        let media_type = unsafe { objc2_av_foundation::AVMediaTypeAudio };
        let Some(media_type) = media_type else {
            eprintln!(
                "[sottovoce] microphone authorization: AVMediaTypeAudio unavailable, skipping request"
            );
            return;
        };

        // SAFETY: `authorizationStatusForMediaType` is called exactly per
        // Apple's documented contract: a valid, non-null media type
        // (`AVMediaTypeAudio`) and no other preconditions.
        let status = unsafe { AVCaptureDevice::authorizationStatusForMediaType(media_type) };
        record_status(encode_status(status));

        if status != AVAuthorizationStatus::NotDetermined {
            // Already decided by a previous run (or an MDM/profile-managed
            // restriction) -- macOS won't show a prompt again regardless,
            // so there's nothing further to request.
            return;
        }

        let handler = RcBlock::new(move |granted: Bool| {
            record_status(if granted.as_bool() {
                AUTHORIZED
            } else {
                DENIED
            });
        });

        // SAFETY: called exactly per Apple's documented contract -- a valid,
        // non-null media type and a completion handler block matching the
        // `Fn(Bool)` signature `requestAccessForMediaType_completionHandler`
        // requires. The handler runs later, on an arbitrary dispatch queue
        // chosen by AVFoundation; `record_status` only touches an atomic and
        // stderr, so it's safe to run from any thread.
        unsafe {
            AVCaptureDevice::requestAccessForMediaType_completionHandler(media_type, &handler);
        }
    }

    /// Cached microphone authorization status: `"authorized"`, `"denied"`,
    /// `"restricted"`, or `"not_determined"`.
    pub fn microphone_status() -> &'static str {
        status_label(LAST_STATUS.load(Ordering::SeqCst))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        // Deliberately never calls `request_microphone_access` from a test:
        // it triggers a real AVFoundation call and, the first time, a real
        // system permission dialog -- not something `cargo test` should ever
        // pop on a dev machine or CI runner.

        #[test]
        fn status_label_maps_every_known_code() {
            assert_eq!(status_label(NOT_DETERMINED), "not_determined");
            assert_eq!(status_label(RESTRICTED), "restricted");
            assert_eq!(status_label(DENIED), "denied");
            assert_eq!(status_label(AUTHORIZED), "authorized");
        }

        #[test]
        fn status_label_falls_back_to_not_determined_for_unknown_codes() {
            assert_eq!(status_label(u8::MAX), "not_determined");
        }

        #[test]
        fn encode_status_maps_every_known_status() {
            assert_eq!(
                encode_status(AVAuthorizationStatus::NotDetermined),
                NOT_DETERMINED
            );
            assert_eq!(encode_status(AVAuthorizationStatus::Restricted), RESTRICTED);
            assert_eq!(encode_status(AVAuthorizationStatus::Denied), DENIED);
            assert_eq!(encode_status(AVAuthorizationStatus::Authorized), AUTHORIZED);
        }

        #[test]
        fn microphone_status_defaults_to_not_determined_before_any_request() {
            assert_eq!(microphone_status(), "not_determined");
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos::{microphone_status, request_microphone_access};

/// Non-macOS builds (e.g. a Linux/CI type-check of this crate): no
/// microphone permission model to request against, so both calls are no-ops
/// that always report "not_determined".
#[cfg(not(target_os = "macos"))]
pub fn request_microphone_access() {}

#[cfg(not(target_os = "macos"))]
pub fn microphone_status() -> &'static str {
    "not_determined"
}
