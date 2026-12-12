//! `LARP_D3D12_BACKGROUND=0` (off by default in VODKA: unset leaves the
//! runtime's background work as it is): the D3D12 runtime's background
//! processing (the driver compiling shaders again on its "D3D Background
//! Thread"s, for minutes after pipelines were made or loaded, 30 to 150 ms of
//! processor a frame in a traced heavy scene) is switched off for the run with
//! `ID3D12Device6::SetBackgroundProcessingMode`.
//!
//! Ported from RicerBoy/DropItLikeItsHot (larp-dilih 1.3, `background.rs`,
//! GPL-3.0-or-later), there after dsvk/bandaid and Darner's
//! `DARNER_D3D12_BACKGROUND`. DILIH turns it off by default; VODKA keeps it an
//! opt-in until an A/B on VODKA shows it helps: the shaders the driver would
//! have improved stay as first compiled, so the GPU time a frame can rise
//! while the processor's falls (check both in the frame line).
//!
//! Windows allows `DISABLE_BACKGROUND_WORK` only with Developer Mode on (the
//! DirectX spec's BackgroundProcessing page: restricted so that games do not
//! ship with it set); without it the call fails and nothing changes.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK, D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
    ID3D12Device, ID3D12Device6,
};
use windows::core::Interface;

/// Whether the switch asks for the background work off: `0`, `off`, `false`
/// or `no` (any other value, or none, leaves it as it is).
fn wants_off(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        ["0", "off", "false", "no"].iter().any(|w| v.eq_ignore_ascii_case(w))
    })
}

/// Called once the host device is made.
pub(crate) fn at_device(device: &ID3D12Device) {
    if !wants_off(std::env::var("LARP_D3D12_BACKGROUND").ok().as_deref()) {
        return;
    }
    let Ok(device6) = device.cast::<ID3D12Device6>() else {
        tracing::warn!("LARP_D3D12_BACKGROUND=0: the device has no ID3D12Device6; background work left as it is");
        return;
    };
    // SAFETY: a plain device setting; no event or out value.
    let set = unsafe {
        device6.SetBackgroundProcessingMode(
            D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
            D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
            None,
            None,
        )
    };
    match set {
        Ok(()) => tracing::info!("the runtime's background shader work is switched off (LARP_D3D12_BACKGROUND=0)"),
        // The DirectX spec (BackgroundProcessing) restricts DISABLE_BACKGROUND_WORK
        // to systems with Windows Developer Mode on; elsewhere the call fails
        // (seen on an RTX 5080, Windows 11 26H2, Developer Mode off).
        Err(error) => tracing::warn!(
            %error,
            "LARP_D3D12_BACKGROUND=0: the runtime refused to switch its background shader work off, so it runs as \
             usual; Windows allows this only with Developer Mode on (Settings > System > For developers)"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::wants_off;

    #[test]
    fn only_an_off_word_switches_it_off() {
        assert!(!wants_off(None));
        assert!(!wants_off(Some("1")));
        assert!(!wants_off(Some("")));
        assert!(wants_off(Some("0")));
        assert!(wants_off(Some(" OFF ")));
        assert!(wants_off(Some("no")));
    }
}
