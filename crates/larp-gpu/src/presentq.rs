//! A queue of its own for the swap chain under Streamline (opt-in:
//! `LARP_PRESENT_QUEUE_SL=1`).
//!
//! Why: on D3D12, Streamline's DLSS frame generation blocks the queue the
//! swap chain was made on until DLSS-G has run (`sl_dlss_g.h`:
//! `eBlockPresentingClientQueue`; the mode that blocks no client queue is
//! Vulkan-only). With the swap chain on the graphics queue, the title's next
//! frame cannot start on the card while DLSS-G generates: about 2.4 ms a
//! frame at 2x on an RTX 5080 at 4K (the baseline log's `CARD_TIMES` gap
//! right after `layer: the present's copy`). Here the swap chain is made on
//! a second DIRECT queue, so only that queue waits for DLSS-G.
//!
//! The design follows larpcity/larp #4020 ("Parallel Streamline", Soulize),
//! re-done for this code, where the present's copy and Streamline's tags
//! stay on the graphics queue:
//!
//! - The back buffer is still written on the graphics queue (the present's
//!   copy, or frame generation's own list for FSR). Before that, the
//!   graphics queue waits until the present queue has finished the last
//!   present of that buffer ([`before_back_buffer_write`]); after it, the
//!   present queue waits for the graphics queue's fence behind the write
//!   ([`after_back_buffer_write`]), and only then is `Present` called.
//!   Behind each `Present` the present queue signals its fence
//!   ([`after_present`]), which DLSS-G's own work is in front of.
//! - Streamline's inputs: the layer tags depth, motion vectors and the
//!   HUD-less picture as `eOnlyValidNow`, so Streamline copies each into a
//!   clone of its own pool on the tagging list (graphics queue). It gives a
//!   frame's clones back to the pool two present markers later, and its pool
//!   hands them out again assuming everything runs on one queue
//!   (`sl.chi/generic.cpp`, `ResourcePool::allocate`): at frame N's tags
//!   (its PresentStart marker is already set) the clones of frames up to
//!   N-2 may be written again. So before a frame's tags are copied, the
//!   graphics queue waits until the present queue has finished the present
//!   before the previous one (N-2), DLSS-G's work for it included
//!   ([`before_tags`]). Waiting for the previous present (N-1), as first
//!   done, held the graphics queue on the RTX 5080 (2026-12-12): with frame
//!   generation the present queue is paced to the screen and was often
//!   still on N-1 at N's tags, which gave 65-70 ms hitches. Not covered:
//!   DLSS-G reading frame N-2's clones again for present N-1 (its plugin's
//!   source is not public); artefacts in generated frames would show it.
//!   The line below counts the waits that still go on the queue. Streamline's own
//!   `DLSSGState::inputsProcessingCompletionFence` is not waited on as
//!   well: on D3D12 the present queue is blocked until DLSS-G's work has
//!   run, so the present queue's fence behind a present is at or past it,
//!   and asking `slDLSSGGetState` a second time each frame would split its
//!   "frames presented since the last call" count that `crate::dlssfg`
//!   reads.
//! - A resize waits for the present queue on the CPU ([`drain`]).
//!
//! Without the switch, without Streamline, or with Intel's XeSS frame
//! generation swap chain, the swap chain stays on the graphics queue and
//! nothing here does anything.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_NONE,
    ID3D12CommandQueue, ID3D12Device, ID3D12Fence,
};

/// Whether `LARP_PRESENT_QUEUE_SL` asks for the present queue.
pub(crate) fn wanted() -> bool {
    static WANTED: OnceLock<bool> = OnceLock::new();
    *WANTED.get_or_init(|| {
        std::env::var("LARP_PRESENT_QUEUE_SL")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
    })
}

struct State {
    /// The value last signalled on the present queue's fence.
    sent: u64,
    /// By back buffer index: the value signalled behind its last present.
    consumed: Vec<u64>,
}

struct PresentQueue {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    state: Mutex<State>,
}

// SAFETY: a D3D12 queue and fence are free-threaded; the state is behind
// its lock.
unsafe impl Send for PresentQueue {}
unsafe impl Sync for PresentQueue {}

/// Decided once, when the first swap chain is made.
static QUEUE: OnceLock<Option<PresentQueue>> = OnceLock::new();

fn queue() -> Option<&'static PresentQueue> {
    QUEUE.get().and_then(Option::as_ref)
}

/// Whether swap chain presents go through the present queue.
pub(crate) fn active() -> bool {
    queue().is_some()
}

/// The queue to make the swap chain on: the present queue where it is
/// asked for and Streamline is up (made at the first call), else
/// `graphics`.
pub(crate) fn for_swap_chain(
    device: &ID3D12Device,
    graphics: &ID3D12CommandQueue,
) -> ID3D12CommandQueue {
    let made = QUEUE.get_or_init(|| {
        if !wanted() {
            return None;
        }
        if !crate::streamline::active() || crate::xefg::on() {
            tracing::warn!(
                streamline = crate::streamline::active(),
                xess_fg = crate::xefg::on(),
                "present queue: LARP_PRESENT_QUEUE_SL asks for it, but it is only used with Streamline (and \
                 without XeSS frame generation); the swap chain stays on the graphics queue"
            );
            return None;
        }
        // SAFETY: plain object creation.
        let made = unsafe {
            device
                .CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .and_then(|queue| {
                    device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).map(|fence| (queue, fence))
                })
        };
        match made {
            Ok((queue, fence)) => {
                tracing::info!(
                    "present queue: the swap chain presents on a DIRECT queue of its own (LARP_PRESENT_QUEUE_SL); \
                     DLSS frame generation no longer holds the graphics queue"
                );
                Some(PresentQueue { queue, fence, state: Mutex::new(State { sent: 0, consumed: Vec::new() }) })
            }
            Err(error) => {
                tracing::warn!(%error, "present queue: not made; the swap chain stays on the graphics queue");
                None
            }
        }
    });
    made.as_ref()
        .map_or_else(|| graphics.clone(), |p| p.queue.clone())
}

fn completed(fence: &ID3D12Fence) -> u64 {
    // SAFETY: a plain query.
    unsafe { fence.GetCompletedValue() }
}

// Since the last line: waits put on the graphics queue because the present
// queue had not got that far yet, by reason; presents.
static WAITED_BACK_BUFFER: AtomicU64 = AtomicU64::new(0);
static WAITED_TAGS: AtomicU64 = AtomicU64::new(0);
static PRESENTS: AtomicU64 = AtomicU64::new(0);
/// The most earlier presents the present queue had not run yet, at a present.
static MOST_BEHIND: AtomicU64 = AtomicU64::new(0);

/// `graphics` runs nothing sent to it after this before the present queue
/// has reached `value` (a value signalled already).
fn graphics_waits(
    p: &PresentQueue,
    graphics: &ID3D12CommandQueue,
    value: u64,
    counter: &AtomicU64,
) {
    if value == 0 || completed(&p.fence) >= value {
        return;
    }
    // SAFETY: our queue and the present queue's fence, at a value whose
    // signal is on the present queue.
    if let Err(e) = unsafe { graphics.Wait(&p.fence, value) } {
        crate::host::fail(format_args!(
            "present queue: the graphics queue could not be told to wait ({e})"
        ));
    }
    counter.fetch_add(1, Relaxed);
}

/// Before a list on `graphics` writes back buffer `index`: the present
/// queue has finished that buffer's last present.
pub(crate) fn before_back_buffer_write(graphics: &ID3D12CommandQueue, index: u32) {
    let Some(p) = queue() else { return };
    let value = {
        let state = p.state.lock().unwrap_or_else(|e| e.into_inner());
        state.consumed.get(index as usize).copied().unwrap_or(0)
    };
    graphics_waits(p, graphics, value, &WAITED_BACK_BUFFER);
}

/// Before a list on `graphics` has Streamline copy a frame's tagged inputs:
/// the present queue has finished the present before the previous one, and
/// with it DLSS-G's work on the clones Streamline may now hand out again.
pub(crate) fn before_tags(graphics: &ID3D12CommandQueue) {
    let Some(p) = queue() else { return };
    let value = p.state.lock().unwrap_or_else(|e| e.into_inner()).sent.saturating_sub(1);
    graphics_waits(p, graphics, value, &WAITED_TAGS);
}

/// The back buffer was written on another queue, behind which `fence` is
/// signalled with `value`: the present queue waits for it before the
/// present that follows.
pub(crate) fn after_back_buffer_write(fence: &ID3D12Fence, value: u64) {
    let Some(p) = queue() else { return };
    if value == 0 || completed(fence) >= value {
        return;
    }
    // SAFETY: the present queue and a fence whose signal at `value` is on
    // the queue that wrote the buffer.
    if let Err(e) = unsafe { p.queue.Wait(fence, value) } {
        crate::host::fail(format_args!(
            "present queue: could not be told to wait for the graphics queue ({e})"
        ));
    }
}

/// Back buffer `index` was just presented: the present queue signals its
/// fence behind it.
pub(crate) fn after_present(index: u32) {
    let Some(p) = queue() else { return };
    let mut state = p.state.lock().unwrap_or_else(|e| e.into_inner());
    // Presents sent before this one that the present queue has not run yet.
    MOST_BEHIND.fetch_max(state.sent.saturating_sub(completed(&p.fence)), Relaxed);
    let value = state.sent + 1;
    // SAFETY: the present queue and its fence.
    if let Err(e) = unsafe { p.queue.Signal(&p.fence, value) } {
        crate::host::fail(format_args!(
            "present queue: its fence could not be signalled ({e})"
        ));
    }
    state.sent = value;
    let index = index as usize;
    if state.consumed.len() <= index {
        state.consumed.resize(index + 1, 0);
    }
    state.consumed[index] = value;
    drop(state);
    PRESENTS.fetch_add(1, Relaxed);
    line();
}

/// Waits (bounded: a removed device never signals) until the present queue
/// has run every present; for a resize, when no back buffer may be held.
pub(crate) fn drain() {
    let Some(p) = queue() else { return };
    let mut state = p.state.lock().unwrap_or_else(|e| e.into_inner());
    let until = Instant::now() + Duration::from_secs(2);
    while completed(&p.fence) < state.sent && Instant::now() < until {
        std::thread::sleep(Duration::from_micros(200));
    }
    if completed(&p.fence) < state.sent {
        tracing::warn!(
            sent = state.sent,
            done = completed(&p.fence),
            "present queue: still busy after 2 s at a resize"
        );
    }
    // New buffers: no present of theirs to wait for. The fence never goes
    // back.
    state.consumed.clear();
}

/// Every ten seconds or so, what was counted since the last line.
fn line() {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|t| t.elapsed() < Duration::from_secs(10)) {
        return;
    }
    let first = last.is_none();
    *last = Some(Instant::now());
    drop(last);
    let presents = PRESENTS.swap(0, Relaxed);
    if first {
        return;
    }
    tracing::info!(
        presents,
        graphics_waited_for_back_buffer = WAITED_BACK_BUFFER.swap(0, Relaxed),
        graphics_waited_before_tags = WAITED_TAGS.swap(0, Relaxed),
        most_presents_behind = MOST_BEHIND.swap(0, Relaxed),
        "present queue: since the last line (waits put on the graphics queue because the present queue was behind)"
    );
}

#[cfg(test)]
mod tests {
    #[test]
    fn off_without_the_switch() {
        // Nothing was made: every call is a no-op and nothing is active.
        assert!(!super::active());
        super::after_present(3);
        super::drain();
        assert!(!super::active());
    }
}
