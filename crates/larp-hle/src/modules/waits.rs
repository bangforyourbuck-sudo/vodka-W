//! The title's `Sleep`, passed to the host with the call's place in the
//! title noted for the frame's waits (`larp_gpu::framewaits`): its
//! polls sleep where its render thread ends a frame and where one of its
//! pools has run out, and only the place tells those apart.
#![allow(non_snake_case)]

use std::sync::{Once, OnceLock};

use crate::{HleModule, hle_export, runtime};

/// `Sleep(ms)`: the return address is the place, and it is on the stack
/// only here, before any frame of ours.
#[unsafe(naked)]
extern "system" fn Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from)
}

/// `Sleep(ms)` called from `caller`.
extern "system" fn sleep_from(ms: u32, caller: usize) {
    // An offset past the image's end is a caller above the title, and
    // reads as one.
    let place = runtime::main_image().and_then(|base| caller.checked_sub(base)).unwrap_or(0);
    larp_gpu::framewaits::title_sleep(place, ms, || {
        if !(exact() && exact_sleep(ms)) {
            // SAFETY: plain wait.
            unsafe { windows_sys::Win32::System::Threading::Sleep(ms) }
        }
    });
}

/// Whether `value` of `LARP_TITLE_SLEEP` asks for exact sleeps.
fn parse_exact(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("exact" | "1"))
}

/// `LARP_TITLE_SLEEP=exact` (opt-in): the title's `Sleep(ms)` of a
/// millisecond or more waits on a high-resolution timer and so returns
/// when the time is up. A plain `Sleep` returns at the system's next
/// timer tick after it, which at the 1 ms period the layer asks for is
/// 0.7 ms late on average: the title's `Sleep(1)` and `Sleep(2)` polls
/// measure 1.7 and 2.75 ms asleep (`LARP_CARD_TIMES`).
fn exact() -> bool {
    static EXACT: OnceLock<bool> = OnceLock::new();
    *EXACT.get_or_init(|| {
        let exact = parse_exact(std::env::var("LARP_TITLE_SLEEP").ok().as_deref());
        if exact {
            tracing::info!("the title's Sleep calls wait on a high-resolution timer (LARP_TITLE_SLEEP=exact)");
        }
        exact
    })
}

/// A thread's high-resolution timer (null: this Windows has none), closed
/// with the thread.
struct Timer(windows_sys::Win32::Foundation::HANDLE);

impl Timer {
    fn new() -> Self {
        use windows_sys::Win32::System::Threading::{
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, TIMER_ALL_ACCESS,
        };
        // SAFETY: an unnamed timer with default security.
        let timer = unsafe {
            CreateWaitableTimerExW(
                core::ptr::null(),
                core::ptr::null(),
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                TIMER_ALL_ACCESS,
            )
        };
        if timer.is_null() {
            static TOLD: Once = Once::new();
            TOLD.call_once(|| {
                tracing::warn!(
                    "LARP_TITLE_SLEEP=exact: this Windows has no high-resolution timers ({}); the title's Sleep calls stay plain",
                    std::io::Error::last_os_error()
                );
            });
        }
        Self(timer)
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: our handle, closed once.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0) };
        }
    }
}

thread_local! {
    static TIMER: Timer = Timer::new();
}

/// Sleeps `ms` milliseconds on this thread's high-resolution timer.
/// False: nothing was slept (a yield, an endless sleep, no timer, a thread
/// that is ending), and the plain `Sleep` is the caller's to make.
fn exact_sleep(ms: u32) -> bool {
    use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
    use windows_sys::Win32::System::Threading::{INFINITE, SetWaitableTimer, WaitForSingleObject};
    // `Sleep(0)` gives the rest of the time slice away, which no timer does.
    if ms == 0 || ms == INFINITE {
        return false;
    }
    TIMER
        .try_with(|timer| {
            if timer.0.is_null() {
                return false;
            }
            // Negative: from now, in 100 ns units.
            let due = -i64::from(ms) * 10_000;
            // SAFETY: our live timer; no completion routine.
            unsafe {
                SetWaitableTimer(timer.0, &due, 0, None, core::ptr::null(), 0) != 0
                    && WaitForSingleObject(timer.0, INFINITE) == WAIT_OBJECT_0
            }
        })
        .unwrap_or(false)
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "waits",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports: vec![hle_export!(Sleep)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_opt_in() {
        assert!(!parse_exact(None));
        assert!(!parse_exact(Some("")));
        assert!(!parse_exact(Some("0")));
        assert!(parse_exact(Some("exact")));
        assert!(parse_exact(Some(" 1 ")));
    }

    #[test]
    fn an_exact_sleep_waits_its_time_and_not_a_tick_more() {
        // A yield and an endless sleep are left to the plain call.
        assert!(!exact_sleep(0));
        assert!(!exact_sleep(u32::MAX));
        let began = std::time::Instant::now();
        let slept = (0..20).all(|_| exact_sleep(2));
        let took = began.elapsed();
        if !slept {
            // No high-resolution timers on this Windows.
            return;
        }
        // Not early (the clocks of the timer and of `Instant` differ a
        // little): the title's polls count on the time at least.
        assert!(took >= std::time::Duration::from_millis(38), "{took:?}");
    }
}
