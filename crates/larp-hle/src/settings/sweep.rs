//! `LARP_SETTINGS_SWEEP=1` (opt-in): measures what the title's settings
//! that take effect at once cost on this machine, in one unattended run.
//!
//! Once the world has run a while (`LARP_SETTINGS_SWEEP_WAIT`, seconds in
//! the world with a local player and nothing paused, default 60), each such setting is put in turn to its first choice and
//! to its last (the two ends of its list), then back to what this run had;
//! every step is left to settle and then timed (`LARP_SETTINGS_SWEEP_SECS`,
//! `settle,measure` in seconds, default `2,4`). The time is that of the
//! title's frames: the condition of the settings manager's update is asked
//! once a frame ([`super::asking`]), and with the card as the limit (the
//! Reflex sleep holds the frame back for it) a frame's interval is the
//! card's time for it. An end's cost is its median frame time against the
//! mean of the two medians of the setting as before, either side of it,
//! so the scene's own drift (the hour of the day moves on) mostly cancels.
//! `LARP_SETTINGS_SWEEP_ONLY=key,key` sweeps just those settings, through
//! every one of their choices rather than the two ends.
//!
//! The changes go the way the menu's do but are not written to the
//! settings file, and every setting is put back before the next one; the
//! last line is a table of all of them, cheapest saving first. Settings
//! whose change would end the measurement or say nothing about the card
//! (the window, the frame rate, the queues the title may use, the memory
//! budgets, settings no reader was found for) are left alone.

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use larp_game::settings::When;

use super::{Opt, Pick, QUEUED, State, ours, state};

/// Settings the sweep leaves alone (see the module's note).
const SKIPPED: &[&str] = &[
    "display_mode",
    "frame_rate",
    "desired_fps",
    "graphics_quality_preset",
    "async_compute_enabled",
    "transfer_queues_enabled",
    "hair_gpu_memory_budget",
    "max_tex_upgrades_per_frame",
    "map_msaa",
    "panel_scale",
    "first_person",
    "first_person_fov",
    "sync_interval",
    "gamma",
    "scaling_mode",
    "taa",
    "sharpen_intensity",
    "texture_quality",
    "texture_detail",
    "upscaler",
    "upscaler_scale",
    "upscaler_sharpener",
    "ray_reconstruction",
    "frame_generation",
    "frame_generator",
    "reflex",
    "frame_warp",
];

/// What `LARP_SETTINGS_SWEEP*` asks for.
#[derive(Clone, Debug, PartialEq)]
struct Asked {
    wait: Duration,
    settle: Duration,
    measure: Duration,
    only: Option<Vec<String>>,
}

fn parse(on: Option<&str>, wait: Option<&str>, secs: Option<&str>, only: Option<&str>) -> Option<Asked> {
    if !matches!(on.map(str::trim), Some("1" | "on")) {
        return None;
    }
    let seconds = |text: &str| text.trim().parse::<f64>().ok().filter(|s| (0.0..=3600.0).contains(s));
    let wait = wait.and_then(seconds).unwrap_or(60.0);
    let (settle, measure) = secs
        .and_then(|t| t.split_once(','))
        .and_then(|(a, b)| Some((seconds(a)?, seconds(b)?)))
        .filter(|&(_, m)| m >= 1.0)
        .unwrap_or((2.0, 4.0));
    let only = only
        .map(|t| t.split(',').map(|k| k.trim().to_owned()).filter(|k| !k.is_empty()).collect::<Vec<_>>())
        .filter(|keys| !keys.is_empty());
    Some(Asked {
        wait: Duration::from_secs_f64(wait),
        settle: Duration::from_secs_f64(settle),
        measure: Duration::from_secs_f64(measure),
        only,
    })
}

fn asked() -> Option<&'static Asked> {
    static ASKED: OnceLock<Option<Asked>> = OnceLock::new();
    ASKED
        .get_or_init(|| {
            let var = |name| std::env::var(name).ok();
            let asked = parse(
                var("LARP_SETTINGS_SWEEP").as_deref(),
                var("LARP_SETTINGS_SWEEP_WAIT").as_deref(),
                var("LARP_SETTINGS_SWEEP_SECS").as_deref(),
                var("LARP_SETTINGS_SWEEP_ONLY").as_deref(),
            );
            if let Some(a) = &asked {
                tracing::info!(
                    "settings sweep (LARP_SETTINGS_SWEEP): starts after {:.0} s in the world; {:.0} s to settle and {:.0} s timed per step; the settings file is not written",
                    a.wait.as_secs_f64(),
                    a.settle.as_secs_f64(),
                    a.measure.as_secs_f64()
                );
            }
            asked
        })
        .as_ref()
}

/// One step: the option (its index), the pick it is put to, and whether
/// that is the option standing as before (a reference step).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Step {
    opt: usize,
    pick: Pick,
    reference: bool,
}

/// Frame times of one step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Timed {
    frames: usize,
    mean: f64,
    median: f64,
    p95: f64,
}

fn timed(intervals: &mut [f64]) -> Timed {
    if intervals.is_empty() {
        return Timed::default();
    }
    intervals.sort_by(f64::total_cmp);
    let at = |q: f64| intervals[((intervals.len() as f64 * q).ceil() as usize).clamp(1, intervals.len()) - 1];
    Timed {
        frames: intervals.len(),
        mean: intervals.iter().sum::<f64>() / intervals.len() as f64,
        median: at(0.5),
        p95: at(0.95),
    }
}

enum Phase {
    /// Not yet in the world (a local player, nothing paused).
    Idle,
    /// In the world since then.
    Waiting(Instant),
    /// Step `at` of `steps`: put (or last found in the world) at `since`,
    /// timed from `since + settle`.
    Running { steps: Vec<Step>, at: usize, since: Instant, intervals: Vec<f64>, results: Vec<(Step, Timed)> },
    Done,
}

struct Sweep {
    phase: Phase,
    first: Option<Instant>,
    last: Option<Instant>,
}

static SWEEP: Mutex<Sweep> = Mutex::new(Sweep { phase: Phase::Idle, first: None, last: None });

/// Whether the sweep may change an option (see [`SKIPPED`]).
fn sweeps(o: &Opt, live: bool, only: Option<&[String]>) -> bool {
    let key = o.def.key;
    o.env.is_none()
        && o.queued.is_none()
        && o.def.choices.len() >= 2
        && o.when(live) == When::Now
        && match only {
            Some(keys) => keys.iter().any(|k| k == key),
            None => !SKIPPED.contains(&key),
        }
}

/// The steps for the options as they stand: per option, its first choice
/// and its last (`every`: each of its choices) where it is not there
/// already, each followed by the option as before.
fn plan(opts: &[(Pick, usize)], every: bool) -> Vec<Step> {
    let mut steps = Vec::new();
    for (opt, &(running, choices)) in opts.iter().enumerate() {
        if choices < 2 {
            continue;
        }
        let picks: Vec<usize> = if every { (0..choices).collect() } else { vec![0, choices - 1] };
        for end in picks {
            if running != Some(end) {
                steps.push(Step { opt, pick: Some(end), reference: false });
                steps.push(Step { opt, pick: running, reference: true });
            }
        }
    }
    steps
}

/// Puts option `o` to `pick` for this run only (the menu's way, without
/// the file).
fn put(s: &mut State, o: usize, pick: Pick) {
    let opt = &mut s.opts[o];
    if opt.def.target.in_block() {
        opt.queued = Some(pick);
        QUEUED.store(true, std::sync::atomic::Ordering::Release);
    } else {
        opt.running = pick;
        ours(opt.def.target, pick.map(|i| opt.def.choices[i].value));
    }
}

/// The title's frame: at the entry of the settings manager's update's
/// condition, before a queued change is given.
pub(super) fn frame() {
    let Some(asked) = asked() else { return };
    let now = Instant::now();
    let in_world = crate::vehicle::in_world();
    let mut sweep = SWEEP.lock().unwrap_or_else(|e| e.into_inner());
    let first = *sweep.first.get_or_insert(now);
    let interval = sweep.last.replace(now).map(|last| now.duration_since(last).as_secs_f64() * 1e3);
    let next = match &mut sweep.phase {
        Phase::Idle if in_world => Some(Phase::Waiting(now)),
        Phase::Idle => {
            static TOLD: std::sync::Once = std::sync::Once::new();
            if now.duration_since(first) > Duration::from_secs(900) {
                TOLD.call_once(|| {
                    tracing::warn!("settings sweep: no sign of the world (a local player, nothing paused) in 15 minutes; it has not started");
                });
            }
            None
        }
        Phase::Waiting(_) if !in_world => Some(Phase::Idle),
        Phase::Waiting(since) => (now.duration_since(*since) >= asked.wait).then(|| start(asked, now)),
        Phase::Running { since, intervals, .. } if !in_world => {
            // A menu or a pause: this step is timed again from the world's
            // next frame.
            *since = now;
            intervals.clear();
            None
        }
        Phase::Running { steps, at, since, intervals, results } => {
            if now.duration_since(*since) > asked.settle
                && let Some(ms) = interval
            {
                intervals.push(ms);
            }
            if now.duration_since(*since) < asked.settle + asked.measure {
                return;
            }
            let step = steps[*at];
            let t = timed(intervals);
            intervals.clear();
            log_step(step, t, *at, steps.len());
            results.push((step, t));
            *at += 1;
            *since = now;
            match steps.get(*at) {
                Some(&next) => {
                    if let Some(s) = state().as_mut() {
                        put(s, next.opt, next.pick);
                    }
                    None
                }
                None => {
                    report(results);
                    Some(Phase::Done)
                }
            }
        }
        Phase::Done => None,
    };
    if let Some(next) = next {
        sweep.phase = next;
    }
}

fn start(asked: &Asked, now: Instant) -> Phase {
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return Phase::Done };
    let live = s.live && s.manager.is_some();
    let picked: Vec<usize> = (0..s.opts.len()).filter(|&o| sweeps(&s.opts[o], live, asked.only.as_deref())).collect();
    let ends: Vec<(Pick, usize)> = picked.iter().map(|&o| (s.opts[o].running, s.opts[o].def.choices.len())).collect();
    let mut steps: Vec<Step> = plan(&ends, asked.only.is_some()).into_iter().map(|st| Step { opt: picked[st.opt], ..st }).collect();
    // A reference step first: the run as it stands.
    if let Some(&first) = steps.first() {
        steps.insert(0, Step { opt: first.opt, pick: s.opts[first.opt].running, reference: true });
    }
    let per = (asked.settle + asked.measure).as_secs_f64();
    tracing::info!(
        "settings sweep: {} settings, {} steps, about {:.0} minutes; the world should stay as it is (standing, the camera still)",
        picked.len(),
        steps.len(),
        steps.len() as f64 * per / 60.0
    );
    match steps.first() {
        Some(&first) => {
            put(s, first.opt, first.pick);
            Phase::Running { steps, at: 0, since: now, intervals: Vec::new(), results: Vec::new() }
        }
        None => {
            tracing::warn!("settings sweep: no setting to sweep");
            Phase::Done
        }
    }
}

/// The option's key and the text of a pick, for the log.
fn named(step: Step) -> (String, String) {
    let guard = state();
    match guard.as_ref().and_then(|s| s.opts.get(step.opt)) {
        Some(o) => (o.def.key.to_owned(), o.text(step.pick)),
        None => (format!("#{}", step.opt), String::new()),
    }
}

fn log_step(step: Step, t: Timed, at: usize, of: usize) {
    let (key, text) = named(step);
    tracing::info!(
        "settings sweep: step {}/{} {key}={text}{}: median {:.2} ms a frame, mean {:.2}, 95th {:.2} ms, {} frames",
        at + 1,
        of,
        if step.reference { " (as before)" } else { "" },
        t.median,
        t.mean,
        t.p95,
        t.frames
    );
}

/// An end's cost against the option as before on both sides of it.
#[derive(Clone, Debug, PartialEq)]
struct Cost {
    opt: usize,
    pick: Pick,
    /// Of the medians: a frame that waited for a new pipeline or another
    /// one-off moves the mean of a short step, not its median.
    delta: f64,
    delta_mean: f64,
    delta_p95: f64,
}

fn costs(results: &[(Step, Timed)]) -> Vec<Cost> {
    let mut costs = Vec::new();
    for (i, &(step, t)) in results.iter().enumerate() {
        if step.reference || t.frames == 0 {
            continue;
        }
        let around: Vec<Timed> = [i.checked_sub(1), Some(i + 1)]
            .into_iter()
            .flatten()
            .filter_map(|j| results.get(j))
            .filter(|(s, t)| s.reference && t.frames > 0)
            .map(|&(_, t)| t)
            .collect();
        if around.is_empty() {
            continue;
        }
        let n = around.len() as f64;
        let of = |f: fn(&Timed) -> f64| around.iter().map(f).sum::<f64>() / n;
        costs.push(Cost {
            opt: step.opt,
            pick: step.pick,
            delta: t.median - of(|t| t.median),
            delta_mean: t.mean - of(|t| t.mean),
            delta_p95: t.p95 - of(|t| t.p95),
        });
    }
    costs.sort_by(|a, b| a.delta.total_cmp(&b.delta));
    costs
}

fn report(results: &[(Step, Timed)]) {
    let refs: Vec<f64> = results.iter().filter(|(s, t)| s.reference && t.frames > 0).map(|(_, t)| t.median).collect();
    let spread = refs.iter().copied().fold(f64::NEG_INFINITY, f64::max) - refs.iter().copied().fold(f64::INFINITY, f64::min);
    let rows: Vec<String> = costs(results)
        .iter()
        .map(|c| {
            let (key, text) = named(Step { opt: c.opt, pick: c.pick, reference: false });
            let (_, before) = named(Step {
                opt: c.opt,
                pick: results.iter().find(|(s, _)| s.opt == c.opt && s.reference).and_then(|(s, _)| s.pick),
                reference: true,
            });
            format!("{key} {before} -> {text}: {:+.2} ms (mean {:+.2}, 95th {:+.2})", c.delta, c.delta_mean, c.delta_p95)
        })
        .collect();
    tracing::info!(
        "settings sweep done: {} steps; the frame's median as before ranged {:.2} ms over the run (changes under that are noise); each setting's ends against it as before (medians), cheapest first: {}",
        results.len(),
        if refs.is_empty() { 0.0 } else { spread },
        rows.join("; ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sweep_is_opt_in_with_sane_times() {
        assert_eq!(parse(None, None, None, None), None);
        assert_eq!(parse(Some("0"), None, None, None), None);
        let a = parse(Some("1"), None, None, None).unwrap();
        assert_eq!((a.wait, a.settle, a.measure), (Duration::from_secs(60), Duration::from_secs(2), Duration::from_secs(4)));
        assert_eq!(a.only, None);
        let a = parse(Some("1"), Some("30"), Some("3,10"), Some("lod_scale, grass_lod,")).unwrap();
        assert_eq!((a.wait, a.settle, a.measure), (Duration::from_secs(30), Duration::from_secs(3), Duration::from_secs(10)));
        assert_eq!(a.only, Some(vec!["lod_scale".to_owned(), "grass_lod".to_owned()]));
        // A measurement under a second, or nonsense, keeps the defaults.
        let a = parse(Some("1"), Some("x"), Some("1,0.5"), Some(" , ")).unwrap();
        assert_eq!((a.wait, a.measure), (Duration::from_secs(60), Duration::from_secs(4)));
        assert_eq!(a.only, None);
    }

    #[test]
    fn each_end_is_measured_between_two_references() {
        // At the title's value, in the middle, at the first end.
        let steps = plan(&[(None, 3), (Some(1), 4), (Some(0), 2), (Some(0), 1)], false);
        let at = |opt, pick, reference| Step { opt, pick, reference };
        assert_eq!(
            steps,
            vec![
                at(0, Some(0), false),
                at(0, None, true),
                at(0, Some(2), false),
                at(0, None, true),
                at(1, Some(0), false),
                at(1, Some(1), true),
                at(1, Some(3), false),
                at(1, Some(1), true),
                at(2, Some(1), false),
                at(2, Some(0), true),
            ]
        );
    }

    #[test]
    fn a_focused_sweep_takes_every_choice() {
        let at = |pick, reference| Step { opt: 0, pick: Some(pick), reference };
        assert_eq!(
            plan(&[(Some(1), 3)], true),
            vec![at(0, false), at(1, true), at(2, false), at(1, true)]
        );
    }

    #[test]
    fn costs_are_against_the_references_around_them() {
        let t = |mean, p95| Timed { frames: 100, mean, median: mean, p95 };
        let s = |pick, reference| Step { opt: 0, pick, reference };
        let results = [
            (s(None, true), t(32.0, 35.0)),
            (s(Some(0), false), t(30.0, 33.0)),
            (s(None, true), t(32.4, 35.4)),
            (s(Some(3), false), t(33.2, 36.0)),
            (s(None, true), t(32.0, 35.0)),
        ];
        let c = costs(&results);
        assert_eq!(c.len(), 2);
        assert_eq!(c[0].pick, Some(0));
        assert!((c[0].delta + 2.2).abs() < 1e-9);
        assert!((c[1].delta - 1.0).abs() < 1e-9);
        assert!((c[1].delta_p95 - 0.8).abs() < 1e-9);
    }

    #[test]
    fn the_95th_is_of_the_sorted_times() {
        let mut v: Vec<f64> = (1..=100).map(f64::from).collect();
        v.reverse();
        let t = timed(&mut v);
        assert_eq!((t.frames, t.median, t.p95), (100, 50.0, 95.0));
        assert!((t.mean - 50.5).abs() < 1e-9);
        assert_eq!(timed(&mut []), Timed::default());
    }
}
