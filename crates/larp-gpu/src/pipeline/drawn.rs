//! The graphics pipelines draws asked for in recent runs, made and kept at
//! the start (`super::make`, `Pending::make`).
//!
//! A graphics pipeline made at the start with nothing asking for it is
//! released once its blob is on disk, and a warm start's manifest passes it
//! over undescribed (`super::manifest`): the first draw with it in the world
//! makes it again, from its blob, on the thread that asks or on one of the
//! two below-normal workers of play, while the draw waits. A place's first
//! visit in a run then waits for every pipeline it draws with (101 to 109 ms
//! waits in #323, 8 to 12 made a minute while driving in #224), however many
//! runs drew there before (#300).
//!
//! So the key of each graphics pipeline a draw asks for (`make::ready`, its
//! first ask in the run) is written to [`FILE`] beside the list of creations,
//! and the next start makes the most recent of them ([`cap`]) and keeps them,
//! as if a draw had asked: with the listed pipelines, while the title is held
//! at its menu. Kept so, each holds its driver code in the host's memory (the
//! 95,000 of a run held 11.7 GB, some 120 KB each), so the start keeps:
//!
//! - no more than [`cap`] of them: 2,048 with 16 GB of RAM or less (or not
//!   known), 4,096 with more (LarpCity's reports: a session draws with 1,900
//!   to 4,900);
//! - none while the system is short of memory ([`paused_after`]): Windows'
//!   commit headroom under 4 GiB or free RAM under 2 GiB (until back to 6 and
//!   3 GiB), or the card's use at or over the layer's target
//!   (`crate::cardmem`). Sampled at the first such pipeline and every
//!   [`CHECK_STRIDE`]th; one not kept is released as before.
//!
//! Ported from LarpCity (`larpcity/larp` commit `0ef11a7`, "keep previously
//! drawn graphics PSOs resident with commit guard", with the guard's resume of
//! `larpcity/larp#2469` and the torn-line care of `larpcity/larp#1313`;
//! GPL-3.0-or-later). Unlike there (every key ever drawn, kept with no cap),
//! the file is ordered by run and the start keeps a bounded number of the
//! most recent: the newest run's in the order first drawn, then those of the
//! run before that are not in yet, and so on.
//!
//! The file: a line [`RUN`] at the start of each run's keys, then a key (32
//! lower-case hex digits) a line, each at most once a run. Other lines (a
//! torn last line) are ignored, and an append after one begins on a line of
//! its own. A start whose file has more than [`COMPACT_AT`] keys writes it
//! anew with the [`HISTORY_MOST`] most recent, to a temporary name renamed
//! over it.
//!
//! `LARP_KEEP_DRAWN_PIPELINES`: unset, empty, `1`, `on`, `true` or `yes` on
//! with the default cap; `0`, `off`, `false` or `no` off (nothing written,
//! nothing kept: the start releases every unasked graphics pipeline, as
//! before); a number from 1 the cap, up to [`HISTORY_MOST`]. Any other value
//! warns and is on. It changes no blob's name (`super::manifest`'s
//! `RUNTIME_ONLY`).

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

const FILE: &str = "drawn-pipelines.txt";
/// The line that begins a run's keys.
const RUN: &str = "--";
/// The default cap with 16 GB of RAM or less, and with more.
const CAP_SMALL: usize = 2_048;
const CAP: usize = 4_096;
/// Installed RAM (in whole GiB, as the system counts it: a 16 GB PC has
/// 15) up to which [`CAP_SMALL`] is the default.
const SMALL_RAM_GIB: u64 = 16;
/// The most keys the file keeps when written anew, and the keys it holds
/// before it is.
const HISTORY_MOST: usize = 16_384;
const COMPACT_AT: usize = 2 * HISTORY_MOST;
const _: () = assert!(CAP_SMALL <= CAP && CAP <= HISTORY_MOST);

/// Windows' commit headroom and free RAM under which the start keeps no
/// more ([`paused_after`]), and from which it keeps them again.
const COMMIT_FLOOR: u64 = 4 << 30;
const COMMIT_RESUME: u64 = 6 << 30;
const RAM_FLOOR: u64 = 2 << 30;
const RAM_RESUME: u64 = 3 << 30;
/// The memory is sampled at the first pipeline of the history made and at
/// every this many after.
const CHECK_STRIDE: u64 = 16;

/// Pipelines of the history kept at their making (`Pending::make`), and
/// those released because memory was short.
pub(super) static KEPT: AtomicU64 = AtomicU64::new(0);
pub(super) static PAUSED_SKIPS: AtomicU64 = AtomicU64::new(0);

/// What `LARP_KEEP_DRAWN_PIPELINES` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Asked {
    Off,
    Default,
    Most(usize),
}

/// `LARP_KEEP_DRAWN_PIPELINES`'s value (see the module's docs).
fn parse(value: Option<&OsStr>) -> Asked {
    let Some(raw) = value else { return Asked::Default };
    let lossy = raw.to_string_lossy();
    let said = lossy.trim().to_ascii_lowercase();
    match said.as_str() {
        "" | "1" | "on" | "true" | "yes" => Asked::Default,
        "0" | "off" | "false" | "no" => Asked::Off,
        number => match number.parse::<usize>() {
            Ok(most) => Asked::Most(most.min(HISTORY_MOST)),
            Err(_) => {
                tracing::warn!(
                    "LARP_KEEP_DRAWN_PIPELINES: {raw:?} is none of 0, 1, on, off or a number; read as on"
                );
                Asked::Default
            }
        },
    }
}

/// The most pipelines of the history the start keeps; `None`: off.
fn cap_for(asked: Asked, ram_gib: Option<u64>) -> Option<usize> {
    match asked {
        Asked::Off => None,
        Asked::Most(most) => Some(most),
        Asked::Default => Some(match ram_gib {
            Some(gib) if gib > SMALL_RAM_GIB => CAP,
            _ => CAP_SMALL,
        }),
    }
}

/// This run's cap ([`cap_for`]); `None`: off, or no folder for the lists.
fn cap() -> Option<usize> {
    static CAP_NOW: OnceLock<Option<usize>> = OnceLock::new();
    *CAP_NOW.get_or_init(|| {
        let ram_gib = installed_ram_gib();
        let cap = cap_for(parse(std::env::var_os("LARP_KEEP_DRAWN_PIPELINES").as_deref()), ram_gib);
        if cap.is_none() {
            tracing::info!(
                "pipelines: those draws asked for in recent runs are not kept (LARP_KEEP_DRAWN_PIPELINES)"
            );
        }
        cap.filter(|_| super::blobs::dir().is_some())
    })
}

/// Installed RAM in whole GiB as the system counts it; `None` if not known.
fn installed_ram_gib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    (ok && m.ullTotalPhys > 0).then_some(m.ullTotalPhys >> 30)
}

/// This run's draws not written yet, and what of them it has seen.
#[derive(Default)]
struct Noted {
    seen: HashSet<String>,
    fresh: Vec<String>,
    /// The run's [`RUN`] line is written.
    marked: bool,
}

static NOTED: Mutex<Option<Noted>> = Mutex::new(None);
/// One reading or writing of the file at a time.
static FILE_LOCK: Mutex<()> = Mutex::new(());

/// A draw asked for the graphics pipeline with `key`, for the first time
/// in this run (`make::ready`): put aside for the next save.
pub(super) fn note(key: &str) {
    if cap().is_none() {
        return;
    }
    note_into(&NOTED, key);
}

fn note_into(noted: &Mutex<Option<Noted>>, key: &str) {
    let mut noted = noted.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Noted::default);
    if noted.seen.insert(key.to_owned()) {
        noted.fresh.push(key.to_owned());
    }
}

/// Whether anything waits for a save (`super::blobs::save_soon`).
pub(super) fn waiting() -> bool {
    NOTED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|n| !n.fresh.is_empty())
}

/// Appends the keys put aside to the file (`super::blobs::save_created`):
/// how many, `None` with nothing put aside or no folder. What a failed
/// write leaves is put aside again.
pub(super) fn flush() -> Option<io::Result<usize>> {
    let dir = super::blobs::dir()?;
    flush_into(&dir.join(FILE), &NOTED)
}

fn flush_into(path: &Path, noted: &Mutex<Option<Noted>>) -> Option<io::Result<usize>> {
    let _one = FILE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (fresh, marked) = {
        let mut noted = noted.lock().unwrap_or_else(|e| e.into_inner());
        let noted = noted.as_mut()?;
        if noted.fresh.is_empty() {
            return None;
        }
        (std::mem::take(&mut noted.fresh), noted.marked)
    };
    match append(path, !marked, &fresh) {
        Ok(()) => {
            if let Some(noted) = noted.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                noted.marked = true;
            }
            Some(Ok(fresh.len()))
        }
        Err(e) => {
            if let Some(noted) = noted.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                noted.fresh.splice(0..0, fresh);
            }
            Some(Err(e))
        }
    }
}

/// Appends `keys` a line each to the file at `path`, behind a [`RUN`] line
/// if `mark`, and on a line of its own if the file ends in a torn one.
fn append(path: &Path, mark: bool, keys: &[String]) -> io::Result<()> {
    let mut file = OpenOptions::new().read(true).append(true).create(true).open(path)?;
    let mut text = String::with_capacity((keys.len() + 2) * 33);
    if file.metadata()?.len() > 0 {
        let mut last = [0u8];
        file.seek(SeekFrom::End(-1))?;
        file.read_exact(&mut last)?;
        if last[0] != b'\n' {
            text.push('\n');
        }
    }
    if mark {
        text.push_str(RUN);
        text.push('\n');
    }
    for key in keys {
        text.push_str(key);
        text.push('\n');
    }
    file.write_all(text.as_bytes())
}

/// Whether the graphics pipeline with `key`, which nothing asked for yet,
/// is made and kept (`Pending::make`): it is among the [`cap`] most recent
/// of the file, read at the first call, and memory is not short.
pub(super) fn keeps(key: &str) -> bool {
    let Some(kept) = history() else { return false };
    if !kept.contains(key) {
        return false;
    }
    static HITS: AtomicU64 = AtomicU64::new(0);
    if HITS.fetch_add(1, Ordering::Relaxed).is_multiple_of(CHECK_STRIDE) {
        refresh_guard();
    }
    if PAUSED.load(Ordering::Relaxed) {
        PAUSED_SKIPS.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    true
}

/// The keys the start keeps ([`chosen`]); `None` when off or none.
fn history() -> Option<&'static HashSet<String>> {
    static HISTORY: OnceLock<Option<HashSet<String>>> = OnceLock::new();
    HISTORY
        .get_or_init(|| {
            let cap = cap()?;
            let dir = super::blobs::dir()?;
            let began = std::time::Instant::now();
            let (kept, in_file) = load(&dir.join(FILE), cap);
            tracing::info!(
                kept = kept.len(),
                in_file,
                cap,
                ms = began.elapsed().as_millis() as u64,
                "pipelines: the graphics pipelines draws asked for in recent runs are made and kept at the start \
                 (LARP_KEEP_DRAWN_PIPELINES=0 to release them as before)"
            );
            (!kept.is_empty()).then_some(kept)
        })
        .as_ref()
}

/// The [`chosen`] `cap` keys of the file at `path` and the different keys
/// it holds; writes it anew with the [`HISTORY_MOST`] most recent when it
/// holds more than [`COMPACT_AT`] keys.
fn load(path: &Path, cap: usize) -> (HashSet<String>, usize) {
    let _one = FILE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let text = match std::fs::read(path) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(e) => {
            if e.kind() != io::ErrorKind::NotFound {
                tracing::warn!(error = %e, path = %path.display(), "pipelines drawn in recent runs: not read");
            }
            return (HashSet::new(), 0);
        }
    };
    let runs = runs_of(&text);
    let lines: usize = runs.iter().map(Vec::len).sum();
    let in_file = runs.iter().flatten().collect::<HashSet<_>>().len();
    if lines > COMPACT_AT {
        let compacted = compacted(&runs, HISTORY_MOST);
        match write_whole(path, compacted.as_bytes()) {
            Ok(()) => tracing::debug!(
                lines,
                kept = in_file.min(HISTORY_MOST),
                "pipelines drawn in recent runs: the file is written anew"
            ),
            Err(e) => tracing::warn!(error = %e, "pipelines drawn in recent runs: the file is not written anew"),
        }
    }
    let kept = chosen(&runs, cap).into_iter().map(|(_, key)| key.to_owned()).collect();
    (kept, in_file)
}

/// The keys of `text`, by run (the oldest first), in the order written.
fn runs_of(text: &str) -> Vec<Vec<&str>> {
    let mut runs = vec![Vec::new()];
    for line in text.lines().map(str::trim) {
        if line == RUN {
            runs.push(Vec::new());
        } else if is_key(line) {
            runs.last_mut().expect("never empty").push(line);
        }
    }
    runs.retain(|run| !run.is_empty());
    runs
}

/// Whether `line` is a title pipeline's key (`make::key_of`): 32
/// lower-case hex digits.
fn is_key(line: &str) -> bool {
    line.len() == 32 && line.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The `most` keys of `runs` (the oldest first) to keep, with the run each
/// is taken from: the newest run's in the order written, then those of the
/// run before that are not in yet, and so on.
fn chosen<'a>(runs: &[Vec<&'a str>], most: usize) -> Vec<(usize, &'a str)> {
    let mut seen = HashSet::new();
    let mut chosen = Vec::new();
    for (index, run) in runs.iter().enumerate().rev() {
        for &key in run {
            if chosen.len() == most {
                return chosen;
            }
            if seen.insert(key) {
                chosen.push((index, key));
            }
        }
    }
    chosen
}

/// The file holding the [`chosen`] `most` of `runs`, each in the newest
/// run it is in, the runs in their order.
fn compacted(runs: &[Vec<&str>], most: usize) -> String {
    let mut chosen = chosen(runs, most);
    // Stable: a run's keys stay in the order written.
    chosen.sort_by_key(|&(run, _)| run);
    let mut text = String::with_capacity(chosen.len() * 33 + runs.len() * 3);
    let mut last = None;
    for (run, key) in chosen {
        if last != Some(run) {
            last = Some(run);
            text.push_str(RUN);
            text.push('\n');
        }
        text.push_str(key);
        text.push('\n');
    }
    text
}

/// Writes `bytes` to a temporary name beside `path`, renamed over it when
/// whole.
fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = path.with_file_name(format!("{FILE}.{}.tmp", std::process::id()));
    let written = File::create(&tmp)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_data()
        })
        .and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

/// Whether the start keeps no more pipelines of the history now
/// ([`paused_after`]).
static PAUSED: AtomicBool = AtomicBool::new(false);

/// What memory is left: Windows' commit headroom, free RAM, and the card's
/// use and the layer's target for it (`crate::cardmem`). `None`: not known.
#[derive(Clone, Copy, Debug, Default)]
struct Room {
    commit: Option<u64>,
    ram: Option<u64>,
    card: Option<(u64, u64)>,
}

/// Whether keeping is paused after a look at `room`, given whether it was
/// (`paused`): it pauses under [`COMMIT_FLOOR`] or [`RAM_FLOOR`], or with the
/// card's use at or over the target, and resumes only from
/// [`COMMIT_RESUME`] and [`RAM_RESUME`] up, so a reading near a floor does
/// not switch it at every look. What is not known pauses nothing.
fn paused_after(paused: bool, room: Room) -> bool {
    let (commit_floor, ram_floor) = if paused { (COMMIT_RESUME, RAM_RESUME) } else { (COMMIT_FLOOR, RAM_FLOOR) };
    room.commit.is_some_and(|c| c < commit_floor)
        || room.ram.is_some_and(|r| r < ram_floor)
        || room.card.is_some_and(|(used, target)| used >= target)
}

/// Looks at the memory and pauses or resumes keeping ([`paused_after`]),
/// said in the log when that changes.
fn refresh_guard() {
    static ONE: Mutex<()> = Mutex::new(());
    static WARNED: AtomicBool = AtomicBool::new(false);
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let room = Room {
        commit: crate::host::available_commit_headroom(),
        ram: crate::host::available_physical_ram(),
        card: crate::cardmem::figures().filter(|f| f.budget > 0).map(|f| (f.used, f.target())),
    };
    let was = PAUSED.load(Ordering::Relaxed);
    let paused = paused_after(was, room);
    if paused == was {
        return;
    }
    PAUSED.store(paused, Ordering::Relaxed);
    let mib = |bytes: Option<u64>| bytes.map(|b| b >> 20);
    if paused && !WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            commit_headroom_mib = ?mib(room.commit),
            free_ram_mib = ?mib(room.ram),
            card_used_mib = ?mib(room.card.map(|c| c.0)),
            card_target_mib = ?mib(room.card.map(|c| c.1)),
            "pipelines: memory is short (commit headroom under 4 GiB, free RAM under 2 GiB or the card at its \
             target); those draws asked for in recent runs are released as made until it is back"
        );
    } else {
        tracing::info!(
            commit_headroom_mib = ?mib(room.commit),
            free_ram_mib = ?mib(room.ram),
            "pipelines: keeping those draws asked for in recent runs {}",
            if paused { "paused again (memory is short)" } else { "resumed" }
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn key(n: u32) -> String {
        format!("{n:032x}")
    }

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap_or_default().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-drawn-{name}-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn the_switch_reads_off_on_and_a_cap() {
        let asked = |value: Option<&str>| parse(value.map(OsStr::new));
        for on in [None, Some(""), Some(" "), Some("1"), Some("on"), Some("TRUE"), Some(" yes\r")] {
            assert_eq!(asked(on), Asked::Default, "{on:?}");
        }
        for off in ["0", "off", "OFF", " false ", "no", "0 "] {
            assert_eq!(asked(Some(off)), Asked::Off, "{off:?}");
        }
        assert_eq!(asked(Some("3000")), Asked::Most(3000));
        assert_eq!(asked(Some(" 512 ")), Asked::Most(512));
        assert_eq!(asked(Some("999999")), Asked::Most(HISTORY_MOST));
        for bogus in ["-1", "lots", "2k", "\"0\""] {
            assert_eq!(asked(Some(bogus)), Asked::Default, "{bogus:?}");
        }
    }

    #[test]
    fn the_default_cap_follows_the_ram_and_is_bounded() {
        // A 16 GB PC counts 15 GiB; not known is taken as small.
        assert_eq!(cap_for(Asked::Default, Some(15)), Some(CAP_SMALL));
        assert_eq!(cap_for(Asked::Default, Some(16)), Some(CAP_SMALL));
        assert_eq!(cap_for(Asked::Default, None), Some(CAP_SMALL));
        assert_eq!(cap_for(Asked::Default, Some(31)), Some(CAP));
        assert_eq!(cap_for(Asked::Default, Some(127)), Some(CAP));
        assert_eq!(cap_for(Asked::Off, Some(127)), None);
        assert_eq!(cap_for(Asked::Most(100), Some(7)), Some(100));
    }

    #[test]
    fn only_keys_count_and_runs_split_the_file() {
        let (a, b, c) = (key(1), key(2), key(3));
        let torn = &c[..13];
        let upper = key(0xabc).to_uppercase();
        let text = format!("{a}\n{b}\n{torn}\n--\r\n\n{c}\r\n{upper}\n--\n--\n{a} \nnot a key\n");
        assert_eq!(runs_of(&text), vec![vec![a.as_str(), b.as_str()], vec![c.as_str()], vec![a.as_str()]]);
        assert!(runs_of("").is_empty());
        assert!(is_key(&a));
        assert!(!is_key(&format!("{a}0")));
        assert!(!is_key(&a[1..]));
    }

    #[test]
    fn the_newest_run_comes_first_in_the_order_drawn() {
        let keys: Vec<String> = (0..8).map(key).collect();
        let k = |i: usize| keys[i].as_str();
        let runs = vec![vec![k(0), k(1), k(2)], vec![k(3), k(1), k(4)], vec![k(5), k(3), k(6)]];
        assert_eq!(chosen(&runs, 4), vec![(2, k(5)), (2, k(3)), (2, k(6)), (1, k(1))]);
        assert_eq!(
            chosen(&runs, 100),
            vec![(2, k(5)), (2, k(3)), (2, k(6)), (1, k(1)), (1, k(4)), (0, k(0)), (0, k(2))]
        );
        assert!(chosen(&runs, 0).is_empty());
        // Written anew: each key in its newest run, the runs in order.
        assert_eq!(
            compacted(&runs, 5),
            format!("--\n{}\n{}\n--\n{}\n{}\n{}\n", k(1), k(4), k(5), k(3), k(6))
        );
        assert_eq!(runs_of(&compacted(&runs, 5)).len(), 2);
    }

    #[test]
    fn a_run_appends_its_keys_once_behind_its_mark_and_after_a_torn_line() {
        let dir = temp_dir("append");
        let path = dir.join(FILE);
        std::fs::write(&path, format!("{}\n{}", key(1), &key(2)[..7])).unwrap();
        let noted = Mutex::new(None);
        assert!(flush_into(&path, &noted).is_none(), "nothing noted");
        for n in [3, 4, 3] {
            note_into(&noted, &key(n));
        }
        assert!(matches!(flush_into(&path, &noted), Some(Ok(2))));
        assert!(flush_into(&path, &noted).is_none(), "nothing new");
        note_into(&noted, &key(4));
        note_into(&noted, &key(5));
        assert!(matches!(flush_into(&path, &noted), Some(Ok(1))));
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text, format!("{}\n{}\n--\n{}\n{}\n{}\n", key(1), &key(2)[..7], key(3), key(4), key(5)));
        let (k1, k3, k4, k5) = (key(1), key(3), key(4), key(5));
        assert_eq!(runs_of(&text), vec![vec![k1.as_str()], vec![k3.as_str(), k4.as_str(), k5.as_str()]]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_failed_append_puts_the_keys_back() {
        let dir = temp_dir("failed");
        // A folder where the file would be: the open fails.
        let path = dir.join(FILE);
        std::fs::create_dir_all(&path).unwrap();
        let noted = Mutex::new(None);
        note_into(&noted, &key(1));
        note_into(&noted, &key(2));
        assert!(matches!(flush_into(&path, &noted), Some(Err(_))));
        note_into(&noted, &key(3));
        let guard = noted.lock().unwrap();
        let n = guard.as_ref().unwrap();
        assert_eq!(n.fresh, vec![key(1), key(2), key(3)]);
        assert!(!n.marked);
        drop(guard);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_start_keeps_the_most_recent_and_writes_a_long_file_anew() {
        let dir = temp_dir("load");
        let path = dir.join(FILE);
        assert_eq!(load(&path, 10), (HashSet::new(), 0), "no file");
        // Older runs of 1,000 keys each, then a newest run repeating some.
        let mut text = String::new();
        for run in 0..40u32 {
            text.push_str("--\n");
            for n in 0..1_000 {
                text.push_str(&key(run * 1_000 + n));
                text.push('\n');
            }
        }
        text.push_str("--\n");
        for n in [5u32, 39_999, 7] {
            text.push_str(&key(n));
            text.push('\n');
        }
        std::fs::write(&path, &text).unwrap();
        let (kept, in_file) = load(&path, 4);
        assert_eq!(in_file, 40_000);
        assert_eq!(kept, HashSet::from([key(5), key(39_999), key(7), key(39_000)]));
        // Written anew with the most recent, which a start then reads the same.
        let again = std::fs::read_to_string(&path).unwrap();
        let runs = runs_of(&again);
        assert_eq!(runs.iter().map(Vec::len).sum::<usize>(), HISTORY_MOST);
        assert_eq!(runs.last().unwrap(), &vec![key(5).as_str(), key(39_999).as_str(), key(7).as_str()]);
        assert_eq!(load(&path, 4).0, kept);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "no temporary file left");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn short_memory_pauses_and_only_ample_memory_resumes() {
        let room = |commit: u64, ram: u64| Room { commit: Some(commit * GIB), ram: Some(ram * GIB), card: None };
        assert!(!paused_after(false, room(16, 8)));
        assert!(paused_after(false, room(3, 8)), "commit under the floor");
        assert!(paused_after(false, room(16, 1)), "RAM under the floor");
        assert!(!paused_after(false, room(4, 2)), "at the floors");
        // Paused: resumes only at 6 GiB of commit and 3 of RAM.
        assert!(paused_after(true, room(5, 8)));
        assert!(paused_after(true, room(16, 2)));
        assert!(!paused_after(true, room(6, 3)));
        // The card at or over its target pauses; what is not known does not.
        let card = |used: u64| Room { card: Some((used * GIB, 7 * GIB)), ..room(16, 8) };
        assert!(paused_after(false, card(7)));
        assert!(!paused_after(false, card(6)));
        assert!(!paused_after(false, Room::default()));
        assert!(!paused_after(true, Room::default()));
    }
}
