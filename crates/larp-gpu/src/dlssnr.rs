//! NVIDIA DLSS 5 neural rendering ("DLSS-NR") on the title's finished
//! picture: experimental, off unless asked for (`LARP_NR=1`, or
//! `neural_rendering = on` in `settings.ini`).
//!
//! NVIDIA has published no SDK for it. What is here is the NGX feature the
//! public headers only name as reserved (`NVSDK_NGX_Feature_Reserved18`),
//! driven with the parameter names the open-source community integrations
//! found its model to read (OptiScaler's DLSS-NR forks, GPL-3.0: the names
//! are the model's own; nothing of those projects is copied). Nothing here
//! was run on a card by its author: every refusal is logged with NGX's
//! result and ends neural rendering for the run, leaving the picture as the
//! title made it.
//!
//! The model is NVIDIA's `nvngx_dlssnr.dll`, which the layer neither ships
//! nor downloads: it is looked for in NGX's model folder (`LARP_DLSS_PATH`)
//! and beside the program, and used only with a valid Authenticode
//! signature. A modified model (the builds that open it to cards NVIDIA
//! does not offer it on) has none and is refused; the layer does not get
//! around the driver's own checks either. Whether the feature is made is
//! the driver's answer: at the time of writing, GeForce RTX 50 cards only.
//!
//! It runs at the title's present ([`present`], from `Host::present`), on
//! the picture the title hands to the display: tone-mapped, as the model
//! wants its colour, and before frame generation reads it, so generated
//! frames are made from the picture it gives. Its guides are the frame's
//! depth and motion vectors, the copies frame generation gathers at the
//! title's upscaler dispatch ([`crate::dlssfg::peek_for_nr`]); a present
//! without them (a menu, a film) is shown as it is. The picture is copied
//! into a texture of ours, evaluated into a second, and that one copied
//! back over the title's picture, all on a list of ours that runs behind
//! the title's lists and before the present's own: nothing after it knows
//! the picture was changed.
//!
//! Not done: an HDR10 picture (the model's colour contract for one is not
//! known; shown as it is), the model's interface and mask inputs (planes
//! the title lays over its picture stay out of it; an interface drawn into
//! the picture goes through the model).

use std::any::Any;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES, ID3D12CommandAllocator,
    ID3D12Fence, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_SAMPLE_DESC,
};
use windows::core::Interface;

use crate::dlss::{Map, Ngx, Params, succeeded};
use crate::host::{Host, transition};

/// `NVSDK_NGX_Feature_Reserved18` (`nvsdk_ngx_defs.h`): neural rendering.
const NGX_FEATURE_NEURAL_RENDERING: i32 = 18;

/// The model, NVIDIA's own file.
const RUNTIME: &str = "nvngx_dlssnr.dll";

/// The state our colour copy is in between lists: read by the model.
const INPUT_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
/// The state the model's output is in between lists: written by the model.
const OUTPUT_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

/// Evaluations NGX refuses in a row before neural rendering is given up.
const GIVE_UP_AFTER: u32 = 8;

/// Override from the settings: 0 = unset (the environment's), 1 = off, 2 = on.
static ASKED_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// Why neural rendering is off for the rest of the run, once it is.
static GIVEN_UP: OnceLock<String> = OnceLock::new();

static EVALUATED: AtomicU64 = AtomicU64::new(0);
static NO_INPUTS: AtomicU64 = AtomicU64::new(0);
static NOT_THIS_PICTURE: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static FEATURES: AtomicU64 = AtomicU64::new(0);

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// A switch of the environment's: on, off, or neither said.
fn flag(text: &str) -> Option<bool> {
    match text.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

/// Neural rendering asked on or off by the settings (`None`: as the
/// environment says, `LARP_NR`; off without it). Taken at the next present.
pub fn ask(on: Option<bool>) {
    ASKED_OVERRIDE.store(
        match on {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Relaxed,
    );
}

pub fn asked() -> bool {
    match ASKED_OVERRIDE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static ENV: OnceLock<bool> = OnceLock::new();
            *ENV.get_or_init(|| {
                std::env::var("LARP_NR")
                    .ok()
                    .and_then(|v| flag(&v))
                    .unwrap_or(false)
            })
        }
    }
}

/// What the model is told to do with the picture. The names and the
/// values at rest are the model's own defaults as the community
/// integrations give them; only the intensity is the user's
/// (`LARP_NR_INTENSITY`, 0 to 1).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Tuning {
    preset: u32,
    style: u32,
    intensity: f32,
    local_structure: f32,
    local_tone: f32,
    skin_structure: f32,
    auto_mask: bool,
}

impl Tuning {
    const DEFAULT: Tuning = Tuning {
        preset: 0,
        style: 0,
        intensity: 1.0,
        local_structure: 1.0,
        local_tone: 0.0,
        skin_structure: -1.0,
        auto_mask: true,
    };

    /// The defaults with the intensity `text` names, where it names one.
    fn with_intensity(text: Option<&str>) -> Tuning {
        let intensity = text
            .and_then(|t| t.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .map_or(Tuning::DEFAULT.intensity, |v| v.clamp(0.0, 1.0));
        Tuning {
            intensity,
            ..Tuning::DEFAULT
        }
    }

    fn get() -> Tuning {
        static TUNING: OnceLock<Tuning> = OnceLock::new();
        *TUNING.get_or_init(|| {
            Tuning::with_intensity(std::env::var("LARP_NR_INTENSITY").ok().as_deref())
        })
    }

    /// Read by the model when the feature is made, and given again at
    /// every evaluation.
    fn set(&self, map: &Map) {
        map.set_f32(c"DLSSNR.Intensity", self.intensity);
        map.set_u32(c"DLSSNR.Style", self.style);
        map.set_f32(c"DLSSNR.LocalStructureStrength", self.local_structure);
        map.set_f32(c"DLSSNR.LocalToneStrength", self.local_tone);
        map.set_f32(c"DLSSNR.SkinStructureStrength", self.skin_structure);
        map.set_u32(c"DLSSNR.UseAutoMask", u32::from(self.auto_mask));
    }
}

/// Where the model's file is, if it is there and validly signed: NGX's
/// model folder, then beside the program. Looked for once.
fn runtime() -> &'static Result<PathBuf, String> {
    static RUNTIME_AT: OnceLock<Result<PathBuf, String>> = OnceLock::new();
    RUNTIME_AT.get_or_init(|| {
        let folders = crate::dlss::model_folder()
            .map(PathBuf::from)
            .into_iter()
            .chain(std::env::current_exe().ok().and_then(|exe| exe.parent().map(PathBuf::from)));
        let mut looked = Vec::new();
        for folder in folders {
            let path = folder.join(RUNTIME);
            if path.is_file() {
                // A modified model has no valid signature: not used.
                return crate::streamline::verify_signature(&path).map(|()| path);
            }
            looked.push(folder.display().to_string());
        }
        Err(format!(
            "{RUNTIME} not found (looked in {}); it comes with a DLSS 5 game, the layer does not download it",
            if looked.is_empty() { "no folder: LARP_DLSS_PATH unset".to_owned() } else { looked.join(", ") }
        ))
    })
}

/// Whether neural rendering is asked for and nothing known stands against
/// it: NGX is up, the model's file is there and signed, and no refusal
/// ended it. The frame's depth and motion vectors are gathered for it
/// then ([`crate::dlssfg::dispatched`]).
pub(crate) fn wanted() -> bool {
    asked() && GIVEN_UP.get().is_none() && crate::dlss::ngx().is_some() && runtime().is_ok()
}

/// How it stands, for the settings menu.
pub fn status() -> String {
    if let Some(why) = GIVEN_UP.get() {
        return format!("Off for this run: {why}.");
    }
    if !asked() {
        return String::new();
    }
    if crate::dlss::ngx().is_none() {
        return "Unavailable (needs DLSS: an NVIDIA card with NGX ready).".to_owned();
    }
    if let Err(why) = runtime() {
        return format!("Unavailable ({why}).");
    }
    let evaluated = EVALUATED.load(Relaxed);
    if evaluated > 0 {
        format!(
            "Experimental. Active ({evaluated} frames; since then {} shown as they were, {} refused).",
            NO_INPUTS.load(Relaxed) + NOT_THIS_PICTURE.load(Relaxed),
            FAILED.load(Relaxed)
        )
    } else if crate::hdr::hdr_active() {
        "Experimental. Waiting: not applied to an HDR10 picture.".to_owned()
    } else {
        "Experimental. On (waiting for a frame with depth and motion vectors; needs DLSS, FSR or XeSS upscaling)."
            .to_owned()
    }
}

/// Ends neural rendering for the run, saying why once.
fn give_up(why: String) {
    if GIVEN_UP.set(why.clone()).is_ok() {
        tracing::warn!("DLSS neural rendering: off for the rest of the run: {why}");
    }
}

/// Whether a picture the swap chain shows in `format` is one the model is
/// given: 8 or 10 bits a channel, display-encoded, not HDR10.
fn picture_fits(format: DXGI_FORMAT, hdr: bool) -> bool {
    !hdr && matches!(
        format,
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_R10G10B10A2_UNORM
    )
}

/// A motion vector scale as the upscalers take it: 0 says none, which is 1.
fn scale_or_one(v: f32) -> f32 {
    if v == 0.0 { 1.0 } else { v }
}

/// The part of a guide texture the frame uses, within the texture: the
/// whole texture where the frame did not say (a size of 0).
fn guide_region(used: [u32; 2], texture: [u32; 2]) -> [u32; 2] {
    [
        if used[0] == 0 {
            texture[0]
        } else {
            used[0].min(texture[0])
        },
        if used[1] == 0 {
            texture[1]
        } else {
            used[1].min(texture[1])
        },
    ]
}

/// The NGX feature and the map it is made and evaluated with.
struct Feature {
    handle: usize,
    params: usize,
    /// Our fence's value behind the list that made it: evaluated only on
    /// lists that run after that one has finished.
    made_at: u64,
    /// Nothing was evaluated with it yet: the model's history starts anew.
    fresh: bool,
}

// SAFETY: a handle and a map of NGX's, used under `crate::dlss::lock`.
unsafe impl Send for Feature {}

impl Drop for Feature {
    fn drop(&mut self) {
        let Some(ngx) = crate::dlss::ngx() else {
            return;
        };
        let _held = crate::dlss::lock();
        // SAFETY: a handle and a map from the core; no list that names
        // them is still to run (dropped only behind our fence).
        unsafe {
            if self.handle != 0 {
                let result = (ngx.release)(self.handle as *mut c_void);
                if !succeeded(result) {
                    tracing::warn!(
                        result = format_args!("{result:#x}"),
                        "DLSS neural rendering: the feature could not be released"
                    );
                }
            }
            (ngx.destroy)(self.params as *mut Params);
        }
    }
}

/// Our two textures: the title's picture as the model reads it, and what
/// the model writes.
struct Textures {
    input: ID3D12Resource,
    output: ID3D12Resource,
}

/// A list of ours and its allocator, and our fence's value behind its last run.
struct OwnList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    sent: u64,
}

/// Everything neural rendering has on the host, under one lock.
struct State {
    fence: ID3D12Fence,
    /// The value last signalled behind a list of ours.
    sent: u64,
    lists: Vec<OwnList>,
    /// The picture's width, height and format the textures and the feature
    /// are made for.
    made_for: Option<(u32, u32, i32)>,
    textures: Option<Textures>,
    feature: Option<Feature>,
    /// Things lists of ours name, each until our fence passes its value.
    retiring: Vec<(u64, Box<dyn Any + Send>)>,
    /// The dispatch whose inputs were last evaluated with.
    last_serial: u64,
    /// The last present was not evaluated: the model's history is not of
    /// the frame before this one.
    gap: bool,
    failures: u32,
}

// SAFETY: host objects that are free-threaded, used by whoever holds the lock.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

impl State {
    fn new(host: &Host) -> Option<State> {
        // SAFETY: plain object creation.
        let fence = unsafe {
            host.device
                .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
        }
        .ok()?;
        Some(State {
            fence,
            sent: 0,
            lists: Vec::new(),
            made_for: None,
            textures: None,
            feature: None,
            retiring: Vec::new(),
            last_serial: 0,
            gap: true,
            failures: 0,
        })
    }

    /// Lets go of what lists that have finished named; our fence's value.
    fn reap(&mut self) -> u64 {
        // SAFETY: our fence.
        let finished = unsafe { self.fence.GetCompletedValue() };
        self.retiring.retain(|(value, _)| *value > finished);
        finished
    }

    /// Keeps `thing` until the list of ours run last has finished.
    fn retire(&mut self, thing: Box<dyn Any + Send>) {
        self.retiring.push((self.sent, thing));
    }

    /// The feature and the textures, kept until no list names them.
    fn retire_made(&mut self) {
        if let Some(feature) = self.feature.take() {
            self.retire(Box::new(feature));
        }
        if let Some(textures) = self.textures.take() {
            self.retire(Box::new((textures.input, textures.output)));
        }
        self.made_for = None;
        self.gap = true;
    }

    /// Records with `record` into a list of ours whose last run has
    /// finished (a new one if none has), runs it on the graphics queue
    /// behind everything sent so far and signals our fence behind it.
    /// False if there was no list or it did not run.
    fn run(&mut self, host: &Host, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> bool {
        let finished = self.reap();
        let index = match self.lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<OwnList> {
                        let allocator: ID3D12CommandAllocator = host
                            .device
                            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                        let list: ID3D12GraphicsCommandList = host.device.CreateCommandList(
                            0,
                            D3D12_COMMAND_LIST_TYPE_DIRECT,
                            &allocator,
                            None,
                        )?;
                        list.Close()?;
                        Ok(OwnList {
                            allocator,
                            list,
                            sent: 0,
                        })
                    })()
                };
                match made {
                    Ok(list) => {
                        self.lists.push(list);
                        self.lists.len() - 1
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "DLSS neural rendering: no host list");
                        return false;
                    }
                }
            }
        };
        let own = &mut self.lists[index];
        // SAFETY: the list's last run has finished and `record` records into an open list.
        let recorded = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                record(&own.list);
                own.list.Close()
            })()
        };
        if let Err(error) = recorded {
            tracing::warn!(%error, "DLSS neural rendering: a list of ours did not record");
            return false;
        }
        // The queue may have accepted the list before signalling failed:
        // what it names cannot be let go without the fence.
        if let Err(error) = host.run_own(&own.list, &self.fence, self.sent + 1) {
            crate::host::fail(format_args!(
                "DLSS neural rendering: a submitted list could not be tracked ({error})"
            ));
        }
        self.sent += 1;
        own.sent = self.sent;
        true
    }
}

/// A texture of ours for a picture of `width` by `height` in `format`.
fn texture(
    host: &Host,
    [width, height]: [u32; 2],
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> Result<ID3D12Resource, String> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: flags,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            state,
            None,
            &mut made,
        )
    }
    .map_err(|e| {
        format!(
            "a {width}x{height} texture of format {} could not be made ({e})",
            format.0
        )
    })?;
    made.inspect(|t| crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t))
        .ok_or_else(|| "a texture was not made".to_owned())
}

/// A map of the core's for the feature, with what the model reads when the
/// feature is made: its size, its tuning, and no interface or mask inputs.
fn creation_map(ngx: &Ngx, [width, height]: [u32; 2], tuning: &Tuning) -> Result<Map, String> {
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer, which is the caller's to destroy.
    let result = unsafe { (ngx.capability)(&mut params) };
    if !succeeded(result) || params.is_null() {
        return Err(format!("NGX gave no parameter map ({result:#x})"));
    }
    let map = Map {
        params,
        layout: ngx.layout,
    };
    map.set_u32(c"DLSSNR.Enabled", 1);
    map.set_u32(c"DLSSNR.Width", width);
    map.set_u32(c"DLSSNR.Height", height);
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"DLSSNR.Hint.Render.Preset", tuning.preset);
    tuning.set(&map);
    map.set_u32(c"DLSSNR.UICorrection", 1);
    for name in [
        c"DLSSNR.ControlMask",
        c"DLSSNR.UI",
        c"DLSSNR.UIAlpha",
        c"DLSSNR.Backbuffer",
    ] {
        map.set_resource(name, std::ptr::null_mut());
    }
    for name in [
        c"DLSSNR.UISubrectBaseX",
        c"DLSSNR.UISubrectBaseY",
        c"DLSSNR.UISubrectWidth",
        c"DLSSNR.UISubrectHeight",
        c"DLSSNR.UIAlphaSubrectBaseX",
        c"DLSSNR.UIAlphaSubrectBaseY",
        c"DLSSNR.UIAlphaSubrectWidth",
        c"DLSSNR.UIAlphaSubrectHeight",
        c"DLSSNR.BackbufferSubrectBaseX",
        c"DLSSNR.BackbufferSubrectBaseY",
        c"DLSSNR.BackbufferSubrectWidth",
        c"DLSSNR.BackbufferSubrectHeight",
    ] {
        map.set_u32(name, 0);
    }
    Ok(map)
}

/// What one evaluation is given.
struct Frame<'a> {
    textures: &'a Textures,
    inputs: &'a crate::dlssfg::NrInputs,
    size: [u32; 2],
    reset: bool,
}

/// What the model reads at an evaluation: the frame's resources, the part
/// of each it uses, and how its guides are encoded.
fn set_evaluation(map: &Map, frame: &Frame, tuning: &Tuning) {
    let Frame {
        textures,
        inputs,
        size,
        reset,
    } = frame;
    map.set_resource(c"DLSSNR.Color", textures.input.as_raw());
    map.set_resource(c"DLSSNR.Depth", inputs.depth.as_raw());
    map.set_resource(c"DLSSNR.MVec", inputs.vectors.as_raw());
    map.set_resource(c"DLSSNR.Output", textures.output.as_raw());
    map.set_u32(c"DLSSNR.Enabled", 1);
    map.set_u32(c"DLSSNR.Width", size[0]);
    map.set_u32(c"DLSSNR.Height", size[1]);
    map.set_u32(c"DLSSNR.DepthInverted", u32::from(inputs.depth_inverted));
    map.set_u32(c"DLSSNR.Reset", u32::from(*reset));
    let extent = |texture: &ID3D12Resource| {
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        [desc.Width as u32, desc.Height]
    };
    let depth = guide_region(inputs.render, extent(&inputs.depth));
    let vectors = guide_region(inputs.vectors_size, extent(&inputs.vectors));
    for (base_x, base_y, width, height, region) in [
        (
            c"DLSSNR.ColorSubrectBaseX",
            c"DLSSNR.ColorSubrectBaseY",
            c"DLSSNR.ColorSubrectWidth",
            c"DLSSNR.ColorSubrectHeight",
            *size,
        ),
        (
            c"DLSSNR.OutputSubrectBaseX",
            c"DLSSNR.OutputSubrectBaseY",
            c"DLSSNR.OutputSubrectWidth",
            c"DLSSNR.OutputSubrectHeight",
            *size,
        ),
        (
            c"DLSSNR.DepthSubrectBaseX",
            c"DLSSNR.DepthSubrectBaseY",
            c"DLSSNR.DepthSubrectWidth",
            c"DLSSNR.DepthSubrectHeight",
            depth,
        ),
        (
            c"DLSSNR.MVecSubrectBaseX",
            c"DLSSNR.MVecSubrectBaseY",
            c"DLSSNR.MVecSubrectWidth",
            c"DLSSNR.MVecSubrectHeight",
            vectors,
        ),
    ] {
        map.set_u32(base_x, 0);
        map.set_u32(base_y, 0);
        map.set_u32(width, region[0]);
        map.set_u32(height, region[1]);
    }
    // The title's own encoding, as its upscaler is told it.
    map.set_f32(c"DLSSNR.MVecScaleX", scale_or_one(inputs.vectors_scale[0]));
    map.set_f32(c"DLSSNR.MVecScaleY", scale_or_one(inputs.vectors_scale[1]));
    tuning.set(map);
}

/// Lets go of everything once no list of ours is still to run; until then
/// it is kept, and asked again at the next present.
fn release(state: &mut Option<State>) {
    let Some(s) = state.as_mut() else { return };
    s.retire_made();
    if s.reap() >= s.sent {
        *state = None;
        tracing::info!("DLSS neural rendering: off; its feature and textures are released");
    }
}

/// The title presents `shown`, a picture of `size` the swap chain shows in
/// `format`: where neural rendering is on and the frame has its guides,
/// the picture is the model's from here on. Called before anything reads
/// the picture for the present.
pub(crate) fn present(
    host: &Host,
    shown: &crate::resource::HostTexture,
    size: [u32; 2],
    format: DXGI_FORMAT,
) {
    let mut guard = held(&STATE);
    if !wanted() {
        release(&mut guard);
        return;
    }
    let Some(ngx) = crate::dlss::ngx() else {
        return;
    };
    let _zone = larp_tracy::zone!("neural rendering: present");
    // Read even where this picture is not evaluated: a frame's inputs are
    // not left for a later one.
    let inputs = crate::dlssfg::peek_for_nr();
    if guard.is_none() {
        *guard = State::new(host);
    }
    let Some(s) = guard.as_mut() else {
        give_up("no fence could be made".to_owned());
        return;
    };
    s.reap();
    let aside = |s: &mut State, counter: &AtomicU64| {
        // Counted from the first frame evaluated: the loading screens and
        // menus before it have no guides, and would swamp the count.
        if EVALUATED.load(Relaxed) > 0 {
            counter.fetch_add(1, Relaxed);
        }
        s.gap = true;
    };
    let Some(inputs) = inputs.filter(|i| i.serial != s.last_serial) else {
        return aside(s, &NO_INPUTS);
    };
    s.last_serial = inputs.serial;
    // SAFETY: a live resource.
    let desc = unsafe { shown.texture.GetDesc() };
    if !picture_fits(format, crate::hdr::hdr_active())
        || desc.MipLevels != 1
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(
                format = format.0,
                hdr = crate::hdr::hdr_active(),
                mips = desc.MipLevels,
                samples = desc.SampleDesc.Count,
                "DLSS neural rendering: not applied to a picture of this kind (HDR10, or not one plain 8- or 10-bit \
                 image); such frames are shown as they are (said once; counted)"
            );
        }
        return aside(s, &NOT_THIS_PICTURE);
    }
    let tuning = Tuning::get();
    let key = (size[0], size[1], format.0);
    if s.made_for != Some(key) {
        // Another picture: the feature and the textures are made again.
        s.retire_made();
        let made =
            texture(host, size, format, D3D12_RESOURCE_FLAG_NONE, INPUT_REST).and_then(|input| {
                texture(
                    host,
                    size,
                    format,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    OUTPUT_REST,
                )
                .map(|output| Textures { input, output })
            });
        match made {
            Ok(textures) => {
                s.textures = Some(textures);
                s.made_for = Some(key);
            }
            Err(why) => return give_up(why),
        }
    }
    if s.feature.is_none() {
        // Made on a list of its own: it is evaluated only once that list
        // has run, so this frame is shown as it is.
        let map = match creation_map(ngx, size, &tuning) {
            Ok(map) => map,
            Err(why) => return give_up(why),
        };
        host.log_video_memory("right before the DLSS neural rendering feature is made");
        let mut handle = std::ptr::null_mut();
        let mut result = 0;
        let ran = s.run(host, |list| {
            let _held = crate::dlss::lock();
            // SAFETY: an open list of ours, a map of the core's and its out pointer.
            result = unsafe {
                (ngx.create)(
                    list.as_raw(),
                    NGX_FEATURE_NEURAL_RENDERING,
                    map.params,
                    &mut handle,
                )
            };
        });
        host.log_video_memory("right after the DLSS neural rendering feature is made");
        // (Dropped behind the list that may name it: the map and, if one
        // was made, the feature.)
        let feature = Feature {
            handle: handle as usize,
            params: map.params as usize,
            made_at: s.sent,
            fresh: true,
        };
        if !ran || !succeeded(result) || handle.is_null() {
            s.retire(Box::new(feature));
            return give_up(if ran {
                format!(
                    "NGX did not make the feature ({result:#x}): the driver or the card does not offer DLSS 5 neural \
                     rendering to this program (GeForce RTX 50 and a current driver are needed)"
                )
            } else {
                "the list that makes the feature did not run".to_owned()
            });
        }
        FEATURES.fetch_add(1, Relaxed);
        tracing::info!(
            picture = format_args!("{}x{} format {}", size[0], size[1], format.0),
            ?tuning,
            "DLSS neural rendering: feature made (experimental; evaluated from the next frame with depth and motion \
             vectors on)"
        );
        s.feature = Some(feature);
        s.gap = true;
        return;
    }
    let finished = s.reap();
    let (Some(feature), Some(textures)) = (s.feature.as_ref(), s.textures.as_ref()) else {
        return;
    };
    if feature.made_at > finished {
        // The list that makes the feature has not run yet.
        s.gap = true;
        return;
    }
    // (Shares of our own: the list names them, and `s` runs it.)
    let textures = Textures {
        input: textures.input.clone(),
        output: textures.output.clone(),
    };
    let (handle, map) = (
        feature.handle as *const c_void,
        Map {
            params: feature.params as *mut Params,
            layout: ngx.layout,
        },
    );
    let frame = Frame {
        textures: &textures,
        inputs: &inputs,
        size,
        reset: inputs.reset || feature.fresh || s.gap,
    };
    let (input, output) = (&textures.input, &textures.output);
    let mut result = None;
    let ran = s.run(host, |list| {
        // SAFETY: an open list of ours; the title's picture, bracketed to
        // where a copy reads it and back; our copy of it, left at rest.
        unsafe {
            let (read, unread) =
                crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
            crate::barriers::record_textures(list, &read);
            list.ResourceBarrier(&[transition(
                input,
                INPUT_REST,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list.CopyResource(input, &shown.texture);
            list.ResourceBarrier(&[transition(
                input,
                D3D12_RESOURCE_STATE_COPY_DEST,
                INPUT_REST,
            )]);
            crate::barriers::record_textures(list, &unread);
        }
        let evaluated = {
            let _held = crate::dlss::lock();
            set_evaluation(&map, &frame, &tuning);
            // SAFETY: an open list of ours, the feature and its map; the
            // resources the map names are live and at rest, and kept until
            // the list has run.
            unsafe { (ngx.evaluate)(list.as_raw(), handle, map.params, std::ptr::null()) }
        };
        result = Some(evaluated);
        if !succeeded(evaluated) {
            return;
        }
        // SAFETY: as above; the model's output, and the title's picture
        // bracketed to where a copy writes it and back.
        unsafe {
            list.ResourceBarrier(&[transition(
                output,
                OUTPUT_REST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let (write, unwrite) =
                crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_DEST);
            crate::barriers::record_textures(list, &write);
            list.CopyResource(&shown.texture, output);
            crate::barriers::record_textures(list, &unwrite);
            list.ResourceBarrier(&[transition(
                output,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                OUTPUT_REST,
            )]);
        }
    });
    match result {
        Some(code) if ran && succeeded(code) => {
            EVALUATED.fetch_add(1, Relaxed);
            s.failures = 0;
            s.gap = false;
            if let Some(feature) = s.feature.as_mut() {
                feature.fresh = false;
            }
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::info!(
                    picture = format_args!("{}x{} format {}", size[0], size[1], format.0),
                    depth = ?frame_region(&frame, false),
                    motion_vectors = ?frame_region(&frame, true),
                    "DLSS neural rendering: the first frame was evaluated"
                );
            }
        }
        refused => {
            FAILED.fetch_add(1, Relaxed);
            s.failures += 1;
            s.gap = true;
            if let Some(code) = refused.filter(|_| s.failures == 1) {
                tracing::warn!(
                    result = format_args!("{code:#x}"),
                    "DLSS neural rendering: NGX refused an evaluation; the frame is shown as it is"
                );
            }
            if s.failures >= GIVE_UP_AFTER {
                give_up(match refused {
                    Some(code) => {
                        format!("NGX refused {GIVE_UP_AFTER} evaluations in a row (last {code:#x})")
                    }
                    None => format!("{GIVE_UP_AFTER} lists in a row did not run"),
                });
            }
        }
    }
    // Until that list has run: the frame's guides and our two textures.
    s.retire(Box::new((
        inputs.hold,
        inputs.depth,
        inputs.vectors,
        textures.input,
        textures.output,
    )));
}

/// The part of a frame's depth (or motion vector) texture it uses, for the log.
fn frame_region(frame: &Frame, vectors: bool) -> [u32; 2] {
    let (used, texture) = if vectors {
        (frame.inputs.vectors_size, &frame.inputs.vectors)
    } else {
        (frame.inputs.render, &frame.inputs.depth)
    };
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    guide_region(used, [desc.Width as u32, desc.Height])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_read_on_off_and_nothing_else() {
        for on in ["1", "on", " ON ", "true", "yes"] {
            assert_eq!(flag(on), Some(true), "{on}");
        }
        for off in ["0", "off", "False", "no"] {
            assert_eq!(flag(off), Some(false), "{off}");
        }
        assert_eq!(flag(""), None);
        assert_eq!(flag("2"), None);
    }

    #[test]
    fn intensity_is_clamped_and_defaults_to_full() {
        assert_eq!(Tuning::with_intensity(None), Tuning::DEFAULT);
        assert_eq!(Tuning::with_intensity(Some("0.5")).intensity, 0.5);
        assert_eq!(Tuning::with_intensity(Some(" 3 ")).intensity, 1.0);
        assert_eq!(Tuning::with_intensity(Some("-1")).intensity, 0.0);
        assert_eq!(Tuning::with_intensity(Some("NaN")).intensity, 1.0);
        assert_eq!(Tuning::with_intensity(Some("strong")).intensity, 1.0);
        // Only the intensity is the user's.
        assert_eq!(
            Tuning {
                intensity: 1.0,
                ..Tuning::with_intensity(Some("0.25"))
            },
            Tuning::DEFAULT
        );
    }

    #[test]
    fn only_plain_sdr_pictures_are_given_to_the_model() {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16G16B16A16_FLOAT;
        for format in [
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_B8G8R8A8_UNORM,
            DXGI_FORMAT_R10G10B10A2_UNORM,
        ] {
            assert!(picture_fits(format, false));
            assert!(
                !picture_fits(format, true),
                "an HDR10 picture is shown as it is"
            );
        }
        assert!(!picture_fits(DXGI_FORMAT_R16G16B16A16_FLOAT, false));
    }

    #[test]
    fn guide_regions_stay_inside_their_textures() {
        assert_eq!(guide_region([1280, 720], [2560, 1440]), [1280, 720]);
        assert_eq!(
            guide_region([0, 0], [2560, 1440]),
            [2560, 1440],
            "a frame that did not say uses the whole"
        );
        assert_eq!(guide_region([4000, 720], [2560, 1440]), [2560, 720]);
    }

    #[test]
    fn a_motion_vector_scale_of_none_is_one() {
        assert_eq!(scale_or_one(0.0), 1.0);
        assert_eq!(scale_or_one(-0.5), -0.5);
        assert_eq!(scale_or_one(1920.0), 1920.0);
    }

    #[test]
    fn asked_follows_the_settings_over_the_environment() {
        ask(Some(true));
        assert!(asked());
        ask(Some(false));
        assert!(!asked());
        ask(None);
    }
}
