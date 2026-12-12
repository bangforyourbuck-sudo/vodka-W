//! NVIDIA DLSS 5 neural rendering ("DLSS-NR") on the title's finished
//! picture: experimental, off unless asked for (`LARP_NR=1`, or
//! `neural_rendering = on` in `settings.ini`).
//!
//! NVIDIA has published no SDK for it. What is here is the NGX feature the
//! public headers only name as reserved (`NVSDK_NGX_Feature_Reserved18`),
//! driven with the parameter names the open-source community integrations
//! found its model to read (OptiScaler's DLSS-NR forks, GPL-3.0: the names
//! are the model's own; nothing of those projects is copied). It was tried
//! on one card (a GeForce RTX 5080, SDR and HDR10, at each model
//! resolution, with NVIDIA's 310.8 and 310.9.16 models): every refusal is
//! logged with NGX's result and ends neural rendering for the run, leaving
//! the picture as the title made it.
//!
//! The model is NVIDIA's `nvngx_dlssnr.dll`, which the layer neither ships
//! nor downloads. NGX looks for it beside the program, then in each folder
//! `crate::dlss` hands it (the model folder, `LARP_DLSS_PATH`, and any
//! Reflex 2 latewarp folder); it is used only if every copy there has a
//! valid Authenticode signature made with NVIDIA Corporation's certificate.
//! A modified model (the builds that open it to cards NVIDIA does not offer
//! it on) has none and is refused, as is one signed by anyone else; the
//! layer does not get around the driver's own checks either. Whether the
//! feature is made is the driver's answer: at the time of writing, GeForce
//! RTX 50 cards only.
//!
//! It runs at the title's present ([`present`], from `Host::present`), on
//! the picture the title hands to the display, before frame generation
//! reads it, so generated frames are made from the picture it gives. Its
//! guides are the frame's depth and motion vectors, the copies frame
//! generation gathers at the title's upscaler dispatch
//! ([`crate::dlssfg::peek_for_nr`]); a present without them (a menu, a
//! film) is shown as it is. All on a list of ours on the graphics queue,
//! behind the title's lists and before the present's own: behind every
//! compute flight of the title's in the air too, and marked so that its
//! later compute work goes behind it, since the picture and the guides
//! may be made there (`Host::run_own_over_picture`). It holds the picture
//! until it has run (`dlssnr/shader.hlsl` does the colour work):
//!
//! - a pass of ours makes the "proxy" the model is shown: the picture as
//!   8-bit, display-encoded colour at the model's working size ([`scale`]:
//!   the whole size, or three quarters or half of each side, which leaves
//!   the model about a half or a quarter of the pixels). An HDR10 picture is
//!   brought to linear light relative to the paper white and pressed into
//!   the proxy's range by one hue-keeping scalar;
//! - the model is evaluated on the proxy;
//! - a second pass lays the model's answer on the picture at its own size
//!   and in its own encoding, into a texture of ours that is copied back
//!   over the title's picture: nothing after it knows the picture was
//!   changed. Where the picture is what the model was shown (SDR, the
//!   model at full size) the picture becomes the model's answer; where it
//!   is finer or brighter than that (the model worked smaller, or an HDR
//!   highlight was pressed into the proxy), the model's change is laid on
//!   as a ratio of each channel's light, so the picture keeps its own
//!   detail and highlights.
//!
//! Not done: the model's interface and mask inputs (planes the title lays
//! over its picture stay out of it; an interface drawn into the picture
//! goes through the model). A floating-point HDR picture (scRGB) is shown
//! as it is; the title presents HDR10.

use std::any::Any;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
};
use windows::core::Interface;

use crate::dlss::{Map, Ngx, Params, succeeded};
use crate::host::{Host, transition};

/// `NVSDK_NGX_Feature_Reserved18` (`nvsdk_ngx_defs.h`): neural rendering.
const NGX_FEATURE_NEURAL_RENDERING: i32 = 18;

/// The model, NVIDIA's own file.
const RUNTIME: &str = "nvngx_dlssnr.dll";

/// The state the proxy is in between lists: read by the model.
const PROXY_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
/// The state the model's answer and the resolved picture are in between
/// lists: written by the model and by our resolve.
const OUTPUT_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

/// The proxy's and the model's format: the one the model was seen to take.
const PROXY_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;

/// HDR10: the most a pixel's light is raised by the model's change (a
/// highlight in a part the model brightened as a whole, at a working size
/// below the picture's).
const MAX_RATIO: f32 = 2.0;

/// Evaluations NGX refuses in a row before neural rendering is given up.
const GIVE_UP_AFTER: u32 = 8;

/// Override from the settings: 0 = unset (the environment's), 1 = off, 2 = on.
static ASKED_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// The working scale asked by the settings, as an `f32`'s bits; 0 for
/// none (the environment's, `LARP_NR_SCALE`; else the whole size).
static ASKED_SCALE: AtomicU32 = AtomicU32::new(0);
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

/// The model's working scale, each side as a part of the picture's: one
/// of the scales it is offered ([`SCALES`]), the nearest to what is asked.
pub fn ask_scale(scale: Option<f64>) {
    let bits = scale
        .filter(|v| v.is_finite())
        .map_or(0, |v| nearest_scale(v as f32).to_bits());
    ASKED_SCALE.store(bits, Relaxed);
}

/// The scales offered: the whole size, three quarters, a half.
pub const SCALES: [f32; 3] = [1.0, 0.75, 0.5];

fn nearest_scale(v: f32) -> f32 {
    let mut best = SCALES[0];
    for s in SCALES {
        if (s - v).abs() < (best - v).abs() {
            best = s;
        }
    }
    best
}

/// The model's working scale now.
pub fn scale() -> f32 {
    match ASKED_SCALE.load(Relaxed) {
        0 => {
            static ENV: OnceLock<f32> = OnceLock::new();
            *ENV.get_or_init(|| {
                std::env::var("LARP_NR_SCALE")
                    .ok()
                    .and_then(|v| parse_scale(&v))
                    .unwrap_or(1.0)
            })
        }
        bits => f32::from_bits(bits),
    }
}

/// A scale as text: a part (`0.5`), a percentage (`50%`) or `full`.
fn parse_scale(text: &str) -> Option<f32> {
    let t = text.trim().to_ascii_lowercase();
    let v = match t.as_str() {
        "full" | "native" => 1.0,
        t => match t.strip_suffix('%') {
            Some(pct) => pct.trim().parse::<f32>().ok()? / 100.0,
            None => t.parse::<f32>().ok()?,
        },
    };
    (v.is_finite() && v > 0.0).then(|| nearest_scale(v))
}

/// The model's working size for a picture of `size` at `scale`: even, and
/// at least 64 pixels a side (the picture's own size at a scale of 1).
fn work_size(size: [u32; 2], scale: f32) -> [u32; 2] {
    if scale >= 1.0 {
        return size;
    }
    let side = |v: u32| (((v as f32 * scale).round() as u32) & !1).clamp(64.min(v), v);
    [side(size[0]), side(size[1])]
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

/// Whose certificate the model's file must be signed with.
const SIGNER: &str = "NVIDIA Corporation";

/// The folders NGX may load the model from, in the order it looks in them:
/// the program's own, then those `crate::dlss` hands it
/// ([`crate::dlss::search_folders`]), each once (Windows paths, so letter
/// case does not tell two apart).
fn search_folders(program: Option<PathBuf>, ngx: impl IntoIterator<Item = PathBuf>) -> Vec<PathBuf> {
    let mut folders: Vec<PathBuf> = Vec::new();
    for folder in program.into_iter().chain(ngx) {
        let same = |f: &PathBuf| f.as_os_str().eq_ignore_ascii_case(folder.as_os_str());
        if !folders.iter().any(same) {
            folders.push(folder);
        }
    }
    folders
}

/// Where the model's file is, if NGX can find one and every copy it may
/// load is NVIDIA's, validly signed ([`SIGNER`]): the first in NGX's order
/// ([`search_folders`]), which is the one it loads. Looked for once.
fn runtime() -> &'static Result<PathBuf, String> {
    static RUNTIME_AT: OnceLock<Result<PathBuf, String>> = OnceLock::new();
    RUNTIME_AT.get_or_init(|| {
        let folders = search_folders(
            std::env::current_exe().ok().and_then(|exe| exe.parent().map(PathBuf::from)),
            crate::dlss::search_folders().iter().map(PathBuf::from),
        );
        let copies: Vec<PathBuf> =
            folders.iter().map(|f| f.join(RUNTIME)).filter(|p| p.is_file()).collect();
        // A modified model, or one signed by anyone but NVIDIA, is not
        // used, and not passed over for a good copy in the other folder
        // either: NGX might load it.
        for copy in &copies {
            crate::streamline::verify_signed_by(copy, SIGNER)?;
        }
        copies.into_iter().next().ok_or_else(|| {
            let looked: Vec<String> = folders.iter().map(|f| f.display().to_string()).collect();
            format!(
                "{RUNTIME} not found (looked in {}); it comes with a DLSS 5 game, the layer does not download it",
                if looked.is_empty() { "no folder".to_owned() } else { looked.join(", ") }
            )
        })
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
            "Experimental. Active, model at {}{} ({evaluated} frames; since then {} shown as they were, {} \
             refused).",
            scale_name(scale()),
            if crate::hdr::hdr_active() {
                ", HDR10"
            } else {
                ""
            },
            NO_INPUTS.load(Relaxed) + NOT_THIS_PICTURE.load(Relaxed),
            FAILED.load(Relaxed)
        )
    } else {
        "Experimental. On (waiting for a frame with depth and motion vectors; needs DLSS, FSR or XeSS upscaling)."
            .to_owned()
    }
}

fn scale_name(scale: f32) -> String {
    format!("{:.0}% resolution", scale.min(1.0) * 100.0)
}

/// Ends neural rendering for the run, saying why once.
fn give_up(why: String) {
    if GIVEN_UP.set(why.clone()).is_ok() {
        tracing::warn!("DLSS neural rendering: off for the rest of the run: {why}");
    }
}

/// How our passes read and write the title's picture.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Picture {
    /// HDR10: PQ over BT.2020.
    hdr: bool,
    /// The format our passes view the picture in.
    view: DXGI_FORMAT,
    /// That view decodes sRGB itself.
    srgb_view: bool,
    /// The resolved picture's format: the view's without sRGB (an
    /// unordered access view cannot be sRGB), and one a copy takes to the
    /// picture.
    store: DXGI_FORMAT,
}

/// The picture's resource format as our passes take it, where they can:
/// 8 or 10 bits a channel, and HDR10 (`hdr`, the swap chain's colour
/// space) only in 10 bits.
fn picture(resource: DXGI_FORMAT, hdr: bool) -> Option<Picture> {
    let (view, srgb_view) = match resource.0 {
        27 | 28 => (28, false),
        29 => (29, true),
        87 | 90 => (87, false),
        91 => (91, true),
        23 | 24 => (24, false),
        _ => return None,
    };
    if hdr && view != 24 {
        return None;
    }
    let store = match view {
        29 => 28,
        91 => 87,
        v => v,
    };
    Some(Picture {
        hdr,
        view: DXGI_FORMAT(view),
        srgb_view,
        store: DXGI_FORMAT(store),
    })
}

/// Whether shaders on the host can read `format` and write it through a
/// typed unordered access view.
fn usable(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: format,
        ..Default::default()
    };
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut support).cast(),
            size_of_val(&support) as u32,
        )
    };
    asked.is_ok()
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
        && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0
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

/// Our three textures: the proxy the model is shown and what it gives,
/// at its working size, and the resolved picture at the picture's.
struct Textures {
    proxy: ID3D12Resource,
    model: ID3D12Resource,
    resolved: ID3D12Resource,
}

/// What the textures and the feature are made for: made again when any of
/// it changes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Made {
    size: [u32; 2],
    work: [u32; 2],
    picture: Picture,
}

/// Our compute passes (`dlssnr/shader.hlsl`): the root signature, the
/// pipeline and a ring of descriptors.
#[derive(Clone)]
struct Pass {
    device: ID3D12Device,
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
}

const SHADER: &str = include_str!("dlssnr/shader.hlsl");

/// The shader's constants, as its `Params`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Constants {
    mode: u32,
    hdr: u32,
    src_srgb: u32,
    same_size: u32,
    src: [u32; 2],
    work: [u32; 2],
    white: f32,
    max_ratio: f32,
    pad: [f32; 2],
}

const CONSTANT_WORDS: u32 = (size_of::<Constants>() / 4) as u32;
const _: () = assert!(CONSTANT_WORDS == 12);

/// Descriptors a frame takes: three views read and one written, for each
/// of the two passes.
const VIEWS_PER_FRAME: u32 = 8;
/// Frames whose descriptors are kept before they are written again: more
/// than lists of ours are ever in flight.
const VIEW_RING: u32 = 16;

impl Pass {
    fn new(device: &ID3D12Device) -> Result<Pass, String> {
        let ranges = [
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 3,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 3,
            },
        ];
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: CONSTANT_WORDS,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            ..Default::default()
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let code = crate::host::compile(
            SHADER,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .map_err(|e| format!("its shader did not compile ({e})"))?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: the descriptions point at live parameters, ranges, sampler
        // and code; the blob's bytes are used before it is dropped.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                .map_err(|e| format!("its root signature was refused ({e})"))?;
            let blob = blob.ok_or("no root signature blob")?;
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device
                .CreateRootSignature(0, bytes)
                .map_err(|e| format!("its root signature was not made ({e})"))?;
            let pipeline: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .map_err(|e| format!("its pipeline was not made ({e})"))?;
            let views: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: VIEWS_PER_FRAME * VIEW_RING,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| format!("its descriptor heap was not made ({e})"))?;
            Ok(Pass {
                device: device.clone(),
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                root,
                pipeline,
                views,
            })
        }
    }

    /// Records one dispatch over `groups_of` pixels into `list`: `read` as
    /// t0 to t2 (none: a null view), `target` as u0, with `constants`.
    /// Descriptors from `slot` on are written: no list still to run may
    /// use them.
    ///
    /// # Safety
    /// An open list of ours; the resources live and in the states the
    /// views ask for until the list has run.
    unsafe fn dispatch(
        &self,
        list: &ID3D12GraphicsCommandList,
        slot: u32,
        read: [Option<(&ID3D12Resource, DXGI_FORMAT)>; 3],
        target: (&ID3D12Resource, DXGI_FORMAT),
        constants: &Constants,
        groups_of: [u32; 2],
    ) {
        let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + ((slot + at) * self.step) as usize,
        };
        let srv = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        };
        // SAFETY: the caller's.
        unsafe {
            for (at, view) in read.iter().enumerate() {
                let at = cpu(at as u32);
                match view {
                    Some((resource, format)) => {
                        self.device
                            .CreateShaderResourceView(*resource, Some(&srv(*format)), at)
                    }
                    None => self.device.CreateShaderResourceView(
                        None::<&ID3D12Resource>,
                        Some(&srv(PROXY_FORMAT)),
                        at,
                    ),
                }
                crate::shows::wrote(
                    at,
                    view.map(|(r, _)| r),
                    "as a view of neural rendering's passes",
                );
            }
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: target.1,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV {
                        MipSlice: 0,
                        PlaneSlice: 0,
                    },
                },
            };
            self.device.CreateUnorderedAccessView(
                target.0,
                None::<&ID3D12Resource>,
                Some(&uav),
                cpu(3),
            );
            crate::shows::wrote(
                cpu(3),
                Some(target.0),
                "as the target of neural rendering's passes",
            );
            list.SetDescriptorHeaps(&[Some(self.views.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pipeline);
            list.SetComputeRoot32BitConstants(0, CONSTANT_WORDS, (&raw const *constants).cast(), 0);
            list.SetComputeRootDescriptorTable(
                1,
                D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: self.gpu + u64::from(slot * self.step),
                },
            );
            list.Dispatch(groups_of[0].div_ceil(8), groups_of[1].div_ceil(8), 1);
        }
    }
}

/// A title texture a list of ours reads or writes, held until that list
/// has run (the title may let go of it before then), and let go of then
/// the way the host lets go of what its lists name ([`crate::host::retire`]).
struct Held(Option<ID3D12Resource>);

impl Drop for Held {
    fn drop(&mut self) {
        if let Some(texture) = self.0.take() {
            crate::host::retire(texture);
        }
    }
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
    /// What the textures and the feature are made for.
    made_for: Option<Made>,
    /// Our passes, made at the first frame.
    pass: Option<Pass>,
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
            pass: None,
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
            self.retire(Box::new(textures));
        }
        self.made_for = None;
        self.gap = true;
    }

    /// Records with `record` into a list of ours whose last run has
    /// finished (a new one if none has), runs it on the graphics queue
    /// behind everything sent to it so far and every compute flight in the
    /// air, as a send the compute queue's later work goes behind
    /// (`Host::run_own_over_picture`), and signals our fence behind it.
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
        if let Err(error) = host.run_own_over_picture(&own.list, &self.fence, self.sent + 1) {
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
    map.set_resource(c"DLSSNR.Color", textures.proxy.as_raw());
    map.set_resource(c"DLSSNR.Depth", inputs.depth.as_raw());
    map.set_resource(c"DLSSNR.MVec", inputs.vectors.as_raw());
    map.set_resource(c"DLSSNR.Output", textures.model.as_raw());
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
    let hdr = crate::hdr::hdr_active();
    let kind = picture(desc.Format, hdr).filter(|p| usable(&host.device, p.store));
    let Some(kind) = kind.filter(|_| {
        desc.MipLevels == 1 && desc.DepthOrArraySize == 1 && desc.SampleDesc.Count == 1
    }) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(
                format = desc.Format.0,
                hdr,
                mips = desc.MipLevels,
                samples = desc.SampleDesc.Count,
                "DLSS neural rendering: not applied to a picture of this kind (not one plain 8- or 10-bit \
                 image, or HDR other than HDR10); such frames are shown as they are (said once; counted)"
            );
        }
        return aside(s, &NOT_THIS_PICTURE);
    };
    if s.pass.is_none() {
        match Pass::new(&host.device) {
            Ok(pass) => s.pass = Some(pass),
            Err(why) => return give_up(why),
        }
    }
    let tuning = Tuning::get();
    let work = work_size(size, scale());
    let made = Made {
        size,
        work,
        picture: kind,
    };
    if s.made_for != Some(made) {
        // Another picture or working size: the feature and the textures
        // are made again.
        s.retire_made();
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let textures = (|| {
            Ok::<_, String>(Textures {
                proxy: texture(host, work, PROXY_FORMAT, uav, PROXY_REST)?,
                model: texture(host, work, PROXY_FORMAT, uav, OUTPUT_REST)?,
                resolved: texture(host, size, kind.store, uav, OUTPUT_REST)?,
            })
        })();
        match textures {
            Ok(textures) => {
                s.textures = Some(textures);
                s.made_for = Some(made);
            }
            Err(why) => return give_up(why),
        }
    }
    if s.feature.is_none() {
        // Made on a list of its own: it is evaluated only once that list
        // has run, so this frame is shown as it is.
        let map = match creation_map(ngx, work, &tuning) {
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
            model = format_args!("{}x{}", work[0], work[1]),
            hdr10 = kind.hdr,
            ?tuning,
            "DLSS neural rendering: feature made (experimental; evaluated from the next frame with depth and motion \
             vectors on)"
        );
        s.feature = Some(feature);
        s.gap = true;
        return;
    }
    let finished = s.reap();
    let next = s.sent + 1;
    if next > u64::from(VIEW_RING) && finished < next - u64::from(VIEW_RING) {
        // This frame's views take the slot of the list sent `VIEW_RING`
        // lists before it, which has not run yet.
        return aside(s, &NO_INPUTS);
    }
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
        proxy: textures.proxy.clone(),
        model: textures.model.clone(),
        resolved: textures.resolved.clone(),
    };
    let Some(pass) = s.pass.clone() else {
        return;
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
        size: work,
        reset: inputs.reset || feature.fresh || s.gap,
    };
    let constants = Constants {
        mode: 0,
        hdr: u32::from(kind.hdr),
        src_srgb: u32::from(kind.srgb_view),
        same_size: u32::from(work == size),
        src: size,
        work,
        white: crate::hdr::paper_white(),
        max_ratio: MAX_RATIO,
        pad: [0.0; 2],
    };
    // Each frame's descriptors in a slot of the ring of its own.
    let slot = (next % u64::from(VIEW_RING)) as u32 * VIEWS_PER_FRAME;
    let (proxy, model, resolved) = (&textures.proxy, &textures.model, &textures.resolved);
    let picture_view = Some((&shown.texture, kind.view));
    let mut result = None;
    let ran = s.run(host, |list| {
        let (read, unread) =
            crate::barriers::bracket(shown, crate::barriers::ACCESS_SHADER_RESOURCE);
        // SAFETY: an open list of ours; the title's picture, bracketed to
        // where a shader reads it; our textures, at rest before and after.
        unsafe {
            crate::barriers::record_textures(list, &read);
            list.ResourceBarrier(&[transition(
                proxy,
                PROXY_REST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            pass.dispatch(
                list,
                slot,
                [picture_view, None, None],
                (proxy, PROXY_FORMAT),
                &constants,
                work,
            );
            list.ResourceBarrier(&[transition(
                proxy,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                PROXY_REST,
            )]);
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
        let ok = succeeded(evaluated);
        // SAFETY: as above. NGX's evaluation set state of its own on the
        // list: the dispatch sets everything it uses again.
        unsafe {
            if ok {
                let read_back = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                list.ResourceBarrier(&[transition(model, OUTPUT_REST, read_back)]);
                pass.dispatch(
                    list,
                    slot + 4,
                    [
                        picture_view,
                        Some((proxy, PROXY_FORMAT)),
                        Some((model, PROXY_FORMAT)),
                    ],
                    (resolved, kind.store),
                    &Constants {
                        mode: 1,
                        ..constants
                    },
                    size,
                );
                list.ResourceBarrier(&[
                    transition(model, read_back, OUTPUT_REST),
                    transition(resolved, OUTPUT_REST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                ]);
            }
            crate::barriers::record_textures(list, &unread);
            if ok {
                let (write, unwrite) =
                    crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_DEST);
                crate::barriers::record_textures(list, &write);
                list.CopyResource(&shown.texture, resolved);
                crate::barriers::record_textures(list, &unwrite);
                list.ResourceBarrier(&[transition(
                    resolved,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    OUTPUT_REST,
                )]);
            }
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
    // Until that list has run: the frame's guides, our textures, and the
    // title's picture it reads and writes.
    s.retire(Box::new((
        inputs.hold,
        inputs.depth,
        inputs.vectors,
        textures,
        Held(Some(shown.texture.clone())),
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
    fn pictures_are_taken_in_8_or_10_bits_and_hdr10_in_10() {
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
            DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            DXGI_FORMAT_R10G10B10A2_TYPELESS, DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        };
        for format in [
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_B8G8R8A8_UNORM,
            DXGI_FORMAT_R10G10B10A2_UNORM,
        ] {
            let kind = picture(format, false).expect("an SDR picture");
            assert_eq!(
                (kind.view, kind.store, kind.srgb_view, kind.hdr),
                (format, format, false, false)
            );
        }
        // An sRGB view decodes itself; what is written back is the same
        // bytes in the plain format, which a copy takes to the picture.
        let kind = picture(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, false).unwrap();
        assert_eq!(
            (kind.view, kind.store, kind.srgb_view),
            (
                DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                true
            )
        );
        let kind = picture(DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, false).unwrap();
        assert_eq!(kind.store, DXGI_FORMAT_B8G8R8A8_UNORM);
        assert_eq!(
            picture(DXGI_FORMAT_R8G8B8A8_TYPELESS, false).unwrap().view,
            DXGI_FORMAT_R8G8B8A8_UNORM
        );
        // HDR10 is PQ in 10 bits; an 8-bit picture in an HDR10 swap chain
        // is not one the passes know how to read.
        let kind = picture(DXGI_FORMAT_R10G10B10A2_TYPELESS, true).expect("an HDR10 picture");
        assert_eq!((kind.view, kind.hdr), (DXGI_FORMAT_R10G10B10A2_UNORM, true));
        assert_eq!(picture(DXGI_FORMAT_R8G8B8A8_UNORM, true), None);
        assert_eq!(picture(DXGI_FORMAT_R16G16B16A16_FLOAT, false), None);
        assert_eq!(
            picture(DXGI_FORMAT_R16G16B16A16_FLOAT, true),
            None,
            "scRGB is shown as it is"
        );
    }

    #[test]
    fn the_working_size_is_even_and_never_tiny() {
        assert_eq!(work_size([3840, 2160], 1.0), [3840, 2160]);
        assert_eq!(work_size([3840, 2160], 0.75), [2880, 1620]);
        assert_eq!(work_size([3840, 2160], 0.5), [1920, 1080]);
        assert_eq!(work_size([2560, 1440], 0.75), [1920, 1080]);
        assert_eq!(work_size([1366, 768], 0.75), [1024, 576]);
        assert_eq!(
            work_size([1365, 767], 1.0),
            [1365, 767],
            "the whole size as it is"
        );
        assert_eq!(work_size([1365, 767], 0.5), [682, 384]);
        assert_eq!(
            work_size([100, 40], 0.5),
            [64, 40],
            "64 a side, or the picture's own if smaller"
        );
    }

    #[test]
    fn scales_are_read_as_parts_percentages_or_full_and_snap_to_those_offered() {
        assert_eq!(parse_scale("full"), Some(1.0));
        assert_eq!(parse_scale(" Native "), Some(1.0));
        assert_eq!(parse_scale("50%"), Some(0.5));
        assert_eq!(parse_scale("75 %"), Some(0.75));
        assert_eq!(parse_scale("0.75"), Some(0.75));
        assert_eq!(parse_scale("0.6"), Some(0.5));
        assert_eq!(parse_scale("0.7"), Some(0.75));
        assert_eq!(parse_scale("2"), Some(1.0));
        assert_eq!(parse_scale("0.1"), Some(0.5));
        assert_eq!(parse_scale("0"), None);
        assert_eq!(parse_scale("-1"), None);
        assert_eq!(parse_scale("half"), None);
        assert_eq!(parse_scale("NaN"), None);
        ask_scale(Some(0.5));
        assert_eq!(scale(), 0.5);
        ask_scale(Some(0.8));
        assert_eq!(scale(), 0.75);
        ask_scale(Some(f64::NAN));
        ask_scale(None);
    }

    #[test]
    fn the_status_names_the_model_resolution() {
        assert_eq!(scale_name(1.0), "100% resolution");
        assert_eq!(scale_name(0.75), "75% resolution");
        assert_eq!(scale_name(0.5), "50% resolution");
    }

    #[test]
    fn the_passes_compile() {
        let code = crate::host::compile(
            SHADER,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .unwrap_or_else(|e| panic!("neural rendering's shader failed to compile: {e}"));
        assert!(code.len() > 64, "bytecode unexpectedly tiny");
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

    #[test]
    fn the_model_is_looked_for_beside_the_program_first_and_in_each_folder_once() {
        let program = PathBuf::from(r"C:\game");
        let model = PathBuf::from(r"C:\game\dlss");
        let latewarp = PathBuf::from(r"C:\ProgramData\NVIDIA\NGX\models\latewarp\1");
        assert_eq!(
            search_folders(Some(program.clone()), [model.clone(), latewarp.clone()]),
            [program.clone(), model.clone(), latewarp.clone()]
        );
        assert_eq!(
            search_folders(Some(program.clone()), [PathBuf::from(r"c:\GAME"), model.clone()]),
            [program.clone(), model.clone()]
        );
        assert_eq!(search_folders(None, [model.clone()]), [model]);
        assert!(search_folders(None, []).is_empty());
    }

    #[test]
    fn a_valid_signature_counts_only_with_the_signers_certificate() {
        // Files with an embedded signature of Microsoft's on most Windows
        // machines. GitHub's runners have them, so there the test must run;
        // elsewhere, with none of them, there is nothing to try.
        let candidates = [
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\PowerShell\7\pwsh.exe",
        ];
        let Some(file) = candidates
            .iter()
            .map(std::path::Path::new)
            .find(|file| crate::streamline::verify_signature(file).is_ok())
        else {
            assert!(
                std::env::var_os("GITHUB_ACTIONS").is_none(),
                "none of {candidates:?} is validly signed here"
            );
            return;
        };
        assert_eq!(
            crate::streamline::verify_signed_by(file, "Microsoft Corporation"),
            Ok(())
        );
        let refused = crate::streamline::verify_signed_by(file, SIGNER).unwrap_err();
        assert!(refused.contains("not NVIDIA Corporation"), "{refused}");
    }

    #[test]
    fn an_unsigned_copy_is_refused() {
        // Programs cargo builds, this test included, carry no signature.
        let unsigned = std::env::current_exe().unwrap();
        let refused = crate::streamline::verify_signed_by(&unsigned, SIGNER).unwrap_err();
        assert!(refused.contains("is not validly signed"), "{refused}");
    }
}
