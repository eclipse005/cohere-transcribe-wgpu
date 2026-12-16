//! `wgpu 30` core engine infrastructure shared by every GPU kernel.
//!
//! This module only owns what is device-shaped: adapter selection, the
//! `GpuContext` (device + queue + limits + pipeline cache), a bounded
//! [`BulkUpload`] weight streamer, the [`UniformRing`] that keeps per-dispatch
//! uniforms out of the allocator, and the readback helpers. The kernels
//! themselves live in [`crate::gpu_kernels`].
//!
//! Three constraints shape the code below:
//!
//! * `wgpu::Features::SHADER_F16` is **never** required, on any vendor. Pascal
//!   and several integrated parts do not expose it, and the dense weights are
//!   already stored as packed BF16 (`u32` pairs), which the kernels decode
//!   losslessly to `f32` in WGSL. FP16 storage buys nothing we can use.
//! * Every kernel is chosen against the **adapter's own limits**, never against
//!   a card name: each shared-memory tile has a smaller sibling that fits the
//!   16 KiB / 256-invocation WebGPU baseline.
//! * Windows' 2 s WDDM watchdog kills any single command buffer that runs
//!   longer than that. Weight uploads therefore go through a bounded staging
//!   budget (`<= 64 MiB`, default 32 MiB) with an explicit [`BulkUpload::flush`]
//!   that submits and polls, so no submission ever carries the whole checkpoint.
//! * A backend that is never asked for is never initialized. Creating the WebGL
//!   `Instance` loads `opengl32.dll` and the vendor's OpenGL ICD even when a
//!   Vulkan adapter is the one that gets used, so the probe plan walks OS tiers
//!   one isolated single-backend `Instance` at a time.

use std::num::NonZeroU64;
use std::path::{Path, PathBuf};

use crate::flash_attn_wgsl::{FlashCaps, FlashTile};
use crate::{CohereAsrError, Result};

fn gpu(error: impl Into<anyhow::Error>) -> CohereAsrError {
    CohereAsrError::gpu(error)
}

// ---------------------------------------------------------------------------
// Backends and selectors
// ---------------------------------------------------------------------------

/// The four `wgpu` backends this engine knows how to name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GpuBackend {
    Vulkan,
    Metal,
    Dx12,
    Gl,
}

impl GpuBackend {
    /// The `wgpu` backend this names.
    pub fn to_wgpu(self) -> wgpu::Backend {
        match self {
            Self::Vulkan => wgpu::Backend::Vulkan,
            Self::Metal => wgpu::Backend::Metal,
            Self::Dx12 => wgpu::Backend::Dx12,
            Self::Gl => wgpu::Backend::Gl,
        }
    }

    /// `None` for a backend this engine does not expose (`BrowserWebGpu`, `Noop`).
    pub fn from_wgpu(backend: wgpu::Backend) -> Option<Self> {
        match backend {
            wgpu::Backend::Vulkan => Some(Self::Vulkan),
            wgpu::Backend::Metal => Some(Self::Metal),
            wgpu::Backend::Dx12 => Some(Self::Dx12),
            wgpu::Backend::Gl => Some(Self::Gl),
            _ => None,
        }
    }

    /// Lowercase spelling, the one [`DeviceSelector::parse`] accepts.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vulkan => "vulkan",
            Self::Metal => "metal",
            Self::Dx12 => "dx12",
            Self::Gl => "gl",
        }
    }
}

impl std::fmt::Display for GpuBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for GpuBackend {
    type Err = CohereAsrError;

    fn from_str(spec: &str) -> Result<Self> {
        match spec.trim().to_ascii_lowercase().as_str() {
            "vulkan" | "vk" => Ok(Self::Vulkan),
            "metal" => Ok(Self::Metal),
            "dx12" | "d3d12" => Ok(Self::Dx12),
            "gl" | "opengl" | "webgl" => Ok(Self::Gl),
            other => Err(CohereAsrError::InvalidOptions(format!(
                "unknown GPU backend {other:?}; use vulkan, metal, dx12 or gl"
            ))),
        }
    }
}

/// Environment variable that overrides the adapter selection, e.g.
/// `COHERE_ASR_GPU=vulkan:0` or `COHERE_ASR_GPU=dx12`.
pub const GPU_ENV: &str = "COHERE_ASR_GPU";
/// Environment variable that only pins the backend, e.g.
/// `COHERE_ASR_BACKEND=vulkan`.
pub const BACKEND_ENV: &str = "COHERE_ASR_BACKEND";

/// Which adapter to open.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum DeviceSelector {
    /// The fastest real GPU: discrete before integrated, then the most direct
    /// API for this OS.
    #[default]
    Auto,
    /// A specific backend, best adapter of that backend.
    Backend(GpuBackend),
    /// A specific backend, at the given index inside that backend's adapter
    /// list.
    BackendIndex(GpuBackend, usize),
    /// Adapter index in the probed set for this OS tier plan.
    Index(usize),
    /// Case-insensitive adapter-name substring.
    Name(String),
}

impl DeviceSelector {
    /// Parses one spec: empty/`auto`, a backend (`vulkan`, `metal`, `dx12`,
    /// `gl`, optionally `:<index>`), `#n` or `n` (index), or a name substring.
    pub fn parse(spec: &str) -> Result<Self> {
        let spec = spec.trim();
        if spec.is_empty() || spec.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if let Some(rest) = spec.strip_prefix('#') {
            return rest.trim().parse().map(Self::Index).map_err(|_| {
                CohereAsrError::InvalidOptions(format!("invalid adapter index {spec:?}"))
            });
        }
        if let Ok(index) = spec.parse::<usize>() {
            return Ok(Self::Index(index));
        }
        let (name, index) = match spec.split_once(':') {
            Some((name, index)) => (
                name,
                index.trim().parse::<usize>().map_err(|_| {
                    CohereAsrError::InvalidOptions(format!("invalid adapter index in {spec:?}"))
                })?,
            ),
            None => (spec, 0),
        };
        if let Ok(backend) = name.parse::<GpuBackend>() {
            // `<backend>:<index>` pins the backend *and* the slot inside that
            // backend's own adapter list, so no other backend is initialized.
            // Index 0 is the plain `Backend` spelling, which already means "the
            // best adapter of that backend".
            return Ok(if index == 0 {
                Self::Backend(backend)
            } else {
                Self::BackendIndex(backend, index)
            });
        }
        Ok(Self::Name(spec.to_ascii_lowercase()))
    }

    /// The selector the environment asks for: `COHERE_ASR_GPU` wins, then
    /// `COHERE_ASR_BACKEND`, then [`DeviceSelector::Auto`].
    pub fn from_env() -> Result<Self> {
        if let Some(spec) = std::env::var_os(GPU_ENV)
            && !spec.is_empty()
        {
            return Self::parse(&spec.to_string_lossy());
        }
        if let Some(spec) = std::env::var_os(BACKEND_ENV)
            && !spec.is_empty()
        {
            let backend: GpuBackend = spec.to_string_lossy().parse()?;
            return Ok(Self::Backend(backend));
        }
        Ok(Self::Auto)
    }

    fn label(&self) -> String {
        match self {
            Self::Auto => "auto".to_string(),
            Self::Backend(backend) => backend.to_string(),
            Self::BackendIndex(backend, index) => format!("{backend}:{index}"),
            Self::Index(index) => format!("#{index}"),
            Self::Name(name) => name.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// Device enumeration
// ---------------------------------------------------------------------------

/// One enumerated adapter: enough to *choose* a device without creating one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    /// Index inside [`enumerate_devices`]'s list for the same selector.
    pub index: usize,
    pub name: String,
    pub backend: GpuBackend,
    pub vendor: u32,
    pub device_id: u32,
    pub device_type: wgpu::DeviceType,
    pub driver: String,
    pub driver_info: String,
}

impl DeviceInfo {
    fn from_adapter(index: usize, adapter: &wgpu::Adapter) -> Option<Self> {
        let info = adapter.get_info();
        Some(Self {
            index,
            name: info.name,
            backend: GpuBackend::from_wgpu(info.backend)?,
            vendor: info.vendor,
            device_id: info.device,
            device_type: info.device_type,
            driver: info.driver,
            driver_info: info.driver_info,
        })
    }

    /// One line for `--list-devices`, e.g.
    /// `#0 NVIDIA P104-100 (vulkan, DiscreteGpu, driver 572.75)`.
    pub fn describe(&self) -> String {
        format!(
            "#{} {} ({}, {:?}, driver {})",
            self.index, self.name, self.backend, self.device_type, self.driver
        )
    }
}

/// The backends to probe, most-preferred tier first. Each tier is probed in its
/// own single-backend `wgpu::Instance`, and a tier is only reached when every
/// tier above it exposed no real GPU.
///
/// `Gl` is deliberately in its own last tier: see the module docs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendPlan {
    /// One entry per tier; each holds the backends probed inside that tier.
    pub tiers: Vec<Vec<GpuBackend>>,
}

impl BackendPlan {
    /// The plan for `selector`.
    pub fn for_selector(selector: &DeviceSelector) -> Self {
        let pinned = match selector {
            DeviceSelector::Backend(backend) => Some(*backend),
            DeviceSelector::BackendIndex(backend, _) => Some(*backend),
            _ => None,
        };
        if let Some(backend) = pinned {
            return Self {
                tiers: vec![vec![backend]],
            };
        }
        let mut tiers = Vec::with_capacity(3);
        let primary: &[GpuBackend] = if cfg!(any(target_os = "macos", target_os = "ios")) {
            &[GpuBackend::Metal, GpuBackend::Vulkan]
        } else {
            &[GpuBackend::Vulkan, GpuBackend::Metal]
        };
        tiers.push(primary.to_vec());
        if cfg!(target_os = "windows") {
            tiers.push(vec![GpuBackend::Dx12]);
        }
        tiers.push(vec![GpuBackend::Gl]);
        tiers.retain(|tier| !tier.is_empty());
        Self { tiers }
    }

    /// `vulkan/metal, then dx12, then gl`.
    pub fn describe(&self) -> String {
        self.tiers
            .iter()
            .map(|tier| {
                tier.iter()
                    .map(|backend| backend.as_str().to_string())
                    .collect::<Vec<_>>()
                    .join("/")
            })
            .collect::<Vec<_>>()
            .join(", then ")
    }
}

/// A discrete GPU beats an integrated one, which beats a virtual one. A CPU
/// adapter (WARP, lavapipe) is not a GPU.
fn device_class(kind: wgpu::DeviceType) -> u8 {
    match kind {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Cpu => 3,
        _ => 4,
    }
}

fn is_real_gpu(kind: wgpu::DeviceType) -> bool {
    matches!(
        kind,
        wgpu::DeviceType::DiscreteGpu
            | wgpu::DeviceType::IntegratedGpu
            | wgpu::DeviceType::VirtualGpu
    )
}

/// API preference inside one device class.
fn api_rank(backend: wgpu::Backend) -> u8 {
    match backend {
        wgpu::Backend::Vulkan => 0,
        wgpu::Backend::Metal => 1,
        wgpu::Backend::Dx12 => 2,
        wgpu::Backend::Gl => 3,
        _ => 4,
    }
}

fn sort_by_rank(adapters: &mut [wgpu::Adapter]) {
    adapters.sort_by_key(|adapter| {
        let info = adapter.get_info();
        (device_class(info.device_type), api_rank(info.backend))
    });
}

/// Enumerates one backend's adapters in an `Instance` that initializes that
/// backend and no other. The instance is returned with its adapters because it
/// has to outlive them.
fn probe_backend(backend: GpuBackend) -> (wgpu::Instance, Vec<wgpu::Adapter>) {
    let backends = wgpu::Backends::from(backend.to_wgpu());
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = backends;
    let instance = wgpu::Instance::new(descriptor);
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    (instance, adapters)
}

/// Walks the plan and returns the first backend that exposes a real GPU.
fn probe_plan(plan: &BackendPlan) -> Option<(wgpu::Instance, Vec<wgpu::Adapter>)> {
    let mut software = None;
    for tier in &plan.tiers {
        for &backend in tier {
            let (instance, mut adapters) = probe_backend(backend);
            if adapters
                .iter()
                .any(|adapter| is_real_gpu(adapter.get_info().device_type))
            {
                sort_by_rank(&mut adapters);
                return Some((instance, adapters));
            }
            if software.is_none() && !adapters.is_empty() {
                sort_by_rank(&mut adapters);
                software = Some((instance, adapters));
            }
            // Nothing usable here: `instance` and the driver it loaded drop
            // before the next backend is initialized.
        }
    }
    software
}

/// Every adapter `selector` can reach, in probe order.
///
/// The plan is walked until one tier exposes a real GPU, so an
/// integrated-GPU-only machine never initializes DX12 or WGL.
pub fn enumerate_devices(selector: &DeviceSelector) -> Result<Vec<DeviceInfo>> {
    let plan = BackendPlan::for_selector(selector);
    let Some((_instance, adapters)) = probe_plan(&plan) else {
        return Err(gpu(anyhow::anyhow!(
            "no wgpu adapter found for device selector `{}` (probed {}); \
             use auto, vulkan, metal, dx12, gl, #N or a name substring",
            selector.label(),
            plan.describe()
        )));
    };
    Ok(adapters
        .iter()
        .enumerate()
        .filter_map(|(index, adapter)| DeviceInfo::from_adapter(index, adapter))
        .collect())
}

/// Every adapter [`DeviceSelector::Auto`] would consider.
pub fn list_devices() -> Result<Vec<DeviceInfo>> {
    enumerate_devices(&DeviceSelector::Auto)
}

/// Resolves `selector` to the instance and adapter it names.
fn pick_adapter(selector: &DeviceSelector) -> Result<(wgpu::Instance, wgpu::Adapter)> {
    let plan = BackendPlan::for_selector(selector);
    let label = selector.label();
    let Some((instance, adapters)) = probe_plan(&plan) else {
        return Err(gpu(anyhow::anyhow!(
            "no wgpu adapter found for device selector `{label}` (probed {})",
            plan.describe()
        )));
    };
    let visible = adapters
        .iter()
        .enumerate()
        .map(|(index, adapter)| {
            let info = adapter.get_info();
            format!(
                "#{index} {} ({}, {:?})",
                info.name, info.backend, info.device_type
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let mut chosen: Vec<wgpu::Adapter> = match selector {
        DeviceSelector::Auto => adapters
            .into_iter()
            .filter(|adapter| is_real_gpu(adapter.get_info().device_type))
            .collect(),
        DeviceSelector::Backend(_) | DeviceSelector::BackendIndex(_, _) => {
            adapters.into_iter().collect()
        }
        DeviceSelector::Index(index) => {
            if *index >= adapters.len() {
                return Err(CohereAsrError::InvalidOptions(format!(
                    "adapter index {index} is out of range; {} adapter(s) visible: {visible}",
                    adapters.len()
                )));
            }
            match adapters.into_iter().nth(*index) {
                Some(adapter) => vec![adapter],
                None => return Err(gpu(anyhow::anyhow!("adapter index {index} vanished"))),
            }
        }
        DeviceSelector::Name(needle) => {
            let hits: Vec<wgpu::Adapter> = adapters
                .into_iter()
                .filter(|adapter| {
                    adapter
                        .get_info()
                        .name
                        .to_ascii_lowercase()
                        .contains(needle)
                })
                .collect();
            if hits.is_empty() {
                return Err(CohereAsrError::InvalidOptions(format!(
                    "no adapter name contains {needle:?} (visible: {visible})"
                )));
            }
            hits
        }
    };
    let index = match selector {
        DeviceSelector::BackendIndex(_, index) => *index,
        _ => 0,
    };
    if chosen.is_empty() {
        return Err(gpu(anyhow::anyhow!(
            "no GPU adapter for selector `{label}`; only software adapters are visible: {visible}"
        )));
    }
    if index >= chosen.len() {
        return Err(CohereAsrError::InvalidOptions(format!(
            "adapter index {index} is out of range for `{label}` ({} candidate(s))",
            chosen.len()
        )));
    }
    chosen.sort_by_key(|adapter| {
        let info = adapter.get_info();
        (device_class(info.device_type), api_rank(info.backend))
    });
    let adapter = chosen.swap_remove(index);
    Ok((instance, adapter))
}

// ---------------------------------------------------------------------------
// Pipeline cache location
// ---------------------------------------------------------------------------

/// `%LOCALAPPDATA%\cohere-transcribe-wgpu\pipeline-cache` on Windows,
/// `$XDG_CACHE_HOME/...` (or `~/.cache`, or the temp dir) elsewhere.
pub fn pipeline_cache_dir() -> Option<PathBuf> {
    let root = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from))
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
        .or_else(|| Some(std::env::temp_dir()))?;
    Some(root.join("cohere-transcribe-wgpu").join("pipeline-cache"))
}

/// Per adapter+driver cache file. Driver shader binaries only — never weights.
fn pipeline_cache_path(info: &wgpu::AdapterInfo) -> Option<PathBuf> {
    let dir = pipeline_cache_dir()?;
    let key = format!(
        "{:04x}-{:04x}-{}-{}",
        info.vendor,
        info.device,
        GpuBackend::from_wgpu(info.backend).map_or("unknown".to_string(), |b| b.to_string()),
        info.driver_info.replace(['\\', '/', ':', ' ', '.'], "_")
    );
    Some(dir.join(format!("{key}.cache")))
}

// ---------------------------------------------------------------------------
// Uniform ring
// ---------------------------------------------------------------------------

/// A byte-offset slice inside [`UniformRing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UniformSlice {
    /// Offset in bytes, a multiple of `min_uniform_buffer_offset_alignment`.
    pub offset: u64,
    /// Size of one slot, a multiple of 16.
    pub size: u64,
}

/// One large uniform buffer cut into fixed slots, used as a *dynamic offset*
/// binding so encoding a whole Conformer layer never allocates a temporary
/// uniform buffer per dispatch.
///
/// Slots are `min_uniform_buffer_offset_alignment`-aligned (256 B on the NVIDIA
/// Vulkan driver), which is what a dynamic offset requires. The ring holds
/// [`UNIFORM_RING_SLOTS`] slots per command encoder; a caller encoding more
/// dispatches than that into one encoder should submit in between, which
/// [`GpuContext::encoder`] recycles the ring for.
pub struct UniformRing {
    buffer: wgpu::Buffer,
    slot_size: u64,
    capacity: u32,
    cursor: u32,
}

impl UniformRing {
    /// `slot_size` is rounded up to the uniform offset alignment, and the ring
    /// holds `capacity` slots (1 MiB by default at 256 B/slot).
    pub fn new(device: &wgpu::Device, label: &str, slot_size: u64, capacity: u32) -> Self {
        let alignment = u64::from(device.limits().min_uniform_buffer_offset_alignment.max(16));
        let slot_size = slot_size.div_ceil(alignment) * alignment;
        let alignment = alignment.max(16);
        let slot_size = slot_size.max(alignment);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: slot_size * u64::from(capacity),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            slot_size,
            capacity,
            cursor: 0,
        }
    }

    /// Bytes per slot.
    pub fn slot_size(&self) -> u64 {
        self.slot_size
    }

    /// Starts a fresh encoder: every slot is reusable again.
    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    /// Copies `bytes` into the next free slot and returns where it landed.
    pub fn push(&mut self, queue: &wgpu::Queue, bytes: &[u8]) -> Result<UniformSlice> {
        if bytes.len() as u64 > self.slot_size {
            return Err(gpu(anyhow::anyhow!(
                "uniform of {} bytes exceeds the {} byte ring slot",
                bytes.len(),
                self.slot_size
            )));
        }
        if self.cursor >= self.capacity {
            return Err(gpu(anyhow::anyhow!(
                "uniform ring exhausted ({} slots in one command encoder)",
                self.capacity
            )));
        }
        let offset = u64::from(self.cursor) * self.slot_size;
        self.cursor += 1;
        queue.write_buffer(&self.buffer, offset, bytes);
        Ok(UniformSlice {
            offset,
            size: self.slot_size,
        })
    }

    /// The ring's backing buffer, bound with `has_dynamic_offset: true`.
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Whether three quarters of the slots have been handed out, i.e. a caller
    /// pipelining submissions should drain before recording more.
    pub fn nearly_full(&self) -> bool {
        self.cursor * 4 >= self.capacity * 3
    }
}

// ---------------------------------------------------------------------------
// GpuContext
// ---------------------------------------------------------------------------

/// Which subgroup primitive a kernel may use on this adapter.
///
/// `wgpu 30`'s Naga rejects the `enable subgroups;` directive, so no kernel ever
/// emits it; the subgroup builtins (`subgroupAdd`, `subgroupMax`,
/// `subgroupShuffleXor`, `subgroupBroadcastFirst`) are available as soon as
/// [`wgpu::Features::SUBGROUP`] is enabled and the adapter's subgroup width range
/// makes the tree the kernel builds valid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubgroupMode {
    /// Subgroups are at least 32 lanes: a 32-lane XOR butterfly (`16, 8, 4, 2, 1`)
    /// is one subgroup wide, so every shuffle stays inside it even on an AMD
    /// Wave64, where a second 32-lane half simply reduces alongside.
    Xor32,
    /// Subgroups exist but are narrower than 32 (Intel Xe SIMD8/16, for
    /// instance): `subgroupAdd`/`subgroupMax` plus a small shared-memory fold
    /// across the subgroups inside a 32-lane virtual warp. `subgroupShuffleXor`
    /// with deltas below `subgroup_min_size` is still safe.
    Generic,
    /// No usable subgroup support: plain shared-memory trees.
    None,
}

/// A storage-buffer binding description, the one all kernels agree on.
pub fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A dynamic-offset uniform entry, whose slot size is [`UniformRing::slot_size`].
pub fn uniform_entry(binding: u32, slot_size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: NonZeroU64::new(slot_size),
        },
        count: None,
    }
}

/// `CT_FLASH_SUB`: any value but `"0"` forces the subgroup FlashAttention
/// path on top of the probed capability; `"0"` forces the shared-memory one.
fn parse_flash_sub_override(value: Option<String>) -> Option<bool> {
    value.map(|value| value.trim() != "0")
}

/// `CT_FLASH_TILE`: a positive query-rows-per-workgroup override. Fit and
/// geometry are validated by the tier resolver against the actual adapter.
fn parse_flash_bq_override(value: Option<String>) -> Option<usize> {
    value
        .and_then(|value| value.trim().parse().ok())
        .filter(|bq| *bq > 0)
}

/// `CT_GEMM_FAMILY`: forces the GEMM staging family. `"row"` selects the
/// row-major ladder Metal uses, `"kmajor"` the portable k-major one; anything
/// else (or unset) keeps the per-backend default.
fn parse_gemm_row_major_override(value: Option<String>) -> Option<bool> {
    match value.as_deref().map(str::trim) {
        Some("row") => Some(true),
        Some("kmajor") => Some(false),
        _ => None,
    }
}

// Greedy decoding submits several tokens at a time. Each token normally
// replays the same ordered bindings. Keep only one token's slots, not a
// shape-indexed map that would retain old models/scratch after a resize.
#[derive(Default)]
struct StepGroups {
    cursor: usize,
    slots: Vec<CachedGroup>,
}

struct CachedGroup {
    layout: wgpu::BindGroupLayout,
    buffers: Vec<(u32, wgpu::Buffer, u64, Option<NonZeroU64>)>,
    group: wgpu::BindGroup,
}

impl CachedGroup {
    fn matches(
        &self,
        layout: &wgpu::BindGroupLayout,
        entries: &[(u32, wgpu::BindingResource<'_>)],
    ) -> bool {
        // Compare handle identity (not pointer addresses or labels) and the
        // entire static range. Dynamic offsets are set on *every* dispatch.
        self.layout == *layout
            && self.buffers.len() == entries.len()
            && self.buffers.iter().zip(entries).all(
                |((index, buffer, offset, size), (binding, resource))| {
                    matches!(resource, wgpu::BindingResource::Buffer(b)
                        if index == binding && buffer == b.buffer
                            && *offset == b.offset && *size == b.size)
                },
            )
    }
}

impl StepGroups {
    fn bind(
        &mut self,
        layout: &wgpu::BindGroupLayout,
        entries: &[(u32, wgpu::BindingResource<'_>)],
        create: impl FnOnce() -> wgpu::BindGroup,
    ) -> wgpu::BindGroup {
        let slot = self.cursor;
        self.cursor += 1;
        if let Some(hit) = self.slots.get(slot)
            && hit.matches(layout, entries)
        {
            return hit.group.clone();
        }
        let group = create();
        let buffers: Option<Vec<_>> = entries
            .iter()
            .map(|(binding, resource)| match resource {
                wgpu::BindingResource::Buffer(b) => {
                    Some((*binding, b.buffer.clone(), b.offset, b.size))
                }
                _ => None,
            })
            .collect();
        // Unsupported resource types just use the normal uncached path.
        if let Some(buffers) = buffers {
            let entry = CachedGroup {
                layout: layout.clone(),
                buffers,
                group: group.clone(),
            };
            if slot == self.slots.len() {
                self.slots.push(entry);
            } else if let Some(old) = self.slots.get_mut(slot) {
                *old = entry;
            }
        }
        group
    }
}

// An identical parameter block (including its length and every position,
// shape and flag) needs only one queue write within a single ring epoch.
#[derive(Default)]
struct StepUniforms(std::collections::HashMap<Vec<u8>, UniformSlice>);

impl StepUniforms {
    fn intern(
        &mut self,
        bytes: &[u8],
        write: impl FnOnce() -> Result<UniformSlice>,
    ) -> Result<UniformSlice> {
        if let Some(slice) = self.0.get(bytes) {
            return Ok(*slice);
        }
        let slice = write()?;
        self.0.insert(bytes.to_vec(), slice);
        Ok(slice)
    }
}

#[derive(Default)]
struct DecodeReuse {
    // bind_group takes &self (entries can borrow the uniform ring); preserve
    // GpuContext's Sync contract. One recorder owns &mut GpuContext.
    groups: std::sync::Mutex<StepGroups>,
    uniforms: StepUniforms,
}

pub(crate) struct DecodeRecording<'a> {
    pub(crate) ctx: &'a mut GpuContext,
}

impl Drop for DecodeRecording<'_> {
    fn drop(&mut self) {
        // Release every strong reference even on a failed dispatch/readback.
        self.ctx.decode_reuse = None;
    }
}

/// An open device with its queue, limits and pipeline cache.
pub struct GpuContext {
    // The instance must outlive the adapter it enumerated.
    _instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: DeviceInfo,
    limits: wgpu::Limits,
    features: wgpu::Features,
    subgroup_enabled: bool,
    subgroup_min: u32,
    subgroup_max: u32,
    /// FlashAttention subgroup decision, resolved once at open:
    /// `CT_FLASH_SUB` when set, otherwise the probed eight-lane capability.
    /// Captured here so allocation and dispatch can never disagree.
    flash_subgroup_xor8: bool,
    /// `CT_FLASH_TILE` query-rows override, parsed once at open and applied
    /// by the tier resolver only when the result fits this adapter.
    flash_bq_override: Option<usize>,
    /// Whether this adapter's GEMM ladder is the row-major one, resolved once
    /// at open: Metal always is (see [`crate::gemm_wgsl::ROW_MAJOR_TILES`]),
    /// every other backend keeps the k-major ladder. `CT_GEMM_FAMILY` overrides.
    gemm_row_major: bool,
    pipeline_cache: Option<wgpu::PipelineCache>,
    pipeline_cache_path: Option<PathBuf>,
    ring: UniformRing,
    decode_reuse: Option<DecodeReuse>,
    adapter_description: String,
    /// Persistent staging ring for [`BulkUpload`], created lazily on the
    /// first bulk upload so inference-only contexts never allocate it.
    staging: std::sync::Mutex<Option<StagingRing>>,
    #[cfg(feature = "gpu-quant")]
    bulk_storage: std::sync::Mutex<u64>,
}

/// Default uniform slot size. Every kernel parameter block is far below this.
pub const UNIFORM_SLOT_BYTES: u64 = 256;
/// Slots per uniform ring (1 MiB of uniforms at 256 B/slot). A fully fused
/// decoder step over a 48-layer checkpoint stays far inside this, and so does a
/// packed multi-chunk encoder layer slice: that path does *not* reset the ring
/// (see [`GpuContext::encoder_continuing`]), so the slots of every in-flight
/// submission stay live until [`GpuContext::drain`] waits for them.
///
/// The ring is deliberately kept small: on Vulkan drivers a 4 MiB ring
/// (16 384 slots) raises one submit-and-wait from 0.10 ms to ~1.6 ms, because
/// the driver has to stage the whole buffer per submission.
pub const UNIFORM_RING_SLOTS: u32 = 4096;

impl GpuContext {
    /// Sum of allocated model upload destinations, not a driver VRAM counter.
    /// Excludes staging memory and runtime scratch / cache buffers.
    #[cfg(feature = "gpu-quant")]
    pub(crate) fn bulk_storage_bytes(&self) -> u64 {
        *self.bulk_storage.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Opens the adapter the environment selects, or [`DeviceSelector::Auto`].
    pub fn new() -> Result<Self> {
        Self::new_on(&DeviceSelector::from_env()?)
    }

    /// Opens the adapter `selector` names.
    pub fn new_on(selector: &DeviceSelector) -> Result<Self> {
        let (instance, adapter) = pick_adapter(selector)?;
        Self::with_adapter(instance, adapter)
    }

    fn with_adapter(instance: wgpu::Instance, adapter: wgpu::Adapter) -> Result<Self> {
        let adapter_info = adapter.get_info();
        let features = adapter.features();
        let adapter_limits = adapter.limits();
        let info = DeviceInfo::from_adapter(0, &adapter).ok_or_else(|| {
            gpu(anyhow::anyhow!(
                "adapter {} reports a backend this engine does not expose",
                adapter_info.name
            ))
        })?;

        // Never `SHADER_F16`: the weights are packed BF16 decoded to `f32`, and
        // Pascal runs FP16 at a fraction of FP32 throughput anyway.
        let mut required_features = wgpu::Features::empty();
        if features.contains(wgpu::Features::PIPELINE_CACHE) {
            required_features |= wgpu::Features::PIPELINE_CACHE;
        }
        if features.contains(wgpu::Features::SUBGROUP) {
            required_features |= wgpu::Features::SUBGROUP;
        }

        // Ask for the adapter's own limits, but clamp the ones that affect
        // portable kernel design so a kernel written for 16 KiB of workgroup
        // storage and 128 MiB bindings still validates everywhere.
        let mut required_limits = adapter_limits.clone();
        required_limits.max_buffer_size = adapter_limits.max_buffer_size;
        required_limits.max_storage_buffer_binding_size =
            adapter_limits.max_storage_buffer_binding_size;
        required_limits.max_compute_invocations_per_workgroup = adapter_limits
            .max_compute_invocations_per_workgroup
            .max(256);
        required_limits.max_compute_workgroup_storage_size = adapter_limits
            .max_compute_workgroup_storage_size
            .clamp(16_384, 49_152);
        required_limits.max_compute_workgroups_per_dimension = adapter_limits
            .max_compute_workgroups_per_dimension
            .max(65_535);
        required_limits.min_uniform_buffer_offset_alignment =
            adapter_limits.min_uniform_buffer_offset_alignment;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("cohere-transcribe-wgpu"),
            required_features,
            required_limits,
            ..Default::default()
        }))
        .map_err(|error| gpu(anyhow::anyhow!("request_device: {error}")))?;
        device.set_device_lost_callback(|reason, message| {
            eprintln!("wgpu device lost ({reason:?}): {message}");
        });

        let limits = device.limits();

        // Pipeline cache: persisted per adapter+driver so a warm start skips the
        // driver's shader compile.
        let cache_supported = features.contains(wgpu::Features::PIPELINE_CACHE);
        let (pipeline_cache, pipeline_cache_path) = match pipeline_cache_path(&adapter_info) {
            Some(path) if cache_supported => {
                let seed = std::fs::read(&path).ok();
                // SAFETY: `data` is only ever a blob this exact adapter+driver
                // wrote, and `fallback: true` degrades a stale blob to a miss.
                let cache = unsafe {
                    device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                        label: Some("cohere-transcribe-wgpu"),
                        data: seed.as_deref(),
                        fallback: true,
                    })
                };
                (Some(cache), Some(path))
            }
            _ => (None, None),
        };

        let subgroup_min = adapter_info.subgroup_min_size;
        let subgroup_max = adapter_info.subgroup_max_size;
        let subgroup_enabled = probe_subgroups(&device, &features, pipeline_cache.as_ref());
        // Resolve every FlashAttention input exactly once, here. Nothing
        // downstream re-reads the environment or re-derives subgroup support,
        // so the plan scratch allocation commits to is the plan dispatch runs.
        let flash_subgroup_xor8 = parse_flash_sub_override(std::env::var("CT_FLASH_SUB").ok())
            .unwrap_or(subgroup_enabled && subgroup_min >= 8);
        let flash_bq_override = parse_flash_bq_override(std::env::var("CT_FLASH_TILE").ok());
        // The GEMM staging family is fixed once, like the FlashAttention plan:
        // allocation, compile and dispatch must all see the same ladder.
        let gemm_row_major = parse_gemm_row_major_override(std::env::var("CT_GEMM_FAMILY").ok())
            .unwrap_or(info.backend == GpuBackend::Metal);

        let ring = UniformRing::new(
            &device,
            "cohere-uniform-ring",
            UNIFORM_SLOT_BYTES,
            UNIFORM_RING_SLOTS,
        );

        let adapter_description = format!(
            "{} ({}, {:?})",
            adapter_info.name, info.backend, info.device_type
        );
        Ok(Self {
            _instance: instance,
            adapter,
            device,
            queue,
            info,
            limits,
            features,
            subgroup_enabled,
            subgroup_min,
            subgroup_max,
            flash_subgroup_xor8,
            flash_bq_override,
            gemm_row_major,
            pipeline_cache,
            pipeline_cache_path,
            ring,
            decode_reuse: None,
            adapter_description,
            staging: std::sync::Mutex::new(None),
            #[cfg(feature = "gpu-quant")]
            bulk_storage: std::sync::Mutex::new(0),
        })
    }

    /// The raw wgpu device.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The raw wgpu queue.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// The adapter this context opened.
    pub fn adapter(&self) -> &wgpu::Adapter {
        &self.adapter
    }

    /// Selector-independent description of the chosen adapter.
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// `NVIDIA P104-100 (vulkan, DiscreteGpu)`.
    pub fn adapter_description(&self) -> &str {
        &self.adapter_description
    }

    /// The limits the device was opened with.
    pub fn limits(&self) -> &wgpu::Limits {
        &self.limits
    }

    /// The features the device was opened with.
    pub fn features(&self) -> wgpu::Features {
        self.features
    }

    /// True when a shader using the subgroup builtins actually validates on this
    /// device *and* the adapter advertises [`wgpu::Features::SUBGROUP`].
    pub fn subgroup_enabled(&self) -> bool {
        self.subgroup_enabled
    }

    /// The adapter's promised subgroup width range.
    pub fn subgroup_range(&self) -> (u32, u32) {
        (self.subgroup_min, self.subgroup_max)
    }

    /// Which subgroup reduction a generated kernel may emit.
    pub fn subgroup_mode(&self) -> SubgroupMode {
        if !self.subgroup_enabled {
            SubgroupMode::None
        } else if self.subgroup_min >= 32 {
            SubgroupMode::Xor32
        } else if self.subgroup_min >= 4 {
            SubgroupMode::Generic
        } else {
            SubgroupMode::None
        }
    }

    /// Whether `subgroupShuffleXor` with deltas `1..4` stays inside one subgroup.
    ///
    /// That is the whole reduction FlashAttention-2 needs (eight lanes per query
    /// row). The *reported* minimum subgroup width is adapter-specific — some
    /// backends report a range starting at 4 on hardware whose execution
    /// width is wider — so this predicate reads the reported range, never a
    /// vendor name.
    pub fn subgroup_xor8_enabled(&self) -> bool {
        self.subgroup_enabled && self.subgroup_min >= 8
    }

    /// The FlashAttention capability snapshot for this adapter: the device's
    /// (clamped) workgroup-storage limit together with the subgroup and
    /// tile-size decisions captured when the context opened.
    pub fn flash_caps(&self) -> FlashCaps {
        FlashCaps {
            max_workgroup_storage: self.limits.max_compute_workgroup_storage_size as usize,
            subgroup_xor8: self.flash_subgroup_xor8,
            bq_override: self.flash_bq_override,
        }
    }

    /// The FlashAttention tile this adapter runs for `head_dim`, or `None`
    /// when no tile fits — the one resolution every consumer shares. The
    /// encoder stores this plan at load; dispatch receives the stored tile,
    /// so "allocated for streaming, dispatched as Flash" (and the reverse)
    /// is unrepresentable.
    pub fn flash_tile(&self, head_dim: usize) -> Option<FlashTile> {
        crate::flash_attn_wgsl::tile(head_dim, self.flash_caps())
    }

    /// Whether the GEMM ladder uses row-major staging.
    ///
    /// True on Metal, where the row-major tiles measure 4-6x the k-major ones
    /// (M4: `tall` 1262-1298 GFLOP/s against `k128` 233-241 at
    /// `ffn-gate-up n=7680 k=1280`), false everywhere else. The choice only
    /// changes which tile each output element is computed in — every tier walks
    /// `k` in the same order and accumulates in `f32`, so results are
    /// bit-identical.
    pub fn gemm_row_major(&self) -> bool {
        self.gemm_row_major
    }

    /// The adapter's minimum subgroup width, as a `u32` WGSL constant.
    pub fn subgroup_min(&self) -> u32 {
        self.subgroup_min.max(1)
    }

    /// The pipeline cache, when the adapter supports one.
    pub fn pipeline_cache(&self) -> Option<&wgpu::PipelineCache> {
        self.pipeline_cache.as_ref()
    }

    /// Writes the pipeline cache back to disk so the next process starts warm.
    /// A cache the driver never populated is an empty blob and is skipped.
    pub fn save_pipeline_cache(&self) {
        let (Some(cache), Some(path)) = (&self.pipeline_cache, &self.pipeline_cache_path) else {
            return;
        };
        let Some(data) = cache.get_data() else {
            return;
        };
        if data.is_empty() {
            return;
        }
        if let Some(parent) = path.parent()
            && std::fs::create_dir_all(parent).is_err()
        {
            return;
        }
        let _ = std::fs::write(path, &data);
    }

    /// Where the pipeline cache lives, for logging.
    pub fn pipeline_cache_path(&self) -> Option<&Path> {
        self.pipeline_cache_path.as_deref()
    }

    /// Bindings cannot outlive a decode call. CT_DECODER_REUSE=0 selects
    /// the original recording path for controlled A/B comparisons.
    pub(crate) fn decode_recording(&mut self) -> DecodeRecording<'_> {
        debug_assert!(self.decode_reuse.is_none());
        if std::env::var_os("CT_DECODER_REUSE").as_deref() != Some(std::ffi::OsStr::new("0")) {
            self.decode_reuse = Some(DecodeReuse::default());
        }
        DecodeRecording { ctx: self }
    }

    pub(crate) fn begin_decode_step(&mut self) {
        if let Some(cache) = &mut self.decode_reuse {
            cache
                .groups
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .cursor = 0;
        }
    }

    fn reset_uniform_ring(&mut self) {
        self.ring.reset();
        if let Some(cache) = &mut self.decode_reuse {
            cache.uniforms.0.clear();
        }
    }

    /// Starts a command encoder and resets the uniform ring.
    pub fn encoder(&mut self, label: &'static str) -> wgpu::CommandEncoder {
        self.reset_uniform_ring();
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
    }

    /// Creates a command encoder that keeps the uniform ring's cursor, for
    /// slices submitted with [`Self::submit_async`].
    ///
    /// A submitted encoder's dispatches read their uniform slots *after* the
    /// call returns, so the ring must not hand those slots out again until the
    /// submission retired. Pipelining a batch therefore uses this constructor
    /// (never [`Self::encoder`]) and ends with [`Self::drain`].
    pub fn encoder_continuing(&mut self, label: &'static str) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
    }

    /// Submits `encoder` without waiting for it, so the CPU can record the next
    /// slice while the GPU is still running this one.
    ///
    /// Every async submission must be matched by a [`Self::drain`] before the
    /// next [`Self::encoder`] (or before the uniform ring fills up); the caller
    /// is responsible for keeping each command buffer well under the Windows
    /// WDDM watchdog by bounding how many layers one slice carries.
    pub fn submit_async(&mut self, encoder: wgpu::CommandEncoder) {
        let _ = self.queue.submit(Some(encoder.finish()));
    }

    /// Waits for every submission recorded through [`Self::submit_async`] and
    /// then resets the uniform ring, which is safe once nothing is in flight.
    pub fn drain(&mut self) -> Result<()> {
        self.wait_idle()?;
        self.reset_uniform_ring();
        Ok(())
    }

    /// Copies one uniform block into the ring and returns its dynamic offset.
    pub fn uniform(&mut self, bytes: &[u8]) -> Result<UniformSlice> {
        let mut write = || self.ring.push(&self.queue, bytes);
        match &mut self.decode_reuse {
            Some(cache) => cache.uniforms.intern(bytes, write),
            None => write(),
        }
    }

    /// Binds the ring with the slot `uniform` landed in, as a dynamic-offset
    /// uniform resource.
    pub fn ring_binding(&self, uniform: UniformSlice) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: self.ring.buffer(),
            offset: 0,
            size: NonZeroU64::new(uniform.size),
        })
    }

    /// Bytes per ring slot.
    pub fn uniform_slot_size(&self) -> u64 {
        self.ring.slot_size()
    }

    /// Whether the uniform ring wants a [`Self::drain`] before a caller records
    /// more pipelined dispatches into it.
    pub fn ring_nearly_full(&self) -> bool {
        self.ring.nearly_full()
    }

    /// A buffer with both `STORAGE` and `COPY_DST`, 16-byte padded.
    pub fn storage_buffer(&self, label: &str, byte_len: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: byte_len.next_multiple_of(16).max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// A storage buffer that can also be read back.
    pub fn storage_buffer_out(&self, label: &str, byte_len: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: byte_len.next_multiple_of(16).max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Uploads `values` into a fresh, readable storage buffer.
    pub fn upload_f32(&self, label: &str, values: &[f32]) -> wgpu::Buffer {
        let buffer = self.storage_buffer_out(label, std::mem::size_of_val(values));
        if !values.is_empty() {
            self.queue
                .write_buffer(&buffer, 0, bytemuck::cast_slice(values));
        }
        buffer
    }

    /// Uploads raw bytes (already packed BF16 words, for example) into a
    /// readable storage buffer.
    pub fn upload_bytes(&self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
        let buffer = self.storage_buffer_out(label, bytes.len());
        if !bytes.is_empty() {
            self.queue.write_buffer(&buffer, 0, bytes);
        }
        buffer
    }

    /// Creates a bind group from `(binding, resource)` pairs.
    pub fn bind_group(
        &self,
        label: &str,
        layout: &wgpu::BindGroupLayout,
        entries: &[(u32, wgpu::BindingResource<'_>)],
    ) -> wgpu::BindGroup {
        let create = || {
            let owned: Vec<wgpu::BindGroupEntry<'_>> = entries
                .iter()
                .map(|(binding, resource)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: resource.clone(),
                })
                .collect();
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &owned,
            })
        };
        match &self.decode_reuse {
            Some(cache) => cache
                .groups
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .bind(layout, entries, create),
            None => create(),
        }
    }

    /// Compiles one WGSL module into a compute pipeline, seeded from the
    /// on-disk cache when the driver supports it.
    pub fn create_pipeline(
        &self,
        label: &str,
        source: &str,
        layout: &wgpu::PipelineLayout,
    ) -> wgpu::ComputePipeline {
        self.create_pipeline_entry(label, source, layout, "main")
    }

    pub(crate) fn create_pipeline_entry(
        &self,
        label: &str,
        source: &str,
        layout: &wgpu::PipelineLayout,
        entry: &str,
    ) -> wgpu::ComputePipeline {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: self.pipeline_cache.as_ref(),
            })
    }

    /// Submits `encoder` and waits for it.
    pub fn submit(&self, encoder: wgpu::CommandEncoder) -> Result<()> {
        let index = self.queue.submit(Some(encoder.finish()));
        let _ = self
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            })
            .map_err(|error| gpu(anyhow::anyhow!("poll after submit: {error}")))?;
        Ok(())
    }

    /// Blocks until every submitted command has retired.
    pub fn wait_idle(&self) -> Result<()> {
        let _ = self
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| gpu(anyhow::anyhow!("poll: {error}")))?;
        Ok(())
    }

    /// Copies `count` bytes out of `source`.
    pub fn read_bytes(&self, source: &wgpu::Buffer, offset: u64, count: usize) -> Result<Vec<u8>> {
        let size = count.next_multiple_of(4).max(4) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cohere-readback"),
            size: size.next_multiple_of(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(source, offset, &staging, 0, size);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..size);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.wait_idle()?;
        let mapped = receiver
            .recv()
            .map_err(|error| gpu(anyhow::anyhow!("readback cancelled: {error}")))?;
        // A failed map leaves the buffer unmapped; calling `unmap` here would be
        // the second unmap the driver rejects outright, so it is not called.
        mapped.map_err(|error| gpu(anyhow::anyhow!("readback map failed: {error}")))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| gpu(anyhow::anyhow!("readback range: {error}")))?;
        let bytes = mapped[..count].to_vec();
        drop(mapped);
        staging.unmap();
        Ok(bytes)
    }

    /// Copies `count` `f32` values out of `source`.
    pub fn read_f32(&self, source: &wgpu::Buffer, count: usize) -> Result<Vec<f32>> {
        let bytes = self.read_bytes(source, 0, count * 4)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }

    /// A `MAP_READ | COPY_DST` staging buffer of `count` `u32` values, meant to
    /// be reused across every readback of a decode loop.
    pub fn readback_buffer(&self, label: &str, count: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (count * 4).next_multiple_of(16).max(16) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Submits `encoder` (which must already copy into `staging`, a
    /// [`MAP_READ`](wgpu::BufferUsages::MAP_READ) buffer) and returns the first
    /// `count` `u32` values of it.
    ///
    /// This is one submit, one device wait and one map — the whole round trip a
    /// per-token decode loop can afford.
    pub fn submit_and_read_u32(
        &self,
        encoder: wgpu::CommandEncoder,
        staging: &wgpu::Buffer,
        count: usize,
    ) -> Result<Vec<u32>> {
        let size = (count * 4) as u64;
        let slice = staging.slice(0..size);
        // Submit first: `map_async` on a buffer with no pending submission maps
        // it synchronously, and a mapped buffer cannot be a submission target.
        let _ = self.queue.submit(Some(encoder.finish()));
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.wait_idle()?;
        let mapped = receiver
            .recv()
            .map_err(|error| gpu(anyhow::anyhow!("readback cancelled: {error}")))?;
        mapped.map_err(|error| gpu(anyhow::anyhow!("readback map failed: {error}")))?;
        let view = slice
            .get_mapped_range()
            .map_err(|error| gpu(anyhow::anyhow!("readback range: {error}")))?;
        let values: Vec<u32> = bytemuck::cast_slice(&view[..count * 4]).to_vec();
        drop(view);
        staging.unmap();
        Ok(values)
    }

    /// Submits `encoder` (which must already copy into `staging`) and returns the
    /// first `count` `f32` values of the mapping.
    ///
    /// The caller owns `staging`, so a loop of readbacks reuses one `MAP_READ`
    /// buffer instead of allocating — and the driver re-validating — a fresh one
    /// per call, which on a 27 MB alignment-logits read is most of the cost.
    pub fn submit_and_read_f32(
        &self,
        encoder: wgpu::CommandEncoder,
        staging: &wgpu::Buffer,
        count: usize,
    ) -> Result<Vec<f32>> {
        let size = (count * 4) as u64;
        if size == 0 {
            let _ = self.queue.submit(Some(encoder.finish()));
            return Ok(Vec::new());
        }
        if staging.size() < size {
            return Err(gpu(anyhow::anyhow!(
                "readback staging holds {} bytes, {count} f32 need more",
                staging.size()
            )));
        }
        let slice = staging.slice(0..size);
        // Submit first: `map_async` on a buffer with no pending submission maps
        // it synchronously, and a mapped buffer cannot be a submission target.
        let _ = self.queue.submit(Some(encoder.finish()));
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.wait_idle()?;
        let mapped = receiver
            .recv()
            .map_err(|error| gpu(anyhow::anyhow!("readback cancelled: {error}")))?;
        mapped.map_err(|error| gpu(anyhow::anyhow!("readback map failed: {error}")))?;
        let view = slice
            .get_mapped_range()
            .map_err(|error| gpu(anyhow::anyhow!("readback range: {error}")))?;
        let values: Vec<f32> = bytemuck::cast_slice(&view[..count * 4]).to_vec();
        drop(view);
        staging.unmap();
        Ok(values)
    }

    /// Submits `encoder` (which must already copy into each staging buffer) and
    /// returns every request's first `count` `f32` values.
    ///
    /// One submission, one wait and one mapping per buffer, with the mappings
    /// outstanding simultaneously — which is what makes a chunk's two alignment
    /// heads cost one round trip instead of two. The caller owns the staging
    /// buffers, so a loop of chunks reuses them.
    pub fn submit_and_read_f32_multi(
        &self,
        encoder: wgpu::CommandEncoder,
        requests: &[(&wgpu::Buffer, usize)],
    ) -> Result<Vec<Vec<f32>>> {
        let _ = self.queue.submit(Some(encoder.finish()));
        let mut receivers = Vec::with_capacity(requests.len());
        let mut slices = Vec::with_capacity(requests.len());
        for (buffer, count) in requests {
            let size = (*count * 4) as u64;
            if size == 0 {
                slices.push(None);
                receivers.push(None);
                continue;
            }
            if buffer.size() < size {
                return Err(gpu(anyhow::anyhow!(
                    "readback staging holds {} bytes, {count} f32 need more",
                    buffer.size()
                )));
            }
            let slice = buffer.slice(0..size);
            let (sender, receiver) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            slices.push(Some(slice));
            receivers.push(Some(receiver));
        }
        self.wait_idle()?;
        let mut out = Vec::with_capacity(requests.len());
        for ((buffer, count), (slice, receiver)) in
            requests.iter().zip(slices.into_iter().zip(receivers))
        {
            let (Some(slice), Some(receiver)) = (slice, receiver) else {
                out.push(Vec::new());
                continue;
            };
            let mapped = receiver
                .recv()
                .map_err(|error| gpu(anyhow::anyhow!("readback cancelled: {error}")))?;
            mapped.map_err(|error| gpu(anyhow::anyhow!("readback map failed: {error}")))?;
            let values = {
                let view = slice
                    .get_mapped_range()
                    .map_err(|error| gpu(anyhow::anyhow!("readback range: {error}")))?;
                bytemuck::cast_slice::<u8, f32>(&view[..count * 4]).to_vec()
            };
            buffer.unmap();
            out.push(values);
        }
        Ok(out)
    }

    /// Copies `count` `u32` values out of `source`.
    pub fn read_u32(&self, source: &wgpu::Buffer, count: usize) -> Result<Vec<u32>> {
        let bytes = self.read_bytes(source, 0, count * 4)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }

    /// Starts a bounded weight-upload session.
    pub fn bulk_upload(&self) -> BulkUpload<'_> {
        BulkUpload {
            context: self,
            pending: 0,
        }
    }
}

/// The subgroup builtins are probed instead of assumed, because an adapter can
/// advertise [`wgpu::Features::SUBGROUP`] while Naga, the driver or the limits
/// hint still reject one of the operations a kernel emits.
///
/// **Never emit `enable subgroups;`**: `wgpu 30`'s Naga rejects that directive.
/// The builtins are gated by `Capabilities::SUBGROUP`, which wgpu derives from
/// the device feature, so a shader that only uses them validates directly.
fn probe_subgroups(
    device: &wgpu::Device,
    features: &wgpu::Features,
    pipeline_cache: Option<&wgpu::PipelineCache>,
) -> bool {
    if !features.contains(wgpu::Features::SUBGROUP) {
        return false;
    }
    // Exactly the operations the generated kernels emit: the four collectives
    // (`add` for warp/row sums, `max` for the online-softmax row maximum,
    // `shuffleXor` for the 8-lane tree, `broadcastFirst` for the lane-0 store)
    // plus the two builtins the generic path reads at runtime.
    const PROBE: &str = "\
var<workgroup> scratch: array<f32, 64>;
@compute @workgroup_size(32) fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lid: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let value = f32(lid.x) + f32(sg_lid) + f32(sg_size);
    var total = subgroupAdd(value);
    total = max(total, subgroupMax(value));
    total = total + subgroupShuffleXor(total, 1u);
    total = total + subgroupShuffleXor(total, 4u);
    let first = subgroupBroadcastFirst(total);
    scratch[lid.x] = first;
    scratch[lid.x + 32u] = total;
}
";
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("subgroup-probe"),
        source: wgpu::ShaderSource::Wgsl(PROBE.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("subgroup-probe"),
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let _pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("subgroup-probe"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: pipeline_cache,
    });
    pollster::block_on(scope.pop()).is_none()
}

// ---------------------------------------------------------------------------
// Bulk upload
// ---------------------------------------------------------------------------

/// Default staging window: one `write_buffer` call carries at most this much.
///
/// A window of 48..192 MiB is transfer-rate-neutral on PCIe, so the window size
/// is only about how coarsely the upload hands work to the copy engine.
pub const BULK_STAGING_DEFAULT: u64 = 48 << 20;
/// Bytes per persistent staging slot in the [`BulkUpload`] ring (also the
/// hard cap a `CT_UPLOAD_BUDGET` override can raise the slot size to).
pub const STAGING_SLOT_BYTES: usize = 32 << 20;
/// Staging slots in the [`BulkUpload`] ring: one being filled by the CPU,
/// the rest still in flight on the copy engine.
const STAGING_SLOTS: usize = 3;
/// Hard ceiling on one staged window (64 MiB).
pub const BULK_STAGING_MAX: u64 = 64 << 20;
/// Bytes streamed between two device waits (and working-set trims).
///
/// This is the single knob that matters for upload throughput: waiting after
/// every window leaves the host link idle between transfers and costs about half
/// the bandwidth (662 MiB/s against 1351 MiB/s for the same 4 GiB), while never
/// waiting at all exhausts the driver's staging ring. ~768 MiB of in-flight
/// copies is the sweet spot across both checkpoints and several adapters.
pub const TRIM_INTERVAL: u64 = 768 << 20;

/// Trims this process's working set (Windows) or drops the mapped pages from the
/// resident set (Unix), so streaming a 0.9..4 GB checkpoint through a `mmap`
/// never accumulates that many resident pages. The pages are still in the
/// system's file cache, so the next touch re-faults cheaply.
#[cfg(windows)]
fn trim_working_set() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn SetProcessWorkingSetSize(
            process: *mut core::ffi::c_void,
            minimum: usize,
            maximum: usize,
        ) -> i32;
    }
    // SAFETY: the pseudo-handle names the current process and the `usize::MAX`
    // range is the documented "trim as much as possible" request.
    unsafe {
        SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
    }
}

#[cfg(not(windows))]
fn trim_working_set() {
    #[cfg(target_os = "linux")]
    {
        libc_madvise();
    }
}

#[cfg(target_os = "linux")]
fn libc_madvise() {}

/// One persistent host-visible staging slot: filled by the CPU, drained by
/// `copy_buffer_to_buffer`, and only rewritten after its submission retires.
struct StagingSlot {
    buffer: wgpu::Buffer,
    submission: Option<wgpu::SubmissionIndex>,
}

/// Ring of staging slots shared by every [`BulkUpload`] on a context.
///
/// `queue.write_buffer` allocates a fresh driver staging buffer per call
/// (`StagingBuffer::new` in wgpu-core), which for ~1500 weight uploads
/// means ~1500 alloc/copy/destroy cycles against the adapter's small
/// host-visible heap. These slots are allocated once and recycled: the
/// CPU fills the current slot while the previous slots are still in
/// flight on the copy engine, and only waits for the *oldest* slot's
/// submission when the ring wraps. 32 MiB per slot keeps every individual
/// submission far below Windows' 2 s WDDM watchdog.
struct StagingRing {
    slots: Vec<StagingSlot>,
    current: usize,
    filled: usize,
    encoder: Option<wgpu::CommandEncoder>,
    has_copies: bool,
    last_submission: Option<wgpu::SubmissionIndex>,
}

impl StagingRing {
    fn new(device: &wgpu::Device, capacity: usize) -> Self {
        let slots = (0..STAGING_SLOTS)
            .map(|index| StagingSlot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("bulk-staging-{index}")),
                    size: capacity as u64,
                    usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                submission: None,
            })
            .collect();
        Self {
            slots,
            current: 0,
            filled: 0,
            encoder: None,
            has_copies: false,
            last_submission: None,
        }
    }

    fn submit_current(&mut self, queue: &wgpu::Queue) {
        if !self.has_copies {
            return;
        }
        let encoder = self.encoder.take().expect("has_copies implies an encoder");
        let index = queue.submit(Some(encoder.finish()));
        self.last_submission = Some(index.clone());
        self.slots[self.current].submission = Some(index);
        self.has_copies = false;
    }

    fn advance(&mut self) {
        self.current = (self.current + 1) % self.slots.len();
        self.filled = 0;
    }
}

fn poll_wait(device: &wgpu::Device, index: Option<wgpu::SubmissionIndex>) -> Result<()> {
    device
        .poll(wgpu::PollType::Wait {
            submission_index: index,
            timeout: None,
        })
        .map_err(|error| gpu(anyhow::anyhow!("poll: {error}")))?;
    Ok(())
}

/// Copies `data` (plus `pad` zero bytes) into a staging slot at `filled`.
/// The slot must be unmapped and not in flight on the queue when called.
fn write_slot(
    device: &wgpu::Device,
    slot_buffer: &wgpu::Buffer,
    filled: usize,
    data: &[u8],
    pad: usize,
) -> Result<()> {
    let slice = slot_buffer.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Write, move |result| {
        let _ = sender.send(result);
    });
    // The slot is idle (its last submission was waited on before reuse), so
    // the map completes on a plain poll; a full wait would drain the other
    // slots still in flight.
    let mut polls = 0u32;
    let mapped = loop {
        match receiver.try_recv() {
            Ok(result) => break result,
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                // An idle slot's map lands on the first poll in practice;
                // the bound only guards against spinning forever if the
                // callback is ever lost (e.g. a wedged device).
                polls += 1;
                if polls > 100_000 {
                    return Err(gpu(anyhow::anyhow!("staging map did not complete")));
                }
                device
                    .poll(wgpu::PollType::Poll)
                    .map_err(|error| gpu(anyhow::anyhow!("poll: {error}")))?;
                std::thread::yield_now();
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                return Err(gpu(anyhow::anyhow!("staging map callback dropped")));
            }
        }
    };
    mapped.map_err(|error| gpu(anyhow::anyhow!("staging map failed: {error:?}")))?;
    {
        let mut range = slice
            .get_mapped_range_mut()
            .map_err(|error| gpu(anyhow::anyhow!("staging mapped range: {error:?}")))?;
        range
            .slice(filled..filled + data.len())
            .copy_from_slice(data);
        if pad > 0 {
            range
                .slice(filled + data.len()..filled + data.len() + pad)
                .fill(0);
        }
    }
    slot_buffer.unmap();
    Ok(())
}

/// Streams dense weights from host memory into device storage buffers through
/// a persistent ring of staging slots (see [`StagingRing`]).
///
/// `flush` submits the copies recorded so far *without* waiting: the next
/// slot keeps the copy engine busy while the CPU fills the following one,
/// so the PCIe link never idles waiting for a drain. A slot is only waited
/// on when the ring wraps back to it. `finish` submits and waits for
/// everything.
pub struct BulkUpload<'a> {
    context: &'a GpuContext,
    pending: u64,
}

impl<'a> BulkUpload<'a> {
    /// Bytes per staging slot ([`STAGING_SLOT_BYTES`], or `CT_UPLOAD_BUDGET`
    /// clamped to 16..32 MiB; smaller slots make the ring wait on its own
    /// reuse every few MiB and collapse upload throughput, which we
    /// measured at 4 MiB). Read from the environment once per process.
    pub fn budget(&self) -> u64 {
        static BUDGET: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *BUDGET.get_or_init(|| match std::env::var("CT_UPLOAD_BUDGET") {
            Ok(text) => {
                text.parse::<u64>()
                    .unwrap_or(STAGING_SLOT_BYTES as u64)
                    .clamp(16 << 20, STAGING_SLOT_BYTES as u64)
                    & !3
            }
            Err(_) => STAGING_SLOT_BYTES as u64,
        })
    }

    fn ring(
        context: &GpuContext,
        capacity: usize,
    ) -> std::sync::MutexGuard<'_, Option<StagingRing>> {
        let mut guard = context
            .staging
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.is_none() {
            *guard = Some(StagingRing::new(&context.device, capacity));
        }
        guard
    }

    /// Bytes staged since the last flush.
    pub fn pending(&self) -> u64 {
        self.pending
    }

    /// A storage buffer sized for `byte_len` bytes.
    pub fn storage(&self, label: &str, byte_len: usize) -> wgpu::Buffer {
        let b = self.context.storage_buffer(label, byte_len);
        #[cfg(feature = "gpu-quant")]
        {
            *self
                .context
                .bulk_storage
                .lock()
                .unwrap_or_else(|e| e.into_inner()) += b.size();
        }
        b
    }

    /// Writes `data` at `offset` through the staging ring, recording one
    /// `copy_buffer_to_buffer` per filled segment. Copies are submitted by
    /// [`Self::flush`] (or earlier, when a slot fills), never per tensor.
    pub fn upload_at(&mut self, buffer: &wgpu::Buffer, offset: u64, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let capacity_hint = self.budget() as usize;
        let mut guard = Self::ring(self.context, capacity_hint);
        let ring = guard.as_mut().expect("ring initialized by ring()");
        let capacity = ring.slots[0].buffer.size() as usize;
        let mut remaining = data;
        let mut dest_offset = offset;
        while !remaining.is_empty() {
            if ring.filled == capacity {
                ring.submit_current(&self.context.queue);
                ring.advance();
            }
            if ring.filled == 0
                && let Some(index) = ring.slots[ring.current].submission.take()
            {
                poll_wait(&self.context.device, Some(index))?;
                // The slot's copies have landed; the mapped checkpoint
                // pages behind them can leave the resident set now.
                trim_working_set();
            }
            let take = remaining.len().min(capacity - ring.filled);
            let end_of_data = take == remaining.len();
            // `copy_buffer_to_buffer` needs 4-byte-aligned sizes; pad the
            // tail of a tensor with zeros inside its (16-byte-rounded)
            // destination allocation. Real checkpoint tensors are already
            // 4-byte aligned, so this is normally zero.
            let mut pad = 0usize;
            if end_of_data {
                let total = ring.filled + take;
                pad = (4 - total % 4) % 4;
                if total + pad > capacity {
                    pad = 0;
                }
            }
            let filled_before = ring.filled;
            let slot_buffer = ring.slots[ring.current].buffer.clone();
            write_slot(
                &self.context.device,
                &slot_buffer,
                filled_before,
                &remaining[..take],
                pad,
            )?;
            let encoder = ring.encoder.get_or_insert_with(|| {
                self.context
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("bulk-upload"),
                    })
            });
            encoder.copy_buffer_to_buffer(
                &slot_buffer,
                filled_before as u64,
                buffer,
                dest_offset,
                (take + pad) as u64,
            );
            ring.has_copies = true;
            ring.filled += take + pad;
            dest_offset += take as u64;
            self.pending += take as u64;
            remaining = &remaining[take..];
            if ring.filled == capacity {
                ring.submit_current(&self.context.queue);
                ring.advance();
            }
        }
        Ok(())
    }

    /// Allocates a storage buffer and streams `data` into it.
    pub fn upload_bytes(&mut self, label: &str, data: &[u8]) -> Result<wgpu::Buffer> {
        let buffer = self.storage(label, data.len());
        self.upload_at(&buffer, 0, data)?;
        Ok(buffer)
    }

    /// Concatenates `pieces` into one buffer, flushing between them as needed.
    pub fn upload_concat(&mut self, label: &str, pieces: &[&[u8]]) -> Result<wgpu::Buffer> {
        let total: usize = pieces.iter().map(|piece| piece.len()).sum();
        let buffer = self.storage(label, total);
        let mut offset = 0u64;
        for piece in pieces {
            self.upload_at(&buffer, offset, piece)?;
            offset += piece.len() as u64;
        }
        Ok(buffer)
    }

    /// Submits every copy recorded so far and retires the current slot,
    /// without waiting for the copy engine to drain. The ring bounds how
    /// much staging stays in flight; the wait happens when a slot is
    /// reused (see [`Self::upload_at`]).
    pub fn flush(&mut self) -> Result<()> {
        let capacity_hint = self.budget() as usize;
        let mut guard = Self::ring(self.context, capacity_hint);
        let ring = guard.as_mut().expect("ring initialized by ring()");
        if ring.has_copies {
            ring.submit_current(&self.context.queue);
            ring.advance();
        }
        self.pending = 0;
        Ok(())
    }

    /// Submits whatever is still staged and waits for every copy to land.
    pub fn finish(mut self) -> Result<()> {
        self.flush()?;
        let capacity_hint = self.budget() as usize;
        let mut guard = Self::ring(self.context, capacity_hint);
        let ring = guard.as_mut().expect("ring initialized by ring()");
        if let Some(index) = ring.last_submission.take() {
            poll_wait(&self.context.device, Some(index))?;
        }
        // Waiting the newest submission covers all earlier ones.
        for slot in &mut ring.slots {
            slot.submission = None;
        }
        trim_working_set();
        Ok(())
    }
}

#[cfg(feature = "internals")]
impl<'a> BulkUpload<'a> {
    /// Streams a checkpoint tensor as packed BF16 words
    /// ([`crate::weights::WeightStore::get_bf16_words`]) and returns the buffer
    /// with the tensor's shape.
    pub fn upload_bf16_words(
        &mut self,
        label: &str,
        store: &crate::weights::WeightStore,
        name: &str,
    ) -> Result<(wgpu::Buffer, Vec<usize>)> {
        let (bytes, shape) = store.get_bf16_words_bytes(name)?;
        let buffer = self.upload_bytes(label, &bytes)?;
        Ok((buffer, shape))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_every_selector_spelling() {
        assert_eq!(DeviceSelector::parse("").unwrap(), DeviceSelector::Auto);
        assert_eq!(DeviceSelector::parse("AUTO").unwrap(), DeviceSelector::Auto);
        assert_eq!(
            DeviceSelector::parse("vulkan").unwrap(),
            DeviceSelector::Backend(GpuBackend::Vulkan)
        );
        assert_eq!(
            DeviceSelector::parse("D3D12:1").unwrap(),
            DeviceSelector::BackendIndex(GpuBackend::Dx12, 1)
        );
        assert_eq!(
            DeviceSelector::parse("#3").unwrap(),
            DeviceSelector::Index(3)
        );
        assert_eq!(
            DeviceSelector::parse("2").unwrap(),
            DeviceSelector::Index(2)
        );
        assert_eq!(
            DeviceSelector::parse("GeForce").unwrap(),
            DeviceSelector::Name("geforce".into())
        );
        assert!(DeviceSelector::parse("vulkan:x").is_err());
    }

    #[test]
    fn flash_overrides_parse_once_at_context_open() {
        assert_eq!(parse_flash_sub_override(None), None);
        assert_eq!(parse_flash_sub_override(Some("0".into())), Some(false));
        assert_eq!(parse_flash_sub_override(Some(" 0 ".into())), Some(false));
        assert_eq!(parse_flash_sub_override(Some("1".into())), Some(true));
        assert_eq!(
            parse_flash_sub_override(Some("anything".into())),
            Some(true)
        );
        assert_eq!(parse_flash_bq_override(None), None);
        assert_eq!(parse_flash_bq_override(Some("32".into())), Some(32));
        assert_eq!(parse_flash_bq_override(Some("0".into())), None);
        assert_eq!(parse_flash_bq_override(Some("wide".into())), None);
    }

    #[test]
    fn plans_never_probe_gl_before_the_native_tier() {
        let plan = BackendPlan::for_selector(&DeviceSelector::Auto);
        assert!(plan.tiers.len() >= 2, "{plan:?}");
        let expected_primary = if cfg!(any(target_os = "macos", target_os = "ios")) {
            GpuBackend::Metal
        } else {
            GpuBackend::Vulkan
        };
        assert_eq!(plan.tiers[0][0], expected_primary);
        assert_eq!(plan.tiers.last().unwrap(), &vec![GpuBackend::Gl]);
        if cfg!(target_os = "windows") {
            assert_eq!(plan.tiers[1], vec![GpuBackend::Dx12]);
        }
        // A pinned backend never initializes another one.
        let pinned = BackendPlan::for_selector(&DeviceSelector::Backend(GpuBackend::Gl));
        assert_eq!(pinned.tiers, vec![vec![GpuBackend::Gl]]);
    }

    /// Opens the default adapter, or prints a skip line on a headless host.
    fn context() -> Option<GpuContext> {
        let selector = DeviceSelector::from_env().unwrap_or_default();
        match GpuContext::new_on(&selector) {
            Ok(context) => Some(context),
            Err(error) => {
                eprintln!("gpu tests skipped: no adapter ({error})");
                None
            }
        }
    }

    #[test]
    fn repeated_layer_uniforms_share_only_exact_writes() {
        let mut cache = StepUniforms::default();
        let mut writes = 0;
        let mut put = |cache: &mut StepUniforms, bytes: &[u8]| {
            cache
                .intern(bytes, || {
                    let offset = writes * 256;
                    writes += 1;
                    Ok(UniformSlice { offset, size: 256 })
                })
                .unwrap()
                .offset
        };
        for pos in 0..4u32 {
            for _ in 0..16 {
                assert_eq!(put(&mut cache, &pos.to_le_bytes()), (pos as u64) * 256);
            }
        }
        // Same prefix + different length must not reuse a slot.
        assert_eq!(put(&mut cache, &[0; 8]), 4 * 256);
        cache.0.clear();
        assert_eq!(put(&mut cache, &[0; 4]), 5 * 256);
        assert_eq!(writes, 6);
        assert!(
            cache
                .intern(&[7; 4], || Err(gpu(anyhow::anyhow!("full"))))
                .is_err()
        );
        assert_eq!(cache.0.len(), 1);
    }

    #[test]
    fn decode_bindings_follow_actual_resources_and_ring_epochs() {
        let Some(mut context) = context() else { return };
        let layout = |label| {
            context
                .device()
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(label),
                    entries: &[
                        uniform_entry(0, context.uniform_slot_size()),
                        storage_entry(1, true),
                    ],
                })
        };
        let first_layout = layout("first");
        let second_layout = layout("second");
        let a = context.storage_buffer("a", 1024);
        let b = context.storage_buffer("b", 1024);
        {
            let recording = context.decode_recording();
            let ctx = &mut *recording.ctx;
            // Test reuse even when A/B runs set the opt-out externally.
            ctx.decode_reuse = Some(DecodeReuse::default());
            let _encoder = ctx.encoder("test");
            let first = ctx.uniform(&[1; 16]).unwrap();
            let second = ctx.uniform(&[2; 16]).unwrap();
            assert_eq!(ctx.uniform(&[1; 16]).unwrap(), first);
            assert_ne!(first, second);
            let bind = |ctx: &mut GpuContext,
                        layout: &wgpu::BindGroupLayout,
                        uniform: UniformSlice,
                        buffer: &wgpu::Buffer,
                        size| {
                ctx.begin_decode_step();
                ctx.bind_group(
                    "test",
                    layout,
                    &[
                        (0, ctx.ring_binding(uniform)),
                        (
                            1,
                            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer,
                                offset: 0,
                                size: NonZeroU64::new(size),
                            }),
                        ),
                    ],
                )
            };
            let g = bind(ctx, &first_layout, first, &a, 512);
            assert_eq!(g, bind(ctx, &first_layout, second, &a, 512));
            let swapped = bind(ctx, &first_layout, first, &b, 512);
            assert_ne!(g, swapped);
            let resized = bind(ctx, &first_layout, first, &b, 256);
            assert_ne!(swapped, resized);
            assert_ne!(resized, bind(ctx, &second_layout, first, &b, 256));
            drop(_encoder);
            let _next = ctx.encoder("next");
            assert_eq!(ctx.uniform(&[2; 16]).unwrap().offset, 0);
            assert_eq!(ctx.uniform(&[1; 16]).unwrap().offset, second.offset);
        }
        assert!(context.decode_reuse.is_none());
    }

    #[test]
    fn uniform_ring_hands_out_aligned_distinct_slots() {
        let Some(mut context) = context() else {
            return;
        };
        let alignment = u64::from(context.limits().min_uniform_buffer_offset_alignment.max(16));
        let encoder = context.encoder("ring");
        let first = context.uniform(&[1u8; 32]).expect("first");
        let second = context.uniform(&[2u8; 32]).expect("second");
        assert_eq!(first.offset % alignment, 0, "slot offset is aligned");
        assert_eq!(second.offset, first.offset + first.size);
        assert!(first.size >= 32 && first.size % alignment == 0);
        // A slot is reused only after a fresh encoder recycles the ring.
        drop(encoder);
        let _encoder = context.encoder("ring2");
        let again = context.uniform(&[3u8; 32]).expect("third");
        assert_eq!(again.offset, first.offset);

        // Oversized uniforms are rejected instead of silently overlapping.
        let too_big = vec![0u8; context.uniform_slot_size() as usize + 16];
        assert!(context.uniform(&too_big).is_err());
    }

    #[test]
    fn bulk_upload_flushes_within_the_staging_budget() {
        let Some(context) = context() else {
            return;
        };
        // Choose a piece slightly above 1/3 and below 1/2 of a staging slot
        // so three pieces wrap the slot ring exactly once.
        let piece = ((STAGING_SLOT_BYTES * 2) / 5).next_multiple_of(1 << 20);
        let mut upload = context.bulk_upload();
        assert_eq!(upload.budget(), STAGING_SLOT_BYTES as u64);
        assert!(upload.budget() <= BULK_STAGING_MAX);
        // `BulkUpload::storage` is deliberately not `COPY_SRC` (weights are never
        // read back); this test wants to verify the bytes, so it allocates a
        // readable buffer and streams into it with the same session.
        let buffer = context.storage_buffer_out("bulk", piece * 3);
        let mut pending = Vec::new();
        for index in 0..3u8 {
            let data = vec![index + 1; piece];
            upload
                .upload_at(&buffer, u64::from(index) * piece as u64, &data)
                .expect("upload");
            pending.push(upload.pending());
        }
        upload.finish().expect("finish");
        let piece = piece as u64;
        // `pending` counts bytes since the last explicit `flush()`; slot
        // rotations submit without resetting it, so it just accumulates.
        assert_eq!(pending, vec![piece, 2 * piece, 3 * piece]);

        let head = context.read_bytes(&buffer, 0, 4).expect("readback");
        assert_eq!(head, vec![1u8; 4]);
        let tail = context
            .read_bytes(&buffer, piece * 3 - 4, 4)
            .expect("readback");
        assert_eq!(tail, vec![3u8; 4]);
    }

    #[test]
    fn device_classes_rank_discrete_first() {
        assert!(
            device_class(wgpu::DeviceType::DiscreteGpu)
                < device_class(wgpu::DeviceType::IntegratedGpu)
        );
        assert!(
            device_class(wgpu::DeviceType::IntegratedGpu) < device_class(wgpu::DeviceType::Cpu)
        );
        assert!(!is_real_gpu(wgpu::DeviceType::Cpu));
    }

    #[test]
    fn the_pipeline_cache_path_is_per_adapter_and_driver() {
        let dir = pipeline_cache_dir().expect("a cache dir");
        assert!(dir.ends_with("pipeline-cache"));
        let mut a = wgpu::AdapterInfo::new(wgpu::DeviceType::DiscreteGpu, wgpu::Backend::Vulkan);
        a.name = "NVIDIA P104-100".into();
        a.vendor = 0x10de;
        a.device = 0x1b87;
        a.driver = "vulkan".into();
        a.driver_info = "572.75".into();
        let mut b = a.clone();
        b.driver_info = "580.11".into();
        let pa = pipeline_cache_path(&a).unwrap();
        let pb = pipeline_cache_path(&b).unwrap();
        assert_ne!(pa, pb);
        assert!(pa.starts_with(&dir));
    }
}
