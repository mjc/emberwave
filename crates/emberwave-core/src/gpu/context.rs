//! Creating the wgpu device.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::GpuError;
use super::decoder::{PLANE_FORMAT, PLANE_FORMAT_R16};
use super::pipelines::{
    CoarseTextureStages, EncoderPipelines, PackedTextureStages, Pipelines, QuadStages, RgbStages,
    Stage, TextureStages, conceal_quads_stage, conceal_stage, dequant_quads_stages,
    dequant_quads_tex_stages, idwt_packed_texture_stages, idwt_planes_r16_stage, idwt_planes_stage,
    idwt_texture_coarse_stages, idwt_texture_stages, with_error_scope,
};
use super::resources::CachedUmaAllocator;

/// Environment variable that restricts the backends considered, for example
/// `vulkan`, `metal`, `dx12` or a comma separated list. Unset or `auto` means
/// all of them.
pub const BACKEND_ENV: &str = "EMBERWAVE_BACKEND";

/// How the adapter is chosen.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GpuOptions {
    /// Backends to consider.
    pub backends: wgpu::Backends,
    /// Preference between an integrated and a discrete GPU.
    pub power_preference: wgpu::PowerPreference,
    /// Insist on a software adapter (lavapipe, WARP).
    pub force_fallback_adapter: bool,
    /// Restrict the device to what the WebGPU specification guarantees: the
    /// default limits and no optional features. Used by tests to show that the
    /// shaders are portable.
    #[doc(hidden)]
    pub strict_webgpu: bool,
    /// Ask for GPU timestamp queries if the adapter has them, so that
    /// [`Decoder::time_frame`](super::Decoder::time_frame) can report the time
    /// of each stage. Ignored with `strict_webgpu`.
    pub timestamps: bool,
    /// Let the decoders store the Y, Cb and Cr planes straight into textures
    /// that allow it, where the adapter can write 8-bit storage textures: on
    /// Metal, through the adapter's own format features (decision D52).
    /// Without it, and elsewhere, the decoders copy the planes into the
    /// textures (decision D41). Ignored with `strict_webgpu`.
    #[doc(hidden)]
    pub plane_stores: bool,
    /// Let the decoders write a frame, and the encoders a picture's planes,
    /// where their shaders read them, on unified-memory GPUs: integrated GPUs
    /// on Metal (Apple silicon) and Vulkan (APUs and SoCs such as Tegra X1)
    /// through mappable primary buffers (decisions D53, D54). Discrete GPUs
    /// and other backends keep an upload buffer that the GPU copies from
    /// (decisions D30, D34). Ignored with `strict_webgpu`.
    #[doc(hidden)]
    pub shared_uploads: bool,
    /// Let the decoders write 16-bit normalised Y, Cb and Cr planes into
    /// `r16unorm` storage textures where the adapter supports
    /// [`wgpu::Features::TEXTURE_FORMAT_16BIT_NORM`]. Ignored with
    /// `strict_webgpu`.
    #[doc(hidden)]
    pub r16_planes: bool,
    /// Let the inverse transform store intermediate wavelet levels in 16-bit
    /// floating-point (`f16`) where the adapter supports
    /// [`wgpu::Features::SHADER_F16`]. Ignored with `strict_webgpu`.
    #[doc(hidden)]
    pub shader_f16: bool,
    /// Use subgroup shuffles and subgroup scans in the texture inverse and
    /// atlas dequant when the adapter exposes [`wgpu::Features::SUBGROUP`].
    /// Set to `false` (or `EMBERWAVE_SUBGROUP_QUADS=0`) to force the portable
    /// non-subgroup texture path. Ignored with `strict_webgpu`.
    #[doc(hidden)]
    pub subgroup_quads: bool,
    /// Override selection of merged 64x32 `@workgroup_size(128)` fine-level
    /// texture inverse shaders (`EMBERWAVE_TEXTURE_WG128=0|1`). `None` enables
    /// them automatically on Imagination PowerVR adapters without subgroups.
    /// Ignored with `strict_webgpu`.
    #[doc(hidden)]
    pub texture_wg128: Option<bool>,
}

impl GpuOptions {
    /// The options without any influence of the environment.
    fn base() -> Self {
        Self {
            backends: wgpu::Backends::PRIMARY,
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            strict_webgpu: false,
            timestamps: false,
            plane_stores: true,
            shared_uploads: true,
            r16_planes: true,
            shader_f16: false,
            subgroup_quads: true,
            texture_wg128: None,
        }
    }

    /// The default options with the backends taken from [`BACKEND_ENV`] if it
    /// is set. A value that names no backend is an error.
    pub fn from_env() -> Result<Self, String> {
        let mut options = Self::base();
        if let Some(value) = std::env::var_os(BACKEND_ENV) {
            let value = value.to_string_lossy();
            options.backends = parse_backends(&value).ok_or_else(|| {
                format!(
                    "{BACKEND_ENV}={value} names no backend: use vulkan, metal, dx12, a comma separated list of them, or auto"
                )
            })?;
        }
        if let Some(value) = std::env::var_os("EMBERWAVE_SHADER_F16") {
            let value = value.to_string_lossy();
            options.shader_f16 = value != "0" && !value.eq_ignore_ascii_case("false");
        }
        if let Some(value) = std::env::var_os("EMBERWAVE_SUBGROUP_QUADS") {
            let value = value.to_string_lossy();
            options.subgroup_quads = value != "0" && !value.eq_ignore_ascii_case("false");
        }
        if let Some(value) = std::env::var_os("EMBERWAVE_TEXTURE_WG128") {
            let value = value.to_string_lossy();
            options.texture_wg128 = Some(value != "0" && !value.eq_ignore_ascii_case("false"));
        }
        Ok(options)
    }
}

impl Default for GpuOptions {
    /// All native backends, preferring the high-performance GPU. The
    /// environment has no say: [`GpuOptions::from_env`] gives it one.
    fn default() -> Self {
        Self::base()
    }
}

/// Parses a backend name (`vulkan`, `metal` or `dx12`), a comma separated list
/// of them, or `auto` (or `all`) for all primary backends. Anything else,
/// including `gl`, which is not supported, gives `None`.
pub fn parse_backends(text: &str) -> Option<wgpu::Backends> {
    let mut backends = wgpu::Backends::empty();
    for name in text.split(',') {
        backends |= match name.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "all" => wgpu::Backends::PRIMARY,
            "vulkan" | "vk" => wgpu::Backends::VULKAN,
            "metal" | "mtl" => wgpu::Backends::METAL,
            "dx12" | "d3d12" => wgpu::Backends::DX12,
            _ => return None,
        };
    }
    (!backends.is_empty()).then_some(backends)
}

/// The limits a context asks for: the portable default limits, except that
/// buffers and textures may be as large as the adapter allows, and that no
/// limit is beyond what the adapter has. Large frames need large buffers, and
/// the textures of pictures to encode are as large as the pictures, up to
/// 16384 where WebGPU guarantees 8192. Some adapters fall short of a default
/// that emberwave does not need: Metal gives the iOS Simulator and Apple GPUs
/// before the A11 15 inter-stage variables, one fewer than WebGPU's default,
/// and the compute shaders use none. A limit the shaders do need fails where
/// the pipelines are made, naming it. With `strict_webgpu`, the defaults
/// exactly.
fn required_limits(supported: &wgpu::Limits, strict_webgpu: bool) -> wgpu::Limits {
    if strict_webgpu {
        return wgpu::Limits::default();
    }
    let mut limits = wgpu::Limits::default().or_worse_values_from(supported);
    limits.max_storage_buffer_binding_size = supported.max_storage_buffer_binding_size;
    // No more than 4 GiB: wgpu-core's validation of indirect calls, on by
    // default, asserts that much, and some adapters offer more.
    limits.max_buffer_size = supported.max_buffer_size.min(u64::from(u32::MAX));
    limits.max_texture_dimension_2d = supported.max_texture_dimension_2d;
    limits
}

/// Held while [`GpuContext::new`] makes a context, so that two never overlap
/// (decision D31).
#[cfg(not(target_arch = "wasm32"))]
static CREATING: Mutex<()> = Mutex::new(());

/// The id of the next context made (see [`GpuContext::id`]).
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// An adapter, a device and its queue.
#[derive(Debug, Clone)]
pub struct GpuContext {
    /// Tells this context's device from those of other contexts.
    id: u64,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    timestamps: bool,
    /// Whether the decoders store planes into textures (decision D52).
    plane_stores: bool,
    /// Whether the decoders write frames, and the encoders planes, where
    /// their shaders read them (decisions D53, D54).
    shared_uploads: bool,
    /// Whether the decoders can store 16-bit normalised planes into `r16unorm`
    /// storage textures.
    r16_planes: bool,
    /// Whether the device enables `SHADER_F16` for `f16` intermediate iDWT
    /// storage.
    shader_f16: bool,
    /// Whether the device exposes [`wgpu::Features::SHADER_F16`] for native
    /// `vec2<f16>` workgroup storage in the texture inverse.
    native_f16: bool,
    /// Whether the fast inverse may shuffle inside groups of four lanes.
    /// True when the reported subgroup sizes are multiples of 4.
    subgroup_quads: bool,
    /// Whether the fine-level texture inverse uses merged 64x32
    /// `@workgroup_size(128)` shaders (auto-enabled on PowerVR without subgroups).
    texture_wg128: bool,
    /// Built on first use, shared by every clone of the context: the
    /// decoder's and the encoder's, so that neither compiles the other's.
    pipelines: Arc<Mutex<Option<Arc<Pipelines>>>>,
    idwt_planes: Arc<Mutex<Option<Option<Arc<Stage>>>>>,
    encoder_pipelines: Arc<Mutex<Option<Arc<EncoderPipelines>>>>,
    /// The encoders' pipelines for RGB pictures, built when one first takes
    /// one (decision D65).
    rgb_pipelines: RgbPipelines,
    /// The decoders' pipeline for the concealment of frames drawn in part,
    /// built when one first conceals one (decision D66).
    conceal_pipeline: ConcealPipeline,
    /// The decoders' inverse transform pipeline for `r16unorm` plane textures,
    /// built on first 16-bit plane decode.
    r16_plane_pipeline: R16PlanePipeline,
    /// Why the device was lost, once it has been; shared with the decoders
    /// and the encoders.
    lost: Arc<Mutex<Option<String>>>,
    uncaptured: Arc<UncapturedError>,
    /// On a queue of the caller's, the turns that its decoders and encoders
    /// take at making and submitting command buffers (decision D60). `None`
    /// on a queue of wgpu's, with room for 4096, where turns would only cost
    /// the threads that share a context their overlap.
    pub(crate) turns: Option<Arc<QueueTurns>>,
    /// Optional persistently-mapped cached-UMA buffer allocator for shared
    /// upload ring slots (for example Vulkan `HOST_CACHED` UMA memory).
    cached_uma: Option<Arc<dyn CachedUmaAllocator>>,
    /// Whether `FrameAssembler` writes payload words directly into a ready
    /// cached-UMA slot before GPU submission.
    direct_uma_assembly: bool,
    /// Optional disk-backed Vulkan/driver pipeline cache attached to this
    /// context and threaded into all pipeline creation calls.
    pipeline_cache: Option<wgpu::PipelineCache>,
}

impl GpuContext {
    /// Creates a context, blocking until the device is ready. Not in a
    /// browser, where nothing may block: use [`new_async`](Self::new_async).
    ///
    /// The contexts of a process are made here one at a time. On Linux,
    /// Vulkan loaders 1.3.284 to 1.4.344 can crash the process when one
    /// thread creates a device while another lists the adapters of a new
    /// instance (decision D31; loader 1.4.345 fixed it). That covers the
    /// contexts made here and nothing else: not those of
    /// [`new_async`](Self::new_async) or [`from_adapter`](Self::from_adapter),
    /// not other users of Vulkan in the process, and not, in debug builds,
    /// the naming of every object wgpu creates, which can crash in the same
    /// way while another thread makes a context.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(options: &GpuOptions) -> Result<Self, GpuError> {
        Self::new_matching(options, None)
    }

    /// Creates a context, selecting the first adapter whose name contains
    /// `adapter_filter` (case-insensitive) when provided.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_matching(
        options: &GpuOptions,
        adapter_filter: Option<&str>,
    ) -> Result<Self, GpuError> {
        let _creating = CREATING.lock().unwrap_or_else(PoisonError::into_inner);
        pollster::block_on(Self::new_matching_async(options, adapter_filter))
    }

    /// Creates a context.
    pub async fn new_async(options: &GpuOptions) -> Result<Self, GpuError> {
        Self::new_matching_async(options, None).await
    }

    async fn new_matching_async(
        options: &GpuOptions,
        adapter_filter: Option<&str>,
    ) -> Result<Self, GpuError> {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = options.backends;
        if options.strict_webgpu {
            descriptor.flags |= wgpu::InstanceFlags::STRICT_WEBGPU_COMPLIANCE;
        }
        let instance = wgpu::Instance::new(descriptor);

        let adapter = if let Some(filter) = adapter_filter {
            let needle = filter.to_ascii_lowercase();
            let adapters = instance.enumerate_adapters(options.backends).await;
            let names: Vec<String> = adapters
                .iter()
                .map(|a| format!("{} ({:?})", a.get_info().name, a.get_info().backend))
                .collect();
            adapters
                .into_iter()
                .find(|a| a.get_info().name.to_ascii_lowercase().contains(&needle))
                .ok_or_else(|| {
                    GpuError::Device(format!(
                        "no GPU adapter matching {filter:?}; available: {}",
                        if names.is_empty() {
                            "<none>".to_owned()
                        } else {
                            names.join(", ")
                        }
                    ))
                })?
        } else {
            instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: options.power_preference,
                    force_fallback_adapter: options.force_fallback_adapter,
                    compatible_surface: None,
                    ..Default::default()
                })
                .await?
        };
        Self::from_adapter(adapter, options).await
    }

    /// Creates a context on an adapter the caller has chosen, for example one
    /// that can draw to the caller's window or canvas. The options say which
    /// features to ask for; the backend and adapter options are not used.
    pub async fn from_adapter(
        adapter: wgpu::Adapter,
        options: &GpuOptions,
    ) -> Result<Self, GpuError> {
        let (device, queue) = adapter
            .request_device(&Self::device_descriptor(&adapter, options))
            .await?;
        let mut context = Self::from_device(adapter, device, queue);
        context.shader_f16 = options.shader_f16 && context.native_f16;
        if options.strict_webgpu {
            context.texture_wg128 = false;
        } else if let Some(enabled) = options.texture_wg128 {
            context.texture_wg128 = enabled && supports_texture_wg128(&context.device);
        }
        Ok(context)
    }

    /// What a context asks of `adapter` for `options`: the features and the
    /// limits that [`from_adapter`](Self::from_adapter) requests. For a device
    /// made another way, such as on objects of the caller's graphics API with
    /// `wgpu::Adapter::create_device_from_hal`, which
    /// [`from_device`](Self::from_device) then takes.
    pub fn device_descriptor(
        adapter: &wgpu::Adapter,
        options: &GpuOptions,
    ) -> wgpu::DeviceDescriptor<'static> {
        let timestamps = options.timestamps
            && !options.strict_webgpu
            && adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let plane_stores = options.plane_stores && !options.strict_webgpu && stores_planes(adapter);
        let shared_uploads =
            options.shared_uploads && !options.strict_webgpu && shares_memory(adapter);
        let r16_planes =
            options.r16_planes && !options.strict_webgpu && supports_r16_planes(adapter);
        let native_f16 =
            !options.strict_webgpu && adapter.features().contains(wgpu::Features::SHADER_F16);
        let subgroup_info = adapter.get_info();
        let subgroup_quads = options.subgroup_quads
            && !options.strict_webgpu
            && adapter.features().contains(wgpu::Features::SUBGROUP)
            && subgroup_quads_of(
                subgroup_info.subgroup_min_size,
                subgroup_info.subgroup_max_size,
            );
        let pipeline_cache =
            !options.strict_webgpu && adapter.features().contains(wgpu::Features::PIPELINE_CACHE);
        let mut required_features = wgpu::Features::empty();
        required_features.set(wgpu::Features::TIMESTAMP_QUERY, timestamps);
        required_features.set(
            wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
            plane_stores,
        );
        required_features.set(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS, shared_uploads);
        required_features.set(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM, r16_planes);
        required_features.set(wgpu::Features::SHADER_F16, native_f16);
        required_features.set(wgpu::Features::SUBGROUP, subgroup_quads);
        required_features.set(wgpu::Features::PIPELINE_CACHE, pipeline_cache);
        wgpu::DeviceDescriptor {
            label: Some("emberwave"),
            required_features,
            required_limits: required_limits(&adapter.limits(), options.strict_webgpu),
            ..Default::default()
        }
    }

    /// Makes the decoders and encoders of this context take `turns` at
    /// making and submitting command buffers, with each other and with those
    /// of every context given the same: for contexts made on one queue of the
    /// caller's, with `wgpu::Adapter::create_device_from_hal`, whose room for
    /// command buffers they share (#126, decision D60). The calls that make
    /// and submit their own command buffers take turns; those that record
    /// into the caller's encoder, such as `Decoder::record_rgb`, leave the
    /// submission and the turn to the caller, which takes it with
    /// [`QueueTurns::take`].
    ///
    /// wgpu writes through the queue in making a device, and holds the
    /// writes in a command buffer of the queue until the next submission:
    /// they are submitted here, and a decoder or an encoder made on the
    /// context submits its own once made. From the making of the device
    /// until this call, that command buffer is held outside any turn: make
    /// the devices of one queue one at a time, as
    /// `emberwave_context_create_metal` does.
    pub fn with_queue_turns(mut self, turns: Arc<QueueTurns>) -> Self {
        // The turn submits wgpu's writes as it ends.
        drop(take_turn(Some(&turns), &self.device, &self.queue));
        self.turns = Some(turns);
        self
    }

    /// The turns at the queue that [`with_queue_turns`](Self::with_queue_turns)
    /// gave the context, if any.
    pub fn queue_turns(&self) -> Option<&Arc<QueueTurns>> {
        self.turns.as_ref()
    }

    /// Attaches an optional cached-UMA buffer allocator for shared upload
    /// ring slots.
    #[doc(hidden)]
    pub fn with_cached_uma(mut self, allocator: Arc<dyn CachedUmaAllocator>) -> Self {
        self.cached_uma = Some(allocator);
        self
    }

    /// The cached-UMA allocator attached to this context, if any.
    #[doc(hidden)]
    pub fn cached_uma(&self) -> Option<&Arc<dyn CachedUmaAllocator>> {
        self.cached_uma.as_ref()
    }

    /// Controls whether decoders assemble payloads directly into a ready
    /// cached-UMA slot when `cached_uma` is attached.
    #[doc(hidden)]
    pub fn with_direct_uma_assembly(mut self, enabled: bool) -> Self {
        self.direct_uma_assembly = enabled;
        self
    }

    /// Whether direct cached-UMA payload assembly is enabled on this context.
    #[doc(hidden)]
    pub fn direct_uma_assembly(&self) -> bool {
        self.direct_uma_assembly && self.cached_uma.is_some()
    }

    /// Attaches a `wgpu::PipelineCache` for pipeline creation on this context.
    #[doc(hidden)]
    pub fn with_pipeline_cache(mut self, cache: wgpu::PipelineCache) -> Self {
        self.pipeline_cache = Some(cache);
        self
    }

    /// Returns the attached `wgpu::PipelineCache`, if any.
    #[doc(hidden)]
    pub fn pipeline_cache(&self) -> Option<&wgpu::PipelineCache> {
        self.pipeline_cache.as_ref()
    }

    /// Creates a context on a device of `adapter` made with
    /// [`device_descriptor`](Self::device_descriptor), and its queue. The
    /// context takes over the device's lost callback. Without the limits of
    /// the descriptor, making the pipelines fails, naming the limit.
    pub fn from_device(adapter: wgpu::Adapter, device: wgpu::Device, queue: wgpu::Queue) -> Self {
        let timestamps = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let plane_stores = device
            .features()
            .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
            && stores_planes(&adapter);
        let shared_uploads = device
            .features()
            .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
            && shares_memory(&adapter);
        let r16_planes = device
            .features()
            .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
            && supports_r16_planes(&adapter);
        let native_f16 = device.features().contains(wgpu::Features::SHADER_F16);
        let shader_f16 = false;
        let subgroup_info = adapter.get_info();
        let subgroup_quads = device.features().contains(wgpu::Features::SUBGROUP)
            && subgroup_quads_of(
                subgroup_info.subgroup_min_size,
                subgroup_info.subgroup_max_size,
            );
        let texture_wg128 = texture_wg128_default(&adapter, &device, subgroup_quads);

        // A lost device stays lost. Errors of a lost device do not reach the
        // error scopes, so the decoders check this record before and after
        // their work instead of returning whatever is in their buffers.
        let lost: Arc<Mutex<Option<String>>> = Arc::default();
        let record = Arc::clone(&lost);
        device.set_device_lost_callback(move |reason, message| {
            if let Ok(mut lost) = record.lock() {
                lost.get_or_insert_with(|| format!("{reason:?}: {message}"));
            }
        });

        let uncaptured: Arc<UncapturedError> = Arc::default();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let record_err = Arc::clone(&uncaptured);
            device.on_uncaptured_error(Arc::new(move |error| {
                record_err.record(|| error.to_string());
            }));
        }

        Self {
            adapter,
            device,
            queue,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            timestamps,
            plane_stores,
            shared_uploads,
            r16_planes,
            shader_f16,
            native_f16,
            subgroup_quads,
            texture_wg128,
            pipelines: Arc::default(),
            idwt_planes: Arc::default(),
            encoder_pipelines: Arc::default(),
            rgb_pipelines: RgbPipelines::default(),
            conceal_pipeline: ConcealPipeline::default(),
            r16_plane_pipeline: R16PlanePipeline::default(),
            lost,
            uncaptured,
            turns: None,
            cached_uma: None,
            direct_uma_assembly: true,
            pipeline_cache: None,
        }
    }

    /// Why the device was lost, if it was: a driver reset, a GPU that went
    /// away, or [`wgpu::Device::destroy`]. A lost device does not come back;
    /// create a new context.
    pub fn lost(&self) -> Option<String> {
        self.lost.lock().ok().and_then(|lost| lost.clone())
    }

    /// A number that no other context of the process has and that clones of
    /// this one share, which tells whether two objects are on the same
    /// device. Comparing `wgpu::Device`s cannot: every context makes its own
    /// `wgpu::Instance`, devices of different instances can compare equal,
    /// and an object of one instance used on another names whatever has its
    /// id there.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The error of a call that failed on this context's device: the loss of
    /// the device, if it was lost, and `error` otherwise.
    ///
    /// A device that the driver lost has called back already. A destroyed
    /// one calls back only when it is polled with no work left on it, so
    /// this polls once, without waiting, while no loss is recorded, and not
    /// once one is: wgpu panics when a poll finds the driver lost the device
    /// (decision D22).
    pub(crate) fn explain(&self, error: GpuError) -> GpuError {
        if matches!(error, GpuError::DeviceLost(_)) {
            return error;
        }
        notice_loss(&self.device, &self.lost);
        match self.lost() {
            Some(reason) => GpuError::DeviceLost(reason),
            None => error,
        }
    }

    /// The record of a lost device, shared with the decoders and the encoders
    /// of this context.
    pub(crate) fn lost_record(&self) -> Arc<Mutex<Option<String>>> {
        Arc::clone(&self.lost)
    }

    pub(crate) fn uncaptured_error(&self) -> Arc<UncapturedError> {
        Arc::clone(&self.uncaptured)
    }

    /// Name, backend and driver of the adapter in use.
    pub fn adapter_info(&self) -> wgpu::AdapterInfo {
        self.adapter.get_info()
    }

    /// The wgpu device.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The wgpu queue.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Whether the device can time the GPU stages (`timestamps` was asked for
    /// and the adapter supports it).
    pub fn supports_timestamps(&self) -> bool {
        self.timestamps
    }

    /// Whether the decoders store the planes straight into the textures of
    /// decodes into plane textures, those that allow it, rather than copy
    /// them in: on Metal, unless `GpuOptions::plane_stores` was off (decision
    /// D52). Should the device fail to build the shader that
    /// stores, the decoders copy all the same, which
    /// [`Decoder::stores_planes`](super::Decoder::stores_planes) tells.
    pub fn stores_planes(&self) -> bool {
        self.plane_stores
    }

    /// Whether the decoders write a frame's data, and the encoders a
    /// picture's planes, where their shaders read them, without copying from
    /// a staging buffer: on unified-memory integrated GPUs (Metal on Apple
    /// silicon and Vulkan integrated GPUs), unless `GpuOptions::shared_uploads`
    /// was off (decisions D53, D54).
    pub fn shares_uploads(&self) -> bool {
        self.shared_uploads
    }

    /// Whether decoders on this context can write decoded planes into textures
    /// of `format`.
    ///
    /// [`PLANE_FORMAT`] is always supported. [`PLANE_FORMAT_R16`] requires
    /// [`wgpu::Features::TEXTURE_FORMAT_16BIT_NORM`] and write-only storage
    /// texture support on the device.
    pub fn supports_plane_format(&self, format: wgpu::TextureFormat) -> bool {
        if format == PLANE_FORMAT {
            true
        } else if format == PLANE_FORMAT_R16 {
            self.r16_planes
        } else {
            false
        }
    }

    /// Whether the device supports `SHADER_F16` for `f16` intermediate iDWT
    /// storage.
    pub(crate) fn supports_f16(&self) -> bool {
        self.shader_f16
    }

    /// Whether the device exposes `SHADER_F16` for native `vec2<f16>`
    /// workgroup storage in the texture inverse.
    pub(crate) fn supports_native_f16(&self) -> bool {
        self.native_f16
    }

    /// The fast inverse may use subgroup shuffles. Each group of four lanes
    /// stays inside one subgroup, including wave 32 and wave 64.
    pub(crate) fn subgroup_quads(&self) -> bool {
        self.subgroup_quads
    }

    /// Whether fine-level texture inverse stages use merged 64x32
    /// `@workgroup_size(128)` shaders.
    pub(crate) fn texture_wg128(&self) -> bool {
        self.texture_wg128
    }

    /// The decoder's compute pipelines, compiled the first time they are
    /// asked for.
    pub(crate) fn pipelines(&self) -> Result<Arc<Pipelines>, GpuError> {
        cached(&self.pipelines, || {
            Pipelines::new(&self.device, self.shader_f16, self.pipeline_cache.as_ref())
        })
    }

    /// The fallback buffer-pyramid plane-store pipeline, built lazily only for
    /// decoders that run without the texture inverse.
    pub(crate) fn idwt_planes_pipeline(&self) -> Option<Arc<Stage>> {
        if !self.plane_stores {
            return None;
        }
        let mut slot = self
            .idwt_planes
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(cached) = slot.as_ref() {
            return cached.clone();
        }
        let built = idwt_planes_stage(&self.device, self.pipeline_cache.as_ref(), self.shader_f16)
            .map(Arc::new);
        *slot = Some(built.clone());
        built
    }

    /// The encoder's compute pipelines, compiled the first time they are
    /// asked for.
    pub(crate) fn encoder_pipelines(&self) -> Result<Arc<EncoderPipelines>, GpuError> {
        cached(&self.encoder_pipelines, || {
            EncoderPipelines::new(&self.device, self.pipeline_cache.as_ref())
        })
    }

    /// Where the encoders find the pipelines for RGB pictures, which the
    /// first that needs them builds.
    pub(crate) fn rgb_pipelines(&self) -> RgbPipelines {
        self.rgb_pipelines.clone()
    }

    /// Where the decoders find the pipeline that conceals what frames drawn
    /// in part lack, which the first that needs it builds.
    pub(crate) fn conceal_pipeline(&self) -> ConcealPipeline {
        self.conceal_pipeline.clone()
    }

    /// Where the decoders find the inverse transform pipeline for `r16unorm`
    /// plane textures, which the first 16-bit plane decode builds.
    pub(crate) fn r16_plane_pipeline(&self) -> R16PlanePipeline {
        self.r16_plane_pipeline.clone()
    }
}

/// A context's inverse transform pipeline for 16-bit normalised plane textures
/// (`r16unorm`), shared by its decoders and built on first use.
#[derive(Debug, Clone, Default)]
pub(crate) struct R16PlanePipeline {
    buffer: Arc<Mutex<Option<Arc<Stage>>>>,
    quad_dequant: Arc<Mutex<Option<Arc<QuadStages>>>>,
    quad_dequant_buffer: Arc<Mutex<Option<Arc<QuadStages>>>>,
    r8_texture: Arc<Mutex<Option<Arc<TextureStages>>>>,
    texture: Arc<Mutex<Option<Arc<TextureStages>>>>,
    packed_texture: Arc<Mutex<Option<Arc<PackedTextureStages>>>>,
    texture_coarse: Arc<Mutex<Option<Arc<CoarseTextureStages>>>>,
}

impl R16PlanePipeline {
    /// The buffer-schedule pipeline, compiled on `device` if it is not yet.
    pub(crate) fn get_buffer(
        &self,
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
        shader_f16: bool,
    ) -> Result<Arc<Stage>, GpuError> {
        cached(&self.buffer, || {
            idwt_planes_r16_stage(device, cache, shader_f16)
        })
    }

    /// The quad-atlas dequantisation pipelines (`clear_blocks` and `main`).
    pub(crate) fn get_quad_dequant(
        &self,
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
        subgroup_quads: bool,
    ) -> Result<Arc<QuadStages>, GpuError> {
        cached(&self.quad_dequant, || {
            dequant_quads_tex_stages(device, cache, subgroup_quads)
        })
    }

    /// The buffer-quad dequantisation pipelines (`clear_blocks` and `main`).
    pub(crate) fn get_quad_dequant_buffer(
        &self,
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Arc<QuadStages>, GpuError> {
        cached(&self.quad_dequant_buffer, || {
            dequant_quads_stages(device, cache)
        })
    }
    /// The texture-schedule pipelines storing 8-bit samples directly into
    /// `r8unorm` plane textures.
    pub(crate) fn get_r8_texture(
        &self,
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
        shader_f16: bool,
        subgroup_quads: bool,
        texture_wg128: bool,
    ) -> Result<Arc<TextureStages>, GpuError> {
        cached(&self.r8_texture, || {
            idwt_texture_stages(
                device,
                cache,
                PLANE_FORMAT,
                shader_f16,
                subgroup_quads,
                texture_wg128,
            )
        })
    }

    /// The texture-schedule pipelines storing 16-bit samples directly into
    /// `r16unorm` plane textures.
    pub(crate) fn get_texture(
        &self,
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
        shader_f16: bool,
        subgroup_quads: bool,
        texture_wg128: bool,
    ) -> Result<Arc<TextureStages>, GpuError> {
        cached(&self.texture, || {
            idwt_texture_stages(
                device,
                cache,
                PLANE_FORMAT_R16,
                shader_f16,
                subgroup_quads,
                texture_wg128,
            )
        })
    }

    /// The texture-schedule pipelines packing 8-bit samples into `packed`.
    pub(crate) fn get_packed_texture(
        &self,
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
        shader_f16: bool,
        subgroup_quads: bool,
        texture_wg128: bool,
    ) -> Result<Arc<PackedTextureStages>, GpuError> {
        cached(&self.packed_texture, || {
            idwt_packed_texture_stages(device, cache, shader_f16, subgroup_quads, texture_wg128)
        })
    }

    pub(crate) fn get_texture_coarse(
        &self,
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
        shader_f16: bool,
        subgroup_quads: bool,
        texture_wg128: bool,
    ) -> Result<Arc<CoarseTextureStages>, GpuError> {
        cached(&self.texture_coarse, || {
            idwt_texture_coarse_stages(device, cache, shader_f16, subgroup_quads, texture_wg128)
        })
    }
}

/// PCI/Khronos vendor ID for Imagination Technologies (PowerVR).
const VENDOR_IMAGINATION: u32 = 0x1010;
const TEXTURE_WG128_MIN_SHARED_BYTES: u32 = 6_144;
const TEXTURE_WG128_MIN_INVOCATIONS: u32 = 128;

fn supports_texture_wg128(device: &wgpu::Device) -> bool {
    let limits = device.limits();
    limits.max_compute_workgroup_storage_size >= TEXTURE_WG128_MIN_SHARED_BYTES
        && limits.max_compute_invocations_per_workgroup >= TEXTURE_WG128_MIN_INVOCATIONS
        && limits.max_compute_workgroup_size_x >= TEXTURE_WG128_MIN_INVOCATIONS
}

fn texture_wg128_default(
    adapter: &wgpu::Adapter,
    device: &wgpu::Device,
    subgroup_quads: bool,
) -> bool {
    adapter.get_info().vendor == VENDOR_IMAGINATION
        && !subgroup_quads
        && supports_texture_wg128(device)
}

/// Groups of four lanes stay in one subgroup when the reported sizes are
/// multiples of four. Wave 32 and wave 64 both qualify.
pub(crate) fn subgroup_quads_of(min_size: u32, max_size: u32) -> bool {
    min_size >= 4
        && max_size >= min_size
        && min_size.is_multiple_of(4)
        && max_size.is_multiple_of(4)
}

/// A context's pipeline for the concealment of frames drawn in part,
/// shared by its decoders and built when the first of them conceals one
/// (decision D66).
#[derive(Debug, Clone, Default)]
pub(crate) struct ConcealPipeline {
    pyramid: Arc<Mutex<Option<Arc<Stage>>>>,
    quads: Arc<Mutex<Option<Arc<Stage>>>>,
    quads_tex: Arc<Mutex<Option<Arc<Stage>>>>,
}

impl ConcealPipeline {
    /// The pipeline, compiled on `device`, the context's, if it is not yet.
    pub(crate) fn get(
        &self,
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Arc<Stage>, GpuError> {
        cached(&self.pyramid, || conceal_stage(device, cache))
    }

    /// The fast-path concealment pipeline, compiled lazily on first use.
    pub(crate) fn get_quads(
        &self,
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
        atlas: bool,
    ) -> Result<Arc<Stage>, GpuError> {
        let slot = if atlas { &self.quads_tex } else { &self.quads };
        cached(slot, || conceal_quads_stage(device, cache, atlas))
    }

    #[cfg(test)]
    pub(crate) fn is_compiled(&self) -> bool {
        self.pyramid
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
    }
}

/// A context's pipelines for RGB pictures, shared by its encoders and built
/// when the first of them takes such a picture (decision D65).
#[derive(Debug, Clone, Default)]
pub(crate) struct RgbPipelines(Arc<Mutex<Option<Arc<RgbStages>>>>);

impl RgbPipelines {
    /// The pipelines, compiled on `device`, the context's, if they are not
    /// yet.
    pub(crate) fn get(
        &self,
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Arc<RgbStages>, GpuError> {
        cached(&self.0, || RgbStages::new(device, cache))
    }
}

/// Whether the decoders can store the planes into textures on `adapter`, once
/// its device has the adapter's own format features: on Metal and Vulkan
/// adapters whose GPUs write 8-bit storage textures efficiently (decision D52).
/// DX12/WARP and Imagination PowerVR (where 16 scalar 1-byte `textureStore`s
/// per thread are ~25% slower than 4 coalesced `u32` buffer writes plus
/// `vkCmdCopyBufferToImage`) keep copies.
fn stores_planes(adapter: &wgpu::Adapter) -> bool {
    let info = adapter.get_info();
    let format = adapter.get_texture_format_features(PLANE_FORMAT);
    matches!(info.backend, wgpu::Backend::Metal | wgpu::Backend::Vulkan)
        && info.vendor != VENDOR_IMAGINATION
        && adapter
            .features()
            .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
        && format
            .allowed_usages
            .contains(wgpu::TextureUsages::STORAGE_BINDING)
        && format
            .flags
            .contains(wgpu::TextureFormatFeatureFlags::STORAGE_WRITE_ONLY)
}

/// Whether `adapter` supports 16-bit normalised plane textures (`r16unorm`)
/// written from a compute shader and sampled or copied afterwards.
fn supports_r16_planes(adapter: &wgpu::Adapter) -> bool {
    let format = adapter.get_texture_format_features(PLANE_FORMAT_R16);
    adapter
        .features()
        .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        && format.allowed_usages.contains(
            wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        )
        && format
            .flags
            .contains(wgpu::TextureFormatFeatureFlags::STORAGE_WRITE_ONLY)
}

/// Whether the decoders can write a frame where their shaders read it on
/// `adapter`, once its device has mappable storage buffers: on Metal or Vulkan
/// with an integrated GPU that shares memory with the CPU (decision D53).
/// Discrete GPUs keep staging copies so shaders never read across a bus.
fn shares_memory(adapter: &wgpu::Adapter) -> bool {
    let info = adapter.get_info();
    matches!(info.backend, wgpu::Backend::Metal | wgpu::Backend::Vulkan)
        && info.device_type == wgpu::DeviceType::IntegratedGpu
        && adapter
            .features()
            .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
}

/// Records uncaptured device errors when hot paths omit per-frame error scopes.
#[derive(Debug, Default)]
pub(crate) struct UncapturedError {
    has_error: AtomicBool,
    message: Mutex<Option<String>>,
}

impl UncapturedError {
    #[cfg(not(target_arch = "wasm32"))]
    fn record(&self, message: impl FnOnce() -> String) {
        if let Ok(mut slot) = self.message.lock() {
            slot.get_or_insert_with(message);
            self.has_error.store(true, Ordering::Release);
        } else {
            self.has_error.store(true, Ordering::Release);
        }
    }

    pub(crate) fn has_error(&self) -> bool {
        self.has_error.load(Ordering::Acquire)
    }

    pub(crate) fn take(&self) -> Option<String> {
        if !self.has_error.load(Ordering::Acquire) {
            return None;
        }
        let Ok(mut slot) = self.message.lock() else {
            self.has_error.store(false, Ordering::Release);
            return Some("wgpu device error".to_owned());
        };
        let message = slot.take();
        self.has_error.store(false, Ordering::Release);
        message
    }
}

/// After a call failed on `device`: polls it once, without waiting, while
/// `lost` records no loss, so that wgpu reports a destroyed device, which it
/// does only when the device is polled with no work left on it. Not once a
/// loss is recorded: a device that the driver lost has called back already,
/// and wgpu panics when a poll finds it (decision D22).
pub(crate) fn notice_loss(device: &wgpu::Device, lost: &Mutex<Option<String>>) {
    let recorded = lost.lock().map_or(true, |lost| lost.is_some());
    if !recorded {
        let _ = device.poll(wgpu::PollType::Poll);
    }
}

/// The turns that the decoders and encoders of the contexts made on one
/// queue of the caller's take at making and submitting command buffers
/// (decision D60). A Metal queue has room for a fixed number of command
/// buffers in flight, and a call makes all of its own before it commits
/// them: calls that each held some while they waited for more could wait
/// for good (#126). Give the contexts of one queue the same turns, with
/// [`GpuContext::with_queue_turns`].
///
/// On a queue that the caller submits to as well, Vulkan requires the uses
/// of the queue to be externally synchronised: the turns then also hold the
/// caller's lock of the queue around each submission (decision D61).
#[derive(Default)]
pub struct QueueTurns {
    turn: Mutex<()>,
    caller: Option<Box<dyn CallerQueueLock>>,
}

/// The caller's lock of a queue it shares with emberwave (decision D61).
/// emberwave holds it around each of its submissions, and while it lets go
/// of the queue, where wgpu waits for the queue to be idle. Not while
/// emberwave holds the caller's lock already: it is not taken twice.
pub trait CallerQueueLock: Send + Sync {
    /// Waits until the queue is free, and takes it.
    fn lock(&self);
    /// Frees the queue.
    fn unlock(&self);
}

impl std::fmt::Debug for QueueTurns {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueueTurns")
            .field("caller_lock", &self.caller.is_some())
            .finish_non_exhaustive()
    }
}

/// The caller's lock of a queue, held until dropped, also on a panic.
struct CallerHold<'a>(&'a dyn CallerQueueLock);

impl<'a> CallerHold<'a> {
    fn take(lock: &'a dyn CallerQueueLock) -> Self {
        lock.lock();
        Self(lock)
    }
}

impl Drop for CallerHold<'_> {
    fn drop(&mut self) {
        self.0.unlock();
    }
}

impl QueueTurns {
    /// Turns for the contexts of one queue.
    pub fn new() -> Self {
        Self::default()
    }

    /// Turns for the contexts of one queue that the caller uses too, under
    /// `lock` (decision D61).
    pub fn with_caller_lock(lock: Box<dyn CallerQueueLock>) -> Self {
        Self {
            turn: Mutex::default(),
            caller: Some(lock),
        }
    }

    /// Runs `body` holding the caller's lock of the queue, if there is one:
    /// for whatever uses the queue outside a submission, such as letting go
    /// of the last of wgpu's handles to it, which waits for it to be idle.
    pub fn caller_locked<T>(&self, body: impl FnOnce() -> T) -> T {
        let _held = self.caller.as_deref().map(CallerHold::take);
        body()
    }

    /// Takes a turn, waiting for it: for work of the caller's own that it
    /// records and submits to the queue alongside emberwave's, such as what
    /// [`Decoder::record_rgb`](super::Decoder::record_rgb) records into the
    /// caller's encoder. Hold it from the first command buffer to the
    /// submission, and not while waiting for the GPU.
    pub fn take(&self) -> QueueTurn<'_> {
        QueueTurn {
            _held: self.turn.lock().unwrap_or_else(PoisonError::into_inner),
        }
    }
}

/// A turn at a queue (decision D60), held until it is dropped.
#[derive(Debug)]
pub struct QueueTurn<'a> {
    _held: MutexGuard<'a, ()>,
}

/// A turn of a context on a queue of the caller's (decision D60), during
/// which a call makes and submits command buffers. wgpu holds what the call
/// writes through the queue in a command buffer of the queue until a
/// submission: if the turn ends before the call submitted, as when the call
/// failed, the turn submits those writes, so that the context holds no
/// command buffer between calls.
pub(crate) struct Turn<'a> {
    turns: Option<&'a QueueTurns>,
    unsubmitted: Option<(wgpu::Device, wgpu::Queue)>,
    _held: Option<QueueTurn<'a>>,
}

impl Turn<'_> {
    /// The call submitted its work, and the writes with it.
    pub(crate) fn submitted(&mut self) {
        self.unsubmitted = None;
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        // Still during the turn: the fields drop after this.
        if let Some((device, queue)) = self.unsubmitted.take() {
            // On a device lost meanwhile, the next call fails instead.
            let _ = with_error_scope(&device, || submit(&queue, self.turns, []));
        }
    }
}

/// Takes a turn of `turns`, those of a context on a queue of the caller's,
/// for a call on `device` and `queue`; no turn if there are no turns
/// (decision D60).
pub(crate) fn take_turn<'a>(
    turns: Option<&'a QueueTurns>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Turn<'a> {
    Turn {
        turns,
        unsubmitted: turns.map(|_| (device.clone(), queue.clone())),
        _held: turns.map(QueueTurns::take),
    }
}

/// Submits `buffers` to `queue`, under the caller's lock of the queue if
/// `turns` has one (decision D61). Called during a turn. wgpu-core submits
/// on its own in two places, outside this: `Queue::on_submitted_work_done`,
/// and `Buffer::map_async` of a buffer that a write through the queue is
/// pending for. emberwave reaches neither; a change that does needs the
/// caller's lock there too.
pub(crate) fn submit(
    queue: &wgpu::Queue,
    turns: Option<&QueueTurns>,
    buffers: impl IntoIterator<Item = wgpu::CommandBuffer>,
) -> wgpu::SubmissionIndex {
    match turns {
        Some(turns) => turns.caller_locked(|| queue.submit(buffers)),
        None => queue.submit(buffers),
    }
}

/// What a caller's graphics API adds to the submission of a decode that
/// does not wait, or of an encode from textures, such as Vulkan semaphores
/// to wait on and to signal (decisions D61, D62), or Direct3D 12 fences and
/// the transitions of shared textures (decision D63). They run during the
/// call's turn at the queue, if the context has turns (decision D60).
pub trait SubmissionHooks {
    /// Records what the call's commands begin with into a separate command
    /// buffer submitted immediately before the main encoder (without putting
    /// the main encoder into raw HAL mode). Nothing (`None`) by default.
    fn begin_record(&mut self, device: &wgpu::Device) -> Option<wgpu::CommandBuffer> {
        let _ = device;
        None
    }
    /// Records what the call's commands end with, in the same command
    /// buffer, such as transitions of textures the caller shares with
    /// another device. Nothing by default.
    fn record(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let _ = encoder;
    }
    /// Records raw HAL commands into a separate command buffer submitted
    /// immediately after the main encoder (without mixing raw HAL calls into
    /// the main encoder). Nothing (`None`) by default.
    fn end_record(&mut self, device: &wgpu::Device) -> Option<wgpu::CommandBuffer> {
        let _ = device;
        None
    }
    /// Runs just before the call's submission.
    fn before_submit(&mut self, queue: &wgpu::Queue);
    /// Runs immediately after `queue.submit()` returns its submission index,
    /// while the turn lasts. Nothing by default.
    fn on_submitted(&mut self, submission: wgpu::SubmissionIndex) {
        let _ = submission;
    }
    /// Runs after the submission, or after a failure before or in it
    /// (`submitted` false), also on a panic, while the turn lasts: to take
    /// back what `before_submit` added, if the submission did not take it.
    /// `submitted` says only that no error was caught: a lost device can
    /// have taken nothing.
    fn after_submit(&mut self, queue: &wgpu::Queue, submitted: bool);
}

/// Runs [`SubmissionHooks::after_submit`] as it is dropped. Declared after
/// the call's [`Turn`], so that it ends first, also on a panic: no other
/// submission, the turn's of wgpu's writes included, takes what the hooks
/// added and the call did not submit.
pub(crate) struct AfterSubmit<'h> {
    pub(crate) hooks: Option<&'h mut dyn SubmissionHooks>,
    pub(crate) queue: wgpu::Queue,
    pub(crate) submitted: bool,
}

impl Drop for AfterSubmit<'_> {
    fn drop(&mut self) {
        if let Some(hooks) = self.hooks.take() {
            hooks.after_submit(&self.queue, self.submitted);
        }
    }
}

/// The value in `cache`, which `build` makes if there is none yet.
fn cached<T>(
    cache: &Mutex<Option<Arc<T>>>,
    build: impl FnOnce() -> Result<T, GpuError>,
) -> Result<Arc<T>, GpuError> {
    let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(value) = cache.as_ref() {
        return Ok(Arc::clone(value));
    }
    let value = Arc::new(build()?);
    *cache = Some(Arc::clone(&value));
    Ok(value)
}

/// The context the unit tests share, or `None` if there is no GPU and none is
/// required: as for the integration tests, `EMBERWAVE_REQUIRE_GPU` turns a
/// missing adapter into a failure.
#[cfg(test)]
pub(crate) fn test_context() -> Option<&'static GpuContext> {
    static CONTEXT: std::sync::OnceLock<Option<GpuContext>> = std::sync::OnceLock::new();
    CONTEXT
        .get_or_init(
            || match GpuContext::new(&GpuOptions::from_env().unwrap_or_default()) {
                Ok(context) => Some(context),
                Err(error) => {
                    let required =
                        std::env::var_os("EMBERWAVE_REQUIRE_GPU").is_some_and(|v| !v.is_empty());
                    assert!(
                        !required,
                        "a GPU is required but none is available: {error}"
                    );
                    eprintln!("no GPU available, skipping: {error}");
                    None
                }
            },
        )
        .as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_names() {
        assert_eq!(parse_backends("vulkan"), Some(wgpu::Backends::VULKAN));
        assert_eq!(parse_backends("Metal"), Some(wgpu::Backends::METAL));
        assert_eq!(parse_backends(" dx12 "), Some(wgpu::Backends::DX12));
        assert_eq!(
            parse_backends("vulkan, metal"),
            Some(wgpu::Backends::VULKAN | wgpu::Backends::METAL)
        );
        assert_eq!(parse_backends("auto"), Some(wgpu::Backends::PRIMARY));
        assert_eq!(parse_backends("opengl"), None);
        assert_eq!(parse_backends("gl"), None);
        assert_eq!(parse_backends("vulkan,nonsense"), None);
    }

    #[test]
    fn subgroup_quads_accept_wave32_and_wave64() {
        assert!(subgroup_quads_of(32, 32));
        assert!(subgroup_quads_of(32, 64));
        assert!(subgroup_quads_of(64, 64));
        assert!(!subgroup_quads_of(32, 33));
        assert!(!subgroup_quads_of(2, 2));
        assert!(!subgroup_quads_of(64, 32));
    }

    #[test]
    fn a_context_asks_for_no_limit_beyond_the_adapter() {
        // Metal's limits for the iOS Simulator and Apple GPUs before the A11.
        let supported = wgpu::Limits {
            max_inter_stage_shader_variables: 15,
            ..wgpu::Limits::default()
        };
        let limits = required_limits(&supported, false);
        assert_eq!(limits.max_inter_stage_shader_variables, 15);
        assert!(limits.check_limits(&supported));

        // An alignment the adapter needs coarser than the default, a minimum
        // rather than a maximum, is kept at the adapter's.
        let supported = wgpu::Limits {
            min_storage_buffer_offset_alignment: 1024,
            ..wgpu::Limits::default()
        };
        let limits = required_limits(&supported, false);
        assert_eq!(limits.min_storage_buffer_offset_alignment, 1024);
        assert!(limits.check_limits(&supported));
    }

    #[test]
    fn a_context_asks_for_the_largest_buffers_and_textures_and_otherwise_the_defaults() {
        let supported = wgpu::Limits {
            max_storage_buffer_binding_size: 1 << 31,
            max_buffer_size: 1 << 34,
            max_texture_dimension_2d: 16384,
            max_inter_stage_shader_variables: 31,
            max_compute_workgroup_storage_size: 32768,
            ..wgpu::Limits::default()
        };
        let limits = required_limits(&supported, false);
        assert_eq!(limits.max_storage_buffer_binding_size, 1 << 31);
        // At most 4 GiB, which wgpu-core's validation of indirect calls
        // asserts; less where the adapter has less.
        assert_eq!(limits.max_buffer_size, u64::from(u32::MAX));
        let smaller = wgpu::Limits {
            max_buffer_size: 1 << 30,
            ..supported.clone()
        };
        assert_eq!(required_limits(&smaller, false).max_buffer_size, 1 << 30);
        assert_eq!(limits.max_texture_dimension_2d, 16384);
        // Better than the default elsewhere, the adapter's values are not
        // asked for: a device with the defaults behaves alike everywhere.
        assert_eq!(limits.max_inter_stage_shader_variables, 16);
        assert_eq!(limits.max_compute_workgroup_storage_size, 16384);

        // Strict WebGPU: the defaults, however much the adapter has.
        assert_eq!(required_limits(&supported, true), wgpu::Limits::default());
    }
}
