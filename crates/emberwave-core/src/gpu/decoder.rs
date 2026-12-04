//! The wgpu decoder: uploads a frame's blocks and runs the GPU stages.
//!
//! The split follows upstream. The CPU assembles packets
//! ([`FrameAssembler`]); the GPU decodes coefficients and dequantises them
//! (`dequant.wgsl`) and runs the inverse transform level by level
//! (`idwt.wgsl`), whose last level writes the 8-bit planes. On request a last
//! stage converts YCbCr to RGB (`yuv2rgb.wgsl`).

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::bitstream::consts::DECOMPOSITION_LEVELS;
#[cfg(target_endian = "little")]
use crate::bitstream::packet::DirectPayloadTarget;
use crate::bitstream::packet::{
    DEFAULT_MINIMUM_PACKET_RATIO, DEFAULT_PRISTINE_BANDS, PAYLOAD_PADDING_WORDS,
};
use crate::bitstream::{
    Band, ChromaSubsampling, Component, FrameAssembler, FrameLayout, SequenceHeader,
};
use crate::color::ColorParams;

use super::context::{
    AfterSubmit, ConcealPipeline, GpuContext, QueueTurns, R16PlanePipeline, SubmissionHooks,
    UncapturedError, notice_loss, submit, take_turn,
};
use super::cull::{self, PyramidCull, TileRegion};
use super::error::GpuError;
use super::layout::{
    BandAtlas, BufferLayout, CODED_FP16_LEVELS, ConcealParams, DequantParams, QuadDequantParams,
    TEXTURE_FP16_LEVELS, TexLevelParams, TransformLevel, YuvParams, band_atlas, grid_for,
};
use super::pipelines::{
    CoarseTextureStages, DrawPipeline, PackedTextureStages, Pipelines, QuadStages, ScopedError,
    Stage, with_error_scope, with_error_scope_kind,
};
use super::resources::{
    ConcealTarget, DecoderUploads, DequantTarget, FrameUpload, PreparedUpload, QuadBind,
    QuadConcealTarget, StageQueries, buffer, check_size, entry, read_back, read_back_with, texture,
    uniform_buffer,
};

/// The payload buffer never shrinks below this many words.
const MIN_PAYLOAD_WORDS: usize = 16 * 1024;

/// One decoded colour plane, 8 bits per sample, rows tightly packed.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct FramePlane {
    /// Width in samples.
    pub width: u32,
    /// Height in samples.
    pub height: u32,
    /// Row-major samples, `width * height` bytes.
    pub data: Vec<u8>,
}

/// A decoded frame: the Y, Cb and Cr planes at 8 bits per sample.
///
/// Values are in the range of the stream: this is what the reference decoder
/// writes to 8-bit UNORM storage, with no colour conversion applied.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Frame {
    /// Chroma subsampling; chroma planes are half size in 4:2:0.
    pub chroma: ChromaSubsampling,
    /// The planes in bitstream order (Y, Cb, Cr).
    pub planes: [FramePlane; 3],
}

/// A decoded frame converted to RGB.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RgbFrame {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Row-major red, green and blue bytes: `3 * width * height` of them.
    pub data: Vec<u8>,
}

/// How frame data is uploaded in [`Decoder::time_frame_with`] and
/// [`Decoder::time_plane_textures`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum TimedUpload {
    /// Persistent mapped upload buffer (or shared-memory in-place write on
    /// Apple silicon).
    #[default]
    Mapped,
    /// `Queue::write_buffer`, matching the non-blocking FFI `submit_*` paths.
    QueueWrite,
}

/// Options for [`Decoder::time_frame_with`] and [`Decoder::time_plane_textures`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct TimingOptions {
    /// Time each of the five inverse transform levels in its own compute pass.
    pub per_level_idwt: bool,
    /// How the frame's block table and payload are uploaded.
    pub upload: TimedUpload,
}

/// What [`Decoder::time_frame`] decodes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TimedOutput {
    /// 8-bit Y, Cb and Cr planes in GPU memory.
    Yuv,
    /// RGB in GPU memory: the stages above plus the colour conversion.
    Rgb(ColorParams),
}

/// GPU time of each stage, measured with timestamp queries.
///
/// Only available on devices that support them. By default the five inverse
/// transform levels run in one pass; setting `per_level_idwt` in
/// [`TimingOptions`] splits them into five passes so each level is timed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct StageTimings {
    /// Coefficient decoding and dequantisation.
    pub dequant: Duration,
    /// The inverse transform, all levels, including the conversion of the
    /// planes to 8 bits (or 16-bit normalised planes) at the last one.
    pub idwt: Duration,
    /// Per-level inverse transform times from coarsest (level 4) to finest
    /// (level 0), when `per_level_idwt` was requested.
    pub idwt_levels: Option<[Duration; DECOMPOSITION_LEVELS]>,
    /// Colour conversion, if it was part of the decode.
    pub yuv2rgb: Option<Duration>,
}

impl StageTimings {
    /// The sum of the stages.
    pub fn total(&self) -> Duration {
        self.dequant + self.idwt + self.yuv2rgb.unwrap_or_default()
    }
}

/// Where the time of one decode went.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct Timings {
    /// CPU time to assemble the packets and prepare the GPU submission.
    pub prepare: Duration,
    /// CPU time spent assembling the frame's packets (`FrameAssembler`).
    pub assemble: Duration,
    /// CPU time spent writing the block table and payload into upload/staging memory.
    pub upload: Duration,
    /// CPU time spent waiting to acquire `QueueTurns`.
    pub queue_turn: Duration,
    /// CPU time spent preparing output bind groups, encoding commands, and submitting.
    pub submit: Duration,
    /// Wall-clock time from encoding the GPU work until it was done. When the
    /// picture is read back this includes that.
    pub gpu_wall: Duration,
    /// GPU time per stage, if the device can measure it.
    pub stages: Option<StageTimings>,
}

/// Where a decode puts the picture beyond the decoder's own buffers: back to
/// the CPU, or drawn into a texture, or its planes into three.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Read<'a> {
    Nothing,
    Yuv,
    Rgb,
    Texture(&'a wgpu::TextureView),
    Planes([&'a wgpu::TextureView; 3]),
}

/// Buffers of the colour conversion, created when it is first used.
struct ColorResources {
    rgba: wgpu::Buffer,
    /// Made by the first decode that reads RGB back: a player never does.
    readback: Option<wgpu::Buffer>,
    params: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    grid: (u32, u32),
}

/// Maximum number of timed stages: dequantisation, up to five inverse transform
/// passes (one per level), and the colour conversion.
const TIMED_STAGES: u32 = 2 + DECOMPOSITION_LEVELS as u32;

/// Quad bindings for an upload slot. `None` on the portable path.
fn quad_bind<'a>(
    stages: Option<&'a QuadStages>,
    fast: Option<&'a FastTiles>,
) -> Option<QuadBind<'a>> {
    stages.zip(fast).map(|(stages, fast)| QuadBind {
        stage: &stages.main,
        params: &fast.dequant_params,
        dirty_ballots: &fast.quad_dirty_ballots,
        quads_f16: &fast.quads_f16,
        quads_f32: &fast.quads_f32,
        coded: fast
            .texture
            .as_ref()
            .map(|images| (&images.coded_f16_view, &images.coded_f32_view)),
    })
}

/// Quad buffers created with a fast decoder, before the upload slots bind them.
struct QuadResources {
    quads_f16: wgpu::Buffer,
    quads_f32: wgpu::Buffer,
    dirty_ballots: wgpu::Buffer,
    dequant_params: wgpu::Buffer,
    quad_params: Vec<wgpu::Buffer>,
}

/// Split-precision coefficient atlases and lowpass images for the texture
/// inverse: levels >= 3 stay in rgba32float, level 2 lifts in f32 and stores
/// rgba16float into `lowpass_f16_l2`, and levels < 2 use rgba16float.
struct BandImages {
    coded_f16_view: wgpu::TextureView,
    coded_f32_view: wgpu::TextureView,
    lowpass_f16_view: wgpu::TextureView,
    lowpass_f16_l2_view: wgpu::TextureView,
    lowpass_f32_view: [wgpu::TextureView; 2],
    dummy_sampled: wgpu::TextureView,
    /// One uniform per level, coarse to fine, the same order as `idwt_stages`.
    tex_params: Vec<wgpu::Buffer>,
    _coded_f16: wgpu::Texture,
    _coded_f32: wgpu::Texture,
    _lowpass_f16: wgpu::Texture,
    _lowpass_f16_l2: wgpu::Texture,
    _lowpass_f32: [wgpu::Texture; 2],
    _dummy_sampled: wgpu::Texture,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TileUploadSource {
    None,
    Full,
    Scratch(usize),
    Direct(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameTileMode {
    None,
    Empty,
    Full,
    Sparse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TileBindingKey {
    SharedTileIds,
    UmaSlot { slot_index: usize, generation: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum FastTargetKind {
    #[default]
    None,
    Packed,
    PlaneR8,
    R16Planes,
}

const MAX_CACHED_PLANES: usize = 48;

/// Buffers for the r16 inverse transform that dispatches one workgroup per
/// changed tile. Even levels below the coarsest are 2×2 quads; the pyramid
/// stays scalar for the portable path and for the coarsest level.
struct FastTiles {
    quads_f16: wgpu::Buffer,
    quads_f32: wgpu::Buffer,
    /// One uniform per level, coarse to fine, the same order as `idwt_stages`.
    quad_params: Vec<wgpu::Buffer>,
    dequant_params: wgpu::Buffer,
    tile_ids: wgpu::Buffer,
    regions: Vec<TileRegion>,
    l0_masked_region: TileRegion,
    l1_masked_region: TileRegion,
    base_words_len: usize,
    tile_capacity_words: usize,
    full_counts: [u32; DECOMPOSITION_LEVELS],
    counts: [u32; DECOMPOSITION_LEVELS],
    full_l0_interior_count: u32,
    full_l0_border_count: u32,
    l0_full_count: u32,
    l0_masked_count: u32,
    l0_ll_count: u32,
    l0_lh_count: u32,
    l1_full_count: u32,
    l1_masked_count: u32,
    l1_ll_count: u32,
    l1_lh_count: u32,
    wg128_half_mode: bool,
    full_words: Vec<u32>,
    scratch_words: Vec<u32>,
    pair_scratch: Vec<u32>,
    masked_spans: Vec<cull::MaskedBandSpans>,
    tile_upload: TileUploadSource,
    frame_tile_mode: FrameTileMode,
    tile_copies: Vec<(u64, u64, u64)>,
    block_masks: Vec<u8>,
    row_bufs: Vec<u8>,
    /// The GPU `tile_ids` buffer holds [`full_words`]. A sparse frame clears it.
    gpu_full: bool,
    /// Per-UMA-slot `full_words` residency bitmask (indexed by slot index).
    slot_full_mask: u8,
    /// `UmaSlot::storage_generation` recorded when each slot bit was marked full.
    slot_generations: [u64; super::resources::MAX_UPLOAD_RING_SLOTS],
    dummy_views: Option<[wgpu::TextureView; 3]>,
    _dummy_textures: Option<[wgpu::Texture; 3]>,
    /// Coefficient textures. Present when this decoder runs the subgroup schedule.
    texture: Option<BandImages>,
    cull: PyramidCull,
    /// Bind groups for direct plane-texture decodes keyed by `(views, tile_source)`.
    cached_planes: Vec<CachedPlanes>,
    /// Bind groups for fast 8-bit `self.packed` decodes keyed by `tile_source`.
    cached_packed: Vec<(TileBindingKey, Arc<PlaneFill>)>,
    /// Output target kind of the most recent fast-tile frame; switching target
    /// kinds forces a full redraw so stale tiles are not skipped.
    last_target: FastTargetKind,
    /// Per-block dirty ballot bitmask owned by `dequant_quads.wgsl`.
    quad_dirty_ballots: wgpu::Buffer,
    /// Per-block dirty bitset owned by `dequant_quads.wgsl` so switching
    /// between `Read::Yuv` and fast targets keeps both pyramids consistent.
    quad_dirty_mask: Vec<u64>,
    quad_has_dirty: bool,
}

impl FastTiles {
    fn pending_tile_bytes(&self) -> &[u8] {
        match self.tile_upload {
            TileUploadSource::None | TileUploadSource::Direct(_) => &[],
            TileUploadSource::Full => bytemuck::cast_slice(&self.full_words),
            TileUploadSource::Scratch(words) => bytemuck::cast_slice(&self.scratch_words[..words]),
        }
    }

    fn is_slot_full(&self, slot_index: usize, generation: u64) -> bool {
        slot_index < self.slot_generations.len()
            && (self.slot_full_mask & (1u8 << slot_index)) != 0
            && self.slot_generations[slot_index] == generation
    }

    fn mark_slot_full(&mut self, slot_index: usize, generation: u64) {
        if slot_index < self.slot_generations.len() {
            self.slot_full_mask |= 1u8 << slot_index;
            self.slot_generations[slot_index] = generation;
        }
    }

    fn clear_slot_full(&mut self, slot_index: usize) {
        if slot_index < self.slot_generations.len() {
            self.slot_full_mask &= !(1u8 << slot_index);
        }
    }
}

struct CachedPlanes {
    views: [wgpu::TextureView; 3],
    tile_source: TileBindingKey,
    fill: Arc<PlaneFill>,
}

struct PreparedPlanes {
    fill: Arc<PlaneFill>,
    tile_source: TileBindingKey,
}

/// A dispatch of the inverse transform for one decomposition level.
struct IdwtStage {
    bind_group: wgpu::BindGroup,
    /// The level's parameters, which the bind groups of decodes that store
    /// the planes into textures take as well.
    params: wgpu::Buffer,
    /// Whether the level is the last of a component, which writes its plane.
    writes_plane: bool,
    grid: (u32, u32, u32),
}

/// How the planes of a decode into plane textures get there.
///
/// Always heap-allocated behind `Arc<PlaneFill>`, with `Store` as the common
/// variant and `Copy` as the fallback path.
#[allow(clippy::large_enum_variant)]
enum PlaneFill {
    /// Copies of the packed planes (decision D41).
    Copy,
    /// Stores of the inverse transform's last levels (decision D52): the
    /// pipeline and a bind group with the textures for each level that writes
    /// a plane, in the order of `idwt_stages`, and none for the others.
    Store {
        pipeline: wgpu::ComputePipeline,
        /// `idwt_plane_y_full` pipeline for YUV420 level-0 full-detail tile pairs.
        plane_y_full_pipeline: Option<wgpu::ComputePipeline>,
        /// `main_plane_y_ll` pipeline for YUV420 level-0 pure-LL tile pairs.
        plane_y_ll_pipeline: Option<wgpu::ComputePipeline>,
        /// `idwt_plane_y_lh_wg128` pipeline for YUV420 level-0 interior LH-only tiles.
        plane_y_lh_pipeline: Option<wgpu::ComputePipeline>,
        /// `main_ll_out` pipeline for `rgba16float`-only levels (L2 and YUV444 L1).
        ll_pipeline: Option<wgpu::ComputePipeline>,
        /// Coarse-level (`decomposition >= 3`) pipeline writing `rgba32float`
        /// lowpass quads in full f32 precision.
        coarse_pipeline: Option<wgpu::ComputePipeline>,
        /// Level-2 (`decomposition == 2`) pipeline keeping lifting in f32
        /// while storing `rgba16float` lowpass quads into `lowpass_f16_l2`.
        coarse_f16_pipeline: Option<wgpu::ComputePipeline>,
        /// Level-1 mixed `main` pipeline for YUV420 (writes Y lowpass and
        /// chroma `r16unorm` planes in one pass).
        mixed_pipeline: Option<wgpu::ComputePipeline>,
        /// Level-1 interior pure-LL mixed pipeline for 128-wide non-subgroup GPUs
        /// (2,080 B workgroup memory, 2 barriers, no coded atlas reads).
        l1_ll_pipeline: Option<wgpu::ComputePipeline>,
        /// Level-1 interior LH-only mixed pipeline for 128-wide non-subgroup GPUs
        /// (1,600 B workgroup memory, no HL/HH reads).
        l1_lh_pipeline: Option<wgpu::ComputePipeline>,
        /// Level-1 interior full-detail mixed pipeline for 128-wide non-subgroup GPUs.
        l1_full_pipeline: Option<wgpu::ComputePipeline>,
        /// Dedicated level-0 masked bind group for `main_plane_y`, pointing at `l0_masked_region`.
        plane_y_masked_bind_group: Option<wgpu::BindGroup>,
        /// Dedicated level-1 masked/LH bind group for 128-wide non-subgroup GPUs.
        l1_masked_bind_group: Option<wgpu::BindGroup>,
        bind_groups: Box<[Option<wgpu::BindGroup>; DECOMPOSITION_LEVELS]>,
        /// One workgroup per tile id, instead of the level's full grid.
        fast_tiles: bool,
    },
}

/// What a decode puts into textures besides its passes, which
/// [`Decoder::prepare_output`] makes ready.
enum Output {
    /// Nothing.
    None,
    /// The RGB picture.
    Picture(Fill),
    /// The Y, Cb and Cr planes.
    Planes(Arc<PlaneFill>),
}

fn output_uses_fast_tiles(output: &Output) -> bool {
    matches!(
        output,
        Output::Planes(fill)
            if matches!(
                **fill,
                PlaneFill::Store {
                    fast_tiles: true,
                    ..
                }
            )
    )
}

fn rgba_array(
    device: &wgpu::Device,
    label: &str,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    layers: u32,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn array_view(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

/// Zero `layers` of an rgba16float or rgba32float texture. `bytes_per_row`
/// stays a multiple of 256. The queue turn that is already open submits the
/// copies.
fn zero_rgba_layers(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    bytes_per_texel: u32,
    width: u32,
    height: u32,
    layers: u32,
) {
    let bytes_per_row =
        (width * bytes_per_texel).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let bytes = usize::try_from(u64::from(bytes_per_row) * u64::from(height))
        .expect("rgba texture clear fits");
    let zeros = vec![0u8; bytes];
    let layout = wgpu::TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(bytes_per_row),
        rows_per_image: Some(height),
    };
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    for layer in 0..layers {
        let mut copy = texture.as_image_copy();
        copy.origin.z = layer;
        queue.write_texture(copy, &zeros, layout, size);
    }
}

/// The split-precision coefficient atlases, lowpass images, and stand-in views
/// for the texture inverse.
fn allocate_band_images(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &FrameLayout,
    atlas: &BandAtlas,
    texture_wg128: bool,
) -> BandImages {
    let f16 = wgpu::TextureFormat::Rgba16Float;
    let f32 = wgpu::TextureFormat::Rgba32Float;
    let coded_f16 = rgba_array(
        device,
        "idwt coded f16",
        f16,
        atlas.f16_width,
        atlas.f16_height,
        1,
    );
    let coded_f32 = rgba_array(
        device,
        "idwt coded f32",
        f32,
        atlas.f32_width,
        atlas.f32_height,
        1,
    );
    let lowpass_f16 = rgba_array(
        device,
        "idwt lowpass f16",
        f16,
        atlas.lowpass_f16_width,
        atlas.lowpass_f16_height,
        3,
    );
    let lowpass_f16_l2 = rgba_array(
        device,
        "idwt lowpass f16 l2",
        f16,
        atlas.lowpass_f16_l2_width,
        atlas.lowpass_f16_l2_height,
        3,
    );
    let lowpass_f32 = [0, 1].map(|_| {
        rgba_array(
            device,
            "idwt lowpass f32",
            f32,
            atlas.lowpass_f32_width,
            atlas.lowpass_f32_height,
            3,
        )
    });
    let dummy_sampled = rgba_array(device, "idwt dummy sampled", f32, 1, 1, 1);
    zero_rgba_layers(queue, &coded_f16, 8, atlas.f16_width, atlas.f16_height, 1);
    zero_rgba_layers(queue, &coded_f32, 16, atlas.f32_width, atlas.f32_height, 1);
    zero_rgba_layers(
        queue,
        &lowpass_f16,
        8,
        atlas.lowpass_f16_width,
        atlas.lowpass_f16_height,
        3,
    );
    zero_rgba_layers(
        queue,
        &lowpass_f16_l2,
        8,
        atlas.lowpass_f16_l2_width,
        atlas.lowpass_f16_l2_height,
        3,
    );
    for texture in &lowpass_f32 {
        zero_rgba_layers(
            queue,
            texture,
            16,
            atlas.lowpass_f32_width,
            atlas.lowpass_f32_height,
            3,
        );
    }
    zero_rgba_layers(queue, &dummy_sampled, 16, 1, 1, 1);
    let tex_params = (0..DECOMPOSITION_LEVELS)
        .rev()
        .map(|level| {
            let mut params = TexLevelParams::new(layout, atlas, level);
            if texture_wg128 && level <= 1 {
                params.ll_end *= 2;
            }
            uniform_buffer(device, queue, "idwt tex params", &params)
        })
        .collect();
    BandImages {
        coded_f16_view: array_view(&coded_f16),
        coded_f32_view: array_view(&coded_f32),
        lowpass_f16_view: array_view(&lowpass_f16),
        lowpass_f16_l2_view: array_view(&lowpass_f16_l2),
        lowpass_f32_view: lowpass_f32.each_ref().map(array_view),
        dummy_sampled: array_view(&dummy_sampled),
        tex_params,
        _coded_f16: coded_f16,
        _coded_f32: coded_f32,
        _lowpass_f16: lowpass_f16,
        _lowpass_f16_l2: lowpass_f16_l2,
        _lowpass_f32: lowpass_f32,
        _dummy_sampled: dummy_sampled,
    }
}

struct PassOptions<'a> {
    slot_index: usize,
    rgb: bool,
    conceal: bool,
    queries: Option<&'a StageQueries>,
    packed_fast: Option<&'a PlaneFill>,
    per_level_idwt: bool,
}

/// Decodes PyroWave frames of one size and chroma format on the GPU.
///
/// The memory every decode uses is allocated up front and reused for every
/// frame, and the payload buffer grows when a frame needs more room. What
/// only some decodes need, such as the read-back buffer, the RGB picture or
/// what concealment keeps, is made by the first decode that needs it and then
/// reused.
pub struct Decoder {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// [`GpuContext::id`] of the context the decoder was made on.
    context_id: u64,
    assembler: FrameAssembler,
    /// The share of a frame's announced blocks a frame that lost packets
    /// needs ([`set_partial_share`](Self::set_partial_share)).
    partial_share: f32,
    buffers: BufferLayout,

    uploads: DecoderUploads,
    direct_uma_assembly: bool,
    direct_slot: Option<usize>,
    dirty_ballots: wgpu::Buffer,
    block_band: Vec<u8>,
    first_detail_block: u32,
    dirty_mask: Vec<u64>,
    next_dirty_mask: Vec<u64>,
    has_dirty: bool,
    pending_has_dirty: bool,
    pending_dequant_quad: bool,
    last_dequant_quad: bool,
    work_scratch: Vec<u32>,
    work_words: usize,
    pending_decode_count: u32,
    pending_clear_count: u32,
    pyramid: wgpu::Buffer,
    ll_f16: Option<wgpu::Buffer>,
    packed: wgpu::Buffer,
    /// Made by the first decode that reads the planes back: a player never
    /// does, and the browser's never may.
    readback: Option<wgpu::Buffer>,

    pipelines: Arc<Pipelines>,
    /// Fallback buffer-pyramid `r8unorm` plane-store stage, built only when
    /// `texture_idwt` is off.
    idwt_planes: Option<Arc<Stage>>,
    r16_planes: bool,
    r16_plane_pipeline: R16PlanePipeline,
    pipeline_cache: Option<wgpu::PipelineCache>,
    shader_f16: bool,
    native_f16: bool,
    subgroup_quads: bool,
    texture_wg128: bool,
    /// Texture-schedule inverse. Off when a transmitted band is odd or legacy `shader_f16` is set.
    texture_idwt: bool,
    /// Whether this decoder can store 8-bit planes straight into `r8unorm`
    /// storage textures via its active inverse path.
    stores_planes: bool,
    /// Fast 16-bit dequantisation. `None` when this decoder has no fast path.
    quad_dequant: Option<Arc<QuadStages>>,

    dequant_params: wgpu::Buffer,
    dequant_grid: (u32, u32),

    /// Whether frames drawn in part conceal the blocks of detail they lack
    /// ([`set_concealment`](Self::set_concealment)).
    concealment: bool,
    /// What the concealment needs, made by the first frame that conceals;
    /// its pipeline is the context's.
    conceal: Option<ConcealResources>,
    conceal_pipeline: ConcealPipeline,
    /// The `conceal` word of the dequantisation's parameters on the GPU.
    conceal_written: bool,

    idwt_stages: Vec<IdwtStage>,
    /// Present when this device stores `r16unorm` planes and does not run the
    /// `f16` inverse transform. Those decodes use [`FastTiles`].
    fast: Option<FastTiles>,

    color: Option<ColorResources>,
    /// What draws the RGB picture into a texture, made by the first such
    /// draw, and made again for a target of another format.
    draw: Option<DrawResources>,
    timestamps: Option<StageQueries>,

    /// Why the device was lost, once it has been (see [`GpuContext::lost`]).
    lost: Arc<Mutex<Option<String>>>,
    uncaptured: Arc<UncapturedError>,
    /// The turns at the queue of a context on a queue of the caller's
    /// (decision D60).
    turns: Option<Arc<QueueTurns>>,
}

/// The concealment of frames drawn in part (decision D66): the copy of the
/// last decode's coarsest level, the parameters, and the pass that keeps the
/// last frame's detail where the picture is still.
struct ConcealResources {
    last: wgpu::Buffer,
    uniform: wgpu::Buffer,
    params: ConcealParams,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    quad_pipeline: Option<wgpu::ComputePipeline>,
    quad_layout: Option<wgpu::BindGroupLayout>,
}

/// The pipeline of `draw.wgsl` for one target format, and its bind group:
/// the RGBA words and the picture's size, a buffer the bind group keeps.
struct DrawResources {
    pipeline: DrawPipeline,
    bind_group: wgpu::BindGroup,
}

/// How the RGB picture gets into a texture (decision D42).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fill {
    /// A copy of the colour conversion's words, written in the texture's
    /// channel order: blue first with `bgra`.
    Copy { bgra: bool },
    /// A draw of `draw.wgsl`, for the textures a copy cannot fill.
    Draw,
}

impl Fill {
    /// How the picture gets into `texture`: a copy when the texture takes one
    /// and its rows are a multiple of 256 bytes, as a copy's must be, a draw
    /// otherwise. On an Apple M3 Max the copy takes 0.12 to 0.16 ms less a
    /// frame.
    fn of(texture: &wgpu::Texture) -> Self {
        let row_bytes = texture.width() * 4;
        if texture.usage().contains(wgpu::TextureUsages::COPY_DST)
            && row_bytes.is_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        {
            Self::Copy {
                bgra: texture.format() == wgpu::TextureFormat::Bgra8Unorm,
            }
        } else {
            Self::Draw
        }
    }
}

/// The texture formats the decoder draws into: 8-bit RGBA or BGRA, as most
/// graphics APIs and displays take them. Not their sRGB forms: the samples
/// are gamma encoded already, and an sRGB target would encode them again.
pub const TEXTURE_FORMATS: [wgpu::TextureFormat; 2] = [
    wgpu::TextureFormat::Rgba8Unorm,
    wgpu::TextureFormat::Bgra8Unorm,
];

/// The format of the 8-bit textures the decoder puts the planes into: one
/// unsigned normalised 8-bit channel, which holds the 8-bit samples of the
/// stream exactly (decision D41).
pub const PLANE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

/// The format of the 16-bit normalised textures the decoder writes 10-bit
/// precision planes into (`r16unorm`).
pub const PLANE_FORMAT_R16: wgpu::TextureFormat = wgpu::TextureFormat::R16Unorm;

/// The plane texture formats supported by [`Decoder::create_plane_texture_with_format`]
/// and the `*_to_plane_textures` methods.
pub const PLANE_FORMATS: [wgpu::TextureFormat; 2] = [PLANE_FORMAT, PLANE_FORMAT_R16];

impl Decoder {
    /// Creates a decoder for pictures of `width` x `height` luma pixels.
    ///
    /// Allocates all buffers and builds the pipelines.
    pub fn new(
        context: &GpuContext,
        width: u32,
        height: u32,
        chroma: ChromaSubsampling,
    ) -> Result<Self, GpuError> {
        // A lost device stays lost: nothing is made on it.
        if let Some(reason) = context.lost() {
            return Err(GpuError::DeviceLost(reason));
        }
        let layout = FrameLayout::new(width, height, chroma)?;
        let buffers = BufferLayout::for_decoder(&layout)?;
        let device = context.device().clone();
        let queue = context.queue().clone();
        // Compiled once per context, however many decoders are created.
        let pipelines = context
            .pipelines()
            .map_err(|error| context.explain(error))?;

        let shader_f16 = context.supports_f16();
        let native_f16 = context.supports_native_f16();
        let subgroup_quads = context.subgroup_quads();
        let texture_wg128 = context.texture_wg128();
        check_size(&device, "the wavelet pyramid", buffers.pyramid_floats * 4)?;
        if shader_f16 {
            check_size(
                &device,
                "the f16 LL pyramid",
                (buffers.ll_f16_elements * 2).max(4),
            )?;
        }
        check_size(&device, "the packed planes", buffers.packed_words * 4)?;
        let r16_planes = context.supports_plane_format(PLANE_FORMAT_R16);
        let atlas = if !shader_f16 {
            band_atlas(&layout, device.limits().max_texture_dimension_2d)
        } else {
            None
        };
        let texture_idwt = atlas.is_some();
        let fast_tiles = texture_idwt || (r16_planes && !shader_f16);
        let tile_plan = fast_tiles.then(|| {
            super::cull::plan_tiles_with_wg128(
                &layout,
                u64::from(device.limits().min_storage_buffer_offset_alignment.max(256)),
                false,
                texture_idwt && texture_wg128,
            )
        });
        if let Some(plan) = &tile_plan {
            check_size(
                &device,
                "the fp16 quads",
                (buffers.quad_fp16_words * 4).max(16),
            )?;
            check_size(
                &device,
                "the f32 quads",
                (buffers.quad_f32_floats * 4).max(16),
            )?;
            check_size(&device, "the tile lists", plan.words.len() as u64 * 4)?;
        }

        // The parameters written below wait in a command buffer of the queue
        // until a submission. On a queue of the caller's they are written
        // during a turn and submitted at once, so that a decoder not yet
        // used holds none of its command buffers (decision D60).
        let turn = take_turn(context.turns.as_deref(), &device, &queue);
        let pipeline_cache = context.pipeline_cache().cloned();
        let r16_plane_pipeline = context.r16_plane_pipeline();
        let quad_dequant = if texture_idwt {
            Some(r16_plane_pipeline.get_quad_dequant(
                &device,
                pipeline_cache.as_ref(),
                subgroup_quads,
            )?)
        } else if fast_tiles {
            Some(r16_plane_pipeline.get_quad_dequant_buffer(&device, pipeline_cache.as_ref())?)
        } else {
            None
        };
        let (idwt_planes, stores_planes) = if texture_idwt {
            let stores = if context.stores_planes() {
                let _ = r16_plane_pipeline.get_r8_texture(
                    &device,
                    pipeline_cache.as_ref(),
                    native_f16,
                    subgroup_quads,
                    texture_wg128,
                )?;
                true
            } else {
                let _ = r16_plane_pipeline.get_packed_texture(
                    &device,
                    pipeline_cache.as_ref(),
                    native_f16,
                    subgroup_quads,
                    texture_wg128,
                )?;
                false
            };
            let _ = r16_plane_pipeline.get_texture_coarse(
                &device,
                pipeline_cache.as_ref(),
                native_f16,
                subgroup_quads,
                texture_wg128,
            )?;
            (None, stores)
        } else {
            let stage = context.idwt_planes_pipeline();
            let stores = stage.is_some();
            (stage, stores)
        };
        if r16_planes {
            if texture_idwt {
                let _ = r16_plane_pipeline.get_texture(
                    &device,
                    pipeline_cache.as_ref(),
                    native_f16,
                    subgroup_quads,
                    texture_wg128,
                )?;
            } else {
                let _ =
                    r16_plane_pipeline.get_buffer(&device, pipeline_cache.as_ref(), shader_f16)?;
            }
        }
        let tile_capacity_bytes = tile_plan
            .as_ref()
            .map_or(0, |plan| plan.words.len() as u64 * 4);
        let made = with_error_scope(&device, || -> Result<Self, GpuError> {
            let storage = |label: &str, bytes: u64, usage| buffer(&device, label, bytes, usage);

            let block_count = layout.block_count();
            let dirty_ballots = storage(
                "dirty ballots",
                u64::from(block_count) * 4,
                wgpu::BufferUsages::STORAGE,
            );
            let mut block_band = vec![0u8; block_count as usize];
            let mut first_detail_block = block_count;
            for (slot, (_, level, _, info)) in layout.bands().enumerate() {
                if level < DECOMPOSITION_LEVELS - 1 && info.first_block < first_detail_block {
                    first_detail_block = info.first_block;
                }
                let start = info.first_block as usize;
                let end = start + info.block_count() as usize;
                block_band[start..end].fill(slot as u8);
            }
            let pyramid = storage(
                "wavelet pyramid",
                buffers.pyramid_floats * 4,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            );
            let ll_f16 = shader_f16.then(|| {
                storage(
                    "wavelet ll f16",
                    (buffers.ll_f16_elements * 2).max(4),
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                )
            });
            // COPY_DST lets a test fill the planes before a decode, to see
            // that the decode writes every word of them.
            let packed = storage(
                "packed planes",
                buffers.packed_words * 4,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            );
            let dequant_params_data = DequantParams::new(&layout, &buffers);
            let dequant_grid = dequant_params_data.grid();
            let dequant_params =
                uniform_buffer(&device, &queue, "dequant params", &dequant_params_data);
            let quad_resources = fast_tiles.then(|| {
                let fp16_bytes = (buffers.quad_fp16_words * 4).max(16);
                let f32_bytes = (buffers.quad_f32_floats * 4).max(16);
                let quads_f16 = storage(
                    "quads f16",
                    fp16_bytes,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                );
                let quads_f32 = storage(
                    "quads f32",
                    f32_bytes,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                );
                // Missing coefficients are zero. The pyramid is left as it is;
                // these buffers are not.
                queue.write_buffer(&quads_f16, 0, &vec![0u8; fp16_bytes as usize]);
                queue.write_buffer(&quads_f32, 0, &vec![0u8; f32_bytes as usize]);
                let quad_table = match &atlas {
                    Some(atlas) => QuadDequantParams::with_atlas(&layout, &buffers, atlas),
                    None => QuadDequantParams::new(&layout, &buffers),
                };
                let dequant_params =
                    uniform_buffer(&device, &queue, "quad dequant params", &quad_table);
                let quad_params = (0..DECOMPOSITION_LEVELS)
                    .rev()
                    .map(|level| {
                        let level = TransformLevel::for_quads(&layout, &buffers, level);
                        uniform_buffer(&device, &queue, "quad idwt params", &level.params)
                    })
                    .collect();
                let dirty_ballots = storage(
                    "quad dirty ballots",
                    u64::from(block_count) * 4,
                    wgpu::BufferUsages::STORAGE,
                );
                QuadResources {
                    quads_f16,
                    quads_f32,
                    dirty_ballots,
                    dequant_params,
                    quad_params,
                }
            });
            let band_images = atlas
                .as_ref()
                .map(|atlas| allocate_band_images(&device, &queue, &layout, atlas, texture_wg128));
            let uploads = DecoderUploads::new(
                &device,
                DequantTarget {
                    stage: &pipelines.dequant,
                    pyramid: &pyramid,
                    params: &dequant_params,
                    dirty_ballots: &dirty_ballots,
                    quad: quad_dequant.as_ref().zip(quad_resources.as_ref()).map(
                        |(stages, quads)| QuadBind {
                            stage: &stages.main,
                            params: &quads.dequant_params,
                            dirty_ballots: &quads.dirty_ballots,
                            quads_f16: &quads.quads_f16,
                            quads_f32: &quads.quads_f32,
                            coded: band_images
                                .as_ref()
                                .map(|images| (&images.coded_f16_view, &images.coded_f32_view)),
                        },
                    ),
                },
                u64::from(block_count) * 4,
                (3 + 2 * u64::from(block_count)) * 4,
                tile_capacity_bytes,
                MIN_PAYLOAD_WORDS,
                context.shares_uploads(),
                context.cached_uma().cloned(),
            )?;

            // Levels from the coarsest to the finest: each consumes the LL band
            // its predecessor wrote.
            let idwt_stages = (0..DECOMPOSITION_LEVELS)
                .rev()
                .map(|level| {
                    let stage = if shader_f16 {
                        TransformLevel::with_f16_lowpass(&layout, &buffers, level)
                    } else {
                        TransformLevel::new(&layout, &buffers, level)
                    };
                    let params = uniform_buffer(&device, &queue, "idwt params", &stage.params);
                    let bind_group = if let Some(ll_f16) = &ll_f16 {
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("idwt f16"),
                            layout: &pipelines.idwt.layout,
                            entries: &[
                                entry(0, &pyramid),
                                entry(1, &packed),
                                entry(2, &params),
                                entry(6, ll_f16),
                            ],
                        })
                    } else {
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("idwt"),
                            layout: &pipelines.idwt.layout,
                            entries: &[entry(0, &pyramid), entry(1, &packed), entry(2, &params)],
                        })
                    };
                    IdwtStage {
                        bind_group,
                        writes_plane: stage.params.comps.iter().any(|comp| comp.is_plane != 0),
                        params,
                        grid: stage.grid_for_tile(64, 32),
                    }
                })
                .collect();

            let timestamps = context
                .supports_timestamps()
                .then(|| StageQueries::new(&device, &queue, TIMED_STAGES));

            let fast = tile_plan.map(|mut plan| {
                let quads = quad_resources.expect("fast r16 quad buffers");
                let mut full_counts = [0u32; DECOMPOSITION_LEVELS];
                for (index, count) in plan.counts.iter().copied().enumerate() {
                    full_counts[index] = count;
                }
                let l0_full = full_counts[DECOMPOSITION_LEVELS - 1];
                let base_words_len = plan
                    .regions
                    .last()
                    .map_or(0, |r| ((r.offset + r.size) / 4) as usize);
                let l0_masked_word_offset = (plan.l0_masked_region.offset / 4) as usize;
                let (full_l0_interior_count, full_l0_border_count, full_words) =
                    if texture_idwt && layout.chroma() == ChromaSubsampling::Yuv420 {
                        let l0_y = plan
                            .masked_spans
                            .iter()
                            .find(|span| span.level == 0 && span.component == 0)
                            .expect("YUV420 L0 Y span");
                        let part = cull::partition_all_active_l0_y(
                            l0_y,
                            &mut plan.words,
                            l0_masked_word_offset,
                        );
                        let end = if part.masked > 0 {
                            l0_masked_word_offset + part.masked as usize
                        } else {
                            base_words_len
                        };
                        (part.full, part.masked, plan.words[..end].to_vec())
                    } else {
                        (l0_full, 0, plan.words[..base_words_len].to_vec())
                    };
                let tile_ids = storage(
                    "idwt tiles",
                    plan.words.len() as u64 * 4,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                );
                queue.write_buffer(&tile_ids, 0, bytemuck::cast_slice(&plan.words));
                let dummy_textures = r16_planes.then(|| {
                    [0, 1, 2].map(|_| {
                        device.create_texture(&wgpu::TextureDescriptor {
                            label: Some("idwt dummy plane"),
                            size: wgpu::Extent3d {
                                width: 1,
                                height: 1,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: PLANE_FORMAT_R16,
                            usage: wgpu::TextureUsages::STORAGE_BINDING,
                            view_formats: &[],
                        })
                    })
                });
                let dummy_views = dummy_textures.as_ref().map(|textures| {
                    textures
                        .each_ref()
                        .map(|texture| texture.create_view(&wgpu::TextureViewDescriptor::default()))
                });
                let tile_capacity_words = plan.words.len();
                let scratch_words = plan.words;
                let quad_dirty_mask = vec![0u64; (block_count as usize).div_ceil(64)];
                FastTiles {
                    quads_f16: quads.quads_f16,
                    quads_f32: quads.quads_f32,
                    quad_params: quads.quad_params,
                    dequant_params: quads.dequant_params,
                    tile_ids,
                    regions: plan.regions,
                    l0_masked_region: plan.l0_masked_region,
                    l1_masked_region: plan.l1_masked_region,
                    base_words_len,
                    tile_capacity_words,
                    full_counts,
                    counts: full_counts,
                    full_l0_interior_count,
                    full_l0_border_count,
                    l0_full_count: full_l0_interior_count,
                    l0_masked_count: full_l0_border_count,
                    l0_ll_count: 0,
                    l0_lh_count: 0,
                    l1_full_count: 0,
                    l1_masked_count: 0,
                    l1_ll_count: 0,
                    l1_lh_count: 0,
                    wg128_half_mode: false,
                    full_words,
                    scratch_words,
                    pair_scratch: Vec::new(),
                    masked_spans: plan.masked_spans,
                    tile_upload: TileUploadSource::None,
                    frame_tile_mode: FrameTileMode::None,
                    tile_copies: Vec::new(),
                    block_masks: Vec::new(),
                    row_bufs: Vec::new(),
                    gpu_full: true,
                    slot_full_mask: 0,
                    slot_generations: [0; super::resources::MAX_UPLOAD_RING_SLOTS],
                    dummy_views,
                    _dummy_textures: dummy_textures,
                    texture: band_images,
                    cull: PyramidCull::default(),
                    cached_planes: Vec::new(),
                    cached_packed: Vec::new(),
                    last_target: FastTargetKind::None,
                    quad_dirty_ballots: quads.dirty_ballots,
                    quad_dirty_mask,
                    quad_has_dirty: false,
                }
            });

            let direct_uma_assembly = uploads.uses_cached_uma() && context.direct_uma_assembly();
            Ok(Self {
                device: device.clone(),
                queue: queue.clone(),
                assembler: FrameAssembler::new(layout.clone()),
                partial_share: DEFAULT_MINIMUM_PACKET_RATIO,
                buffers: buffers.clone(),
                uploads,
                direct_uma_assembly,
                direct_slot: None,
                dirty_ballots,
                block_band,
                first_detail_block,
                dirty_mask: vec![0u64; (block_count as usize).div_ceil(64)],
                next_dirty_mask: vec![0u64; (block_count as usize).div_ceil(64)],
                has_dirty: false,
                pending_has_dirty: false,
                pending_dequant_quad: false,
                last_dequant_quad: false,
                work_scratch: vec![0u32; 3 + 2 * block_count as usize],
                work_words: 0,
                pending_decode_count: 0,
                pending_clear_count: 0,
                pyramid,
                ll_f16,
                packed,
                readback: None,
                pipelines: Arc::clone(&pipelines),
                idwt_planes,
                r16_planes,
                r16_plane_pipeline,
                pipeline_cache,
                shader_f16,
                native_f16,
                subgroup_quads,
                texture_wg128,
                texture_idwt,
                stores_planes,
                quad_dequant,
                dequant_params,
                dequant_grid,
                concealment: false,
                conceal: None,
                conceal_pipeline: context.conceal_pipeline(),
                conceal_written: false,
                idwt_stages,
                fast,
                color: None,
                draw: None,
                timestamps,
                lost: context.lost_record(),
                uncaptured: context.uncaptured_error(),
                turns: context.turns.clone(),
                context_id: context.id(),
            })
        })
        .and_then(|inner| inner)
        .map_err(|error| context.explain(error));
        // Ending, the turn submits the writes.
        drop(turn);
        made
    }

    /// Why the device of this decoder was lost, if it was. See
    /// [`GpuContext::lost`].
    pub fn lost(&self) -> Option<String> {
        self.lost.lock().ok().and_then(|lost| lost.clone())
    }

    /// An error if the device has been lost or recorded an uncaptured error,
    /// so that nothing is decoded on it and no stale result is returned.
    fn check_device(&self) -> Result<(), GpuError> {
        if let Some(reason) = self.lost() {
            return Err(GpuError::DeviceLost(reason));
        }
        if let Some(error) = self.uncaptured.take() {
            notice_loss(&self.device, &self.lost);
            if let Some(reason) = self.lost() {
                return Err(GpuError::DeviceLost(reason));
            }
            return Err(GpuError::Device(error));
        }
        Ok(())
    }

    /// The block layout of the frames this decoder decodes.
    pub fn layout(&self) -> &FrameLayout {
        self.assembler.layout()
    }

    /// Decodes one complete frame: a start of frame header followed by its
    /// blocks, as stored in a PWV1 file.
    ///
    /// Whatever was assembled before is discarded, so the same frame may be
    /// decoded repeatedly.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decode(&mut self, frame: &[u8]) -> Result<Frame, GpuError> {
        self.assemble_complete(frame, true)?;
        self.decode_assembled()
    }

    /// Decodes one complete frame like [`decode`](Self::decode) and converts
    /// it to RGB on the GPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decode_rgb(&mut self, frame: &[u8], color: &ColorParams) -> Result<RgbFrame, GpuError> {
        self.assemble_complete(frame, true)?;
        self.decode_assembled_rgb(color)
    }

    /// Decodes one complete frame from pre-split record spans.
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub fn decode_spans(&mut self, spans: &[&[u8]]) -> Result<Frame, GpuError> {
        self.assemble_complete_spans(spans, true)?;
        self.decode_assembled()
    }

    /// Decodes one complete frame from pre-split record spans and converts
    /// it to RGB on the GPU.
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub fn decode_spans_rgb(
        &mut self,
        spans: &[&[u8]],
        color: &ColorParams,
    ) -> Result<RgbFrame, GpuError> {
        self.assemble_complete_spans(spans, true)?;
        self.decode_assembled_rgb(color)
    }

    /// Decodes one complete frame and waits for the GPU without reading the
    /// picture back, which is what a player does: the picture stays in GPU
    /// memory. Returns where the time went, for benchmarks.
    ///
    /// The per-stage times are `Some` only if the context was created with
    /// [`GpuOptions::timestamps`](super::GpuOptions::timestamps) and the device
    /// supports them.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn time_frame(&mut self, frame: &[u8], output: TimedOutput) -> Result<Timings, GpuError> {
        self.time_frame_with(frame, output, TimingOptions::default())
    }

    /// Like [`time_frame`](Self::time_frame), with explicit [`TimingOptions`]
    /// for per-level `idwt` timestamps and upload mode selection.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn time_frame_with(
        &mut self,
        frame: &[u8],
        output: TimedOutput,
        options: TimingOptions,
    ) -> Result<Timings, GpuError> {
        let start = Instant::now();
        self.assemble_complete(frame, options.upload == TimedUpload::Mapped)?;
        let assembled = start.elapsed();

        let color = match output {
            TimedOutput::Yuv => None,
            TimedOutput::Rgb(color) => Some(color),
        };
        self.run_gpu(
            color.as_ref(),
            Read::Nothing,
            None,
            Some(options),
            assembled,
            &mut |_| {},
        )
    }

    /// Like [`time_frame_with`](Self::time_frame_with), assembling from record
    /// spans via [`push_record_spans`](Self::push_record_spans).
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub fn time_spans_with(
        &mut self,
        spans: &[&[u8]],
        output: TimedOutput,
        options: TimingOptions,
    ) -> Result<Timings, GpuError> {
        let start = Instant::now();
        self.assemble_complete_spans(spans, options.upload == TimedUpload::Mapped)?;
        let assembled = start.elapsed();

        let color = match output {
            TimedOutput::Yuv => None,
            TimedOutput::Rgb(color) => Some(color),
        };
        self.run_gpu(
            color.as_ref(),
            Read::Nothing,
            None,
            Some(options),
            assembled,
            &mut |_| {},
        )
    }

    /// Decodes one complete frame into caller-provided Y, Cb and Cr plane
    /// textures (`R8Unorm` or `R16Unorm`) and waits for the GPU, returning
    /// per-stage CPU and GPU timings.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn time_plane_textures(
        &mut self,
        frame: &[u8],
        targets: [&wgpu::TextureView; 3],
        options: TimingOptions,
    ) -> Result<Timings, GpuError> {
        self.check_device()?;
        self.check_plane_targets(targets)?;
        let start = Instant::now();
        self.assemble_complete(frame, options.upload == TimedUpload::Mapped)?;
        let assembled = start.elapsed();

        self.run_gpu(
            None,
            Read::Planes(targets),
            None,
            Some(options),
            assembled,
            &mut |_| {},
        )
    }

    /// Like [`time_plane_textures`](Self::time_plane_textures), assembling from
    /// record spans via [`push_record_spans`](Self::push_record_spans).
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub fn time_spans_plane_textures(
        &mut self,
        spans: &[&[u8]],
        targets: [&wgpu::TextureView; 3],
        options: TimingOptions,
    ) -> Result<Timings, GpuError> {
        self.check_device()?;
        self.check_plane_targets(targets)?;
        let start = Instant::now();
        self.assemble_complete_spans(spans, options.upload == TimedUpload::Mapped)?;
        let assembled = start.elapsed();

        self.run_gpu(
            None,
            Read::Planes(targets),
            None,
            Some(options),
            assembled,
            &mut |_| {},
        )
    }

    /// Records the decode of one complete frame, and its conversion to RGB,
    /// into `encoder`, without submitting it or waiting for anything. Once the
    /// caller has submitted `encoder`, [`rgba_buffer`](Self::rgba_buffer)
    /// holds the picture: `width * height` words, one per pixel, red in the
    /// low byte. This is the path for a player that draws the picture on the
    /// GPU, and the only one in a browser, where nothing may block.
    ///
    /// The frame's data goes to the GPU with the next submission on this
    /// decoder's queue, so record one frame per submission.
    pub fn record_rgb(
        &mut self,
        frame: &[u8],
        color: &ColorParams,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), GpuError> {
        self.check_device()?;
        self.assemble_complete(frame, false)?;
        self.record_assembled(Some(color), Read::Nothing, None, encoder)?;
        self.commit_dequant_dirty();
        self.assembler.mark_frame_decoded();
        Ok(())
    }

    /// The RGBA words that [`record_rgb`](Self::record_rgb) and
    /// [`decode_rgb`](Self::decode_rgb) write, once one of them has run:
    /// `width * height` words, one per pixel, red in the low byte, alpha 255.
    /// After a decode copied into a BGRA texture they are BGRA words, blue in
    /// the low byte, until the next decode. The buffer belongs to the
    /// decoder: dropping the decoder destroys it, clones of the handle
    /// included.
    pub fn rgba_buffer(&self) -> Option<&wgpu::Buffer> {
        self.color.as_ref().map(|resources| &resources.rgba)
    }

    /// Records the decode of one complete frame and its conversion to RGB
    /// into `encoder`, as [`record_rgb`](Self::record_rgb) does, and then
    /// what puts the picture into `target`. Once the caller has submitted
    /// `encoder`, the texture holds the picture.
    ///
    /// `target` is a view of a 2D texture of the picture's size, of one mip
    /// level and one layer, in one of [`TEXTURE_FORMATS`], such as a canvas's
    /// or one from [`create_texture`](Self::create_texture). An unsuitable
    /// texture is [`GpuError::Texture`], before the frame is used.
    ///
    /// A texture with the `COPY_DST` usage and a width of a multiple of 64
    /// pixels, so that its rows are a multiple of 256 bytes as a copy's are,
    /// takes the picture with a copy, which costs less than a draw (decision
    /// D42). Any other texture takes a draw, and needs the
    /// `RENDER_ATTACHMENT` usage for it. A copy does not go through the view:
    /// whatever its format, the texture gets the picture's bytes, and a view
    /// in an sRGB format then decodes them once more when it is sampled. A
    /// draw needs the view in the texture's own format, which cannot be
    /// checked: a view in another format the texture allows, such as its sRGB
    /// form, fails wgpu's validation when the picture is drawn.
    pub fn record_rgb_to_texture(
        &mut self,
        frame: &[u8],
        color: &ColorParams,
        target: &wgpu::TextureView,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), GpuError> {
        self.check_device()?;
        self.check_target(target)?;
        self.assemble_complete(frame, false)?;
        self.record_assembled(Some(color), Read::Texture(target), None, encoder)?;
        self.commit_dequant_dirty();
        self.assembler.mark_frame_decoded();
        Ok(())
    }

    /// Decodes the frame assembled from [`push_packet`](Self::push_packet)
    /// calls, converts it to RGB and draws it into `target`, as
    /// [`record_rgb_to_texture`](Self::record_rgb_to_texture) does, and waits
    /// for the GPU. When this returns the texture holds the picture, for any
    /// queue of the device to read; a texture another queue may still be
    /// reading must not be passed. Blocks that did not arrive decode as zeros,
    /// or are concealed ([`set_concealment`](Self::set_concealment)).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decode_assembled_to_texture(
        &mut self,
        color: &ColorParams,
        target: &wgpu::TextureView,
    ) -> Result<(), GpuError> {
        self.check_target(target)?;
        self.run_gpu(
            Some(color),
            Read::Texture(target),
            None,
            None,
            Duration::ZERO,
            &mut |_| {},
        )?;
        Ok(())
    }

    /// Decodes the frame assembled from [`push_packet`](Self::push_packet)
    /// calls into `target`, as
    /// [`decode_assembled_to_texture`](Self::decode_assembled_to_texture)
    /// does, but returns once the work is submitted to the queue, without
    /// waiting for it. Work submitted to the queue later runs after it. On
    /// Metal, which orders the command buffers of a queue that use a texture
    /// by when they were committed, that is all the ordering a client needs
    /// whose queue the context shares (decision D43). The frame goes to the
    /// GPU through the queue's staging memory: the decoder's own upload
    /// buffer can only take a frame once the previous one is done.
    pub fn submit_assembled_to_texture(
        &mut self,
        color: &ColorParams,
        target: &wgpu::TextureView,
    ) -> Result<(), GpuError> {
        self.check_target(target)?;
        self.submit_assembled(Some(color), Read::Texture(target), None, None)
    }

    /// As [`submit_assembled_to_texture`](Self::submit_assembled_to_texture),
    /// with `hooks` around the submission: for what the submission must
    /// carry for the caller's graphics API, such as Vulkan semaphores to wait
    /// on and to signal (decision D61).
    pub fn submit_assembled_to_texture_with(
        &mut self,
        color: &ColorParams,
        target: &wgpu::TextureView,
        hooks: &mut dyn SubmissionHooks,
    ) -> Result<(), GpuError> {
        self.check_target(target)?;
        self.submit_assembled(Some(color), Read::Texture(target), None, Some(hooks))
    }

    /// A texture that [`record_rgb_to_texture`](Self::record_rgb_to_texture)
    /// and [`decode_assembled_to_texture`](Self::decode_assembled_to_texture)
    /// can put the picture into: the picture's size, in `format`, one of
    /// [`TEXTURE_FORMATS`], for drawing and copying into, sampling and copying
    /// from (`RENDER_ATTACHMENT`, `COPY_DST`, `TEXTURE_BINDING` and
    /// `COPY_SRC`). BGRA suits a copy onto a display's surface, which usually
    /// is BGRA.
    pub fn create_texture(&self, format: wgpu::TextureFormat) -> Result<wgpu::Texture, GpuError> {
        self.check_device()?;
        if !TEXTURE_FORMATS.contains(&format) {
            return Err(GpuError::Texture(format!(
                "{format:?} is not one of {TEXTURE_FORMATS:?}"
            )));
        }
        let layout = self.layout();
        self.new_texture(
            "decoded picture",
            (layout.width(), layout.height()),
            format,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_DST,
        )
    }

    /// Records the decode of one complete frame into `encoder`, as
    /// [`record_rgb_to_texture`](Self::record_rgb_to_texture) does but
    /// without the colour conversion, with its Y, Cb and Cr planes going
    /// into `targets`, in that order. Once the caller has submitted
    /// `encoder`, the textures hold the planes: the samples of the stream, as
    /// [`decode`](Self::decode) gives them, for a caller that converts the
    /// colours itself (decision D41).
    ///
    /// `targets` are views of three different 2D textures of the planes'
    /// sizes ([`FrameLayout::plane_size`]), of one mip level and one layer, all
    /// in the same format from [`PLANE_FORMATS`].
    ///
    /// For [`PLANE_FORMAT`], each texture needs the `COPY_DST` usage, such as
    /// those of [`create_plane_texture`](Self::create_plane_texture); where the
    /// decoder [stores the planes](Self::stores_planes) and all three textures
    /// have `STORAGE_BINDING`, the inverse transform stores directly into the
    /// views, and otherwise copies the planes in.
    ///
    /// For [`PLANE_FORMAT_R16`], the device must support
    /// [`PLANE_FORMAT_R16`](Self::supports_plane_format) and every texture and
    /// view must allow `STORAGE_BINDING` (`COPY_DST` is not required).
    /// Unsuitable textures fail with [`GpuError::Texture`] and unsupported
    /// `PLANE_FORMAT_R16` devices fail with [`GpuError::Unsupported`], before
    /// the frame is used.
    pub fn record_to_plane_textures(
        &mut self,
        frame: &[u8],
        targets: [&wgpu::TextureView; 3],
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), GpuError> {
        let fill = self.prepare_plane_targets(targets)?;
        self.assemble_complete(frame, false)?;
        self.record_assembled(None, Read::Planes(targets), Some(fill), encoder)?;
        self.commit_dequant_dirty();
        self.assembler.mark_frame_decoded();
        Ok(())
    }

    /// Decodes the frame assembled from [`push_packet`](Self::push_packet)
    /// calls into its planes in `targets`, as
    /// [`record_to_plane_textures`](Self::record_to_plane_textures) does, and
    /// waits for the GPU. When this returns the textures hold the planes, for
    /// any queue of the device to read; textures another queue may still be
    /// reading must not be passed. Blocks that did not arrive decode as zeros,
    /// or are concealed ([`set_concealment`](Self::set_concealment)).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decode_assembled_to_plane_textures(
        &mut self,
        targets: [&wgpu::TextureView; 3],
    ) -> Result<(), GpuError> {
        let fill = self.prepare_plane_targets(targets)?;
        self.run_gpu(
            None,
            Read::Planes(targets),
            Some(fill),
            None,
            Duration::ZERO,
            &mut |_| {},
        )?;
        Ok(())
    }

    /// Decodes the frame assembled from [`push_packet`](Self::push_packet)
    /// calls into the plane textures `targets`, as
    /// [`decode_assembled_to_plane_textures`](Self::decode_assembled_to_plane_textures)
    /// does, but returns once the work is submitted, as
    /// [`submit_assembled_to_texture`](Self::submit_assembled_to_texture)
    /// does.
    pub fn submit_assembled_to_plane_textures(
        &mut self,
        targets: [&wgpu::TextureView; 3],
    ) -> Result<(), GpuError> {
        let fill = self.prepare_plane_targets(targets)?;
        self.submit_assembled(None, Read::Planes(targets), Some(fill), None)
    }

    /// As
    /// [`submit_assembled_to_plane_textures`](Self::submit_assembled_to_plane_textures),
    /// with `hooks` around the submission, as for
    /// [`submit_assembled_to_texture_with`](Self::submit_assembled_to_texture_with).
    pub fn submit_assembled_to_plane_textures_with(
        &mut self,
        targets: [&wgpu::TextureView; 3],
        hooks: &mut dyn SubmissionHooks,
    ) -> Result<(), GpuError> {
        let fill = self.prepare_plane_targets(targets)?;
        self.submit_assembled(None, Read::Planes(targets), Some(fill), Some(hooks))
    }

    /// A texture that [`record_to_plane_textures`](Self::record_to_plane_textures)
    /// and [`decode_assembled_to_plane_textures`](Self::decode_assembled_to_plane_textures)
    /// can put the plane of `component` into: the plane's size, in
    /// [`PLANE_FORMAT`], for copying into, sampling and copying from
    /// (`COPY_DST`, `TEXTURE_BINDING` and `COPY_SRC`), and where the decoder
    /// [stores the planes](Self::stores_planes) for storing into as well
    /// (`STORAGE_BINDING`).
    pub fn create_plane_texture(&self, component: Component) -> Result<wgpu::Texture, GpuError> {
        self.create_plane_texture_with_format(component, PLANE_FORMAT)
    }

    /// A texture that [`record_to_plane_textures`](Self::record_to_plane_textures),
    /// [`decode_assembled_to_plane_textures`](Self::decode_assembled_to_plane_textures)
    /// and [`submit_assembled_to_plane_textures`](Self::submit_assembled_to_plane_textures)
    /// can put the plane of `component` into, in `format` (one of
    /// [`PLANE_FORMATS`]).
    ///
    /// For [`PLANE_FORMAT_R16`], requires
    /// [`supports_plane_format`](Self::supports_plane_format) and creates the
    /// texture with `STORAGE_BINDING`, `TEXTURE_BINDING` and `COPY_SRC`.
    pub fn create_plane_texture_with_format(
        &self,
        component: Component,
        format: wgpu::TextureFormat,
    ) -> Result<wgpu::Texture, GpuError> {
        self.check_device()?;
        let size = self.layout().plane_size(component);
        if format == PLANE_FORMAT {
            let mut usage = wgpu::TextureUsages::COPY_DST;
            usage.set(wgpu::TextureUsages::STORAGE_BINDING, self.stores_planes());
            self.new_texture("decoded plane", size, PLANE_FORMAT, usage)
        } else if format == PLANE_FORMAT_R16 {
            if !self.r16_planes {
                return Err(GpuError::Unsupported(
                    "16-bit normalised plane textures require the TEXTURE_FORMAT_16BIT_NORM GPU feature, which this device does not support".to_owned(),
                ));
            }
            self.new_texture(
                "decoded plane r16",
                size,
                PLANE_FORMAT_R16,
                wgpu::TextureUsages::STORAGE_BINDING,
            )
        } else {
            Err(GpuError::Texture(format!(
                "{format:?} is not one of {PLANE_FORMATS:?}"
            )))
        }
    }

    /// Whether this decoder's device supports writing decoded planes into
    /// textures of `format`.
    pub fn supports_plane_format(&self, format: wgpu::TextureFormat) -> bool {
        if format == PLANE_FORMAT {
            true
        } else if format == PLANE_FORMAT_R16 {
            self.r16_planes
        } else {
            false
        }
    }

    /// Whether decodes into plane textures store the planes straight into
    /// textures with the `STORAGE_BINDING` usage, from the inverse transform,
    /// rather than copy them in: on Metal, where a 4K frame takes 0.08 to
    /// 0.12 ms less on an Apple M3 Max, frame after frame (decision D52).
    /// See [`GpuContext::stores_planes`].
    pub fn stores_planes(&self) -> bool {
        self.stores_planes
    }

    /// A texture of `size` and `format` that the decoder can write with
    /// `usage`, and that can be sampled and copied from.
    fn new_texture(
        &self,
        label: &str,
        (width, height): (u32, u32),
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> Result<wgpu::Texture, GpuError> {
        with_error_scope(&self.device, || {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: usage | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        })
    }

    /// The GPU device the decoder runs on.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// [`GpuContext::id`] of the context the decoder was made on: an object
    /// made on a context of another id is on another device, whatever
    /// comparing devices says. The methods that draw into textures, such as
    /// [`decode_assembled_to_texture`](Self::decode_assembled_to_texture),
    /// cannot tell from a texture view which device it is on, and a view of
    /// another context's makes wgpu fail, or names an unrelated view of this
    /// device: the caller keeps track.
    pub fn context_id(&self) -> u64 {
        self.context_id
    }

    /// Feeds one packet of the frame being received. See
    /// [`FrameAssembler::push_packet`].
    pub fn push_packet(&mut self, packet: &[u8]) -> Result<(), GpuError> {
        #[cfg(target_endian = "little")]
        if self.direct_uma_assembly {
            return self.push_packet_direct(packet, true);
        }
        Ok(self.assembler.push_packet(packet)?)
    }

    /// Feeds contiguous spans of record-framed packets of the frame being
    /// received. See [`FrameAssembler::push_record_spans`].
    pub fn push_record_spans(&mut self, spans: &[&[u8]]) -> Result<(), GpuError> {
        #[cfg(target_endian = "little")]
        if self.direct_uma_assembly {
            return self.push_record_spans_direct(spans, true);
        }
        Ok(self.assembler.push_record_spans(spans)?)
    }

    #[cfg(target_endian = "little")]
    fn acquire_direct_slot(&mut self, allow_ring: bool) -> Result<Option<(usize, bool)>, GpuError> {
        if let Some(idx) = self.direct_slot {
            return Ok(Some((idx, true)));
        }
        let table_cap = self.table_capacity_bytes();
        let base_work_cap = self.dequant_work_capacity_bytes();
        let tile_cap = self.tile_capacity_bytes();
        let dequant = DequantTarget {
            stage: &self.pipelines.dequant,
            pyramid: &self.pyramid,
            params: &self.dequant_params,
            dirty_ballots: &self.dirty_ballots,
            quad: quad_bind(self.quad_dequant.as_deref(), self.fast.as_ref()),
        };
        let Some(idx) = self.uploads.acquire_ready_cached_slot(
            &self.device,
            &self.queue,
            self.turns.as_deref(),
            dequant,
            table_cap,
            base_work_cap,
            tile_cap,
            MIN_PAYLOAD_WORDS,
            allow_ring,
            allow_ring,
        )?
        else {
            return Ok(None);
        };
        let active = self.assembler.sequence().is_none();
        Ok(Some((idx, active)))
    }

    #[cfg(target_endian = "little")]
    fn push_packet_direct(&mut self, packet: &[u8], allow_ring: bool) -> Result<(), GpuError> {
        let Some((slot_idx, mut active)) = self.acquire_direct_slot(allow_ring)? else {
            return Ok(self.assembler.push_packet(packet)?);
        };
        let Some(words) = self.uploads.slot_payload_mut(slot_idx) else {
            return Ok(self.assembler.push_packet(packet)?);
        };
        let usable = words.len().saturating_sub(PAYLOAD_PADDING_WORDS);
        let result = self.assembler.push_packet_direct(
            packet,
            DirectPayloadTarget {
                words: &mut words[..usable],
                active: &mut active,
            },
        );
        self.direct_slot = active.then_some(slot_idx);
        Ok(result?)
    }

    #[cfg(target_endian = "little")]
    fn push_record_spans_direct(
        &mut self,
        spans: &[&[u8]],
        allow_ring: bool,
    ) -> Result<(), GpuError> {
        let Some((slot_idx, mut active)) = self.acquire_direct_slot(allow_ring)? else {
            return Ok(self.assembler.push_record_spans(spans)?);
        };
        let Some(words) = self.uploads.slot_payload_mut(slot_idx) else {
            return Ok(self.assembler.push_record_spans(spans)?);
        };
        let usable = words.len().saturating_sub(PAYLOAD_PADDING_WORDS);
        let result = self.assembler.push_record_spans_direct(
            spans,
            DirectPayloadTarget {
                words: &mut words[..usable],
                active: &mut active,
            },
        );
        self.direct_slot = active.then_some(slot_idx);
        Ok(result?)
    }

    /// Whether the frame being received can be decoded: all its blocks
    /// arrived, or, with `allow_partial_frame`, every block of the coarsest
    /// level and more than [`partial_share`](Self::partial_share) of the
    /// blocks its start of frame header announced. See
    /// [`FrameAssembler::is_ready_with`].
    pub fn is_ready(&self, allow_partial_frame: bool) -> bool {
        self.assembler.is_ready_with(
            allow_partial_frame,
            DEFAULT_PRISTINE_BANDS,
            self.partial_share,
            None,
        )
    }

    /// Sets the share of a frame's announced blocks that must have arrived,
    /// with every block of the coarsest level, for [`is_ready`](Self::is_ready)
    /// to take a frame that lost packets: 0.9 by default, as upstream's
    /// decoder has it. A lower share takes frames that lost more, with more
    /// of their detail blank, where a client would skip them; 1 takes whole
    /// frames only. A share below 0 or above 1, or NaN, is
    /// [`GpuError::InvalidArgument`], as in the C API and the browser
    /// player, and leaves the share as it was. The share stays until it is
    /// set again.
    pub fn set_partial_share(&mut self, share: f32) -> Result<(), GpuError> {
        if !(0.0..=1.0).contains(&share) {
            return Err(GpuError::InvalidArgument(format!(
                "the share is {share}, not a number from 0 to 1"
            )));
        }
        self.partial_share = share;
        Ok(())
    }

    /// The share of [`set_partial_share`](Self::set_partial_share).
    pub fn partial_share(&self) -> f32 {
        self.partial_share
    }

    /// Sets whether a frame drawn in part conceals the blocks of detail it
    /// lacks, off by default (decision D66). Where the coarsest level
    /// around such a block, which every frame drawn in part has whole,
    /// changed by at most
    /// [`CONCEALMENT_THRESHOLD`](crate::cpu::CONCEALMENT_THRESHOLD) since
    /// the last decode, the picture is taken to be still there, and the
    /// block keeps the last frame's coefficients: the frame shows the detail
    /// it lost. Elsewhere the block is zero, as without concealment. Whole
    /// frames decode as before. [`cpu::Concealer`](crate::cpu::Concealer)
    /// does the same on the CPU, to the last bit of the coefficients.
    ///
    /// Measured with the CPU's, frames drawn from 40 to 60 % of their blocks
    /// of a still game frame came out as the whole frame, 3 to 4 dB of luma
    /// PSNR above the zeros, and those of the same picture moving by one to
    /// eight pixels a frame within 0.03 dB of the zeros (D66 has the table).
    /// Turning concealment on compiles the pass right away if no decoder of the
    /// context already has, so the first partial frame does not stall on
    /// shader compilation.
    pub fn set_concealment(&mut self, on: bool) {
        self.concealment = on;
        if on {
            let _ = self
                .conceal_pipeline
                .get(&self.device, self.pipeline_cache.as_ref());
            if self.fast.is_some() {
                let _ = self.conceal_pipeline.get_quads(
                    &self.device,
                    self.pipeline_cache.as_ref(),
                    self.texture_idwt,
                );
            }
        }
    }

    /// Whether frames drawn in part conceal what they lack
    /// ([`set_concealment`](Self::set_concealment)).
    pub fn concealment(&self) -> bool {
        self.concealment
    }

    /// Compiles the concealment's pass for a frame that will conceal, if the
    /// context has not: before the decode takes its turn at the queue
    /// (decision D60), which other threads may be waiting for, as compiling
    /// needs no queue.
    fn compile_concealment(&self) -> Result<(), GpuError> {
        if self.concealment && self.assembler.received_blocks() < self.assembler.total_blocks() {
            if self.conceal.is_none() {
                self.conceal_pipeline
                    .get(&self.device, self.pipeline_cache.as_ref())?;
            }
            if self.fast.is_some()
                && self
                    .conceal
                    .as_ref()
                    .is_none_or(|conceal| conceal.quad_pipeline.is_none())
            {
                self.conceal_pipeline.get_quads(
                    &self.device,
                    self.pipeline_cache.as_ref(),
                    self.texture_idwt,
                )?;
            }
        }
        Ok(())
    }

    /// Validates plane `targets` and prepares how planes are filled (compiling
    /// any optional pipeline and building store bind groups) before assembling a
    /// new frame or taking a turn at the queue (decision D60).
    fn preview_tile_binding_key(&self) -> TileBindingKey {
        if self.uploads.is_shared() {
            let slot_index = self
                .direct_slot
                .unwrap_or_else(|| self.uploads.preview_slot_index());
            TileBindingKey::UmaSlot {
                slot_index,
                generation: self.uploads.slot(slot_index).storage_generation,
            }
        } else {
            TileBindingKey::SharedTileIds
        }
    }

    fn prepare_plane_targets(
        &mut self,
        targets: [&wgpu::TextureView; 3],
    ) -> Result<PreparedPlanes, GpuError> {
        self.check_device()?;
        self.check_plane_targets(targets)?;
        let tile_source = self.preview_tile_binding_key();
        let outcome = self.plane_fill_cached(targets, tile_source);
        if outcome.is_err() {
            notice_loss(&self.device, &self.lost);
            self.check_device()?;
        }
        outcome.map(|fill| PreparedPlanes { fill, tile_source })
    }

    /// Whether the decode of the assembled frame conceals, and the
    /// dequantisation's `conceal` word set to say so: a frame drawn in part
    /// with concealment on. Makes what the concealment needs on its first
    /// use. Called in the decode's turn at the queue (decision D60), as it
    /// writes through the queue.
    fn prepare_concealment(
        &mut self,
        slot_index: usize,
        fast_dequant: bool,
    ) -> Result<bool, GpuError> {
        let conceal =
            self.concealment && self.assembler.received_blocks() < self.assembler.total_blocks();
        if conceal && self.conceal.is_none() {
            self.conceal = Some(self.make_conceal()?);
        }
        if conceal && fast_dequant {
            let needs_quad = self
                .conceal
                .as_ref()
                .is_some_and(|c| c.quad_pipeline.is_none());
            if needs_quad {
                let stage = self.conceal_pipeline.get_quads(
                    &self.device,
                    self.pipeline_cache.as_ref(),
                    self.texture_idwt,
                )?;
                if let Some(resources) = &mut self.conceal {
                    resources.quad_pipeline = Some(stage.pipeline.clone());
                    resources.quad_layout = Some(stage.layout.clone());
                }
            }
        }
        if let Some(resources) = self.conceal.as_ref().filter(|_| conceal) {
            if fast_dequant {
                if let (Some(quad_layout), Some(fast)) =
                    (resources.quad_layout.as_ref(), self.fast.as_ref())
                {
                    self.uploads.ensure_quad_conceal_bind_group(
                        slot_index,
                        &self.device,
                        QuadConcealTarget {
                            layout: quad_layout,
                            pyramid: &self.pyramid,
                            dequant_params: &fast.dequant_params,
                            uniform: &resources.uniform,
                            last: &resources.last,
                            quads_f16: &fast.quads_f16,
                            quads_f32: &fast.quads_f32,
                            coded: fast
                                .texture
                                .as_ref()
                                .map(|images| (&images.coded_f16_view, &images.coded_f32_view)),
                        },
                    );
                }
            } else {
                self.uploads.ensure_conceal_bind_group(
                    slot_index,
                    &self.device,
                    ConcealTarget {
                        layout: &resources.layout,
                        pyramid: &self.pyramid,
                        dequant_params: &self.dequant_params,
                        uniform: &resources.uniform,
                        last: &resources.last,
                    },
                );
            }
        }
        if conceal != self.conceal_written {
            let word = u32::from(conceal);
            self.queue.write_buffer(
                &self.dequant_params,
                DequantParams::CONCEAL_OFFSET,
                bytemuck::bytes_of(&word),
            );
            if let Some(fast) = &self.fast {
                self.queue.write_buffer(
                    &fast.dequant_params,
                    DequantParams::CONCEAL_OFFSET,
                    bytemuck::bytes_of(&word),
                );
            }
            self.conceal_written = conceal;
        }
        Ok(conceal)
    }

    /// The copy of the coarsest level, the parameters and the bind group layout
    /// of the concealment, with the context's pipeline.
    fn make_conceal(&self) -> Result<ConcealResources, GpuError> {
        let stage = self
            .conceal_pipeline
            .get(&self.device, self.pipeline_cache.as_ref())?;
        let quad_stage = if self.fast.is_some() {
            Some(self.conceal_pipeline.get_quads(
                &self.device,
                self.pipeline_cache.as_ref(),
                self.texture_idwt,
            )?)
        } else {
            None
        };
        let params = ConcealParams::new(self.layout(), &self.buffers);
        let bytes = u64::from(params.coarse_floats()) * 4 * Component::ALL.len() as u64;
        with_error_scope(&self.device, || {
            let last = buffer(
                &self.device,
                "last coarsest level",
                bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let uniform = uniform_buffer(&self.device, &self.queue, "conceal params", &params);
            ConcealResources {
                last,
                uniform,
                params,
                pipeline: stage.pipeline.clone(),
                layout: stage.layout.clone(),
                quad_pipeline: quad_stage.as_ref().map(|s| s.pipeline.clone()),
                quad_layout: quad_stage.map(|s| s.layout.clone()),
            }
        })
    }

    /// Zeroes `self.pyramid` coarsest-level bands (or the full pyramid when
    /// `quad_dequant` also keeps odd-sized detail bands scalar) on transitions
    /// between scalar and quad/atlas dequantisation.
    fn encode_clear_coarse_pyramid(&self, encoder: &mut wgpu::CommandEncoder) {
        if !self.texture_idwt {
            encoder.clear_buffer(&self.pyramid, 0, None);
            return;
        }
        let coarsest = DECOMPOSITION_LEVELS - 1;
        let (width, height) = self.layout().level_size(coarsest);
        let bytes = u64::from(width) * u64::from(height) * 4 * 4;
        if bytes == 0 {
            return;
        }
        for component in Component::ALL {
            if let Some(offset) = self.buffers.band_offset(component, coarsest, Band::Ll) {
                encoder.clear_buffer(&self.pyramid, u64::from(offset) * 4, Some(bytes));
            }
        }
    }

    /// Records the copy of the last decode's coarsest level, which the
    /// pyramid still holds, for the concealment to compare the frame's with.
    fn encode_conceal_copy(&self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(conceal) = &self.conceal {
            let bytes = u64::from(conceal.params.coarse_floats()) * 4;
            for component in Component::ALL {
                let i = component.index();
                encoder.copy_buffer_to_buffer(
                    &self.pyramid,
                    u64::from(conceal.params.pyramid_offset[i]) * 4,
                    &conceal.last,
                    u64::from(conceal.params.last_offset[i]) * 4,
                    bytes,
                );
            }
        }
    }

    /// Discards what was received, and forgets the order of the frames: the
    /// next packet starts a frame, whatever its sequence number. See
    /// [`FrameAssembler::clear`]. The next decode redraws every tile.
    pub fn clear(&mut self) {
        self.assembler.clear();
        self.direct_slot = None;
        if let Some(fast) = &mut self.fast {
            fast.cull.forget();
        }
    }

    /// The start of frame header of the frame being received, once it has
    /// arrived: among other things, the colour signalling of the picture.
    pub fn start_of_frame(&self) -> Option<&SequenceHeader> {
        self.assembler.start_of_frame()
    }

    /// How many distinct blocks of the frame being received have arrived:
    /// for a transport that reports its losses, or sets the share of
    /// [`set_partial_share`](Self::set_partial_share) from them.
    pub fn received_blocks(&self) -> u32 {
        self.assembler.received_blocks()
    }

    /// How many blocks the frame being received has: as many as its start of
    /// frame header announced, or, until that arrives, as many as the
    /// picture can hold.
    pub fn total_blocks(&self) -> u32 {
        self.assembler.total_blocks()
    }

    /// Decodes the frame assembled from [`push_packet`](Self::push_packet)
    /// calls. Blocks that did not arrive decode as zeros, or are concealed
    /// ([`set_concealment`](Self::set_concealment)).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decode_assembled(&mut self) -> Result<Frame, GpuError> {
        let layout = self.layout();
        let chroma = layout.chroma();
        let mut planes = Component::ALL.map(|component| {
            let (width, height) = layout.plane_size(component);
            FramePlane {
                width,
                height,
                data: vec![0; width as usize * height as usize],
            }
        });
        self.decode_assembled_rows(|component, row, samples| {
            let plane = &mut planes[component.index()];
            let width = plane.width as usize;
            plane.data[row as usize * width..][..width].copy_from_slice(samples);
        })?;
        Ok(Frame { chroma, planes })
    }

    /// Like [`decode_assembled`](Self::decode_assembled), converted to RGB.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decode_assembled_rgb(&mut self, color: &ColorParams) -> Result<RgbFrame, GpuError> {
        let (width, height) = (self.layout().width(), self.layout().height());
        let mut data = vec![0; width as usize * height as usize * 3];
        self.run_gpu(
            Some(color),
            Read::Rgb,
            None,
            None,
            Duration::ZERO,
            &mut |rgba| {
                rgba_to_rgb(rgba, &mut data);
            },
        )?;
        Ok(RgbFrame {
            width,
            height,
            data,
        })
    }

    /// Decodes the frame assembled from [`push_packet`](Self::push_packet)
    /// calls, like [`decode_assembled`](Self::decode_assembled), and hands
    /// the picture to `row` one row at a time, rather than in a new frame:
    /// the plane (Y, Cb and Cr in turn), the row's index from the top, and
    /// its samples, as many as the plane is wide. The rows come straight from
    /// the memory the GPU wrote, so a caller can put them where it wants
    /// them, with its own row strides, at the cost of one copy. A panic in
    /// `row` goes on to the caller, and the decoder can still be used.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decode_assembled_rows(
        &mut self,
        mut row: impl FnMut(Component, u32, &[u8]),
    ) -> Result<(), GpuError> {
        let planes = self.packed_planes();
        self.run_gpu(None, Read::Yuv, None, None, Duration::ZERO, &mut |packed| {
            for (component, plane) in Component::ALL.into_iter().zip(&planes) {
                for (index, samples) in plane.rows(packed).enumerate() {
                    row(component, index as u32, samples);
                }
            }
        })?;
        Ok(())
    }

    /// Like [`decode_assembled_rows`](Self::decode_assembled_rows), converted
    /// to RGB: `row` gets the row's index from the top and its pixels, three
    /// bytes each with red first.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decode_assembled_rgb_rows(
        &mut self,
        color: &ColorParams,
        mut row: impl FnMut(u32, &[u8]),
    ) -> Result<(), GpuError> {
        let width = self.layout().width() as usize;
        let mut line = vec![0; width * 3];
        self.run_gpu(
            Some(color),
            Read::Rgb,
            None,
            None,
            Duration::ZERO,
            &mut |rgba| {
                for (index, pixels) in rgba.chunks_exact(width * 4).enumerate() {
                    rgba_to_rgb(pixels, &mut line);
                    row(index as u32, &line);
                }
            },
        )?;
        Ok(())
    }

    /// Discards what was assembled and takes `frame` as a complete frame.
    fn assemble_complete(&mut self, frame: &[u8], use_direct: bool) -> Result<(), GpuError> {
        self.assembler.clear();
        self.direct_slot = None;
        #[cfg(target_endian = "little")]
        if use_direct && self.direct_uma_assembly {
            self.push_packet_direct(frame, false)?;
        } else {
            self.assembler.push_packet(frame)?;
        }
        #[cfg(not(target_endian = "little"))]
        {
            let _ = use_direct;
            self.assembler.push_packet(frame)?;
        }
        self.finish_assemble_complete()
    }

    /// Discards what was assembled and takes `spans` as a complete frame.
    #[cfg(not(target_arch = "wasm32"))]
    fn assemble_complete_spans(
        &mut self,
        spans: &[&[u8]],
        use_direct: bool,
    ) -> Result<(), GpuError> {
        self.assembler.clear();
        self.direct_slot = None;
        #[cfg(target_endian = "little")]
        if use_direct && self.direct_uma_assembly {
            self.push_record_spans_direct(spans, false)?;
        } else {
            self.assembler.push_record_spans(spans)?;
        }
        #[cfg(not(target_endian = "little"))]
        {
            let _ = use_direct;
            self.assembler.push_record_spans(spans)?;
        }
        self.finish_assemble_complete()
    }

    fn finish_assemble_complete(&self) -> Result<(), GpuError> {
        if self.assembler.is_ready(false) {
            Ok(())
        } else {
            Err(GpuError::IncompleteFrame {
                received: self.assembler.received_blocks(),
                total: self.assembler.total_blocks(),
            })
        }
    }

    /// Runs the GPU stages for the assembled frame and waits for them.
    ///
    /// `color` adds the colour conversion. `read` says what is copied back to
    /// the CPU, which `consume` then gets while the buffer is mapped, unless
    /// the device was lost; [`Read::Nothing`] calls it not at all.
    /// `assembled_in` is the CPU time already spent assembling the frame. With
    /// `timed` the stages are timed, if the device can.
    fn run_gpu(
        &mut self,
        color: Option<&ColorParams>,
        read: Read<'_>,
        prepared_planes: Option<PreparedPlanes>,
        timing: Option<TimingOptions>,
        assembled_in: Duration,
        consume: &mut dyn FnMut(&[u8]),
    ) -> Result<Timings, GpuError> {
        self.check_device()?;
        let outcome =
            self.run_gpu_on_device(color, read, prepared_planes, timing, assembled_in, consume);
        // The device can be lost while the frame is on it, and wgpu tells
        // during the wait, or for a destroyed device when it is next polled.
        // Whatever failed then is the loss, and whatever came back is not to
        // be trusted.
        if outcome.is_err() || self.uncaptured.has_error() {
            notice_loss(&self.device, &self.lost);
        }
        self.check_device()?;
        outcome
    }

    /// The work of [`run_gpu`](Self::run_gpu), without the checks for a lost
    /// device.
    fn run_gpu_on_device(
        &mut self,
        color: Option<&ColorParams>,
        read: Read<'_>,
        prepared_planes: Option<PreparedPlanes>,
        timing: Option<TimingOptions>,
        assembled_in: Duration,
        consume: &mut dyn FnMut(&[u8]),
    ) -> Result<Timings, GpuError> {
        let timing_opts = timing.unwrap_or_default();
        let prepare_start = Instant::now();
        self.compile_concealment()?;
        let conceal = self.will_conceal();
        let write_direct = timing_opts.upload == TimedUpload::Mapped;
        let turns = self.turns.clone();
        let prepared_fill_ref = prepared_planes.as_ref().map(|p| &*p.fill);
        let target_kind = self.fast_target_kind(read, prepared_fill_ref);
        let use_quad = target_kind != FastTargetKind::None;
        self.prepare_dequant_work(use_quad, conceal, write_direct);
        let (prepared_upload, upload, queue_turn, mut recording) = match timing_opts.upload {
            TimedUpload::Mapped => {
                self.prepare_fast_tiles(target_kind, conceal, true);
                let upload_start = Instant::now();
                let prepared = self.upload_mapped(false, conceal)?;
                let upload = upload_start.elapsed();
                // The decode makes command buffers from here to its submission, and
                // takes its turn at them (decision D60); the upload above waits for
                // the GPU only if an earlier frame is still in flight.
                let turn_start = Instant::now();
                let recording = take_turn(turns.as_deref(), &self.device, &self.queue);
                let queue_turn = turn_start.elapsed();
                (Some(prepared), upload, queue_turn, recording)
            }
            TimedUpload::QueueWrite => {
                self.prepare_queue_write()?;
                let turn_start = Instant::now();
                let recording = take_turn(turns.as_deref(), &self.device, &self.queue);
                let queue_turn = turn_start.elapsed();
                self.prepare_fast_tiles(target_kind, conceal, false);
                let upload_start = Instant::now();
                self.upload(conceal)?;
                let upload = upload_start.elapsed();
                (None, upload, queue_turn, recording)
            }
        };
        let slot_index = prepared_upload.map_or(0, |p| p.slot_index);
        let tile_source = self.tile_binding_key_for_upload(prepared_upload);
        let submit_prep_start = Instant::now();
        let output = self.prepare_output(color, read, prepared_planes, tile_source)?;
        let packed_fast = if target_kind == FastTargetKind::Packed {
            Some(self.packed_fill_cached(tile_source)?)
        } else {
            None
        };
        let conceal = self.prepare_concealment(slot_index, use_quad)?;
        let submit_prep = submit_prep_start.elapsed();
        let prepare = assembled_in + prepare_start.elapsed();

        self.make_readback(read)?;
        // What the frame copies back and where to: the planes, or the RGBA
        // words, into the buffer just made sure of.
        let copy_back = match read {
            Read::Nothing | Read::Texture(_) | Read::Planes(_) => None,
            Read::Yuv => self
                .readback
                .as_ref()
                .map(|target| (&self.packed, target, self.buffers.packed_words * 4)),
            Read::Rgb => self.color.as_ref().and_then(|resources| {
                let target = resources.readback.as_ref()?;
                Some((&resources.rgba, target, resources.rgba.size()))
            }),
        };

        let queries = self.timestamps.as_ref().filter(|_| timing.is_some());
        let gpu_start = Instant::now();
        let encode_start = Instant::now();
        let encode_and_submit = || {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("decode"),
                });

            if let Some(prepared) = prepared_upload {
                self.encode_staging_copies(&mut encoder, prepared);
            }
            self.encode_passes(
                &mut encoder,
                PassOptions {
                    slot_index,
                    rgb: color.is_some(),
                    conceal,
                    queries,
                    packed_fast: packed_fast.as_deref(),
                    per_level_idwt: timing_opts.per_level_idwt,
                },
                &output,
            );
            self.encode_output(&mut encoder, read, &output);
            if let Some((source, target, bytes)) = copy_back {
                encoder.copy_buffer_to_buffer(source, 0, target, 0, bytes);
            }
            submit(&self.queue, turns.as_deref(), [encoder.finish()])
        };
        let submission = if matches!(output, Output::Picture(Fill::Draw)) {
            with_error_scope(&self.device, encode_and_submit)?
        } else {
            encode_and_submit()
        };
        recording.submitted();
        self.direct_slot = None;
        if let Some(prepared) = prepared_upload {
            self.uploads
                .begin_remap(prepared.slot_index, prepared.remap_table, submission);
        }
        drop(recording);
        let submit_dur = submit_prep + encode_start.elapsed();

        // The wait for the frame polls the device, which records a loss. A
        // device lost by then ran the frame in part or not at all, and its
        // bytes are not the picture: run_gpu reports the loss instead.
        let lost = &self.lost;
        let mut deliver = |bytes: &[u8]| {
            if lost.lock().is_ok_and(|lost| lost.is_none()) {
                consume(bytes);
            }
        };
        let readback_result = match copy_back {
            Some((_, target, bytes)) => read_back_with(&self.device, target, bytes, &mut deliver),
            None => self
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .map(drop)
                .map_err(|error| GpuError::Readback(error.to_string())),
        };
        // The dequant pass was submitted; keep host dirty tracking aligned with
        // GPU `dirty_ballots` even if readback or the row closure failed.
        self.commit_dequant_dirty();
        readback_result?;
        let gpu_wall = gpu_start.elapsed();

        let stages = if timing.is_some() {
            match &self.timestamps {
                Some(q) => {
                    self.read_stage_timings(q, color.is_some(), timing_opts.per_level_idwt)?
                }
                None => None,
            }
        } else {
            None
        };

        self.assembler.mark_frame_decoded();
        Ok(Timings {
            prepare,
            assemble: assembled_in,
            upload,
            queue_turn,
            submit: submit_dur,
            gpu_wall,
            stages,
        })
    }

    fn tile_binding_key_for_upload(&self, prepared: Option<PreparedUpload>) -> TileBindingKey {
        match prepared {
            Some(prepared) if self.uploads.is_shared() => TileBindingKey::UmaSlot {
                slot_index: prepared.slot_index,
                generation: self.uploads.slot(prepared.slot_index).storage_generation,
            },
            _ => TileBindingKey::SharedTileIds,
        }
    }

    /// Makes ready what a decode with `color` and `read` needs besides its
    /// passes: the colour conversion's parameters, in the channel order a
    /// copy into the texture of `read` needs, and the draw, if the texture
    /// takes one, or the bind groups that store the planes into textures.
    /// Says how the picture or the planes get into the textures.
    fn prepare_output(
        &mut self,
        color: Option<&ColorParams>,
        read: Read<'_>,
        prepared_planes: Option<PreparedPlanes>,
        tile_source: TileBindingKey,
    ) -> Result<Output, GpuError> {
        let output = match read {
            Read::Texture(target) => Output::Picture(Fill::of(target.texture())),
            Read::Planes(targets) => Output::Planes(match prepared_planes {
                Some(prepared) if prepared.tile_source == tile_source => prepared.fill,
                _ => self.plane_fill_cached(targets, tile_source)?,
            }),
            Read::Nothing | Read::Yuv | Read::Rgb => Output::None,
        };
        if let Some(color) = color {
            let bgra = matches!(output, Output::Picture(Fill::Copy { bgra: true }));
            self.prepare_color(color, bgra)?;
        }
        if let (Read::Texture(target), Output::Picture(Fill::Draw)) = (read, &output) {
            self.prepare_draw(target.texture().format())?;
        }
        Ok(output)
    }

    /// How the planes get into `targets`: stored by the inverse transform
    /// directly for [`PLANE_FORMAT_R16`] (requiring `STORAGE_BINDING` on every
    /// texture and view), or for [`PLANE_FORMAT`] stored where this decoder
    /// can store them and every texture and view allows `STORAGE_BINDING` and
    /// copied otherwise (decisions D41, D52).
    #[cfg_attr(not(test), allow(dead_code))]
    fn plane_fill(&self, targets: [&wgpu::TextureView; 3]) -> Result<PlaneFill, GpuError> {
        self.plane_fill_with_tiles(targets, TileBindingKey::SharedTileIds)
    }

    fn plane_fill_with_tiles(
        &self,
        targets: [&wgpu::TextureView; 3],
        tile_source: TileBindingKey,
    ) -> Result<PlaneFill, GpuError> {
        let format = targets[0].texture().format();
        if format == PLANE_FORMAT_R16 && self.fast.is_some() {
            return self.bind_fast_planes(targets, tile_source);
        }
        let [y, cb, cr] = targets;
        let build_bind_groups = |stage: &Stage, label: &str| {
            with_error_scope_kind(&self.device, || {
                let bind_groups: Box<[Option<wgpu::BindGroup>; DECOMPOSITION_LEVELS]> =
                    Box::new(std::array::from_fn(|index| {
                        let level = &self.idwt_stages[index];
                        level.writes_plane.then(|| {
                            if let Some(ll_f16) = &self.ll_f16 {
                                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: Some(label),
                                    layout: &stage.layout,
                                    entries: &[
                                        entry(0, &self.pyramid),
                                        entry(2, &level.params),
                                        texture(3, y),
                                        texture(4, cb),
                                        texture(5, cr),
                                        entry(6, ll_f16),
                                    ],
                                })
                            } else {
                                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: Some(label),
                                    layout: &stage.layout,
                                    entries: &[
                                        entry(0, &self.pyramid),
                                        entry(2, &level.params),
                                        texture(3, y),
                                        texture(4, cb),
                                        texture(5, cr),
                                    ],
                                })
                            }
                        })
                    }));
                PlaneFill::Store {
                    pipeline: stage.pipeline.clone(),
                    plane_y_full_pipeline: None,
                    plane_y_ll_pipeline: None,
                    plane_y_lh_pipeline: None,
                    ll_pipeline: None,
                    coarse_pipeline: None,
                    coarse_f16_pipeline: None,
                    mixed_pipeline: None,
                    l1_ll_pipeline: None,
                    l1_lh_pipeline: None,
                    l1_full_pipeline: None,
                    plane_y_masked_bind_group: None,
                    l1_masked_bind_group: None,
                    bind_groups,
                    fast_tiles: false,
                }
            })
        };

        if format == PLANE_FORMAT_R16 {
            let stage = self.r16_plane_pipeline.get_buffer(
                &self.device,
                self.pipeline_cache.as_ref(),
                self.shader_f16,
            )?;
            return build_bind_groups(&stage, "idwt planes r16").map_err(|error| match error {
                ScopedError::Validation(message) => GpuError::Texture(format!(
                    "a target view is unsuitable for 16-bit plane stores: {message}"
                )),
                ScopedError::Device(error) => error,
            });
        }

        let storage = wgpu::TextureUsages::STORAGE_BINDING;
        let all_storage = self.stores_planes()
            && targets
                .iter()
                .all(|target| target.texture().usage().contains(storage));
        if !all_storage {
            return Ok(PlaneFill::Copy);
        }
        let all_copy = targets.iter().all(|target| {
            target
                .texture()
                .usage()
                .contains(wgpu::TextureUsages::COPY_DST)
        });

        if self.texture_idwt && self.fast.is_some() {
            let stages = self.r16_plane_pipeline.get_r8_texture(
                &self.device,
                self.pipeline_cache.as_ref(),
                self.native_f16,
                self.subgroup_quads,
                self.texture_wg128,
            )?;
            let coarse_stages = self.r16_plane_pipeline.get_texture_coarse(
                &self.device,
                self.pipeline_cache.as_ref(),
                self.native_f16,
                self.subgroup_quads,
                self.texture_wg128,
            )?;
            let yuv420_plane_y = self.assembler.layout().chroma() == ChromaSubsampling::Yuv420;
            let (plane_stage, plane_ll_stage, plane_full_stage) = if yuv420_plane_y {
                (
                    &stages.plane_y,
                    Some(&stages.plane_y_ll),
                    Some(&stages.plane_y_full),
                )
            } else {
                (&stages.plane, None, None)
            };
            return match self.bind_texture_planes(
                &stages.ll_out,
                plane_stage,
                plane_ll_stage,
                yuv420_plane_y
                    .then_some(stages.plane_y_lh.as_ref())
                    .flatten(),
                plane_full_stage,
                &stages.mixed,
                yuv420_plane_y
                    .then_some(stages.l1_ll_mixed.as_ref())
                    .flatten(),
                yuv420_plane_y
                    .then_some(stages.l1_lh_mixed.as_ref())
                    .flatten(),
                yuv420_plane_y
                    .then_some(stages.l1_full_mixed.as_ref())
                    .flatten(),
                &coarse_stages,
                targets,
                yuv420_plane_y,
                tile_source,
            ) {
                Ok(fill) => Ok(fill),
                Err(ScopedError::Validation(_)) if all_copy => Ok(PlaneFill::Copy),
                Err(ScopedError::Validation(message)) => Err(GpuError::Texture(format!(
                    "a target view is unsuitable for plane stores: {message}"
                ))),
                Err(ScopedError::Device(error)) => Err(error),
            };
        }

        let Some(stage) = self.idwt_planes.as_deref() else {
            return Ok(PlaneFill::Copy);
        };
        match build_bind_groups(stage, "idwt planes") {
            Ok(fill) => Ok(fill),
            Err(ScopedError::Validation(_)) if all_copy => Ok(PlaneFill::Copy),
            Err(ScopedError::Validation(message)) => Err(GpuError::Texture(format!(
                "a target view is unsuitable for plane stores: {message}"
            ))),
            Err(ScopedError::Device(error)) => Err(error),
        }
    }

    /// [`plane_fill`](Self::plane_fill), reusing the fast inverse transform's
    /// bind groups when `(targets, tile_source)` match a cached entry.
    fn plane_fill_cached(
        &mut self,
        targets: [&wgpu::TextureView; 3],
        tile_source: TileBindingKey,
    ) -> Result<Arc<PlaneFill>, GpuError> {
        if let Some(cached) = self.fast.as_ref().and_then(|fast| {
            fast.cached_planes.iter().find(|entry| {
                entry.tile_source == tile_source
                    && entry.views[0] == *targets[0]
                    && entry.views[1] == *targets[1]
                    && entry.views[2] == *targets[2]
            })
        }) {
            return Ok(Arc::clone(&cached.fill));
        }
        let fill = Arc::new(self.plane_fill_with_tiles(targets, tile_source)?);
        if let PlaneFill::Store {
            fast_tiles: true, ..
        } = *fill
        {
            if let Some(fast) = &mut self.fast {
                if let TileBindingKey::UmaSlot {
                    slot_index,
                    generation,
                } = tile_source
                {
                    fast.cached_planes.retain(|entry| {
                        !matches!(
                            entry.tile_source,
                            TileBindingKey::UmaSlot {
                                slot_index: s,
                                generation: g,
                            } if s == slot_index && g != generation
                        )
                    });
                }
                if fast.cached_planes.len() >= MAX_CACHED_PLANES {
                    fast.cached_planes.remove(0);
                }
                fast.cached_planes.push(CachedPlanes {
                    views: targets.map(Clone::clone),
                    tile_source,
                    fill: Arc::clone(&fill),
                });
            }
        }
        Ok(fill)
    }

    /// Bind groups for every level of the fast 16-bit inverse transform.
    ///
    /// Levels that do not write a plane still bind a group, aimed at 1×1
    /// stand-in textures, because the pipeline's plane bindings are always
    /// there. Every level reads the quad buffers: a coarser level writes the
    /// lowpass the next finer level reads.
    fn bind_fast_planes(
        &self,
        targets: [&wgpu::TextureView; 3],
        tile_source: TileBindingKey,
    ) -> Result<PlaneFill, GpuError> {
        if self.texture_idwt {
            let texture_stages = self.r16_plane_pipeline.get_texture(
                &self.device,
                self.pipeline_cache.as_ref(),
                self.native_f16,
                self.subgroup_quads,
                self.texture_wg128,
            )?;
            let coarse_stages = self.r16_plane_pipeline.get_texture_coarse(
                &self.device,
                self.pipeline_cache.as_ref(),
                self.native_f16,
                self.subgroup_quads,
                self.texture_wg128,
            )?;
            let yuv420_plane_y = self.assembler.layout().chroma() == ChromaSubsampling::Yuv420;
            let active_plane_stage = if yuv420_plane_y {
                &texture_stages.plane_y
            } else {
                &texture_stages.plane
            };
            let active_plane_ll_stage = yuv420_plane_y.then_some(&texture_stages.plane_y_ll);
            let active_plane_full_stage = yuv420_plane_y.then_some(&texture_stages.plane_y_full);
            return self
                .bind_texture_planes(
                    &texture_stages.ll_out,
                    active_plane_stage,
                    active_plane_ll_stage,
                    yuv420_plane_y
                        .then_some(texture_stages.plane_y_lh.as_ref())
                        .flatten(),
                    active_plane_full_stage,
                    &texture_stages.mixed,
                    yuv420_plane_y
                        .then_some(texture_stages.l1_ll_mixed.as_ref())
                        .flatten(),
                    yuv420_plane_y
                        .then_some(texture_stages.l1_lh_mixed.as_ref())
                        .flatten(),
                    yuv420_plane_y
                        .then_some(texture_stages.l1_full_mixed.as_ref())
                        .flatten(),
                    &coarse_stages,
                    targets,
                    yuv420_plane_y,
                    tile_source,
                )
                .map_err(|error| match error {
                    ScopedError::Validation(message) => GpuError::Texture(format!(
                        "a target view is unsuitable for 16-bit plane stores: {message}"
                    )),
                    ScopedError::Device(error) => error,
                });
        }
        let stage = self.r16_plane_pipeline.get_buffer(
            &self.device,
            self.pipeline_cache.as_ref(),
            self.shader_f16,
        )?;
        let fast = self.fast.as_ref().expect("fast r16 tiles");
        let (tile_buffer, tile_base_offset) = match tile_source {
            TileBindingKey::SharedTileIds => (&fast.tile_ids, 0),
            TileBindingKey::UmaSlot { slot_index, .. } => {
                let slot = self.uploads.slot(slot_index);
                (slot.storage_buffer(), slot.tiles_offset)
            }
        };
        let [y, cb, cr] = targets;
        let planes = [y, cb, cr];
        with_error_scope_kind(&self.device, || {
            let bind_groups = Box::new(std::array::from_fn(|index| {
                let level = &self.idwt_stages[index];
                let views = if level.writes_plane {
                    planes
                } else {
                    fast.dummy_views
                        .as_ref()
                        .expect("r16 dummy views exist when r16_planes is enabled")
                        .each_ref()
                };
                let region = &fast.regions[index];
                Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("idwt planes r16"),
                    layout: &stage.layout,
                    entries: &[
                        entry(0, &self.pyramid),
                        entry(2, &fast.quad_params[index]),
                        texture(3, views[0]),
                        texture(4, views[1]),
                        texture(5, views[2]),
                        entry(6, &fast.quads_f16),
                        entry(7, &fast.quads_f32),
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: tile_buffer,
                                offset: tile_base_offset + region.offset,
                                size: std::num::NonZeroU64::new(region.size),
                            }),
                        },
                    ],
                }))
            }));
            PlaneFill::Store {
                pipeline: stage.pipeline.clone(),
                plane_y_full_pipeline: None,
                plane_y_ll_pipeline: None,
                plane_y_lh_pipeline: None,
                ll_pipeline: None,
                coarse_pipeline: None,
                coarse_f16_pipeline: None,
                mixed_pipeline: None,
                l1_ll_pipeline: None,
                l1_lh_pipeline: None,
                l1_full_pipeline: None,
                plane_y_masked_bind_group: None,
                l1_masked_bind_group: None,
                bind_groups,
                fast_tiles: true,
            }
        })
        .map_err(|error| match error {
            ScopedError::Validation(message) => GpuError::Texture(format!(
                "a target view is unsuitable for 16-bit plane stores: {message}"
            )),
            ScopedError::Device(error) => error,
        })
    }

    /// Bind groups for the split-precision texture inverse.
    ///
    /// Coarse levels (`decomposition > TEXTURE_FP16_LEVELS`) sample `coded_f32`
    /// and ping-pong `lowpass_f32` in full f32 precision. Level 2 lifts in f32
    /// from `lowpass_f32` and `coded_f16` and stores `rgba16float` into
    /// `lowpass_f16_l2`. Fine levels sample `coded_f16`: level 1 consumes
    /// `lowpass_f16_l2` and writes `lowpass_f16` (plus chroma planes in YUV420
    /// via `mixed_stage`), and level 0 consumes `lowpass_f16` and stores
    /// directly into the target planes.
    #[allow(clippy::too_many_arguments)]
    fn bind_texture_planes(
        &self,
        ll_stage: &Stage,
        plane_stage: &Stage,
        plane_ll_stage: Option<&Stage>,
        plane_lh_stage: Option<&Stage>,
        plane_full_stage: Option<&Stage>,
        mixed_stage: &Stage,
        l1_ll_stage: Option<&Stage>,
        l1_lh_stage: Option<&Stage>,
        l1_full_stage: Option<&Stage>,
        coarse_stages: &CoarseTextureStages,
        targets: [&wgpu::TextureView; 3],
        yuv420_plane_y: bool,
        tile_source: TileBindingKey,
    ) -> Result<PlaneFill, ScopedError> {
        let fast = self.fast.as_ref().expect("fast tiles");
        let images = fast.texture.as_ref().expect("texture idwt images");
        let (tile_buffer, tile_base_offset) = match tile_source {
            TileBindingKey::SharedTileIds => (&fast.tile_ids, 0),
            TileBindingKey::UmaSlot { slot_index, .. } => {
                let slot = self.uploads.slot(slot_index);
                (slot.storage_buffer(), slot.tiles_offset)
            }
        };
        let planes = targets;
        with_error_scope_kind(&self.device, || {
            let bind_groups = Box::new(std::array::from_fn(|index| {
                let level = &self.idwt_stages[index];
                let region = &fast.regions[index];
                let decomposition = DECOMPOSITION_LEVELS - 1 - index;
                let tile_binding = wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: tile_buffer,
                        offset: tile_base_offset + region.offset,
                        size: std::num::NonZeroU64::new(region.size),
                    }),
                };
                if decomposition >= TEXTURE_FP16_LEVELS {
                    let ll_in = if index == 0 {
                        &images.dummy_sampled
                    } else {
                        &images.lowpass_f32_view[(index - 1) % 2]
                    };
                    let (ll_out, stage_layout, label) = if decomposition == TEXTURE_FP16_LEVELS {
                        (
                            &images.lowpass_f16_l2_view,
                            &coarse_stages.f16_out.layout,
                            "idwt texture f32 to f16",
                        )
                    } else {
                        (
                            &images.lowpass_f32_view[index % 2],
                            &coarse_stages.f32_out.layout,
                            "idwt texture f32",
                        )
                    };
                    let coded = if decomposition < CODED_FP16_LEVELS {
                        &images.coded_f16_view
                    } else {
                        &images.coded_f32_view
                    };
                    Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(label),
                        layout: stage_layout,
                        entries: &[
                            entry(2, &fast.quad_params[index]),
                            tile_binding,
                            texture(10, coded),
                            texture(11, ll_in),
                            texture(12, ll_out),
                            entry(13, &images.tex_params[index]),
                        ],
                    }))
                } else if decomposition == 0 {
                    let entries: &[wgpu::BindGroupEntry<'_>] = if yuv420_plane_y {
                        &[
                            entry(2, &fast.quad_params[index]),
                            texture(3, planes[0]),
                            tile_binding,
                            texture(10, &images.coded_f16_view),
                            texture(11, &images.lowpass_f16_view),
                            entry(13, &images.tex_params[index]),
                        ]
                    } else {
                        &[
                            entry(2, &fast.quad_params[index]),
                            texture(3, planes[0]),
                            texture(4, planes[1]),
                            texture(5, planes[2]),
                            tile_binding,
                            texture(10, &images.coded_f16_view),
                            texture(11, &images.lowpass_f16_view),
                            entry(13, &images.tex_params[index]),
                        ]
                    };
                    Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("idwt texture plane"),
                        layout: &plane_stage.layout,
                        entries,
                    }))
                } else if level.writes_plane {
                    // YUV420 level 1 writes Y lowpass into `lowpass_f16` and
                    // chroma directly to target planes.
                    Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("idwt texture"),
                        layout: &mixed_stage.layout,
                        entries: &[
                            entry(2, &fast.quad_params[index]),
                            texture(3, planes[0]),
                            texture(4, planes[1]),
                            texture(5, planes[2]),
                            tile_binding,
                            texture(10, &images.coded_f16_view),
                            texture(11, &images.lowpass_f16_l2_view),
                            texture(12, &images.lowpass_f16_view),
                            entry(13, &images.tex_params[index]),
                        ],
                    }))
                } else {
                    Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("idwt texture ll"),
                        layout: &ll_stage.layout,
                        entries: &[
                            entry(2, &fast.quad_params[index]),
                            tile_binding,
                            texture(10, &images.coded_f16_view),
                            texture(11, &images.lowpass_f16_l2_view),
                            texture(12, &images.lowpass_f16_view),
                            entry(13, &images.tex_params[index]),
                        ],
                    }))
                }
            }));
            let plane_y_masked_bind_group = yuv420_plane_y.then(|| {
                let l0_index = DECOMPOSITION_LEVELS - 1;
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("idwt texture plane y masked"),
                    layout: &plane_stage.layout,
                    entries: &[
                        entry(2, &fast.quad_params[l0_index]),
                        texture(3, planes[0]),
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: tile_buffer,
                                offset: tile_base_offset + fast.l0_masked_region.offset,
                                size: std::num::NonZeroU64::new(fast.l0_masked_region.size),
                            }),
                        },
                        texture(10, &images.coded_f16_view),
                        texture(11, &images.lowpass_f16_view),
                        entry(13, &images.tex_params[l0_index]),
                    ],
                })
            });
            let l1_masked_bind_group = (yuv420_plane_y && self.texture_wg128).then(|| {
                let l1_index = DECOMPOSITION_LEVELS - 2;
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("idwt texture l1 masked"),
                    layout: &mixed_stage.layout,
                    entries: &[
                        entry(2, &fast.quad_params[l1_index]),
                        texture(3, planes[0]),
                        texture(4, planes[1]),
                        texture(5, planes[2]),
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: tile_buffer,
                                offset: tile_base_offset + fast.l1_masked_region.offset,
                                size: std::num::NonZeroU64::new(fast.l1_masked_region.size),
                            }),
                        },
                        texture(10, &images.coded_f16_view),
                        texture(11, &images.lowpass_f16_l2_view),
                        texture(12, &images.lowpass_f16_view),
                        entry(13, &images.tex_params[l1_index]),
                    ],
                })
            });
            PlaneFill::Store {
                pipeline: plane_stage.pipeline.clone(),
                plane_y_full_pipeline: plane_full_stage.map(|stage| stage.pipeline.clone()),
                plane_y_ll_pipeline: plane_ll_stage.map(|stage| stage.pipeline.clone()),
                plane_y_lh_pipeline: plane_lh_stage.map(|stage| stage.pipeline.clone()),
                ll_pipeline: Some(ll_stage.pipeline.clone()),
                coarse_pipeline: Some(coarse_stages.f32_out.pipeline.clone()),
                coarse_f16_pipeline: Some(coarse_stages.f16_out.pipeline.clone()),
                mixed_pipeline: Some(mixed_stage.pipeline.clone()),
                l1_ll_pipeline: l1_ll_stage.map(|stage| stage.pipeline.clone()),
                l1_lh_pipeline: l1_lh_stage.map(|stage| stage.pipeline.clone()),
                l1_full_pipeline: l1_full_stage.map(|stage| stage.pipeline.clone()),
                plane_y_masked_bind_group,
                l1_masked_bind_group,
                bind_groups,
                fast_tiles: true,
            }
        })
    }

    /// Cached fast 8-bit `self.packed` texture-inverse bind groups keyed by
    /// `tile_source`.
    fn packed_fill_cached(
        &mut self,
        tile_source: TileBindingKey,
    ) -> Result<Arc<PlaneFill>, GpuError> {
        if let Some((_, fill)) = self.fast.as_ref().and_then(|fast| {
            fast.cached_packed
                .iter()
                .find(|(key, _)| *key == tile_source)
        }) {
            return Ok(Arc::clone(fill));
        }
        let packed_stages = self.r16_plane_pipeline.get_packed_texture(
            &self.device,
            self.pipeline_cache.as_ref(),
            self.native_f16,
            self.subgroup_quads,
            self.texture_wg128,
        )?;
        let coarse_stages = self.r16_plane_pipeline.get_texture_coarse(
            &self.device,
            self.pipeline_cache.as_ref(),
            self.native_f16,
            self.subgroup_quads,
            self.texture_wg128,
        )?;
        let yuv420_plane_y = self.assembler.layout().chroma() == ChromaSubsampling::Yuv420;
        let fill = Arc::new(self.bind_packed_texture(
            &packed_stages,
            &coarse_stages,
            yuv420_plane_y,
            tile_source,
        )?);
        if let Some(fast) = &mut self.fast {
            if let TileBindingKey::UmaSlot {
                slot_index,
                generation,
            } = tile_source
            {
                fast.cached_packed.retain(|(key, _)| {
                    !matches!(
                        *key,
                        TileBindingKey::UmaSlot {
                            slot_index: s,
                            generation: g,
                        } if s == slot_index && g != generation
                    )
                });
            }
            if fast.cached_packed.len() >= MAX_CACHED_PLANES {
                fast.cached_packed.remove(0);
            }
            fast.cached_packed.push((tile_source, Arc::clone(&fill)));
        }
        Ok(fill)
    }

    fn bind_packed_texture(
        &self,
        stages: &PackedTextureStages,
        coarse_stages: &CoarseTextureStages,
        yuv420_plane_y: bool,
        tile_source: TileBindingKey,
    ) -> Result<PlaneFill, GpuError> {
        let fast = self.fast.as_ref().expect("fast tiles");
        let images = fast.texture.as_ref().expect("texture idwt images");
        let (tile_buffer, tile_base_offset) = match tile_source {
            TileBindingKey::SharedTileIds => (&fast.tile_ids, 0),
            TileBindingKey::UmaSlot { slot_index, .. } => {
                let slot = self.uploads.slot(slot_index);
                (slot.storage_buffer(), slot.tiles_offset)
            }
        };
        let active_plane_stage = if yuv420_plane_y {
            &stages.plane_y
        } else {
            &stages.plane_packed
        };
        with_error_scope(&self.device, || {
            let bind_groups = Box::new(std::array::from_fn(|index| {
                let level = &self.idwt_stages[index];
                let region = &fast.regions[index];
                let decomposition = DECOMPOSITION_LEVELS - 1 - index;
                let tile_binding = wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: tile_buffer,
                        offset: tile_base_offset + region.offset,
                        size: std::num::NonZeroU64::new(region.size),
                    }),
                };
                if decomposition >= TEXTURE_FP16_LEVELS {
                    let ll_in = if index == 0 {
                        &images.dummy_sampled
                    } else {
                        &images.lowpass_f32_view[(index - 1) % 2]
                    };
                    let (ll_out, stage_layout, label) = if decomposition == TEXTURE_FP16_LEVELS {
                        (
                            &images.lowpass_f16_l2_view,
                            &coarse_stages.f16_out.layout,
                            "idwt packed texture f32 to f16",
                        )
                    } else {
                        (
                            &images.lowpass_f32_view[index % 2],
                            &coarse_stages.f32_out.layout,
                            "idwt packed texture f32",
                        )
                    };
                    let coded = if decomposition < CODED_FP16_LEVELS {
                        &images.coded_f16_view
                    } else {
                        &images.coded_f32_view
                    };
                    Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(label),
                        layout: stage_layout,
                        entries: &[
                            entry(2, &fast.quad_params[index]),
                            tile_binding,
                            texture(10, coded),
                            texture(11, ll_in),
                            texture(12, ll_out),
                            entry(13, &images.tex_params[index]),
                        ],
                    }))
                } else if decomposition == 0 {
                    Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("idwt packed texture plane"),
                        layout: &active_plane_stage.layout,
                        entries: &[
                            entry(1, &self.packed),
                            entry(2, &fast.quad_params[index]),
                            tile_binding,
                            texture(10, &images.coded_f16_view),
                            texture(11, &images.lowpass_f16_view),
                            entry(13, &images.tex_params[index]),
                        ],
                    }))
                } else if level.writes_plane {
                    Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("idwt packed texture mixed"),
                        layout: &stages.mixed.layout,
                        entries: &[
                            entry(1, &self.packed),
                            entry(2, &fast.quad_params[index]),
                            tile_binding,
                            texture(10, &images.coded_f16_view),
                            texture(11, &images.lowpass_f16_l2_view),
                            texture(12, &images.lowpass_f16_view),
                            entry(13, &images.tex_params[index]),
                        ],
                    }))
                } else {
                    Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("idwt packed texture ll"),
                        layout: &stages.ll_out.layout,
                        entries: &[
                            entry(2, &fast.quad_params[index]),
                            tile_binding,
                            texture(10, &images.coded_f16_view),
                            texture(11, &images.lowpass_f16_l2_view),
                            texture(12, &images.lowpass_f16_view),
                            entry(13, &images.tex_params[index]),
                        ],
                    }))
                }
            }));
            let plane_y_masked_bind_group = yuv420_plane_y.then(|| {
                let l0_index = DECOMPOSITION_LEVELS - 1;
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("idwt packed texture plane y masked"),
                    layout: &active_plane_stage.layout,
                    entries: &[
                        entry(1, &self.packed),
                        entry(2, &fast.quad_params[l0_index]),
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: tile_buffer,
                                offset: tile_base_offset + fast.l0_masked_region.offset,
                                size: std::num::NonZeroU64::new(fast.l0_masked_region.size),
                            }),
                        },
                        texture(10, &images.coded_f16_view),
                        texture(11, &images.lowpass_f16_view),
                        entry(13, &images.tex_params[l0_index]),
                    ],
                })
            });
            let l1_masked_bind_group = (yuv420_plane_y && self.texture_wg128).then(|| {
                let l1_index = DECOMPOSITION_LEVELS - 2;
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("idwt packed texture l1 masked"),
                    layout: &stages.mixed.layout,
                    entries: &[
                        entry(1, &self.packed),
                        entry(2, &fast.quad_params[l1_index]),
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: tile_buffer,
                                offset: tile_base_offset + fast.l1_masked_region.offset,
                                size: std::num::NonZeroU64::new(fast.l1_masked_region.size),
                            }),
                        },
                        texture(10, &images.coded_f16_view),
                        texture(11, &images.lowpass_f16_l2_view),
                        texture(12, &images.lowpass_f16_view),
                        entry(13, &images.tex_params[l1_index]),
                    ],
                })
            });
            PlaneFill::Store {
                pipeline: active_plane_stage.pipeline.clone(),
                plane_y_full_pipeline: yuv420_plane_y.then(|| stages.plane_y_full.pipeline.clone()),
                plane_y_ll_pipeline: yuv420_plane_y.then(|| stages.plane_y_ll.pipeline.clone()),
                plane_y_lh_pipeline: yuv420_plane_y
                    .then(|| stages.plane_y_lh.as_ref().map(|s| s.pipeline.clone()))
                    .flatten(),
                ll_pipeline: Some(stages.ll_out.pipeline.clone()),
                coarse_pipeline: Some(coarse_stages.f32_out.pipeline.clone()),
                coarse_f16_pipeline: Some(coarse_stages.f16_out.pipeline.clone()),
                mixed_pipeline: Some(stages.mixed.pipeline.clone()),
                l1_ll_pipeline: yuv420_plane_y
                    .then(|| stages.l1_ll_mixed.as_ref().map(|s| s.pipeline.clone()))
                    .flatten(),
                l1_lh_pipeline: yuv420_plane_y
                    .then(|| stages.l1_lh_mixed.as_ref().map(|s| s.pipeline.clone()))
                    .flatten(),
                l1_full_pipeline: yuv420_plane_y
                    .then(|| stages.l1_full_mixed.as_ref().map(|s| s.pipeline.clone()))
                    .flatten(),
                plane_y_masked_bind_group,
                l1_masked_bind_group,
                bind_groups,
                fast_tiles: true,
            }
        })
    }

    fn fast_target_kind(
        &self,
        read: Read<'_>,
        prepared_planes: Option<&PlaneFill>,
    ) -> FastTargetKind {
        let Some(_) = self.fast else {
            return FastTargetKind::None;
        };
        match read {
            Read::Yuv => FastTargetKind::None,
            Read::Planes(targets) => {
                if targets[0].texture().format() == PLANE_FORMAT_R16 {
                    FastTargetKind::R16Planes
                } else {
                    match prepared_planes {
                        Some(PlaneFill::Store {
                            fast_tiles: false, ..
                        }) => FastTargetKind::None,
                        Some(PlaneFill::Store {
                            fast_tiles: true, ..
                        }) => FastTargetKind::PlaneR8,
                        Some(PlaneFill::Copy) => {
                            if self.texture_idwt {
                                FastTargetKind::Packed
                            } else {
                                FastTargetKind::None
                            }
                        }
                        None => {
                            let stores_r8 = self.stores_planes()
                                && targets.iter().all(|t| {
                                    t.texture()
                                        .usage()
                                        .contains(wgpu::TextureUsages::STORAGE_BINDING)
                                });
                            if stores_r8 && self.texture_idwt {
                                FastTargetKind::PlaneR8
                            } else if !stores_r8 && self.texture_idwt {
                                FastTargetKind::Packed
                            } else {
                                FastTargetKind::None
                            }
                        }
                    }
                }
            }
            Read::Nothing | Read::Rgb | Read::Texture(_) => {
                if self.texture_idwt {
                    FastTargetKind::Packed
                } else {
                    FastTargetKind::None
                }
            }
        }
    }

    /// Rewrites the tile lists the fast inverse transform dispatches and stages
    /// the slice to copy onto `fast.tile_ids` during command encoding.
    ///
    /// A repeated payload keeps the tile it already painted. A concealed frame
    /// redraws every tile with all bands active; a full un-concealed frame
    /// masks out absent detail bands per tile in a single buffer write.
    fn prepare_fast_tiles(
        &mut self,
        target_kind: FastTargetKind,
        conceal: bool,
        write_direct: bool,
    ) {
        let texture_idwt = self.texture_idwt;
        let is_shared = self.uploads.is_shared();
        let direct_slot = write_direct.then_some(self.direct_slot).flatten();
        let direct_slot_gen = direct_slot.map(|idx| self.uploads.slot(idx).storage_generation);
        let Some(fast) = self.fast.as_mut() else {
            return;
        };
        if fast.last_target != target_kind {
            fast.cull.forget();
            fast.last_target = target_kind;
        }
        fast.tile_upload = TileUploadSource::None;
        fast.frame_tile_mode = FrameTileMode::None;
        fast.tile_copies.clear();
        if target_kind == FastTargetKind::None {
            return;
        }
        let layout = self.assembler.layout();
        let all_blocks_present = self.assembler.received_blocks() == layout.block_count();
        let split_l0_y = texture_idwt && layout.chroma() == ChromaSubsampling::Yuv420;
        let change = {
            let frame = if let Some(slot_idx) = direct_slot {
                let words = self
                    .uploads
                    .slot_payload_words(slot_idx, self.assembler.payload_len())
                    .expect("direct UMA slot payload aligned");
                self.assembler.frame_with_payload(words)
            } else {
                self.assembler.frame()
            };
            let mut change = fast.cull.observe_frame(
                layout.block_count(),
                frame.block_offsets(),
                frame.payload(),
            );
            if conceal {
                change.force_full = true;
                fast.cull.forget();
            }
            change
        };
        let mut direct_tiles =
            direct_slot.and_then(|slot_idx| self.uploads.slot_tiles_mut(slot_idx));
        let l0_full = fast.full_counts[DECOMPOSITION_LEVELS - 1];
        if conceal || (change.force_full && all_blocks_present) {
            fast.counts = fast.full_counts;
            fast.l0_full_count = fast.full_l0_interior_count;
            fast.l0_masked_count = fast.full_l0_border_count;
            fast.l0_ll_count = 0;
            fast.l0_lh_count = 0;
            fast.l1_full_count = 0;
            fast.l1_masked_count = 0;
            fast.l1_ll_count = 0;
            fast.l1_lh_count = 0;
            fast.wg128_half_mode = false;
            fast.frame_tile_mode = FrameTileMode::Full;
            let push_full_copies = |tile_copies: &mut Vec<(u64, u64, u64)>,
                                    base_words_len: usize,
                                    l0_masked_offset: u64,
                                    full_l0_border_count: u32| {
                if base_words_len > 0 {
                    tile_copies.push((0, 0, base_words_len as u64 * 4));
                }
                if full_l0_border_count > 0 {
                    tile_copies.push((
                        l0_masked_offset,
                        l0_masked_offset,
                        u64::from(full_l0_border_count) * 4,
                    ));
                }
            };
            if let (Some(slot_idx), Some(slot_gen)) = (direct_slot, direct_slot_gen) {
                if !fast.is_slot_full(slot_idx, slot_gen) {
                    match direct_tiles.as_deref_mut() {
                        Some(dst) if dst.len() >= fast.full_words.len() => {
                            dst[..fast.full_words.len()].copy_from_slice(&fast.full_words);
                            fast.mark_slot_full(slot_idx, slot_gen);
                            fast.tile_upload = TileUploadSource::Direct(fast.full_words.len());
                        }
                        _ => {
                            fast.tile_upload = TileUploadSource::Full;
                        }
                    }
                    push_full_copies(
                        &mut fast.tile_copies,
                        fast.base_words_len,
                        fast.l0_masked_region.offset,
                        fast.full_l0_border_count,
                    );
                }
            } else if (!is_shared || !write_direct) && !fast.gpu_full {
                fast.tile_upload = TileUploadSource::Full;
                push_full_copies(
                    &mut fast.tile_copies,
                    fast.base_words_len,
                    fast.l0_masked_region.offset,
                    fast.full_l0_border_count,
                );
            }
        } else if change.force_full {
            fast.frame_tile_mode = FrameTileMode::Sparse;
            let base_words_len = fast.base_words_len;
            let l0_masked_word_offset = (fast.l0_masked_region.offset / 4) as usize;
            let wg128_split = split_l0_y && self.texture_wg128;
            let needed_words = if wg128_split {
                ((fast.l1_masked_region.offset + fast.l1_masked_region.size) / 4) as usize
            } else if split_l0_y {
                l0_masked_word_offset + l0_full as usize
            } else {
                base_words_len
            };
            let (dst_words, wrote_direct) = match direct_tiles.as_deref_mut() {
                Some(dst) if dst.len() >= needed_words => (&mut dst[..needed_words], true),
                _ => {
                    fast.scratch_words.resize(needed_words, 0);
                    (&mut fast.scratch_words[..needed_words], false)
                }
            };
            let partition = cull::fill_full_ids_masked_partitioned(
                &self.next_dirty_mask,
                &fast.masked_spans,
                &fast.full_words,
                dst_words,
                &mut fast.block_masks,
                &mut fast.row_bufs,
                split_l0_y.then_some(l0_masked_word_offset),
            );
            fast.counts = fast.full_counts;
            fast.l0_lh_count = 0;
            fast.l1_full_count = 0;
            fast.l1_masked_count = 0;
            fast.l1_ll_count = 0;
            fast.l1_lh_count = 0;
            fast.wg128_half_mode = false;
            if wg128_split {
                let l0_index = DECOMPOSITION_LEVELS - 1;
                let l0_start = (fast.regions[l0_index].offset / 4) as usize;
                let l0_pairs = l0_full as usize;
                let l0_cap = (fast.regions[l0_index].size / 4) as usize;
                fast.pair_scratch.clear();
                fast.pair_scratch
                    .extend_from_slice(&dst_words[l0_start..l0_start + partition.full as usize]);
                fast.pair_scratch.extend_from_slice(
                    &dst_words[l0_start + l0_pairs - partition.ll as usize..l0_start + l0_pairs],
                );
                fast.pair_scratch.extend_from_slice(
                    &dst_words
                        [l0_masked_word_offset..l0_masked_word_offset + partition.masked as usize],
                );
                let layout = self.assembler.layout();
                let (l0_bw, l0_bh) = layout.level_size(0);
                let (l0_pw, l0_ph) = layout.plane_size(Component::Y);
                let (l0_f, l0_ll, l0_m, l0_lh) = expand_wg128_halves(
                    &fast.pair_scratch,
                    dst_words,
                    l0_start,
                    l0_masked_word_offset,
                    l0_cap,
                    2 * l0_bw,
                    2 * l0_bh,
                    l0_pw,
                    l0_ph,
                );
                fast.l0_full_count = l0_f;
                fast.l0_ll_count = l0_ll;
                fast.l0_masked_count = l0_m;
                fast.l0_lh_count = l0_lh;

                let l1_index = DECOMPOSITION_LEVELS - 2;
                let l1_start = (fast.regions[l1_index].offset / 4) as usize;
                let l1_pairs = fast.full_counts[l1_index] as usize;
                let l1_cap = (fast.regions[l1_index].size / 4) as usize;
                let l1_masked_word_offset = (fast.l1_masked_region.offset / 4) as usize;
                let (l1_bw, l1_bh) = layout.level_size(1);
                let (l1_pw, l1_ph) = layout.plane_size(Component::Cb);
                fast.pair_scratch.clear();
                fast.pair_scratch
                    .extend_from_slice(&dst_words[l1_start..l1_start + l1_pairs]);
                let (l1_f, l1_ll, l1_m, l1_lh) = expand_wg128_halves(
                    &fast.pair_scratch,
                    dst_words,
                    l1_start,
                    l1_masked_word_offset,
                    l1_cap,
                    2 * l1_bw,
                    2 * l1_bh,
                    l1_pw,
                    l1_ph,
                );
                fast.l1_full_count = l1_f;
                fast.l1_ll_count = l1_ll;
                fast.l1_masked_count = l1_m;
                fast.l1_lh_count = l1_lh;
                fast.wg128_half_mode = true;
            } else if split_l0_y {
                fast.l0_full_count = partition.full;
                fast.l0_masked_count = partition.masked;
                fast.l0_ll_count = partition.ll;
            } else {
                fast.l0_full_count = l0_full;
                fast.l0_masked_count = 0;
                fast.l0_ll_count = 0;
            }
            if wrote_direct {
                if let Some(slot_idx) = direct_slot {
                    fast.clear_slot_full(slot_idx);
                }
            }
            let copy_words = if wg128_split {
                if base_words_len > 0 {
                    fast.tile_copies.push((0, 0, base_words_len as u64 * 4));
                }
                if fast.l0_masked_count > 0 || fast.l0_lh_count > 0 {
                    fast.tile_copies.push((
                        fast.l0_masked_region.offset,
                        fast.l0_masked_region.offset,
                        fast.l0_masked_region.size,
                    ));
                }
                if fast.l1_masked_count > 0 || fast.l1_lh_count > 0 {
                    fast.tile_copies.push((
                        fast.l1_masked_region.offset,
                        fast.l1_masked_region.offset,
                        fast.l1_masked_region.size,
                    ));
                }
                needed_words
            } else if split_l0_y && partition.masked > 0 {
                if base_words_len > 0 {
                    fast.tile_copies.push((0, 0, base_words_len as u64 * 4));
                }
                fast.tile_copies.push((
                    fast.l0_masked_region.offset,
                    fast.l0_masked_region.offset,
                    u64::from(partition.masked) * 4,
                ));
                l0_masked_word_offset + partition.masked as usize
            } else {
                if base_words_len > 0 {
                    fast.tile_copies.push((0, 0, base_words_len as u64 * 4));
                }
                base_words_len
            };
            fast.tile_upload = if wrote_direct {
                TileUploadSource::Direct(copy_words)
            } else {
                TileUploadSource::Scratch(copy_words)
            };
        } else if change.count == 0 {
            fast.counts = [0; DECOMPOSITION_LEVELS];
            fast.l0_full_count = 0;
            fast.l0_masked_count = 0;
            fast.l0_ll_count = 0;
            fast.l0_lh_count = 0;
            fast.l1_full_count = 0;
            fast.l1_masked_count = 0;
            fast.l1_ll_count = 0;
            fast.l1_lh_count = 0;
            fast.wg128_half_mode = false;
            fast.frame_tile_mode = FrameTileMode::Empty;
        } else {
            fast.frame_tile_mode = FrameTileMode::Sparse;
            let mut parent = None;
            let mut counts = [0u32; DECOMPOSITION_LEVELS];
            let uma_layout = is_shared;
            let tile_capacity_words = fast.tile_capacity_words;
            enum TileSink<'a> {
                Direct { buf: &'a mut [u32], len: usize },
                Scratch(&'a mut Vec<u32>),
            }
            impl TileSink<'_> {
                fn len(&self) -> usize {
                    match self {
                        Self::Direct { len, .. } => *len,
                        Self::Scratch(vec) => vec.len(),
                    }
                }
                fn push(&mut self, word: u32) {
                    match self {
                        Self::Direct { buf, len } => {
                            buf[*len] = word;
                            *len += 1;
                        }
                        Self::Scratch(vec) => vec.push(word),
                    }
                }
                fn extend_le(&mut self, words: &[u32]) {
                    match self {
                        Self::Direct { buf, len } => {
                            let end = *len + words.len();
                            for (dst, &src) in buf[*len..end].iter_mut().zip(words) {
                                *dst = src.to_le();
                            }
                            *len = end;
                        }
                        Self::Scratch(vec) => vec.extend(words.iter().map(|id| id.to_le())),
                    }
                }
                fn buf_mut(&mut self) -> &mut [u32] {
                    match self {
                        Self::Direct { buf, .. } => buf,
                        Self::Scratch(vec) => vec.as_mut_slice(),
                    }
                }
            }
            let min_direct_len = if uma_layout {
                tile_capacity_words
            } else {
                fast.base_words_len
            };
            let mut sink = match direct_tiles {
                Some(dst) if dst.len() >= min_direct_len => TileSink::Direct { buf: dst, len: 0 },
                _ => {
                    if uma_layout {
                        if fast.scratch_words.len() < tile_capacity_words {
                            fast.scratch_words.resize(tile_capacity_words, 0);
                        }
                    } else {
                        fast.scratch_words.clear();
                    }
                    TileSink::Scratch(&mut fast.scratch_words)
                }
            };
            let (pw, ph) = layout.plane_size(Component::Y);
            let mut l0_full_count = 0u32;
            let mut l0_masked_count = 0u32;
            let mut max_uma_words = 0usize;
            for (index, level) in (0..DECOMPOSITION_LEVELS).rev().enumerate() {
                let selected = cull::select_tiles(
                    layout,
                    level,
                    &change.bits,
                    parent.as_deref(),
                    None,
                    Some(&self.next_dirty_mask),
                );
                counts[index] = u32::try_from(selected.ids.len()).unwrap_or(u32::MAX);
                if !selected.ids.is_empty() {
                    if uma_layout {
                        let region_off = fast.regions[index].offset;
                        let region_word_off = (region_off / 4) as usize;
                        if split_l0_y && level == 0 {
                            let dst = sink.buf_mut();
                            let mut full_len = 0usize;
                            for &id in &selected.ids {
                                let raw = u32::from_le(id);
                                let tx = raw & 0xFFF;
                                let ty = (raw >> 16) & 0x1FF;
                                if (raw >> 30) == 0 && cull::is_interior_l0_tile(tx, ty, pw, ph) {
                                    dst[region_word_off + full_len] = id;
                                    full_len += 1;
                                }
                            }
                            if full_len > 0 {
                                fast.tile_copies.push((
                                    region_off,
                                    region_off,
                                    full_len as u64 * 4,
                                ));
                                l0_full_count = full_len as u32;
                                max_uma_words = max_uma_words.max(region_word_off + full_len);
                            }
                            let masked_off = fast.l0_masked_region.offset;
                            let masked_word_off = (masked_off / 4) as usize;
                            let mut masked_len = 0usize;
                            for &id in &selected.ids {
                                let raw = u32::from_le(id);
                                let tx = raw & 0xFFF;
                                let ty = (raw >> 16) & 0x1FF;
                                if (raw >> 30) != 0 || !cull::is_interior_l0_tile(tx, ty, pw, ph) {
                                    dst[masked_word_off + masked_len] = id;
                                    masked_len += 1;
                                }
                            }
                            if masked_len > 0 {
                                fast.tile_copies.push((
                                    masked_off,
                                    masked_off,
                                    masked_len as u64 * 4,
                                ));
                                l0_masked_count = masked_len as u32;
                                max_uma_words = max_uma_words.max(masked_word_off + masked_len);
                            }
                        } else {
                            let dst = sink.buf_mut();
                            let end = region_word_off + selected.ids.len();
                            for (d, &src) in dst[region_word_off..end].iter_mut().zip(&selected.ids)
                            {
                                *d = src.to_le();
                            }
                            fast.tile_copies.push((
                                region_off,
                                region_off,
                                selected.ids.len() as u64 * 4,
                            ));
                            max_uma_words = max_uma_words.max(end);
                        }
                    } else if split_l0_y && level == 0 {
                        let full_start = sink.len();
                        for &id in &selected.ids {
                            let raw = u32::from_le(id);
                            let tx = raw & 0xFFF;
                            let ty = (raw >> 16) & 0x1FF;
                            if (raw >> 30) == 0 && cull::is_interior_l0_tile(tx, ty, pw, ph) {
                                sink.push(id);
                            }
                        }
                        let full_len = sink.len() - full_start;
                        if full_len > 0 {
                            fast.tile_copies.push((
                                full_start as u64 * 4,
                                fast.regions[index].offset,
                                full_len as u64 * 4,
                            ));
                            l0_full_count = full_len as u32;
                        }
                        let masked_start = sink.len();
                        for &id in &selected.ids {
                            let raw = u32::from_le(id);
                            let tx = raw & 0xFFF;
                            let ty = (raw >> 16) & 0x1FF;
                            if (raw >> 30) != 0 || !cull::is_interior_l0_tile(tx, ty, pw, ph) {
                                sink.push(id);
                            }
                        }
                        let masked_len = sink.len() - masked_start;
                        if masked_len > 0 {
                            fast.tile_copies.push((
                                masked_start as u64 * 4,
                                fast.l0_masked_region.offset,
                                masked_len as u64 * 4,
                            ));
                            l0_masked_count = masked_len as u32;
                        }
                    } else {
                        let src_off = sink.len() as u64 * 4;
                        sink.extend_le(&selected.ids);
                        fast.tile_copies.push((
                            src_off,
                            fast.regions[index].offset,
                            selected.ids.len() as u64 * 4,
                        ));
                    }
                }
                parent = Some(selected.coverage);
            }
            let total_words = if uma_layout {
                max_uma_words
            } else {
                sink.len()
            };
            let wrote_direct = matches!(sink, TileSink::Direct { .. });
            if wrote_direct {
                if let Some(slot_idx) = direct_slot {
                    fast.clear_slot_full(slot_idx);
                }
            }
            let l0_count = counts[DECOMPOSITION_LEVELS - 1];
            fast.counts = counts;
            if split_l0_y {
                fast.l0_full_count = l0_full_count;
                fast.l0_masked_count = l0_masked_count;
            } else {
                fast.l0_full_count = l0_count;
                fast.l0_masked_count = 0;
            }
            fast.l0_ll_count = 0;
            fast.l0_lh_count = 0;
            fast.l1_full_count = 0;
            fast.l1_masked_count = 0;
            fast.l1_ll_count = 0;
            fast.l1_lh_count = 0;
            fast.wg128_half_mode = false;
            fast.tile_upload = if wrote_direct {
                TileUploadSource::Direct(total_words)
            } else {
                TileUploadSource::Scratch(total_words)
            };
        }
    }

    /// Records, after the passes, what `read` asks of textures, which
    /// [`prepare_output`](Self::prepare_output) made ready.
    fn encode_output(&self, encoder: &mut wgpu::CommandEncoder, read: Read<'_>, output: &Output) {
        match (read, output) {
            (Read::Texture(target), Output::Picture(fill)) => {
                self.encode_picture(encoder, target, *fill);
            }
            (Read::Planes(targets), Output::Planes(fill)) if matches!(**fill, PlaneFill::Copy) => {
                self.encode_plane_copies(encoder, targets);
            }
            _ => {}
        }
        // The textures end ready for sampling, where they allow it, so that a
        // caller on Vulkan knows their layout between decodes,
        // `SHADER_READ_ONLY_OPTIMAL` (decision D61). Elsewhere it changes
        // nothing that matters.
        let textures: [Option<&wgpu::Texture>; 3] = match read {
            Read::Texture(target) => [Some(target.texture()), None, None],
            Read::Planes(targets) => [
                Some(targets[0].texture()),
                Some(targets[1].texture()),
                Some(targets[2].texture()),
            ],
            Read::Nothing | Read::Yuv | Read::Rgb => return,
        };
        encoder.transition_resources(
            std::iter::empty(),
            textures
                .into_iter()
                .flatten()
                .filter(|texture| {
                    texture
                        .usage()
                        .contains(wgpu::TextureUsages::TEXTURE_BINDING)
                })
                .map(|texture| wgpu::TextureTransition {
                    texture,
                    selector: None,
                    state: wgpu::TextureUses::RESOURCE,
                }),
        );
    }

    /// Records the decode of the frame the assembler holds into `encoder`,
    /// its data uploaded through the queue (or directly into a mapped UMA slot
    /// when ready): the passes, with the colour conversion if `color` is
    /// given, and then what `read` asks of textures. The caller marks the frame
    /// decoded once that cannot fail any more.
    fn record_assembled(
        &mut self,
        color: Option<&ColorParams>,
        read: Read<'_>,
        prepared_planes: Option<PreparedPlanes>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), GpuError> {
        let conceal = self.will_conceal();
        let prepared_fill_ref = prepared_planes.as_ref().map(|p| &*p.fill);
        let target_kind = self.fast_target_kind(read, prepared_fill_ref);
        let use_quad = target_kind != FastTargetKind::None;
        self.prepare_dequant_work(use_quad, conceal, false);
        self.prepare_fast_tiles(target_kind, conceal, false);
        let prepared_upload = if let Some(prepared) = self.try_write_uma_for_record(conceal)? {
            self.encode_staging_copies(encoder, prepared);
            Some(prepared)
        } else {
            self.prepare_queue_write()?;
            self.upload(conceal)?;
            None
        };
        let tile_source = self.tile_binding_key_for_upload(prepared_upload);
        let output = self.prepare_output(color, read, prepared_planes, tile_source)?;
        let packed_fast = if target_kind == FastTargetKind::Packed {
            Some(self.packed_fill_cached(tile_source)?)
        } else {
            None
        };
        let conceal = self.prepare_concealment(0, use_quad)?;
        self.encode_passes(
            encoder,
            PassOptions {
                slot_index: 0,
                rgb: color.is_some(),
                conceal,
                queries: None,
                packed_fast: packed_fast.as_deref(),
                per_level_idwt: false,
            },
            &output,
        );
        self.encode_output(encoder, read, &output);
        Ok(())
    }

    /// Records the decode of the frame the assembler holds and submits it
    /// without waiting for it. On native backends this uses the upload ring
    /// (writing into a mapped UMA or staging slot before taking the queue turn)
    /// and schedules an asynchronous remap right after submission. On `wasm32`,
    /// where nothing may block, it falls back to `record_assembled`.
    fn submit_assembled(
        &mut self,
        color: Option<&ColorParams>,
        read: Read<'_>,
        prepared_planes: Option<PreparedPlanes>,
        hooks: Option<&mut dyn SubmissionHooks>,
    ) -> Result<(), GpuError> {
        self.check_device()?;
        self.compile_concealment()?;
        let conceal = self.will_conceal();
        let prepared_fill_ref = prepared_planes.as_ref().map(|p| &*p.fill);
        let target_kind = self.fast_target_kind(read, prepared_fill_ref);
        let use_quad = target_kind != FastTargetKind::None;
        self.prepare_dequant_work(use_quad, conceal, true);
        self.prepare_fast_tiles(target_kind, conceal, true);
        #[cfg(not(target_arch = "wasm32"))]
        let prepared_upload = Some(self.upload_mapped(true, conceal)?);
        #[cfg(target_arch = "wasm32")]
        let prepared_upload: Option<PreparedUpload> = None;
        let slot_index = prepared_upload.map_or(0, |p| p.slot_index);
        let tile_source = self.tile_binding_key_for_upload(prepared_upload);

        let turns = self.turns.clone();
        let mut recording = take_turn(turns.as_deref(), &self.device, &self.queue);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("decode"),
            });
        // Declared after the turn, so that it ends first, also on a panic:
        // no other submission, the turn's of wgpu's writes included, takes
        // what the hooks added and the call did not submit.
        let mut after = AfterSubmit {
            hooks,
            queue: self.queue.clone(),
            submitted: false,
        };
        let outcome = (|| {
            if self.uncaptured.has_error() {
                return Err(GpuError::Device(
                    self.uncaptured
                        .take()
                        .unwrap_or_else(|| "wgpu device error".to_owned()),
                ));
            }
            let output = self.prepare_output(color, read, prepared_planes, tile_source)?;
            let packed_fast = if target_kind == FastTargetKind::Packed {
                Some(self.packed_fill_cached(tile_source)?)
            } else {
                None
            };
            let conceal = self.prepare_concealment(slot_index, use_quad)?;
            if let Some(prepared) = prepared_upload {
                self.encode_staging_copies(&mut encoder, prepared);
            } else {
                self.prepare_queue_write()?;
                self.upload(conceal)?;
            }
            self.encode_passes(
                &mut encoder,
                PassOptions {
                    slot_index,
                    rgb: color.is_some(),
                    conceal,
                    queries: None,
                    packed_fast: packed_fast.as_deref(),
                    per_level_idwt: false,
                },
                &output,
            );
            self.encode_output(&mut encoder, read, &output);
            let encode_and_submit = || {
                let mut begin_cmd = None;
                let mut end_cmd = None;
                if let Some(hooks) = after.hooks.as_deref_mut() {
                    begin_cmd = hooks.begin_record(&self.device);
                    hooks.record(&mut encoder);
                    end_cmd = hooks.end_record(&self.device);
                    hooks.before_submit(&self.queue);
                }
                let submission = match (begin_cmd, end_cmd) {
                    (None, None) => submit(&self.queue, turns.as_deref(), [encoder.finish()]),
                    (Some(begin), None) => {
                        submit(&self.queue, turns.as_deref(), [begin, encoder.finish()])
                    }
                    (None, Some(end)) => {
                        submit(&self.queue, turns.as_deref(), [encoder.finish(), end])
                    }
                    (Some(begin), Some(end)) => submit(
                        &self.queue,
                        turns.as_deref(),
                        [begin, encoder.finish(), end],
                    ),
                };
                if let Some(hooks) = after.hooks.as_deref_mut() {
                    hooks.on_submitted(submission.clone());
                }
                submission
            };
            if matches!(output, Output::Picture(Fill::Draw)) {
                with_error_scope(&self.device, encode_and_submit)
            } else {
                let submission = encode_and_submit();
                if self.uncaptured.has_error() {
                    Err(GpuError::Device(
                        self.uncaptured
                            .take()
                            .unwrap_or_else(|| "wgpu device error".to_owned()),
                    ))
                } else {
                    Ok(submission)
                }
            }
        })();
        after.submitted = outcome.is_ok();
        drop(after);
        if let Ok(submission) = &outcome {
            self.direct_slot = None;
            if let Some(prepared) = prepared_upload {
                self.uploads.begin_remap(
                    prepared.slot_index,
                    prepared.remap_table,
                    submission.clone(),
                );
            }
            recording.submitted();
        }
        drop(recording);
        if outcome.is_ok() {
            self.commit_dequant_dirty();
            self.assembler.mark_frame_decoded();
        }
        if outcome.is_err() || self.uncaptured.has_error() || prepared_upload.is_none() {
            notice_loss(&self.device, &self.lost);
        }
        self.check_device()?;
        outcome.map(drop)
    }

    /// An error unless `target` shows a texture the picture can be put into:
    /// a copy needs `COPY_DST` and rows of a multiple of 256 bytes, anything
    /// else a draw, which needs `RENDER_ATTACHMENT` (decisions D42, D44).
    fn check_target(&self, target: &wgpu::TextureView) -> Result<(), GpuError> {
        let texture = target.texture();
        let size = (self.layout().width(), self.layout().height());
        let any = wgpu::TextureUsages::empty();
        if let Some(problem) = target_problem(texture, &TEXTURE_FORMATS, any, "the picture's", size)
        {
            return Err(GpuError::Texture(format!("the target texture {problem}")));
        }
        if Fill::of(texture) == Fill::Draw
            && !texture
                .usage()
                .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
        {
            return Err(GpuError::Texture(
                "the target texture lacks the RENDER_ATTACHMENT usage that a draw needs: \
                 only a texture with the COPY_DST usage and a width of a multiple of 64 \
                 pixels takes a copy"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// An error unless `targets` show three different textures of the same
    /// format in [`PLANE_FORMATS`] that the Y, Cb and Cr planes, in that
    /// order, can be written into.
    fn check_plane_targets(&self, targets: [&wgpu::TextureView; 3]) -> Result<(), GpuError> {
        let format = targets[0].texture().format();
        let can_store_r8 = format == PLANE_FORMAT
            && self.stores_planes()
            && targets.iter().all(|target| {
                target
                    .texture()
                    .usage()
                    .contains(wgpu::TextureUsages::STORAGE_BINDING)
            });
        for (component, target) in Component::ALL.into_iter().zip(targets) {
            let texture = target.texture();
            let size = self.layout().plane_size(component);
            let tex_format = texture.format();
            let usage = if tex_format == PLANE_FORMAT_R16 || can_store_r8 {
                wgpu::TextureUsages::STORAGE_BINDING
            } else {
                wgpu::TextureUsages::COPY_DST
            };
            if let Some(problem) =
                target_problem(texture, &PLANE_FORMATS, usage, "the plane's", size)
            {
                return Err(GpuError::Texture(format!(
                    "the texture of the {component:?} plane {problem}"
                )));
            }
            if tex_format != format {
                return Err(GpuError::Texture(format!(
                    "the texture of the {component:?} plane is {tex_format:?}, expected {format:?} to match the Y plane"
                )));
            }
        }
        if format == PLANE_FORMAT_R16 && !self.r16_planes {
            return Err(GpuError::Unsupported(
                "16-bit normalised plane textures require the TEXTURE_FORMAT_16BIT_NORM GPU feature, which this device does not support".to_owned(),
            ));
        }
        let [y, cb, cr] = targets.map(|target| target.texture());
        if y == cb || y == cr || cb == cr {
            return Err(GpuError::Texture(
                "two of the planes have the same texture".to_owned(),
            ));
        }
        Ok(())
    }

    /// Makes the pipeline that draws into textures of `format`, and its bind
    /// group, unless they are there. The colour conversion's buffers come
    /// first, from [`prepare_color`](Self::prepare_color).
    fn prepare_draw(&mut self, format: wgpu::TextureFormat) -> Result<(), GpuError> {
        if self
            .draw
            .as_ref()
            .is_some_and(|draw| draw.pipeline.format == format)
        {
            return Ok(());
        }
        let Some(color) = &self.color else {
            return Err(GpuError::Device(
                "there is no RGB picture to draw".to_owned(),
            ));
        };
        let pipeline = DrawPipeline::new(&self.device, format, self.pipeline_cache.as_ref())?;
        let size = [self.layout().width(), self.layout().height(), 0, 0];
        let bind_group = with_error_scope(&self.device, || {
            let picture = uniform_buffer(&self.device, &self.queue, "picture size", &size);
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("draw"),
                layout: &pipeline.layout,
                entries: &[entry(0, &color.rgba), entry(1, &picture)],
            })
        })?;
        self.draw = Some(DrawResources {
            pipeline,
            bind_group,
        });
        Ok(())
    }

    /// Records what puts the RGB picture into `target`: a copy of the colour
    /// conversion's words, which [`prepare_color`](Self::prepare_color) wrote
    /// in the texture's channel order, or a draw.
    fn encode_picture(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        fill: Fill,
    ) {
        match (fill, &self.color) {
            (Fill::Copy { .. }, Some(color)) => {
                let texture = target.texture();
                encoder.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: &color.rgba,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(texture.width() * 4),
                            rows_per_image: None,
                        },
                    },
                    texture.as_image_copy(),
                    texture.size(),
                );
            }
            (Fill::Copy { .. }, None) => {}
            (Fill::Draw, _) => self.encode_draw(encoder, target),
        }
    }

    /// Records the draw of the RGB picture into `target`, which
    /// [`prepare_draw`](Self::prepare_draw) made ready.
    fn encode_draw(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView) {
        let Some(draw) = &self.draw else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("draw"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&draw.pipeline.pipeline);
        pass.set_bind_group(0, &draw.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Records copies of the Y, Cb and Cr planes into the textures of
    /// `targets`. The rows of the packed planes are a multiple of 256 bytes
    /// long ([`BufferLayout::for_decoder`]), as a copy takes them, and a copy
    /// leaves out what pads them; the planes start at multiples of 512 bytes,
    /// where Direct3D 12 copies from. A render pass per plane, the other way
    /// to take the padding out, cost about 0.3 ms more on an Apple M3 Max,
    /// 1080p and 4K alike (decision D41).
    fn encode_plane_copies(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        targets: [&wgpu::TextureView; 3],
    ) {
        for (component, target) in Component::ALL.into_iter().zip(targets) {
            let i = component.index();
            let texture = target.texture();
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.packed,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: u64::from(self.buffers.packed_offsets[i]) * 4,
                        bytes_per_row: Some(self.buffers.packed_strides[i] * 4),
                        rows_per_image: None,
                    },
                },
                texture.as_image_copy(),
                texture.size(),
            );
        }
    }

    /// Makes the buffer that `read` copies the picture back into, the first
    /// time a decode needs it.
    fn make_readback(&mut self, read: Read<'_>) -> Result<(), GpuError> {
        let (slot, bytes, label) = match read {
            Read::Nothing | Read::Texture(_) | Read::Planes(_) => return Ok(()),
            Read::Yuv => (
                &mut self.readback,
                self.buffers.packed_words * 4,
                "readback",
            ),
            Read::Rgb => match self.color.as_mut() {
                Some(resources) => (
                    &mut resources.readback,
                    resources.rgba.size(),
                    "rgba readback",
                ),
                None => return Ok(()),
            },
        };
        if slot.is_none() {
            let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
            *slot = Some(with_error_scope(&self.device, || {
                buffer(&self.device, label, bytes, usage)
            })?);
        }
        Ok(())
    }

    /// Records the GPU stages of a frame into `encoder`: dequantisation, the
    /// inverse transform and, with `opts.rgb`, the colour conversion. With
    /// `opts.queries` each pass writes its timestamps. When `output` stores the
    /// planes into textures, the levels that write planes store them there.
    fn encode_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        opts: PassOptions<'_>,
        output: &Output,
    ) {
        let PassOptions {
            slot_index,
            rgb,
            conceal,
            queries,
            packed_fast,
            per_level_idwt,
        } = opts;
        let idwt_fill = packed_fast.or(match output {
            Output::Planes(fill) => Some(&**fill),
            _ => None,
        });
        let fast_dequant = packed_fast.is_some() || output_uses_fast_tiles(output);
        // Each pass is a stage of its own.
        let writes = |pass: u32| queries.map(|q| q.writes(Some(pass), Some(pass)));

        if conceal {
            self.encode_conceal_copy(encoder);
        }
        if self.last_dequant_quad != fast_dequant {
            self.encode_clear_coarse_pyramid(encoder);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dequant"),
                timestamp_writes: writes(0),
            });
            let slot = self.uploads.slot(slot_index);
            let (clear_pipeline, main_pipeline, dequant_bg) = if fast_dequant {
                let stages = self
                    .quad_dequant
                    .as_ref()
                    .expect("fast r16 has quad dequant");
                let bg = slot
                    .quad_dequant_bind_group
                    .as_ref()
                    .expect("fast r16 quad bind group");
                (&stages.clear.pipeline, &stages.main.pipeline, bg)
            } else {
                (
                    &self.pipelines.dequant_clear.pipeline,
                    &self.pipelines.dequant.pipeline,
                    &slot.dequant_bind_group,
                )
            };
            if self.pending_clear_count > 0 {
                let grid = grid_for(u64::from(self.pending_clear_count));
                pass.set_pipeline(clear_pipeline);
                pass.set_bind_group(0, dequant_bg, &[]);
                pass.dispatch_workgroups(grid.0, grid.1, 1);
            }
            if self.pending_decode_count > 0 {
                let grid = grid_for(u64::from(self.pending_decode_count));
                pass.set_pipeline(main_pipeline);
                pass.set_bind_group(0, dequant_bg, &[]);
                pass.dispatch_workgroups(grid.0, grid.1, 1);
            }
            // A dispatch of a compute pass sees the writes of the ones
            // before it: the concealment, the frame's coarsest level.
            if let (true, Some(resources)) = (conceal, &self.conceal) {
                if fast_dequant {
                    if let (Some(pipeline), Some(conceal_bg)) = (
                        resources.quad_pipeline.as_ref(),
                        self.uploads.quad_conceal_bind_group(slot_index),
                    ) {
                        pass.set_pipeline(pipeline);
                        pass.set_bind_group(0, conceal_bg, &[]);
                        pass.dispatch_workgroups(self.dequant_grid.0, self.dequant_grid.1, 1);
                    }
                } else if let Some(conceal_bg) = self.uploads.conceal_bind_group(slot_index) {
                    pass.set_pipeline(&resources.pipeline);
                    pass.set_bind_group(0, conceal_bg, &[]);
                    pass.dispatch_workgroups(self.dequant_grid.0, self.dequant_grid.1, 1);
                }
            }
        }

        if per_level_idwt {
            for (index, stage) in self.idwt_stages.iter().enumerate() {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("idwt level"),
                    timestamp_writes: writes(1 + index as u32),
                });
                self.dispatch_idwt(&mut pass, index, stage, idwt_fill);
            }
        } else if self.texture_idwt && fast_dequant {
            // A storage write is not visible to a sample in the same pass.
            // Each level stores the lowpass the next one samples, so each
            // level is its own pass. The timestamp still covers the whole
            // inverse: it starts with the coarsest pass and ends with the finest.
            let last = self.idwt_stages.len().saturating_sub(1);
            let skip_empty = queries.is_none();
            for (index, stage) in self.idwt_stages.iter().enumerate() {
                if skip_empty
                    && self
                        .fast
                        .as_ref()
                        .is_some_and(|fast| fast.counts[index] == 0)
                {
                    continue;
                }
                // Middle passes carry no timestamp. A write that sets neither
                // index is rejected.
                let begin = (index == 0).then_some(1);
                let end = (index == last).then_some(1);
                let stamp = queries
                    .and_then(|q| (begin.is_some() || end.is_some()).then(|| q.writes(begin, end)));
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("idwt"),
                    timestamp_writes: stamp,
                });
                self.dispatch_idwt(&mut pass, index, stage, idwt_fill);
            }
        } else {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("idwt"),
                timestamp_writes: writes(1),
            });
            for (index, stage) in self.idwt_stages.iter().enumerate() {
                self.dispatch_idwt(&mut pass, index, stage, idwt_fill);
            }
        }

        if let (true, Some(resources)) = (rgb, self.color.as_ref()) {
            let rgb_slot = if per_level_idwt {
                1 + DECOMPOSITION_LEVELS as u32
            } else {
                2
            };
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("yuv2rgb"),
                timestamp_writes: writes(rgb_slot),
            });
            pass.set_pipeline(&self.pipelines.yuv2rgb.pipeline);
            pass.set_bind_group(0, &resources.bind_group, &[]);
            pass.dispatch_workgroups(resources.grid.0, resources.grid.1, 1);
        }
    }

    /// One inverse-transform level. A fast 16-bit level launches one workgroup
    /// per tile id and skips the level when that list is empty. The timestamp
    /// pass around it is still opened.
    fn dispatch_idwt<'pass>(
        &'pass self,
        pass: &mut wgpu::ComputePass<'pass>,
        index: usize,
        stage: &'pass IdwtStage,
        idwt_fill: Option<&'pass PlaneFill>,
    ) {
        let (
            plane_pipeline,
            plane_y_full_pipeline,
            plane_y_ll_pipeline,
            plane_y_lh_pipeline,
            ll_pipeline,
            coarse_pipeline,
            coarse_f16_pipeline,
            mixed_pipeline,
            l1_ll_pipeline,
            l1_lh_pipeline,
            l1_full_pipeline,
            plane_y_masked_bind_group,
            l1_masked_bind_group,
            stores,
            fast_tiles,
        ) = match idwt_fill {
            Some(PlaneFill::Store {
                pipeline,
                plane_y_full_pipeline,
                plane_y_ll_pipeline,
                plane_y_lh_pipeline,
                ll_pipeline,
                coarse_pipeline,
                coarse_f16_pipeline,
                mixed_pipeline,
                l1_ll_pipeline,
                l1_lh_pipeline,
                l1_full_pipeline,
                plane_y_masked_bind_group,
                l1_masked_bind_group,
                bind_groups,
                fast_tiles,
            }) => (
                Some(pipeline),
                plane_y_full_pipeline.as_ref(),
                plane_y_ll_pipeline.as_ref(),
                plane_y_lh_pipeline.as_ref(),
                ll_pipeline.as_ref(),
                coarse_pipeline.as_ref(),
                coarse_f16_pipeline.as_ref(),
                mixed_pipeline.as_ref(),
                l1_ll_pipeline.as_ref(),
                l1_lh_pipeline.as_ref(),
                l1_full_pipeline.as_ref(),
                plane_y_masked_bind_group.as_ref(),
                l1_masked_bind_group.as_ref(),
                bind_groups.as_slice(),
                *fast_tiles,
            ),
            _ => (
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                &[][..],
                false,
            ),
        };
        let decomposition = DECOMPOSITION_LEVELS - 1 - index;
        let selected_pipeline = if decomposition > TEXTURE_FP16_LEVELS {
            coarse_pipeline.or(plane_pipeline)
        } else if decomposition == TEXTURE_FP16_LEVELS {
            coarse_f16_pipeline.or(coarse_pipeline).or(plane_pipeline)
        } else if decomposition == 0 {
            plane_pipeline
        } else if stage.writes_plane {
            mixed_pipeline.or(plane_pipeline)
        } else {
            ll_pipeline.or(plane_pipeline)
        };
        if let (Some(Some(bind_group)), Some(pipeline)) = (stores.get(index), selected_pipeline) {
            if decomposition == 0 && fast_tiles && self.texture_idwt {
                if let (Some(fast), Some(ll_only_pipeline)) =
                    (self.fast.as_ref(), plane_y_ll_pipeline)
                {
                    let x_groups = if fast.wg128_half_mode { 1 } else { 2 };
                    if fast.l0_ll_count > 0 {
                        pass.set_pipeline(ll_only_pipeline);
                        pass.set_bind_group(0, bind_group, &[]);
                        pass.dispatch_workgroups(x_groups, fast.l0_ll_count, 1);
                    }
                    if fast.l0_lh_count > 0 {
                        let lh_pipeline = plane_y_lh_pipeline.unwrap_or(pipeline);
                        let masked_bind_group = plane_y_masked_bind_group.unwrap_or(bind_group);
                        pass.set_pipeline(lh_pipeline);
                        pass.set_bind_group(0, masked_bind_group, &[]);
                        pass.dispatch_workgroups(x_groups, fast.l0_lh_count, 1);
                    }
                    if fast.l0_full_count > 0 {
                        let full_pipeline = plane_y_full_pipeline.unwrap_or(pipeline);
                        pass.set_pipeline(full_pipeline);
                        pass.set_bind_group(0, bind_group, &[]);
                        pass.dispatch_workgroups(x_groups, fast.l0_full_count, 1);
                    }
                    if fast.l0_masked_count > 0 {
                        let masked_bind_group = plane_y_masked_bind_group.unwrap_or(bind_group);
                        pass.set_pipeline(pipeline);
                        pass.set_bind_group(0, masked_bind_group, &[]);
                        pass.dispatch_workgroups(x_groups, fast.l0_masked_count, 1);
                    }
                    return;
                }
            }
            if decomposition == 1 && stage.writes_plane && fast_tiles && self.texture_idwt {
                if let (Some(fast), Some(l1_ll)) = (self.fast.as_ref(), l1_ll_pipeline) {
                    if fast.wg128_half_mode {
                        let masked_bg = l1_masked_bind_group.unwrap_or(bind_group);
                        if fast.l1_ll_count > 0 {
                            pass.set_pipeline(l1_ll);
                            pass.set_bind_group(0, bind_group, &[]);
                            pass.dispatch_workgroups(1, fast.l1_ll_count, 1);
                        }
                        if fast.l1_lh_count > 0 {
                            let l1_lh = l1_lh_pipeline.unwrap_or(pipeline);
                            pass.set_pipeline(l1_lh);
                            pass.set_bind_group(0, masked_bg, &[]);
                            pass.dispatch_workgroups(1, fast.l1_lh_count, 1);
                        }
                        if fast.l1_full_count > 0 {
                            let l1_full = l1_full_pipeline.unwrap_or(pipeline);
                            pass.set_pipeline(l1_full);
                            pass.set_bind_group(0, bind_group, &[]);
                            pass.dispatch_workgroups(1, fast.l1_full_count, 1);
                        }
                        if fast.l1_masked_count > 0 {
                            pass.set_pipeline(pipeline);
                            pass.set_bind_group(0, masked_bg, &[]);
                            pass.dispatch_workgroups(1, fast.l1_masked_count, 1);
                        }
                        return;
                    }
                    if fast.l1_ll_count > 0 {
                        pass.set_pipeline(l1_ll);
                        pass.set_bind_group(0, bind_group, &[]);
                        pass.dispatch_workgroups(2, fast.l1_ll_count, 1);
                        let rest = fast.counts[index].saturating_sub(fast.l1_ll_count);
                        if rest > 0 {
                            pass.set_pipeline(pipeline);
                            pass.set_bind_group(0, bind_group, &[]);
                            pass.dispatch_workgroups(2, rest, 1);
                        }
                        return;
                    }
                }
            }
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            if fast_tiles {
                match self.fast.as_ref() {
                    Some(fast) if fast.counts[index] > 0 => {
                        if self.texture_idwt {
                            pass.dispatch_workgroups(2, fast.counts[index], 1);
                        } else {
                            pass.dispatch_workgroups(fast.counts[index], 1, 1);
                        }
                    }
                    Some(_) => {}
                    None => {
                        pass.dispatch_workgroups(stage.grid.0, stage.grid.1, stage.grid.2);
                    }
                }
            } else {
                pass.dispatch_workgroups(stage.grid.0, stage.grid.1, stage.grid.2);
            }
        } else {
            pass.set_pipeline(&self.pipelines.idwt.pipeline);
            pass.set_bind_group(0, &stage.bind_group, &[]);
            pass.dispatch_workgroups(stage.grid.0, stage.grid.1, stage.grid.2);
        }
    }

    /// Creates the buffers of the colour conversion on first use and writes
    /// the parameters, which may change from call to call: with `bgra` the
    /// words have blue in the low byte, for a copy into a BGRA texture.
    fn prepare_color(&mut self, color: &ColorParams, bgra: bool) -> Result<(), GpuError> {
        let mut params = YuvParams::new(self.assembler.layout(), &self.buffers, color);
        params.bgra = u32::from(bgra);

        if self.color.is_none() {
            let bytes = u64::from(params.width) * u64::from(params.height) * 4;
            check_size(&self.device, "the RGB image", bytes)?;

            let resources = with_error_scope(&self.device, || {
                let rgba = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rgba"),
                    size: bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let params_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("yuv2rgb params"),
                    size: std::mem::size_of::<YuvParams>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("yuv2rgb"),
                    layout: &self.pipelines.yuv2rgb.layout,
                    entries: &[
                        entry(0, &self.packed),
                        entry(1, &rgba),
                        entry(2, &params_buffer),
                    ],
                });
                ColorResources {
                    rgba,
                    readback: None,
                    params: params_buffer,
                    bind_group,
                    grid: params.grid(),
                }
            })?;
            self.color = Some(resources);
        }

        if let Some(resources) = &self.color {
            self.queue
                .write_buffer(&resources.params, 0, bytemuck::bytes_of(&params));
        }
        Ok(())
    }

    /// Reads the timestamps the last decode wrote and turns them into stage
    /// times. `None` if the device wrote nothing usable.
    fn read_stage_timings(
        &self,
        queries: &StageQueries,
        with_rgb: bool,
        per_level_idwt: bool,
    ) -> Result<Option<StageTimings>, GpuError> {
        let count = if per_level_idwt {
            1 + DECOMPOSITION_LEVELS as u32 + u32::from(with_rgb)
        } else {
            2 + u32::from(with_rgb)
        };
        let Some(stages) =
            queries.read_count(&self.device, &self.queue, self.turns.as_deref(), count)?
        else {
            return Ok(None);
        };
        let Some(dequant) = stages[0] else {
            return Ok(None);
        };
        if per_level_idwt {
            let mut levels = [Duration::ZERO; DECOMPOSITION_LEVELS];
            for (slot, level_dur) in levels.iter_mut().enumerate() {
                let Some(dur) = stages[1 + slot] else {
                    return Ok(None);
                };
                *level_dur = dur;
            }
            let idwt = levels.iter().copied().sum();
            let yuv2rgb = if with_rgb {
                stages[1 + DECOMPOSITION_LEVELS]
            } else {
                None
            };
            Ok(Some(StageTimings {
                dequant,
                idwt,
                idwt_levels: Some(levels),
                yuv2rgb,
            }))
        } else {
            Ok(stages[1].map(|idwt| StageTimings {
                dequant,
                idwt,
                idwt_levels: None,
                yuv2rgb: if with_rgb { stages[2] } else { None },
            }))
        }
    }

    /// Reads one band of the wavelet pyramid back, row-major with the width
    /// of the band as stride. Intended for tests and debugging; it waits for
    /// the GPU.
    ///
    /// After a decode the LL bands of levels 3 to 0 hold the intermediate
    /// results of the inverse transform, and the other bands hold the
    /// dequantised coefficients. Returns `None` if the component has no such
    /// level.
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub fn read_band(
        &self,
        component: Component,
        level: usize,
        band: Band,
    ) -> Result<Option<Vec<f32>>, GpuError> {
        let Some(offset) = self.buffers.band_offset(component, level, band) else {
            return Ok(None);
        };
        let (width, height) = self.layout().level_size(level);
        let samples = (width as usize) * (height as usize);
        let f16_ll = if band == Band::Ll {
            self.ll_f16
                .as_ref()
                .and_then(|buf| Some((buf, self.buffers.ll_f16_offset(component, level)?)))
        } else {
            None
        };
        let (source, source_offset, copy_bytes) = if let Some((buf, ll_offset)) = f16_ll {
            (
                buf,
                u64::from(ll_offset) * 2,
                (samples as u64 * 2).next_multiple_of(4),
            )
        } else {
            (&self.pyramid, u64::from(offset) * 4, samples as u64 * 4)
        };

        self.check_device()?;
        let mut recording = take_turn(self.turns.as_deref(), &self.device, &self.queue);
        let submitted = with_error_scope(&self.device, || {
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("band readback"),
                size: copy_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("band readback"),
                });
            encoder.copy_buffer_to_buffer(source, source_offset, &staging, 0, copy_bytes);
            submit(&self.queue, self.turns.as_deref(), [encoder.finish()]);
            staging
        });
        if submitted.is_ok() {
            recording.submitted();
        }
        drop(recording);
        let copied = submitted.and_then(|staging| read_back(&self.device, &staging, copy_bytes));
        // As in run_gpu: a failure on a device that was lost meanwhile is the loss.
        self.check_device()?;
        let data = copied?;
        if f16_ll.is_some() {
            Ok(Some(
                data.chunks_exact(2)
                    .take(samples)
                    .map(|c| Self::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect(),
            ))
        } else {
            Ok(Some(
                data.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            ))
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn f16_to_f32(bits: u16) -> f32 {
        let sign = u32::from(bits & 0x8000) << 16;
        let exp = u32::from((bits >> 10) & 0x1F);
        let frac = u32::from(bits & 0x03FF);
        let f32_bits = if exp == 0 {
            if frac == 0 {
                sign
            } else {
                let mut m = frac;
                let mut e = 127 - 15 + 1;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                sign | (e << 23) | ((m & 0x03FF) << 13)
            }
        } else if exp == 0x1F {
            sign | (0xFF << 23) | (frac << 13)
        } else {
            sign | ((exp + 127 - 15) << 23) | (frac << 13)
        };
        f32::from_bits(f32_bits)
    }

    /// Bytes of the block table: where the dequant worklist starts in the staging
    /// buffer.
    fn table_capacity_bytes(&self) -> u64 {
        u64::from(self.layout().block_count()) * 4
    }

    /// Maximum bytes of `dequant_work`: where the payload starts in the staging
    /// buffer.
    fn dequant_work_capacity_bytes(&self) -> u64 {
        (3 + 2 * u64::from(self.layout().block_count())) * 4
    }

    fn tile_capacity_bytes(&self) -> u64 {
        self.fast.as_ref().map_or(0, |fast| fast.tile_ids.size())
    }

    #[cfg(test)]
    fn total_work_capacity_bytes(&self) -> u64 {
        let base = self.dequant_work_capacity_bytes();
        let tile_cap = self.tile_capacity_bytes();
        if tile_cap == 0 {
            base
        } else {
            let align = u64::from(
                self.device
                    .limits()
                    .min_storage_buffer_offset_alignment
                    .max(16),
            );
            super::resources::align_up_u64(base.max(16), align) + tile_cap
        }
    }

    fn will_conceal(&self) -> bool {
        self.concealment && self.assembler.received_blocks() < self.assembler.total_blocks()
    }

    /// Builds the compact worklist of received blocks to decode and previously
    /// dirty missing blocks to clear, without mutating `dirty_mask` until the
    /// submission succeeds.
    fn prepare_dequant_work(&mut self, use_quad: bool, conceal: bool, write_direct: bool) {
        self.pending_dequant_quad = use_quad && self.fast.is_some();
        let base_work_cap = self.dequant_work_capacity_bytes();
        let filled = self.assembler.filled();
        let offsets = self.assembler.block_offsets();
        let n_blocks = self.block_band.len();
        let filled_len = filled.len();
        let max_words = 3 + filled_len + n_blocks;
        let direct_dst = if write_direct {
            self.direct_slot
                .and_then(|slot_idx| self.uploads.slot_work_mut(slot_idx, base_work_cap))
                .filter(|dst| dst.len() >= max_words)
        } else {
            None
        };
        let out_words: &mut [u32] = if let Some(dst) = direct_dst {
            dst
        } else {
            if self.work_scratch.len() < max_words {
                self.work_scratch.resize(max_words, 0);
            }
            &mut self.work_scratch
        };

        let clear_offset = 2 + 2 * filled_len as u32;
        out_words[0] = filled_len as u32;
        out_words[1] = clear_offset;

        let decode_out = &mut out_words[2..2 + 2 * filled_len];
        let block_band = &self.block_band;
        let next_dirty = &mut self.next_dirty_mask;
        if filled_len == n_blocks {
            next_dirty.fill(!0u64);
            let rem = n_blocks & 63;
            if rem != 0 {
                if let Some(last) = next_dirty.last_mut() {
                    *last = (1u64 << rem) - 1;
                }
            }
            for (pair, &block_index) in decode_out.chunks_exact_mut(2).zip(filled) {
                let idx = block_index as usize;
                let band_slot = u32::from(block_band[idx]);
                pair[0] = (band_slot << 24) | block_index;
                pair[1] = offsets[idx];
            }
            out_words[2 + 2 * filled_len] = 0;
            self.work_words = 3 + 2 * filled_len;
            self.pending_decode_count = filled_len as u32;
            self.pending_clear_count = 0;
            self.pending_has_dirty = filled_len > 0;
            return;
        }

        next_dirty.fill(0);
        for (pair, &block_index) in decode_out.chunks_exact_mut(2).zip(filled) {
            let idx = block_index as usize;
            next_dirty[idx >> 6] |= 1u64 << (idx & 63);
            let band_slot = u32::from(block_band[idx]);
            pair[0] = (band_slot << 24) | block_index;
            pair[1] = offsets[idx];
        }

        let (prev_has_dirty, prev_dirty_mask) = if self.pending_dequant_quad {
            let fast = self.fast.as_ref().expect("quad dequant has fast tiles");
            (fast.quad_has_dirty, fast.quad_dirty_mask.as_slice())
        } else {
            (self.has_dirty, self.dirty_mask.as_slice())
        };
        if !prev_has_dirty {
            out_words[2 + 2 * filled_len] = 0;
            self.work_words = 3 + 2 * filled_len;
            self.pending_decode_count = filled_len as u32;
            self.pending_clear_count = 0;
            self.pending_has_dirty = filled_len > 0;
            return;
        }

        let clear_count_pos = 2 + 2 * filled_len;
        let mut write_pos = clear_count_pos + 1;
        let mut clear_count = 0u32;
        let mut concealed_kept = false;
        let first_detail = self.first_detail_block;
        for (w, (&dirty_w, next_w)) in prev_dirty_mask
            .iter()
            .zip(next_dirty.iter_mut())
            .enumerate()
        {
            let mut stale = dirty_w & !*next_w;
            if stale == 0 {
                continue;
            }
            let base = (w as u32) << 6;
            while stale != 0 {
                let bit = stale.trailing_zeros();
                stale &= stale - 1;
                let block_index = base + bit;
                if conceal && block_index >= first_detail {
                    *next_w |= 1u64 << bit;
                    concealed_kept = true;
                } else {
                    let band_slot = u32::from(block_band[block_index as usize]);
                    out_words[write_pos] = (band_slot << 24) | block_index;
                    write_pos += 1;
                    clear_count += 1;
                }
            }
        }
        out_words[clear_count_pos] = clear_count;
        self.work_words = write_pos;
        self.pending_decode_count = filled_len as u32;
        self.pending_clear_count = clear_count;
        self.pending_has_dirty = filled_len > 0 || concealed_kept;
    }

    fn commit_dequant_dirty(&mut self) {
        if self.pending_dequant_quad {
            if let Some(fast) = &mut self.fast {
                std::mem::swap(&mut fast.quad_dirty_mask, &mut self.next_dirty_mask);
                fast.quad_has_dirty = self.pending_has_dirty;
            }
        } else {
            std::mem::swap(&mut self.dirty_mask, &mut self.next_dirty_mask);
            self.has_dirty = self.pending_has_dirty;
        }
        self.last_dequant_quad = self.pending_dequant_quad;
    }

    /// Prepares slot 0's shader-read buffers for `Queue::write_buffer`.
    fn prepare_queue_write(&mut self) -> Result<(), GpuError> {
        if let Some(slot_idx) = self.direct_slot.take() {
            if let Some(words) = self
                .uploads
                .slot_payload_words(slot_idx, self.assembler.payload_len())
            {
                self.assembler.adopt_payload(words);
            }
        }
        let needed_words = self.assembler.payload_padded_len();
        self.uploads.prepare_queue_write(
            &self.device,
            DequantTarget {
                stage: &self.pipelines.dequant,
                pyramid: &self.pyramid,
                params: &self.dequant_params,
                dirty_ballots: &self.dirty_ballots,
                quad: quad_bind(self.quad_dequant.as_deref(), self.fast.as_ref()),
            },
            needed_words,
            MIN_PAYLOAD_WORDS,
        )
    }

    /// Writes the dequant worklist, padded payload, and (when concealing) block
    /// table into an upload slot (directly into primary buffers on UMA, or into
    /// a persistent staging ring slot on discrete GPUs).
    fn upload_mapped(
        &mut self,
        allow_ring: bool,
        conceal: bool,
    ) -> Result<PreparedUpload, GpuError> {
        if let Some(slot_idx) = self.direct_slot {
            let table: &[u8] = if conceal {
                bytemuck::cast_slice(self.assembler.block_offsets())
            } else {
                &[]
            };
            let work_bytes = (self.work_words * 4) as u64;
            let mut tile_ranges = [(0u64, 0u64); 8];
            let mut tile_range_count = 0usize;
            if let Some(fast) = &self.fast {
                if !matches!(fast.tile_upload, TileUploadSource::None) {
                    for &(_, dst_off, len) in &fast.tile_copies {
                        if len > 0 && tile_range_count < tile_ranges.len() {
                            tile_ranges[tile_range_count] = (dst_off, len);
                            tile_range_count += 1;
                        }
                    }
                }
            }
            return self.uploads.write_direct_uma_slot(
                slot_idx,
                table,
                work_bytes,
                &tile_ranges[..tile_range_count],
                self.assembler.payload_len(),
                PAYLOAD_PADDING_WORDS,
            );
        }
        let table_capacity_bytes = self.table_capacity_bytes();
        let base_work_capacity_bytes = self.dequant_work_capacity_bytes();
        let tile_capacity_bytes = self.tile_capacity_bytes();
        let work: &[u8] = bytemuck::cast_slice(&self.work_scratch[..self.work_words]);
        let (block_offsets, padded) = self.assembler.padded_payload();
        let needed_words = padded.len();
        let table: &[u8] = if conceal {
            bytemuck::cast_slice(block_offsets)
        } else {
            &[]
        };
        let payload: &[u8] = bytemuck::cast_slice(padded);
        let dequant = DequantTarget {
            stage: &self.pipelines.dequant,
            pyramid: &self.pyramid,
            params: &self.dequant_params,
            dirty_ballots: &self.dirty_ballots,
            quad: quad_bind(self.quad_dequant.as_deref(), self.fast.as_ref()),
        };
        if let Some(slot_idx) = self.uploads.prepare_uma_mapped_slot(
            &self.device,
            &self.queue,
            self.turns.as_deref(),
            dequant,
            table_capacity_bytes,
            base_work_capacity_bytes,
            tile_capacity_bytes,
            needed_words,
            MIN_PAYLOAD_WORDS,
            allow_ring,
        )? {
            let slot_gen = self.uploads.slot(slot_idx).storage_generation;
            let mut full_ranges = [(0u64, 0u64, 0u64); 2];
            let (tiles, tile_ranges) =
                resolve_uma_slot_tiles(self.fast.as_mut(), slot_idx, slot_gen, &mut full_ranges);
            return self.uploads.finish_uma_mapped_slot(
                slot_idx,
                &self.device,
                table,
                work,
                tiles,
                tile_ranges,
                payload,
            );
        }
        let (tiles, next_gpu_full): (&[u8], Option<bool>) = if let Some(fast) = self.fast.as_ref() {
            match fast.frame_tile_mode {
                FrameTileMode::Full if !fast.gpu_full => {
                    (bytemuck::cast_slice(&fast.full_words), Some(true))
                }
                FrameTileMode::Sparse => (fast.pending_tile_bytes(), Some(false)),
                _ => (&[][..], None),
            }
        } else {
            (&[][..], None)
        };
        let dequant = DequantTarget {
            stage: &self.pipelines.dequant,
            pyramid: &self.pyramid,
            params: &self.dequant_params,
            dirty_ballots: &self.dirty_ballots,
            quad: quad_bind(self.quad_dequant.as_deref(), self.fast.as_ref()),
        };
        let prepared = self.uploads.write_staging_mapped(
            &self.device,
            dequant,
            FrameUpload {
                table,
                work,
                payload,
                tiles,
                table_capacity_bytes,
                base_work_capacity_bytes,
                needed_words,
                min_payload_words: MIN_PAYLOAD_WORDS,
            },
            allow_ring,
        )?;
        if let (Some(fast), Some(gpu_full)) = (self.fast.as_mut(), next_gpu_full) {
            fast.gpu_full = gpu_full;
        }
        Ok(prepared)
    }

    /// Writes the frame directly into UMA slot 0 for `record_assembled` when
    /// it is already mapped, returning `None` when `queue.write_buffer`
    /// should be used instead.
    fn try_write_uma_for_record(
        &mut self,
        conceal: bool,
    ) -> Result<Option<PreparedUpload>, GpuError> {
        if !self.uploads.is_shared() {
            return Ok(None);
        }
        let (block_offsets, padded) = self.assembler.padded_payload();
        let needed_words = padded.len();
        let table: &[u8] = if conceal {
            bytemuck::cast_slice(block_offsets)
        } else {
            &[]
        };
        let work: &[u8] = bytemuck::cast_slice(&self.work_scratch[..self.work_words]);
        let payload: &[u8] = bytemuck::cast_slice(padded);
        let dequant = DequantTarget {
            stage: &self.pipelines.dequant,
            pyramid: &self.pyramid,
            params: &self.dequant_params,
            dirty_ballots: &self.dirty_ballots,
            quad: quad_bind(self.quad_dequant.as_deref(), self.fast.as_ref()),
        };
        let Some(slot_idx) = self.uploads.prepare_uma_record_slot(
            &self.device,
            dequant,
            needed_words,
            MIN_PAYLOAD_WORDS,
        )?
        else {
            return Ok(None);
        };
        let slot_gen = self.uploads.slot(slot_idx).storage_generation;
        let mut full_ranges = [(0u64, 0u64, 0u64); 2];
        let (tiles, tile_ranges) =
            resolve_uma_slot_tiles(self.fast.as_mut(), slot_idx, slot_gen, &mut full_ranges);
        self.uploads
            .finish_uma_mapped_slot(
                slot_idx,
                &self.device,
                table,
                work,
                tiles,
                tile_ranges,
                payload,
            )
            .map(Some)
    }

    /// Records staging-to-primary and staged tile-id copies onto `encoder`.
    fn encode_staging_copies(&self, encoder: &mut wgpu::CommandEncoder, prepared: PreparedUpload) {
        if prepared.copy_primary {
            if let Some(staging) = self.uploads.staging_buffer(prepared.slot_index) {
                let slot = self.uploads.slot(prepared.slot_index);
                let work_start = self.table_capacity_bytes();
                let payload_start = work_start + self.dequant_work_capacity_bytes();
                if prepared.table_bytes > 0 {
                    encoder.copy_buffer_to_buffer(
                        staging,
                        0,
                        slot.block_offsets_buffer(),
                        0,
                        prepared.table_bytes,
                    );
                }
                if prepared.work_bytes > 0 {
                    encoder.copy_buffer_to_buffer(
                        staging,
                        work_start,
                        slot.storage_buffer(),
                        0,
                        prepared.work_bytes,
                    );
                }
                encoder.copy_buffer_to_buffer(
                    staging,
                    payload_start,
                    slot.storage_buffer(),
                    slot.payload_offset,
                    prepared.payload_bytes,
                );
            }
        }
        if prepared.copy_tiles {
            if let Some(fast) = &self.fast {
                let src = match self.uploads.staging_buffer(prepared.slot_index) {
                    Some(staging) => staging,
                    None => self.uploads.slot(prepared.slot_index).storage_buffer(),
                };
                for &(src_off, dst_off, len) in &fast.tile_copies {
                    encoder.copy_buffer_to_buffer(
                        src,
                        prepared.tile_src_offset + src_off,
                        &fast.tile_ids,
                        dst_off,
                        len,
                    );
                }
            }
        }
    }

    /// Uploads the dequant worklist, padded payload, tile ids, and (when concealing)
    /// block table through the queue, when `TimedUpload::QueueWrite` or `record_*`
    /// runs on a non-mapped slot.
    fn upload(&mut self, conceal: bool) -> Result<(), GpuError> {
        let (block_offsets, padded) = self.assembler.padded_payload();
        let slot = self.uploads.primary_slot();
        if conceal {
            self.queue.write_buffer(
                slot.block_offsets_buffer(),
                0,
                bytemuck::cast_slice(block_offsets),
            );
        }
        self.queue.write_buffer(
            slot.storage_buffer(),
            0,
            bytemuck::cast_slice(&self.work_scratch[..self.work_words]),
        );
        self.queue.write_buffer(
            slot.storage_buffer(),
            slot.payload_offset,
            bytemuck::cast_slice(padded),
        );
        if let Some(fast) = self.fast.as_mut() {
            match fast.frame_tile_mode {
                FrameTileMode::None | FrameTileMode::Empty => {}
                FrameTileMode::Full => {
                    if !fast.gpu_full {
                        let bytes: &[u8] = bytemuck::cast_slice(&fast.full_words);
                        if fast.base_words_len > 0 {
                            self.queue.write_buffer(
                                &fast.tile_ids,
                                0,
                                &bytes[..fast.base_words_len * 4],
                            );
                        }
                        if fast.full_l0_border_count > 0 {
                            let off = fast.l0_masked_region.offset;
                            let s = off as usize;
                            let l = fast.full_l0_border_count as usize * 4;
                            self.queue
                                .write_buffer(&fast.tile_ids, off, &bytes[s..s + l]);
                        }
                        fast.gpu_full = true;
                    }
                }
                FrameTileMode::Sparse => {
                    let bytes: &[u8] = bytemuck::cast_slice(&fast.scratch_words);
                    for &(src_off, dst_off, len) in &fast.tile_copies {
                        let s = src_off as usize;
                        let l = len as usize;
                        self.queue
                            .write_buffer(&fast.tile_ids, dst_off, &bytes[s..s + l]);
                    }
                    fast.gpu_full = false;
                }
            }
        }
        Ok(())
    }

    /// Where the planes are in the packed buffer, Y, Cb and Cr.
    fn packed_planes(&self) -> [PackedPlane; 3] {
        let layout = self.layout();
        Component::ALL.map(|component| {
            let i = component.index();
            let (width, height) = layout.plane_size(component);
            PackedPlane {
                width: width as usize,
                height: height as usize,
                offset: self.buffers.packed_offsets[i] as usize * 4,
                stride: self.buffers.packed_strides[i] as usize * 4,
            }
        })
    }
}

/// Expands packed 64x32 tile-pair IDs into per-32x32 half-tile buckets for
/// 128-wide non-subgroup GPUs: Region A holds `[FULL -> ... <- LL]` and Region B
/// holds `[MASKED/EDGE -> ... <- LH]`, skipping out-of-bounds right halves.
#[allow(clippy::too_many_arguments)]
fn expand_wg128_halves(
    pairs: &[u32],
    dst_words: &mut [u32],
    reg_a_off: usize,
    reg_b_off: usize,
    cap_words: usize,
    iw: u32,
    ih: u32,
    pw: u32,
    ph: u32,
) -> (u32, u32, u32, u32) {
    let mut full = 0usize;
    let mut ll_pos = cap_words;
    let mut masked = 0usize;
    let mut lh_pos = cap_words;
    for &w_le in pairs {
        let w = u32::from_le(w_le);
        let tx = w & 0xFFF;
        let ty = (w >> 16) & 0x1FF;
        let mode = w >> 30;
        let tile_y = ty * 32;
        let y_interior = tile_y >= 4 && tile_y + 36 <= ih && tile_y + 32 <= ph;
        for half in 0u32..2u32 {
            let tile_x = tx * 64 + half * 32;
            if tile_x >= iw {
                continue;
            }
            let mask = if half == 0 {
                (w >> 25) & 7
            } else {
                (w >> 12) & 7
            };
            let w_half = (w | (half << 15)).to_le();
            let interior = y_interior && tile_x >= 4 && tile_x + 36 <= iw && tile_x + 32 <= pw;
            if interior && (mode == 1 || (mode == 2 && mask == 0)) {
                ll_pos -= 1;
                dst_words[reg_a_off + ll_pos] = w_half;
            } else if interior && mode == 2 && mask == 2 {
                lh_pos -= 1;
                dst_words[reg_b_off + lh_pos] = w_half;
            } else if interior && (mode == 0 || (mode == 2 && mask == 7)) {
                dst_words[reg_a_off + full] = w_half;
                full += 1;
            } else {
                dst_words[reg_b_off + masked] = w_half;
                masked += 1;
            }
        }
    }
    (
        full as u32,
        (cap_words - ll_pos) as u32,
        masked as u32,
        (cap_words - lh_pos) as u32,
    )
}

fn resolve_uma_slot_tiles<'a>(
    fast: Option<&'a mut FastTiles>,
    slot_idx: usize,
    slot_gen: u64,
    full_ranges: &'a mut [(u64, u64, u64); 2],
) -> (&'a [u8], &'a [(u64, u64, u64)]) {
    let Some(fast) = fast else {
        return (&[][..], &[][..]);
    };
    match fast.frame_tile_mode {
        FrameTileMode::None | FrameTileMode::Empty => (&[][..], &[][..]),
        FrameTileMode::Full => {
            if fast.is_slot_full(slot_idx, slot_gen) {
                (&[][..], &[][..])
            } else {
                let mut count = 0usize;
                if fast.base_words_len > 0 {
                    full_ranges[count] = (0, 0, fast.base_words_len as u64 * 4);
                    count += 1;
                }
                if fast.full_l0_border_count > 0 {
                    full_ranges[count] = (
                        fast.l0_masked_region.offset,
                        fast.l0_masked_region.offset,
                        u64::from(fast.full_l0_border_count) * 4,
                    );
                    count += 1;
                }
                fast.mark_slot_full(slot_idx, slot_gen);
                (
                    bytemuck::cast_slice(&fast.full_words),
                    &full_ranges[..count],
                )
            }
        }
        FrameTileMode::Sparse => {
            fast.clear_slot_full(slot_idx);
            (
                bytemuck::cast_slice(&fast.scratch_words),
                fast.tile_copies.as_slice(),
            )
        }
    }
}

/// What keeps `texture` from being a target of `size` in one of `formats`
/// that the decoder writes with `usage`, if anything, said after the texture:
/// the size is `whose`.
fn target_problem(
    texture: &wgpu::Texture,
    formats: &[wgpu::TextureFormat],
    usage: wgpu::TextureUsages,
    whose: &str,
    (width, height): (u32, u32),
) -> Option<String> {
    let problem = if texture.dimension() != wgpu::TextureDimension::D2 {
        format!("is {:?} rather than 2D", texture.dimension())
    } else if !formats.contains(&texture.format()) {
        format!("is {:?}, not one of {formats:?}", texture.format())
    } else if (texture.width(), texture.height()) != (width, height) {
        format!(
            "is {}x{} rather than {whose} {width}x{height}",
            texture.width(),
            texture.height()
        )
    } else if texture.sample_count() != 1 {
        format!(
            "has {} samples per texel rather than 1",
            texture.sample_count()
        )
    } else if (texture.mip_level_count(), texture.depth_or_array_layers()) != (1, 1) {
        // A view cannot be checked, but every view of a texture of one level
        // and one layer shows all of it.
        format!(
            "has {} mip levels and {} layers rather than one of each",
            texture.mip_level_count(),
            texture.depth_or_array_layers()
        )
    } else if !texture.usage().contains(usage) {
        format!("lacks the {usage:?} usage")
    } else {
        return None;
    };
    Some(problem)
}

/// A plane in the packed buffer, in bytes: its rows are padded to whole
/// words, and in a decoder to a multiple of 256 bytes.
#[derive(Debug, Clone, Copy)]
struct PackedPlane {
    width: usize,
    height: usize,
    offset: usize,
    stride: usize,
}

impl PackedPlane {
    /// The plane's rows in `packed`, without their padding.
    fn rows<'a>(&self, packed: &'a [u8]) -> impl Iterator<Item = &'a [u8]> {
        let (width, stride) = (self.width, self.stride);
        packed[self.offset..]
            .chunks(stride)
            .take(self.height)
            .map(move |row| &row[..width])
    }
}

/// Copies the red, green and blue bytes of RGBA pixels, dropping alpha, until
/// either slice runs out. Written so that the compiler vectorises it: 0.5 ms
/// for a 4K frame on an Apple M3 Max, where a copy per pixel took 4.5 ms.
fn rgba_to_rgb(rgba: &[u8], rgb: &mut [u8]) {
    for (to, from) in rgb.chunks_exact_mut(3).zip(rgba.chunks_exact(4)) {
        to[0] = from[0];
        to[1] = from[1];
        to[2] = from[2];
    }
}

impl std::fmt::Debug for Decoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Decoder")
            .field("layout", self.assembler.layout())
            .field(
                "payload_capacity_words",
                &self.uploads.primary_slot().payload_capacity_words,
            )
            .finish_non_exhaustive()
    }
}

impl Drop for Decoder {
    /// Frees the GPU memory of the large buffers at once. Native wgpu does
    /// that when a buffer is dropped anyway, but in a browser dropping it only
    /// lets go of the JavaScript object, and the memory waits for the garbage
    /// collector: about 140 MiB for a 4K decoder. Work already submitted keeps
    /// its buffers until it is done.
    fn drop(&mut self) {
        self.uploads.destroy_all();
        let mut buffers = vec![&self.dirty_ballots, &self.pyramid, &self.packed];
        if let Some(fast) = &self.fast {
            buffers.push(&fast.quads_f16);
            buffers.push(&fast.quads_f32);
            buffers.push(&fast.quad_dirty_ballots);
        }
        buffers.extend(&self.ll_f16);
        buffers.extend(&self.readback);
        if let Some(color) = &self.color {
            buffers.push(&color.rgba);
            buffers.extend(&color.readback);
        }
        if let Some(conceal) = &self.conceal {
            buffers.push(&conceal.last);
        }
        for buffer in buffers {
            buffer.destroy();
        }
    }
}

#[cfg(test)]
mod tests {
    use wgpu::util::DeviceExt;

    use super::*;
    use crate::gpu::context::test_context;

    /// Runs `fn_name` (`to_unorm8` or `to_unorm16`) cut out of `source` on
    /// `values` on the GPU and returns the rounded float levels.
    fn quantise_on_gpu(
        context: &GpuContext,
        source: &str,
        fn_name: &str,
        values: &[f32],
    ) -> Vec<f32> {
        let needle = format!("fn {fn_name}");
        let start = source
            .find(&needle)
            .unwrap_or_else(|| panic!("{needle} in shader"));
        // The function ends with the first line that starts with a brace; "\n}"
        // finds it whatever the line endings.
        let end = start + source[start..].find("\n}").expect("end of function") + 2;
        let shader = format!(
            "@group(0) @binding(0) var<storage, read_write> data: array<f32>;\n{}\n\
             @compute @workgroup_size(64)\n\
             fn main(@builtin(global_invocation_id) id: vec3<u32>) {{\n\
                 if (id.x < arrayLength(&data)) {{ data[id.x] = {fn_name}(data[id.x]); }}\n\
             }}\n",
            &source[start..end]
        );

        let device = context.device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(fn_name),
            source: wgpu::ShaderSource::Wgsl(shader.into()),
        });
        let pipeline = super::super::pipelines::create_compute_pipeline(
            device,
            &wgpu::ComputePipelineDescriptor {
                label: Some(fn_name),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let bytes = (values.len() * 4) as u64;
        let data = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("values"),
            contents: bytemuck::cast_slice(values),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(fn_name),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[entry(0, &data)],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((values.len() as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&data, 0, &readback, 0, bytes);
        context.queue().submit([encoder.finish()]);

        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| result.expect("map"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        bytemuck::cast_slice(&slice.get_mapped_range().expect("range")).to_vec()
    }

    /// Runs `to_unorm8` of `idwt.wgsl`, the rounding of the last level, on
    /// `values` on the GPU and returns the 8-bit levels. The function is cut out
    /// of the shader's source, so the test runs exactly the code the decoder runs.
    fn to_unorm8_on_gpu(context: &GpuContext, values: &[f32]) -> Vec<u8> {
        quantise_on_gpu(
            context,
            super::super::shader_sources::IDWT,
            "to_unorm8",
            values,
        )
        .iter()
        .map(|&level| level as u8)
        .collect()
    }

    /// Runs `to_unorm16` of `idwt_planes_r16.wgsl` on `values` on the GPU and
    /// returns the 16-bit levels.
    fn to_unorm16_on_gpu(context: &GpuContext, values: &[f32]) -> Vec<u16> {
        quantise_on_gpu(
            context,
            super::super::shader_sources::IDWT_PLANES_R16,
            "to_unorm16",
            values,
        )
        .iter()
        .map(|&level| level as u16)
        .collect()
    }

    /// A frame without blocks: all coefficients zero, every sample mid-grey.
    fn empty_frame(width: u32, height: u32, chroma: ChromaSubsampling) -> Vec<u8> {
        let word0 = (width - 1) | ((height - 1) << 14) | (1 << 28) | (1 << 31);
        let word1 = u32::from(chroma == ChromaSubsampling::Yuv444) << 26;
        [word0.to_le_bytes(), word1.to_le_bytes()].concat()
    }

    #[test]
    fn a_copy_fills_the_textures_it_can_and_a_draw_the_others() {
        // The texture tests see the same picture either way: this pins which
        // way each texture takes (decision D42).
        let Some(context) = test_context() else {
            return;
        };
        let texture = |width, format, usage| {
            context.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("target"),
                size: wgpu::Extent3d {
                    width,
                    height: 8,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | usage,
                view_formats: &[],
            })
        };
        let (rgba, bgra) = (
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Bgra8Unorm,
        );
        let copies = wgpu::TextureUsages::COPY_DST;
        let none = wgpu::TextureUsages::empty();
        for (width, format, usage, fill) in [
            (64, rgba, copies, Fill::Copy { bgra: false }),
            (1920, bgra, copies, Fill::Copy { bgra: true }),
            (3840, rgba, copies, Fill::Copy { bgra: false }),
            (1920, bgra, none, Fill::Draw),
            (200, rgba, copies, Fill::Draw),
            (1000, bgra, copies, Fill::Draw),
        ] {
            assert_eq!(
                Fill::of(&texture(width, format, usage)),
                fill,
                "{width} wide, {format:?}, {usage:?}"
            );
        }
    }

    #[test]
    fn frames_go_where_the_shaders_read_them_where_memory_is_shared() {
        // The decode tests see the same frames either way: this pins which
        // way a frame goes (decision D53).
        let Some(context) = test_context() else {
            return;
        };
        let mut decoder =
            Decoder::new(context, 64, 32, ChromaSubsampling::Yuv420).expect("decoder");
        assert_eq!(decoder.uploads.is_shared(), context.shares_uploads());
        decoder
            .decode(&empty_frame(64, 32, ChromaSubsampling::Yuv420))
            .expect("decode");
        // No staging buffer on UMA, and a persistent staging slot on discrete GPUs.
        assert_eq!(
            matches!(decoder.uploads, DecoderUploads::Uma { .. }),
            context.shares_uploads()
        );
        let slot = decoder.uploads.primary_slot();
        let usage = slot.storage_buffer().usage();
        assert_eq!(
            usage.contains(wgpu::BufferUsages::MAP_WRITE),
            context.shares_uploads() && context.cached_uma().is_none()
        );
        assert_eq!(usage, slot.block_offsets_buffer().usage());
    }

    #[test]
    fn the_planes_are_stored_where_all_three_textures_take_stores() {
        // The plane tests see the same planes either way: this pins which way
        // each set of textures takes (decision D52).
        let Some(context) = test_context() else {
            return;
        };
        let decoder = Decoder::new(context, 64, 32, ChromaSubsampling::Yuv420).expect("decoder");
        assert_eq!(decoder.stores_planes(), context.stores_planes());
        // Textures a client samples, which decodes copy into, or store into.
        let copy = wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING;
        let store = copy | wgpu::TextureUsages::STORAGE_BINDING;
        let textures = |usages: [wgpu::TextureUsages; 3]| {
            Component::ALL.map(|component| {
                let (width, height) = decoder.layout().plane_size(component);
                context.device().create_texture(&wgpu::TextureDescriptor {
                    label: Some("plane"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: PLANE_FORMAT,
                    usage: usages[component.index()],
                    view_formats: &[],
                })
            })
        };
        let fill = |textures: &[wgpu::Texture; 3], view: &wgpu::TextureViewDescriptor| {
            let views = textures.each_ref().map(|texture| texture.create_view(view));
            decoder.plane_fill(views.each_ref()).expect("plane_fill")
        };
        let plain = wgpu::TextureViewDescriptor::default();
        assert!(matches!(
            fill(&textures([copy; 3]), &plain),
            PlaneFill::Copy
        ));
        if !context.stores_planes() {
            // Textures of R8 storage need the adapter's own format features.
            return;
        }
        match fill(&textures([store; 3]), &plain) {
            PlaneFill::Store {
                bind_groups,
                fast_tiles,
                ..
            } => {
                let expected = if fast_tiles {
                    vec![true; DECOMPOSITION_LEVELS]
                } else {
                    // In 4:2:0 the portable path stores planes at levels 1 and 0.
                    vec![false, false, false, true, true]
                };
                assert_eq!(
                    bind_groups.iter().map(Option::is_some).collect::<Vec<_>>(),
                    expected
                );
            }
            PlaneFill::Copy => panic!("textures that take stores are copied into"),
        }
        assert!(matches!(
            fill(&textures([store, copy, store]), &plain),
            PlaneFill::Copy
        ));
        let sampled = wgpu::TextureViewDescriptor {
            usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
            ..Default::default()
        };
        assert!(matches!(
            fill(&textures([store; 3]), &sampled),
            PlaneFill::Copy
        ));
    }

    #[test]
    fn the_last_level_writes_every_word_with_zero_padding() {
        let Some(context) = test_context() else {
            return;
        };

        // Odd widths leave padding in the last word of a row; 4:2:0 chroma
        // ends at level 1, whose size need not be a multiple of the tile. The
        // words after that, up to a multiple of 256 bytes, are there for
        // copies only (BufferLayout::for_decoder): the decode leaves them
        // alone, though its tiles reach into them, and nothing reads them.
        let mut shapes = Vec::new();
        for width in [1u32, 2, 3, 5, 31, 33, 127, 129, 131] {
            for height in [1u32, 2, 3, 33, 131] {
                shapes.push((width, height, ChromaSubsampling::Yuv444));
            }
        }
        for width in [2u32, 6, 30, 34, 98, 130, 194, 226] {
            for height in [2u32, 6, 34, 130] {
                shapes.push((width, height, ChromaSubsampling::Yuv420));
            }
        }

        for (width, height, chroma) in shapes {
            let mut decoder = Decoder::new(context, width, height, chroma).unwrap();
            // Anything the decode leaves unwritten keeps this pattern.
            let size = decoder.buffers.packed_words as usize * 4;
            decoder
                .queue
                .write_buffer(&decoder.packed, 0, &vec![0xA5; size]);
            decoder
                .assemble_complete(&empty_frame(width, height, chroma), true)
                .unwrap();
            let mut packed = Vec::new();
            decoder
                .run_gpu(None, Read::Yuv, None, None, Duration::ZERO, &mut |bytes| {
                    packed = bytes.to_vec();
                })
                .unwrap();

            for component in Component::ALL {
                let i = component.index();
                let (w, h) = decoder.layout().plane_size(component);
                let stride = decoder.buffers.packed_strides[i] as usize * 4;
                let start = decoder.buffers.packed_offsets[i] as usize * 4;
                let words = w.div_ceil(4) as usize * 4;
                for row in 0..h as usize {
                    let line = &packed[start + row * stride..][..stride];
                    let (written, unwritten) = line.split_at(words);
                    let (samples, padding) = written.split_at(w as usize);
                    assert!(
                        samples.iter().all(|&s| s == 128),
                        "{width}x{height} {chroma:?} {component:?} row {row}: {samples:?}"
                    );
                    assert!(
                        padding.iter().all(|&p| p == 0),
                        "{width}x{height} {chroma:?} {component:?} row {row}, padding {padding:?}"
                    );
                    assert!(
                        unwritten.iter().all(|&p| p == 0xA5),
                        "{width}x{height} {chroma:?} {component:?} row {row}: written past the \
                         samples"
                    );
                }
            }
        }
    }

    #[test]
    fn no_row_is_handed_out_once_the_device_is_lost() {
        // A context of its own, whose record of a loss is written by hand.
        if test_context().is_none() {
            return;
        }
        let context = GpuContext::new(&crate::gpu::GpuOptions::from_env().unwrap_or_default())
            .expect("a context");
        let chroma = ChromaSubsampling::Yuv420;
        let mut decoder = Decoder::new(&context, 64, 32, chroma).unwrap();
        decoder
            .assemble_complete(&empty_frame(64, 32, chroma), true)
            .unwrap();

        // As the callback of a device lost while the frame is on the GPU
        // writes it during the wait. run_gpu_on_device does not look before
        // the work, so only the check after the wait can hold the rows back.
        *context.lost_record().lock().unwrap() = Some("lost during the frame".to_owned());
        let mut handed_out = 0;
        for read in [Read::Yuv, Read::Rgb] {
            let color = (read == Read::Rgb).then(ColorParams::default);
            decoder
                .run_gpu_on_device(
                    color.as_ref(),
                    read,
                    None,
                    None,
                    Duration::ZERO,
                    &mut |_| {
                        handed_out += 1;
                    },
                )
                .expect("the work itself succeeds");
        }
        assert_eq!(handed_out, 0);

        // And the methods report the loss.
        let outcome = decoder.decode_assembled_rows(|_, _, _| handed_out += 1);
        assert!(
            matches!(outcome, Err(GpuError::DeviceLost(_))),
            "{outcome:?}"
        );
        assert_eq!(handed_out, 0);
    }

    #[test]
    fn rgba_to_rgb_drops_alpha_until_either_side_runs_out() {
        let rgba: Vec<u8> = (0..4 * 37).map(|i| (i * 7 + 3) as u8).collect();
        let expected: Vec<u8> = rgba
            .chunks_exact(4)
            .flat_map(|pixel| pixel[..3].to_vec())
            .collect();
        let mut rgb = vec![0; 3 * 37];
        rgba_to_rgb(&rgba, &mut rgb);
        assert_eq!(rgb, expected);

        // A shorter output takes the first pixels and leaves the input be; a
        // shorter input leaves the rest of the output alone.
        let mut rgb = vec![0; 3 * 5];
        rgba_to_rgb(&rgba, &mut rgb);
        assert_eq!(rgb, expected[..15]);
        let mut rgb = vec![9; 3 * 40];
        rgba_to_rgb(&rgba, &mut rgb);
        assert_eq!(rgb[..3 * 37], expected);
        assert!(rgb[3 * 37..].iter().all(|&byte| byte == 9));
    }

    #[test]
    fn the_payload_buffer_grows_by_doubling_but_never_past_the_limit() {
        use super::super::resources::payload_capacity_bytes;
        const MIB: u64 = 1024 * 1024;

        // Small frames get the minimum, then powers of two.
        assert_eq!(
            payload_capacity_bytes(10, MIN_PAYLOAD_WORDS, 128 * MIB),
            Some(MIN_PAYLOAD_WORDS as u64 * 4)
        );
        assert_eq!(
            payload_capacity_bytes(20_000, MIN_PAYLOAD_WORDS, 128 * MIB),
            Some(32_768 * 4)
        );

        // A payload that fits the limit but whose power of two does not gets
        // exactly its size.
        let needed_words = (70 * MIB / 4) as usize;
        assert_eq!(
            payload_capacity_bytes(needed_words, MIN_PAYLOAD_WORDS, 100 * MIB),
            Some(100 * MIB)
        );
        // A limit that is not a multiple of four is rounded down to whole words.
        assert_eq!(
            payload_capacity_bytes(needed_words, MIN_PAYLOAD_WORDS, 100 * MIB + 3),
            Some(100 * MIB)
        );

        // About 200 MiB, a 4K frame of blocks of the largest size the format
        // allows, does not fit the WebGPU default of 128 MiB but fits a larger limit.
        let huge_words = (12_429u64 * 4095) as usize;
        assert_eq!(
            payload_capacity_bytes(huge_words, MIN_PAYLOAD_WORDS, 128 * MIB),
            None
        );
        assert_eq!(
            payload_capacity_bytes(huge_words, MIN_PAYLOAD_WORDS, 4095 * MIB),
            Some(256 * MIB)
        );

        // Exactly the limit fits, one word more does not.
        let words = (128 * MIB / 4) as usize;
        assert_eq!(
            payload_capacity_bytes(words, MIN_PAYLOAD_WORDS, 128 * MIB),
            Some(128 * MIB)
        );
        assert_eq!(
            payload_capacity_bytes(words + 1, MIN_PAYLOAD_WORDS, 128 * MIB),
            None
        );
    }

    #[test]
    fn the_last_level_rounds_ties_to_even_like_the_cpu() {
        let Some(context) = test_context() else {
            return;
        };

        // (k + 0.5) / 255 for k in 0..255: scaled back by 255 it lands on k + 0.5
        // whenever the float arithmetic allows, which is a tie. Then values
        // outside [0, 1], which are clamped.
        let mut values: Vec<f32> = (0..255).map(|k| (k as f32 + 0.5) / 255.0).collect();
        values.extend([1.5, -0.25, 1.0, 0.0, f32::MIN_POSITIVE, 0.999_999]);

        let expected: Vec<u8> = values
            .iter()
            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8)
            .collect();
        let ties = values
            .iter()
            .take(255)
            .enumerate()
            .filter(|(k, v)| **v * 255.0 == *k as f32 + 0.5)
            .count();
        // Round-half-up would get half of the ties wrong, so there must be plenty.
        assert!(ties >= 40, "only {ties} exact ties");

        assert_eq!(to_unorm8_on_gpu(context, &values), expected);
    }

    #[test]
    fn the_last_level_r16_rounds_ties_to_even_like_the_cpu() {
        let Some(context) = test_context() else {
            return;
        };

        // Include many exact ties (k + 0.5) / 65535, adjacent ULPs around ties,
        // 10-bit code levels, and out-of-range clamped values.
        let mut values = Vec::new();
        let mut exact_ties = 0usize;
        for k in (0u16..65535).step_by(31) {
            let boundary = (f32::from(k) + 0.5) / 65535.0;
            if boundary * 65535.0 == f32::from(k) + 0.5 {
                exact_ties += 1;
            }
            values.push(boundary.next_down());
            values.push(boundary);
            values.push(boundary.next_up());
        }
        assert!(exact_ties >= 40, "only {exact_ties} exact ties");

        values.extend([
            0.0,
            1.0 / 1023.0,
            0.5,
            511.0 / 1023.0,
            512.0 / 1023.0,
            1.0,
            -10.0,
            -0.25,
            -f32::MIN_POSITIVE,
            f32::MIN_POSITIVE,
            1.0 - 1e-6,
            1.0 + 1e-6,
            1.5,
            10.0,
        ]);

        let expected: Vec<u16> = values.iter().copied().map(crate::cpu::unorm16).collect();
        assert_eq!(to_unorm16_on_gpu(context, &values), expected);
    }

    #[test]
    fn r16_plane_fill_stores_and_rejects_non_storage_views() {
        let Some(context) = test_context() else {
            return;
        };
        if !context.supports_plane_format(PLANE_FORMAT_R16) {
            return;
        }
        let decoder = Decoder::new(context, 64, 32, ChromaSubsampling::Yuv420).expect("decoder");
        let textures = Component::ALL.map(|component| {
            decoder
                .create_plane_texture_with_format(component, PLANE_FORMAT_R16)
                .expect("r16 plane texture")
        });
        let plain_views = textures
            .each_ref()
            .map(|texture| texture.create_view(&wgpu::TextureViewDescriptor::default()));
        match decoder
            .plane_fill(plain_views.each_ref())
            .expect("r16 plane_fill")
        {
            PlaneFill::Store {
                bind_groups,
                fast_tiles,
                ..
            } => {
                let fast = !context.supports_f16();
                assert_eq!(fast_tiles, fast);
                let expected = if fast {
                    vec![true, true, true, true, true]
                } else {
                    vec![false, false, false, true, true]
                };
                assert_eq!(
                    bind_groups.iter().map(Option::is_some).collect::<Vec<_>>(),
                    expected
                );
            }
            PlaneFill::Copy => panic!("r16 planes must always store, never copy"),
        }

        // A view restricted to TEXTURE_BINDING must fail with GpuError::Texture,
        // never silently falling back to Copy.
        let sampled = wgpu::TextureViewDescriptor {
            usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
            ..Default::default()
        };
        let sampled_views = textures
            .each_ref()
            .map(|texture| texture.create_view(&sampled));
        let outcome = decoder.plane_fill(sampled_views.each_ref());
        assert!(matches!(outcome, Err(GpuError::Texture(_))));
    }

    #[test]
    fn r16_record_error_preserves_previously_assembled_frame() {
        let Some(context) = test_context() else {
            return;
        };
        if !context.supports_plane_format(PLANE_FORMAT_R16) {
            return;
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/noise_192x136_420.pwv1");
        let bytes = std::fs::read(&path).expect("testdata");
        let file = crate::bitstream::Pwv1File::parse(&bytes).expect("pwv1");
        let frame_a = file.frames().next().expect("frame").expect("valid frame");
        let frame_b = empty_frame(192, 136, ChromaSubsampling::Yuv420);

        let mut reference_decoder =
            Decoder::new(context, 192, 136, ChromaSubsampling::Yuv420).expect("decoder");
        let reference_a = reference_decoder.decode(frame_a).expect("decode Frame A");
        let reference_b = reference_decoder.decode(&frame_b).expect("decode Frame B");
        assert_ne!(reference_a.planes[0].data, reference_b.planes[0].data);

        let mut decoder =
            Decoder::new(context, 192, 136, ChromaSubsampling::Yuv420).expect("decoder");
        decoder.push_packet(frame_a).expect("push Frame A");
        assert!(decoder.is_ready(false));

        let textures = Component::ALL.map(|component| {
            decoder
                .create_plane_texture_with_format(component, PLANE_FORMAT_R16)
                .expect("r16 plane texture")
        });
        let sampled = wgpu::TextureViewDescriptor {
            usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
            ..Default::default()
        };
        let sampled_views = textures
            .each_ref()
            .map(|texture| texture.create_view(&sampled));

        let mut encoder = context
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let outcome =
            decoder.record_to_plane_textures(&frame_b, sampled_views.each_ref(), &mut encoder);
        assert!(matches!(outcome, Err(GpuError::Texture(_))), "{outcome:?}");

        let decoded = decoder
            .decode_assembled()
            .expect("decode preserved Frame A");
        for component in Component::ALL {
            let i = component.index();
            assert_eq!(decoded.planes[i].data, reference_a.planes[i].data);
        }
    }

    #[test]
    fn an_even_frame_uses_the_texture_inverse() {
        let Some(context) = test_context() else {
            return;
        };
        if !context.supports_plane_format(PLANE_FORMAT_R16) || context.supports_f16() {
            return;
        }

        let even = Decoder::new(context, 64, 64, ChromaSubsampling::Yuv420).expect("64x64");
        assert!(even.texture_idwt);
        let odd_l4 = Decoder::new(context, 160, 128, ChromaSubsampling::Yuv420).expect("160x128");
        assert!(odd_l4.texture_idwt);
        let phone =
            Decoder::new(context, 2400, 1080, ChromaSubsampling::Yuv420).expect("2400x1080");
        assert!(phone.texture_idwt);
        // 4K bands are even and the atlas fits a normal device limit.
        let _large =
            Decoder::new(context, 3840, 2160, ChromaSubsampling::Yuv420).expect("3840x2160");
        assert!(_large.texture_idwt);

        let width = 256u32;
        let height = 128u32;
        let mut encoder = crate::encode::Encoder::new(
            width,
            height,
            ChromaSubsampling::Yuv420,
            crate::encode::Signalling::default(),
        )
        .expect("encoder");
        let y: Vec<u8> = (0..height)
            .flat_map(|row| {
                (0..width).map(move |col| {
                    let ramp = (col * 255 / (width - 1)) as u8;
                    let speck = ((col.wrapping_mul(13) ^ row.wrapping_mul(7)) & 31) as u8;
                    ramp.wrapping_add(speck)
                })
            })
            .collect();
        let chroma = vec![128u8; (width as usize / 2) * (height as usize / 2)];
        let packet = encoder
            .encode([&y, &chroma, &chroma], 4_000_000)
            .expect("encode");

        let mut assembler = FrameAssembler::new(
            FrameLayout::new(width, height, ChromaSubsampling::Yuv420).expect("layout"),
        );
        assembler.push_packet(&packet).expect("packet");
        let cpu_frame = crate::cpu::decode_frame(&assembler.frame()).expect("cpu");

        let mut decoder =
            Decoder::new(context, width, height, ChromaSubsampling::Yuv420).expect("decoder");
        assert!(decoder.texture_idwt);
        let textures = Component::ALL.map(|component| {
            decoder
                .create_plane_texture_with_format(component, PLANE_FORMAT_R16)
                .expect("r16")
        });
        let views = textures
            .each_ref()
            .map(|texture| texture.create_view(&Default::default()));
        decoder.push_packet(&packet).expect("push");
        decoder
            .decode_assembled_to_plane_textures(views.each_ref())
            .expect("r16 decode");

        for (component, texture) in Component::ALL.into_iter().zip(&textures) {
            let gpu = read_r16(context, texture);
            let cpu = cpu_frame.planes[component.index()].to_unorm16();
            let max_diff = gpu
                .iter()
                .zip(&cpu)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            let squared: u128 = gpu
                .iter()
                .zip(&cpu)
                .map(|(&a, &b)| {
                    let d = i64::from(a) - i64::from(b);
                    (d * d) as u128
                })
                .sum();
            let db = if squared == 0 {
                f64::INFINITY
            } else {
                let mse = squared as f64 / cpu.len() as f64;
                10.0 * (65535.0 * 65535.0 / mse).log10()
            };
            // L0/L1 use native `vec2<f16>` workgroup storage when `SHADER_F16`
            // is available (measured: Y max_diff=56, psnr=73.71 dB on RADV) and
            // `pack2x16float` otherwise (measured: Y max_diff=73, psnr=70.62 dB
            // on Tegra X1). 1 LSB of 10-bit is 64 u16 codes (~62 dB floor).
            println!("{component:?} texture inverse max_diff={max_diff} psnr={db:.2}");
            let (max_allowed, min_psnr) = if context.supports_native_f16() {
                (64, 73.0)
            } else {
                (80, 70.0)
            };
            assert!(
                max_diff <= max_allowed && db >= min_psnr,
                "{component:?} texture inverse max_diff={max_diff} psnr={db:.2}"
            );
        }

        let gpu8 = decoder.decode(&packet).expect("8-bit");
        for (i, plane) in gpu8.planes.iter().enumerate() {
            let cpu8 = cpu_frame.planes[i].to_unorm8();
            let max_diff = plane
                .data
                .iter()
                .zip(&cpu8)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(max_diff <= 1, "plane {i} 8-bit max_diff={max_diff}");
        }
    }

    #[test]
    fn total_work_capacity_covers_l0_masked_region_on_uma_ring_slots() {
        let Some(context) = test_context() else {
            return;
        };
        if !context.supports_plane_format(PLANE_FORMAT_R16) || context.supports_f16() {
            return;
        }

        let width = 256u32;
        let height = 128u32;
        let mut encoder = crate::encode::Encoder::new(
            width,
            height,
            ChromaSubsampling::Yuv420,
            crate::encode::Signalling::default(),
        )
        .expect("encoder");
        let y: Vec<u8> = (0..height)
            .flat_map(|row| {
                (0..width).map(move |col| {
                    let ramp = (col * 255 / (width - 1)) as u8;
                    let speck = ((col.wrapping_mul(13) ^ row.wrapping_mul(7)) & 31) as u8;
                    ramp.wrapping_add(speck)
                })
            })
            .collect();
        let chroma = vec![128u8; (width as usize / 2) * (height as usize / 2)];
        let packet = encoder
            .encode([&y, &chroma, &chroma], 4_000_000)
            .expect("encode");
        let packet2 = encoder
            .encode([&y, &chroma, &chroma], 4_000_000)
            .expect("encode 2");
        let packet3 = encoder
            .encode([&y, &chroma, &chroma], 4_000_000)
            .expect("encode 3");

        let truncate_last_block = |pkt: &[u8]| -> usize {
            let mut pos = 8usize;
            let mut last_block_start = 8usize;
            while pos + 8 <= pkt.len() {
                let words = usize::from(u16::from_le_bytes([pkt[pos + 2], pkt[pos + 3]]) & 0xfff);
                assert!(words > 0 && pos + words * 4 <= pkt.len());
                last_block_start = pos;
                pos += words * 4;
            }
            assert_eq!(pos, pkt.len());
            last_block_start
        };
        let partial_packet = &packet[..truncate_last_block(&packet)];
        let partial_packet2 = &packet2[..truncate_last_block(&packet2)];
        let partial_packet3 = &packet3[..truncate_last_block(&packet3)];

        let mut decoder =
            Decoder::new(context, width, height, ChromaSubsampling::Yuv420).expect("decoder");
        assert!(decoder.texture_idwt);

        // 1. Capacity must cover the full `tile_ids` buffer including `l0_masked_region`.
        let fast = decoder.fast.as_ref().expect("fast tiles");
        let l0_masked_end = fast.l0_masked_region.offset + fast.l0_masked_region.size;
        let work_cap = decoder.total_work_capacity_bytes();
        let base_work_cap = decoder.dequant_work_capacity_bytes();
        let tile_cap = decoder.tile_capacity_bytes();
        assert!(
            work_cap >= base_work_cap + l0_masked_end,
            "total_work_capacity_bytes ({work_cap}) < dequant_work ({base_work_cap}) + l0_masked_end ({l0_masked_end})"
        );
        assert!(work_cap >= base_work_cap + tile_cap);

        // 2. Construct an upload slot sized with `base_work_cap` and `tile_cap`
        // and verify `tiles_offset` is aligned and `payload_offset` covers
        // the staged `l0_masked_region` tile IDs without overlapping `payload`.
        decoder.push_packet(partial_packet).expect("push partial");
        decoder.prepare_dequant_work(true, false, false);
        decoder.prepare_fast_tiles(FastTargetKind::R16Planes, false, false);
        let fast = decoder.fast.as_ref().expect("fast tiles");
        assert!(fast.l0_masked_count > 0, "expected masked L0 tiles");
        let tiles = fast.pending_tile_bytes().to_vec();
        assert!(
            !tiles.is_empty(),
            "expected staged tile bytes for masked L0 frame"
        );
        let work: Vec<u8> =
            bytemuck::cast_slice(&decoder.work_scratch[..decoder.work_words]).to_vec();
        let table_cap = decoder.table_capacity_bytes();
        let (_, padded) = decoder.assembler.padded_payload();
        let payload: Vec<u8> = bytemuck::cast_slice(padded).to_vec();
        let needed_words = padded.len();
        let shared = context.shares_uploads();
        let mut uma_slot = super::super::resources::UmaSlot::new(
            decoder.device(),
            DequantTarget {
                stage: &decoder.pipelines.dequant,
                pyramid: &decoder.pyramid,
                params: &decoder.dequant_params,
                dirty_ballots: &decoder.dirty_ballots,
                quad: quad_bind(decoder.quad_dequant.as_deref(), decoder.fast.as_ref()),
            },
            table_cap,
            base_work_cap,
            tile_cap,
            MIN_PAYLOAD_WORDS,
            shared,
            None,
        )
        .expect("uma slot");
        uma_slot
            .ensure_payload_capacity(
                decoder.device(),
                DequantTarget {
                    stage: &decoder.pipelines.dequant,
                    pyramid: &decoder.pyramid,
                    params: &decoder.dequant_params,
                    dirty_ballots: &decoder.dirty_ballots,
                    quad: quad_bind(decoder.quad_dequant.as_deref(), decoder.fast.as_ref()),
                },
                needed_words,
                MIN_PAYLOAD_WORDS,
                shared,
                shared,
                None,
            )
            .expect("uma payload capacity");
        assert_eq!(
            uma_slot.tiles_offset
                % u64::from(
                    decoder
                        .device()
                        .limits()
                        .min_storage_buffer_offset_alignment
                        .max(16)
                ),
            0
        );
        assert!(
            uma_slot.tiles_offset + tiles.len() as u64 <= uma_slot.payload_offset,
            "tiles ({} + {}) overlap payload_offset ({})",
            uma_slot.tiles_offset,
            tiles.len(),
            uma_slot.payload_offset
        );
        if shared {
            let slot_tiles_offset = uma_slot.tiles_offset;
            super::super::resources::write_uma_slot(
                &mut uma_slot,
                &[],
                &work,
                slot_tiles_offset,
                &tiles,
                &payload,
            )
            .expect("write_uma_slot");
            uma_slot.storage_buffer().unmap();
            uma_slot.tracker.mark_unmapped();
        } else {
            let payload_cap_bytes = uma_slot.payload_capacity_words as u64 * 4;
            let tile_src_offset = table_cap + base_work_cap + payload_cap_bytes;
            let cap = tile_src_offset + tiles.len() as u64;
            let staging = super::super::resources::StagingSlot::new(decoder.device(), cap)
                .expect("staging slot");
            super::super::resources::write_staging_slot(
                &staging,
                table_cap,
                base_work_cap,
                tile_src_offset,
                &[],
                &work,
                &payload,
                &tiles,
            )
            .expect("write_staging_slot");
            staging.buffer.unmap();
            staging.buffer.destroy();
        }
        uma_slot.storage_buffer().destroy();
        uma_slot.block_offsets_buffer().destroy();

        // 3. Submit consecutive frames (full then masked) via `submit_assembled_to_plane_textures`
        // so ring slot allocation + GPU execution on masked L0 YUV420 are exercised end-to-end.
        decoder.clear();
        let textures = Component::ALL.map(|component| {
            decoder
                .create_plane_texture_with_format(component, PLANE_FORMAT_R16)
                .expect("r16")
        });
        let views = textures
            .each_ref()
            .map(|texture| texture.create_view(&Default::default()));
        decoder.push_packet(&packet).expect("push full");
        decoder
            .submit_assembled_to_plane_textures(views.each_ref())
            .expect("submit full");
        decoder
            .push_packet(partial_packet2)
            .expect("push partial 1");
        decoder
            .submit_assembled_to_plane_textures(views.each_ref())
            .expect("submit partial 1");
        decoder
            .push_packet(partial_packet3)
            .expect("push partial 2");
        decoder
            .submit_assembled_to_plane_textures(views.each_ref())
            .expect("submit partial 2");
        decoder
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");

        let mut assembler = FrameAssembler::new(
            FrameLayout::new(width, height, ChromaSubsampling::Yuv420).expect("layout"),
        );
        assembler.push_packet(partial_packet3).expect("cpu partial");
        let cpu_frame = crate::cpu::decode_frame(&assembler.frame()).expect("cpu decode");
        for (component, texture) in Component::ALL.into_iter().zip(&textures) {
            let gpu = read_r16(context, texture);
            let cpu = cpu_frame.planes[component.index()].to_unorm16();
            let max_diff = gpu
                .iter()
                .zip(&cpu)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            // L0/L1 fp16 workgroup packing (matching other decoders' `packHalf2x16`
            // on the 10-bit path) measures Y max_diff=73, Cb/Cr=0 here.
            // 1 LSB of 10-bit is 64 u16 codes (~62 dB floor).
            let max_allowed = if context.supports_native_f16() {
                80
            } else {
                96
            };
            assert!(
                max_diff <= max_allowed,
                "{component:?} masked L0 r16 max_diff={max_diff}"
            );
        }
    }

    #[derive(Debug)]
    struct MockCachedUmaBuffer {
        buffer: wgpu::Buffer,
        words: Vec<u32>,
        queue: wgpu::Queue,
    }

    impl super::super::resources::CachedUmaBuffer for MockCachedUmaBuffer {
        fn buffer(&self) -> &wgpu::Buffer {
            &self.buffer
        }

        fn as_bytes(&self) -> &[u8] {
            bytemuck::cast_slice(&self.words)
        }

        fn as_mut_bytes(&mut self) -> &mut [u8] {
            bytemuck::cast_slice_mut(&mut self.words)
        }

        fn flush_ranges(&self, ranges: &[(u64, u64)]) -> Result<(), GpuError> {
            let bytes = bytemuck::cast_slice::<u32, u8>(&self.words);
            for &(offset, len) in ranges {
                if len == 0 {
                    continue;
                }
                let start = offset as usize;
                let end = start + len as usize;
                self.queue
                    .write_buffer(&self.buffer, offset, &bytes[start..end]);
            }
            Ok(())
        }
    }

    #[derive(Debug)]
    struct MockCachedUmaAllocator {
        device: wgpu::Device,
        queue: wgpu::Queue,
    }

    impl super::super::resources::CachedUmaAllocator for MockCachedUmaAllocator {
        fn allocate(
            &self,
            label: &str,
            size: u64,
            usage: wgpu::BufferUsages,
        ) -> Result<Box<dyn super::super::resources::CachedUmaBuffer>, GpuError> {
            let word_len = usize::try_from(size.div_ceil(4)).unwrap_or(1);
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (word_len * 4) as u64,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            Ok(Box::new(MockCachedUmaBuffer {
                buffer,
                words: vec![0u32; word_len],
                queue: self.queue.clone(),
            }))
        }
    }

    #[test]
    fn push_direct_falls_back_without_blocking_when_ring_slots_are_busy() {
        let Some(context) = test_context() else {
            return;
        };
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/noise_192x136_420.pwv1");
        let bytes = std::fs::read(&path).expect("testdata");
        let file = crate::bitstream::Pwv1File::parse(&bytes).expect("pwv1");
        let frame = file.frames().next().expect("frame").expect("valid frame");

        let mut reference_decoder =
            Decoder::new(context, 192, 136, ChromaSubsampling::Yuv420).expect("reference decoder");
        let reference = reference_decoder.decode(frame).expect("reference decode");

        let mut decoder =
            Decoder::new(context, 192, 136, ChromaSubsampling::Yuv420).expect("decoder");
        let allocator: Arc<dyn super::super::resources::CachedUmaAllocator> =
            Arc::new(MockCachedUmaAllocator {
                device: decoder.device.clone(),
                queue: decoder.queue.clone(),
            });
        let table_cap = decoder.table_capacity_bytes();
        let base_work_cap = decoder.dequant_work_capacity_bytes();
        let tile_cap = decoder.tile_capacity_bytes();
        let dequant = DequantTarget {
            stage: &decoder.pipelines.dequant,
            pyramid: &decoder.pyramid,
            params: &decoder.dequant_params,
            dirty_ballots: &decoder.dirty_ballots,
            quad: quad_bind(decoder.quad_dequant.as_deref(), decoder.fast.as_ref()),
        };
        let uploads = super::super::resources::DecoderUploads::new(
            &decoder.device,
            dequant,
            table_cap,
            base_work_cap,
            tile_cap,
            MIN_PAYLOAD_WORDS,
            true,
            Some(allocator),
        )
        .expect("cached uma uploads");
        let old_uploads = std::mem::replace(&mut decoder.uploads, uploads);
        old_uploads.destroy_all();
        decoder.direct_uma_assembly = true;

        // Grow the ring to all MAX_UPLOAD_RING_SLOTS (4) and mark all slots in-flight.
        for expected_idx in 0..super::super::resources::MAX_UPLOAD_RING_SLOTS {
            let dequant = DequantTarget {
                stage: &decoder.pipelines.dequant,
                pyramid: &decoder.pyramid,
                params: &decoder.dequant_params,
                dirty_ballots: &decoder.dirty_ballots,
                quad: quad_bind(decoder.quad_dequant.as_deref(), decoder.fast.as_ref()),
            };
            let idx = decoder
                .uploads
                .acquire_ready_cached_slot(
                    &decoder.device,
                    &decoder.queue,
                    decoder.turns.as_deref(),
                    dequant,
                    table_cap,
                    base_work_cap,
                    tile_cap,
                    MIN_PAYLOAD_WORDS,
                    true,
                    true,
                )
                .expect("acquire")
                .expect("slot");
            assert_eq!(idx, expected_idx);
            decoder.uploads.slot_mut(idx).record_used = true;
        }
        assert_eq!(super::super::resources::MAX_UPLOAD_RING_SLOTS, 4);

        // 1. `push_packet` must not block when all 4 slots are busy; it falls back cleanly.
        decoder.push_packet(frame).expect("push_packet fallback");
        assert!(decoder.direct_slot.is_none());
        assert!(decoder.is_ready(false));

        // Free one slot for submit time and verify decoded output matches reference.
        {
            let slot = decoder.uploads.slot_mut(0);
            slot.record_used = false;
            slot.last_submission = None;
        }
        let decoded = decoder.decode_assembled().expect("decode fallback packet");
        for component in Component::ALL {
            assert_eq!(
                decoded.planes[component.index()].data,
                reference.planes[component.index()].data
            );
        }

        // 2. `push_record_spans` must likewise fall back without blocking when all 4 slots are busy.
        decoder.clear();
        for idx in 0..super::super::resources::MAX_UPLOAD_RING_SLOTS {
            decoder.uploads.slot_mut(idx).record_used = true;
        }
        let spans: Vec<&[u8]> = frame.chunks(128).collect();
        decoder
            .push_record_spans(&spans)
            .expect("push_record_spans fallback");
        assert!(decoder.direct_slot.is_none());
        assert!(decoder.is_ready(false));

        {
            let slot = decoder.uploads.slot_mut(0);
            slot.record_used = false;
            slot.last_submission = None;
        }
        let decoded = decoder.decode_assembled().expect("decode fallback spans");
        for component in Component::ALL {
            assert_eq!(
                decoded.planes[component.index()].data,
                reference.planes[component.index()].data
            );
        }

        // 3. With a ready slot available, direct assembly + direct work/tile writes decode identically.
        decoder.clear();
        {
            let slot = decoder.uploads.slot_mut(2);
            slot.record_used = false;
            slot.last_submission = None;
        }
        decoder
            .push_record_spans(&spans)
            .expect("push_record_spans direct");
        assert!(decoder.direct_slot.is_some());
        let decoded = decoder.decode_assembled().expect("decode direct spans");
        for component in Component::ALL {
            assert_eq!(
                decoded.planes[component.index()].data,
                reference.planes[component.index()].data
            );
        }

        // 4. Direct tile_ids + dequant_work + Arc<PlaneFill> cache on r16 planes.
        if context.supports_plane_format(PLANE_FORMAT_R16) {
            let textures = Component::ALL.map(|component| {
                decoder
                    .create_plane_texture_with_format(component, PLANE_FORMAT_R16)
                    .expect("r16")
            });
            let views = textures
                .each_ref()
                .map(|texture| texture.create_view(&Default::default()));
            decoder.clear();
            decoder
                .push_record_spans(&spans)
                .expect("push_record_spans r16 #1");
            assert!(decoder.direct_slot.is_some());
            decoder
                .submit_assembled_to_plane_textures(views.each_ref())
                .expect("submit r16 #1");
            decoder.clear();
            decoder
                .push_record_spans(&spans)
                .expect("push_record_spans r16 #2");
            assert!(decoder.direct_slot.is_some());
            decoder
                .submit_assembled_to_plane_textures(views.each_ref())
                .expect("submit r16 #2");
            decoder
                .device()
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");

            let mut assembler = FrameAssembler::new(
                FrameLayout::new(192, 136, ChromaSubsampling::Yuv420).expect("layout"),
            );
            assembler.push_packet(frame).expect("cpu frame");
            let cpu_frame = crate::cpu::decode_frame(&assembler.frame()).expect("cpu decode");
            for (component, texture) in Component::ALL.into_iter().zip(&textures) {
                let gpu = read_r16(context, texture);
                let cpu = cpu_frame.planes[component.index()].to_unorm16();
                let max_diff = gpu
                    .iter()
                    .zip(&cpu)
                    .map(|(&a, &b)| a.abs_diff(b))
                    .max()
                    .unwrap_or(0);
                // DX12 SM 5.1 `f32tof16` truncates toward zero instead of RNE,
                // landing up to ~85 u16 codes (~1.33 10-bit LSBs) on high-noise
                // frames when native f16 is unavailable.
                let max_allowed = if context.supports_native_f16() {
                    80
                } else {
                    96
                };
                assert!(
                    max_diff <= max_allowed,
                    "{component:?} direct r16 max_diff={max_diff}"
                );
            }
        }
    }

    #[test]
    fn direct_slot_tile_ids_binding_across_ring_slots_resize_and_mixed_frames() {
        let Some(context) = test_context() else {
            return;
        };
        if !context.supports_plane_format(PLANE_FORMAT_R16) || context.supports_f16() {
            return;
        }

        let width = 512u32;
        let height = 320u32;
        let mut encoder = crate::encode::Encoder::new(
            width,
            height,
            ChromaSubsampling::Yuv420,
            crate::encode::Signalling::default(),
        )
        .expect("encoder");

        let make_luma = |seed: u32| -> Vec<u8> {
            (0..height)
                .flat_map(|row| {
                    (0..width).map(move |col| {
                        let v = (col.wrapping_mul(37) ^ row.wrapping_mul(53))
                            .wrapping_add(seed.wrapping_mul(97))
                            .wrapping_mul(2_654_435_761);
                        (v >> 24) as u8
                    })
                })
                .collect()
        };
        let make_chroma = |seed: u32| -> Vec<u8> {
            (0..height / 2)
                .flat_map(|row| {
                    (0..width / 2).map(move |col| {
                        let v = (col.wrapping_mul(19) ^ row.wrapping_mul(41))
                            .wrapping_add(seed.wrapping_mul(61))
                            .wrapping_mul(2_654_435_761);
                        128u8.wrapping_add(((v >> 26) as u8) & 63)
                    })
                })
                .collect()
        };

        let y_a = make_luma(1);
        let c_a = make_chroma(1);
        let y_b = make_luma(2);
        let c_b = make_chroma(2);

        // Truncate the last detail block to exercise masked & concealed L0 paths.
        let truncate_last_block = |pkt: &[u8]| -> usize {
            let mut pos = 8usize;
            let mut last_block_start = 8usize;
            while pos + 8 <= pkt.len() {
                let words = usize::from(u16::from_le_bytes([pkt[pos + 2], pkt[pos + 3]]) & 0xfff);
                assert!(words > 0 && pos + words * 4 <= pkt.len());
                last_block_start = pos;
                pos += words * 4;
            }
            assert_eq!(pos, pkt.len());
            last_block_start
        };

        // Small packets fit in initial MIN_PAYLOAD_WORDS (16 Ki words = 64 KiB).
        let seed_pkt = encoder
            .encode([&y_a, &c_a, &c_a], 16_000)
            .expect("encode seed");
        let small_full_a = encoder
            .encode([&y_a, &c_a, &c_a], 16_000)
            .expect("encode small A");
        let small_full_a_repeat = encoder
            .encode([&y_a, &c_a, &c_a], 16_000)
            .expect("encode small A repeat");
        let small_full_b1 = encoder
            .encode([&y_b, &c_b, &c_b], 16_000)
            .expect("encode small B1");
        let small_full_b2 = encoder
            .encode([&y_b, &c_b, &c_b], 16_000)
            .expect("encode small B2");
        let small_full_a_restore = encoder
            .encode([&y_a, &c_a, &c_a], 16_000)
            .expect("encode small A restore");
        let small_partial_b1 = &small_full_b1[..truncate_last_block(&small_full_b1)];
        let small_partial_b2 = &small_full_b2[..truncate_last_block(&small_full_b2)];

        let mut reference =
            Decoder::new(context, width, height, ChromaSubsampling::Yuv420).expect("reference");
        let ref_textures = Component::ALL.map(|component| {
            reference
                .create_plane_texture_with_format(component, PLANE_FORMAT_R16)
                .expect("ref r16")
        });
        let ref_views = ref_textures
            .each_ref()
            .map(|texture| texture.create_view(&Default::default()));

        let mut decoder =
            Decoder::new(context, width, height, ChromaSubsampling::Yuv420).expect("decoder");
        let allocator: Arc<dyn super::super::resources::CachedUmaAllocator> =
            Arc::new(MockCachedUmaAllocator {
                device: decoder.device.clone(),
                queue: decoder.queue.clone(),
            });
        let table_cap = decoder.table_capacity_bytes();
        let base_work_cap = decoder.dequant_work_capacity_bytes();
        let tile_cap = decoder.tile_capacity_bytes();
        let dequant = DequantTarget {
            stage: &decoder.pipelines.dequant,
            pyramid: &decoder.pyramid,
            params: &decoder.dequant_params,
            dirty_ballots: &decoder.dirty_ballots,
            quad: quad_bind(decoder.quad_dequant.as_deref(), decoder.fast.as_ref()),
        };
        let uploads = super::super::resources::DecoderUploads::new(
            &decoder.device,
            dequant,
            table_cap,
            base_work_cap,
            tile_cap,
            MIN_PAYLOAD_WORDS,
            true,
            Some(allocator),
        )
        .expect("cached uma uploads");
        let old_uploads = std::mem::replace(&mut decoder.uploads, uploads);
        old_uploads.destroy_all();
        decoder.direct_uma_assembly = true;

        let textures = Component::ALL.map(|component| {
            decoder
                .create_plane_texture_with_format(component, PLANE_FORMAT_R16)
                .expect("r16")
        });
        let views = textures
            .each_ref()
            .map(|texture| texture.create_view(&Default::default()));

        // Grow the ring to all MAX_UPLOAD_RING_SLOTS (4) slots up front.
        for expected_idx in 0..super::super::resources::MAX_UPLOAD_RING_SLOTS {
            let dequant = DequantTarget {
                stage: &decoder.pipelines.dequant,
                pyramid: &decoder.pyramid,
                params: &decoder.dequant_params,
                dirty_ballots: &decoder.dirty_ballots,
                quad: quad_bind(decoder.quad_dequant.as_deref(), decoder.fast.as_ref()),
            };
            let idx = decoder
                .uploads
                .acquire_ready_cached_slot(
                    &decoder.device,
                    &decoder.queue,
                    decoder.turns.as_deref(),
                    dequant,
                    table_cap,
                    base_work_cap,
                    tile_cap,
                    MIN_PAYLOAD_WORDS,
                    true,
                    true,
                )
                .expect("acquire seed slot")
                .expect("seed slot");
            assert_eq!(idx, expected_idx);
            decoder.uploads.slot_mut(idx).record_used = true;
        }
        for slot_idx in 0..super::super::resources::MAX_UPLOAD_RING_SLOTS {
            let slot = decoder.uploads.slot_mut(slot_idx);
            slot.record_used = false;
            slot.last_submission = None;
        }

        // Step across all 4 slots with mixed full, masked, concealed, and repeated frames.
        // Force a specific slot ready at each step by marking the other 3 slots busy.
        let run_step = |dec: &mut Decoder,
                        ref_dec: &mut Decoder,
                        slot_idx: usize,
                        pkt: &[u8],
                        conceal: bool,
                        expect_direct: bool| {
            for idx in 0..super::super::resources::MAX_UPLOAD_RING_SLOTS {
                let slot = dec.uploads.slot_mut(idx);
                slot.record_used = idx != slot_idx;
                if idx == slot_idx {
                    slot.last_submission = None;
                }
            }
            dec.set_concealment(conceal);
            ref_dec.set_concealment(conceal);

            dec.push_packet(pkt).expect("push direct");
            assert_eq!(dec.direct_slot.is_some(), expect_direct);
            dec.submit_assembled_to_plane_textures(views.each_ref())
                .expect("submit direct");
            dec.device()
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll direct");
            // Restore all slots ready after poll.
            for idx in 0..super::super::resources::MAX_UPLOAD_RING_SLOTS {
                let slot = dec.uploads.slot_mut(idx);
                slot.record_used = false;
                slot.last_submission = None;
            }

            ref_dec.push_packet(pkt).expect("push ref");
            ref_dec
                .decode_assembled_to_plane_textures(ref_views.each_ref())
                .expect("decode ref");

            for (component, (got_tex, ref_tex)) in Component::ALL
                .into_iter()
                .zip(textures.iter().zip(&ref_textures))
            {
                let got = read_r16(context, got_tex);
                let expected = read_r16(context, ref_tex);
                assert_eq!(
                    got, expected,
                    "slot {slot_idx} conceal={conceal} {component:?} mismatch"
                );
            }
        };

        // Reset sequence numbers cleanly once for the mixed sequence.
        decoder.clear();
        reference.clear();
        // Prime culling history with seed_pkt on slot 0.
        run_step(&mut decoder, &mut reference, 0, &seed_pkt, false, true);
        // Slot 0: full A
        run_step(&mut decoder, &mut reference, 0, &small_full_a, false, true);
        // Slot 1: repeated identical full A on a different slot (change.count == 0)
        run_step(
            &mut decoder,
            &mut reference,
            1,
            &small_full_a_repeat,
            false,
            true,
        );
        // Slot 2: masked partial B (concealment = false)
        run_step(
            &mut decoder,
            &mut reference,
            2,
            small_partial_b1,
            false,
            true,
        );
        // Slot 3: concealed partial B (concealment = true)
        run_step(
            &mut decoder,
            &mut reference,
            3,
            small_partial_b2,
            true,
            true,
        );
        // Slot 2 again: transition masked -> full on same slot
        run_step(
            &mut decoder,
            &mut reference,
            2,
            &small_full_a_restore,
            false,
            true,
        );

        // Now resize every slot's storage via a large packet (spills first, bumping
        // storage_generation to 1) and verify subsequent direct-slot large frames
        // on each slot use generation 1 and prune generation 0 entries.
        for slot_idx in 0..super::super::resources::MAX_UPLOAD_RING_SLOTS {
            let large_full_a = encoder
                .encode([&y_a, &c_a, &c_a], 160_000)
                .expect("encode large A");
            assert!(
                large_full_a.len() > MIN_PAYLOAD_WORDS * 4,
                "large packet ({} bytes) must exceed MIN_PAYLOAD_WORDS ({} bytes)",
                large_full_a.len(),
                MIN_PAYLOAD_WORDS * 4
            );
            let large_full_b_for_partial = encoder
                .encode([&y_b, &c_b, &c_b], 160_000)
                .expect("encode large B partial");
            let large_partial_b =
                &large_full_b_for_partial[..truncate_last_block(&large_full_b_for_partial)];
            let large_full_b = encoder
                .encode([&y_b, &c_b, &c_b], 160_000)
                .expect("encode large B");

            assert_eq!(decoder.uploads.slot(slot_idx).storage_generation, 0);
            run_step(
                &mut decoder,
                &mut reference,
                slot_idx,
                &large_full_a,
                false,
                false,
            );
            assert_eq!(decoder.uploads.slot(slot_idx).storage_generation, 1);
            run_step(
                &mut decoder,
                &mut reference,
                slot_idx,
                large_partial_b,
                false,
                true,
            );
            run_step(
                &mut decoder,
                &mut reference,
                slot_idx,
                &large_full_b,
                false,
                true,
            );
        }

        let fast = decoder.fast.as_ref().expect("fast tiles");
        assert!(
            fast.cached_planes.iter().all(|entry| matches!(
                entry.tile_source,
                TileBindingKey::UmaSlot { generation: 1, .. }
            )),
            "expected all cached_planes entries to point to generation 1 after resize"
        );
    }

    #[test]
    fn cached_uma_submit_assembled_acquires_caller_queue_lock_once_per_frame() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let Some(base_context) = test_context() else {
            return;
        };
        let locks = Arc::new(AtomicUsize::new(0));
        let unlocks = Arc::new(AtomicUsize::new(0));
        struct CountingLock {
            locks: Arc<AtomicUsize>,
            unlocks: Arc<AtomicUsize>,
        }
        impl super::super::context::CallerQueueLock for CountingLock {
            fn lock(&self) {
                self.locks.fetch_add(1, Ordering::SeqCst);
            }
            fn unlock(&self) {
                self.unlocks.fetch_add(1, Ordering::SeqCst);
            }
        }

        let allocator: Arc<dyn super::super::resources::CachedUmaAllocator> =
            Arc::new(MockCachedUmaAllocator {
                device: base_context.device().clone(),
                queue: base_context.queue().clone(),
            });
        let turns = Arc::new(QueueTurns::with_caller_lock(Box::new(CountingLock {
            locks: Arc::clone(&locks),
            unlocks: Arc::clone(&unlocks),
        })));
        let context = base_context
            .clone()
            .with_cached_uma(Arc::clone(&allocator))
            .with_direct_uma_assembly(true)
            .with_queue_turns(turns);

        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/noise_192x136_420.pwv1");
        let bytes = std::fs::read(&path).expect("testdata");
        let file = crate::bitstream::Pwv1File::parse(&bytes).expect("pwv1");
        let frame = file.frames().next().expect("frame").expect("valid frame");

        let mut decoder =
            Decoder::new(&context, 192, 136, ChromaSubsampling::Yuv420).expect("decoder");
        if !decoder.uploads.uses_cached_uma() {
            let table_cap = decoder.table_capacity_bytes();
            let base_work_cap = decoder.dequant_work_capacity_bytes();
            let tile_cap = decoder.tile_capacity_bytes();
            let dequant = DequantTarget {
                stage: &decoder.pipelines.dequant,
                pyramid: &decoder.pyramid,
                params: &decoder.dequant_params,
                dirty_ballots: &decoder.dirty_ballots,
                quad: quad_bind(decoder.quad_dequant.as_deref(), decoder.fast.as_ref()),
            };
            let uploads = super::super::resources::DecoderUploads::new(
                &decoder.device,
                dequant,
                table_cap,
                base_work_cap,
                tile_cap,
                MIN_PAYLOAD_WORDS,
                true,
                Some(allocator),
            )
            .expect("cached uma uploads");
            let old_uploads = std::mem::replace(&mut decoder.uploads, uploads);
            old_uploads.destroy_all();
            decoder.direct_uma_assembly = true;
        }

        let textures = Component::ALL.map(|component| {
            decoder
                .create_plane_texture_with_format(component, PLANE_FORMAT)
                .expect("plane texture")
        });
        let views = textures
            .each_ref()
            .map(|texture| texture.create_view(&Default::default()));

        locks.store(0, Ordering::SeqCst);
        unlocks.store(0, Ordering::SeqCst);
        // Run past MAX_UPLOAD_RING_SLOTS (4) to cover both slot growth and slot reuse.
        let frames = super::super::resources::MAX_UPLOAD_RING_SLOTS + 2;
        for frame_idx in 0..frames {
            let before_locks = locks.load(Ordering::SeqCst);
            let before_unlocks = unlocks.load(Ordering::SeqCst);
            decoder.clear();
            decoder.push_packet(frame).expect("push packet");
            decoder
                .submit_assembled_to_plane_textures(views.each_ref())
                .expect("submit_assembled_to_plane_textures");
            assert_eq!(
                locks.load(Ordering::SeqCst) - before_locks,
                1,
                "frame {frame_idx} acquired caller queue lock more/less than once"
            );
            assert_eq!(
                unlocks.load(Ordering::SeqCst) - before_unlocks,
                1,
                "frame {frame_idx} released caller queue lock more/less than once"
            );
        }
        decoder
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        assert_eq!(locks.load(Ordering::SeqCst), frames);
        assert_eq!(unlocks.load(Ordering::SeqCst), frames);
    }

    #[test]
    fn set_concealment_prewarms_pipeline_when_enabled() {
        let context = match GpuContext::new(&crate::gpu::GpuOptions::from_env().unwrap_or_default())
        {
            Ok(context) => context,
            Err(error) => {
                let required =
                    std::env::var_os("EMBERWAVE_REQUIRE_GPU").is_some_and(|v| !v.is_empty());
                assert!(
                    !required,
                    "a GPU is required but none is available: {error}"
                );
                eprintln!("no GPU available, skipping: {error}");
                return;
            }
        };
        let mut decoder =
            Decoder::new(&context, 192, 136, ChromaSubsampling::Yuv420).expect("decoder");
        assert!(!decoder.concealment());
        assert!(!decoder.conceal_pipeline.is_compiled());
        assert!(decoder.conceal.is_none());

        decoder.set_concealment(false);
        assert!(!decoder.conceal_pipeline.is_compiled());

        decoder.set_concealment(true);
        assert!(decoder.concealment());
        assert!(decoder.conceal_pipeline.is_compiled());
        assert!(decoder.conceal.is_none());
    }

    fn read_r16(context: &GpuContext, texture: &wgpu::Texture) -> Vec<u16> {
        let width = texture.width();
        let height = texture.height();
        let row = width * 2;
        let padded =
            row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = context.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("r16 readback"),
            size: u64::from(padded) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = context.device().create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            texture.size(),
        );
        context.queue().submit([encoder.finish()]);
        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| result.expect("map"));
        context
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let mapped = slice.get_mapped_range().expect("mapped");
        mapped
            .chunks(padded as usize)
            .flat_map(|line| {
                line[..row as usize]
                    .chunks_exact(2)
                    .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]))
            })
            .collect()
    }

    fn read_r8(context: &GpuContext, texture: &wgpu::Texture) -> Vec<u8> {
        let width = texture.width();
        let height = texture.height();
        let padded =
            width.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = context.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("r8 readback"),
            size: u64::from(padded) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = context.device().create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            texture.size(),
        );
        context.queue().submit([encoder.finish()]);
        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| result.expect("map"));
        context
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let mapped = slice.get_mapped_range().expect("mapped");
        mapped
            .chunks(padded as usize)
            .flat_map(|line| line[..width as usize].iter().copied())
            .collect()
    }

    #[test]
    fn portable_texture_inverse_matches_subgroup_bit_for_bit() {
        let Some(sg_ctx) = test_context() else {
            return;
        };
        if !sg_ctx.subgroup_quads() || sg_ctx.supports_f16() {
            return;
        }
        let mut portable_opts = crate::gpu::GpuOptions::from_env().unwrap_or_default();
        portable_opts.subgroup_quads = false;
        let portable_ctx = GpuContext::new(&portable_opts).expect("portable context");
        assert!(!portable_ctx.subgroup_quads());

        for (width, height, chroma) in [
            (256u32, 128u32, ChromaSubsampling::Yuv420),
            (320u32, 192u32, ChromaSubsampling::Yuv420),
            (1280u32, 720u32, ChromaSubsampling::Yuv420),
            (2560u32, 1440u32, ChromaSubsampling::Yuv420),
            (256u32, 128u32, ChromaSubsampling::Yuv444),
        ] {
            let mut encoder = crate::encode::Encoder::new(
                width,
                height,
                chroma,
                crate::encode::Signalling::default(),
            )
            .expect("encoder");
            let y: Vec<u8> = (0..height)
                .flat_map(|row| {
                    (0..width).map(move |col| {
                        let ramp = (col * 255 / (width - 1)) as u8;
                        let tex = ((col.wrapping_mul(17) ^ row.wrapping_mul(11)) & 63) as u8;
                        ramp.wrapping_add(tex)
                    })
                })
                .collect();
            let (cw, ch) = match chroma {
                ChromaSubsampling::Yuv420 => (width / 2, height / 2),
                ChromaSubsampling::Yuv444 => (width, height),
            };
            let cb: Vec<u8> = (0..ch)
                .flat_map(|row| (0..cw).map(move |col| ((col * 7 + row * 13 + 64) & 255) as u8))
                .collect();
            let cr: Vec<u8> = (0..ch)
                .flat_map(|row| (0..cw).map(move |col| ((col * 19 + row * 5 + 128) & 255) as u8))
                .collect();
            let full = encoder.encode([&y, &cb, &cr], 4_000_000).expect("full");
            let low = encoder.encode([&y, &cb, &cr], 20_000).expect("low");

            let mut sg_dec = Decoder::new(sg_ctx, width, height, chroma).expect("sg decoder");
            let mut pt_dec =
                Decoder::new(&portable_ctx, width, height, chroma).expect("portable decoder");
            assert!(sg_dec.texture_idwt);
            assert!(pt_dec.texture_idwt);

            let sg_tex = Component::ALL.map(|c| sg_dec.create_plane_texture(c).expect("sg plane"));
            let pt_tex = Component::ALL.map(|c| pt_dec.create_plane_texture(c).expect("pt plane"));
            let copy_usage = wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING;
            let make_copy = |ctx: &GpuContext, c: Component| {
                let (pw, ph) = match c {
                    Component::Y => (width, height),
                    Component::Cb | Component::Cr => (cw, ch),
                };
                ctx.device().create_texture(&wgpu::TextureDescriptor {
                    label: Some("copy plane"),
                    size: wgpu::Extent3d {
                        width: pw,
                        height: ph,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: PLANE_FORMAT,
                    usage: copy_usage,
                    view_formats: &[],
                })
            };
            let sg_copy = Component::ALL.map(|c| make_copy(sg_ctx, c));
            let pt_copy = Component::ALL.map(|c| make_copy(&portable_ctx, c));
            let sg_views = sg_tex
                .each_ref()
                .map(|t| t.create_view(&Default::default()));
            let pt_views = pt_tex
                .each_ref()
                .map(|t| t.create_view(&Default::default()));
            let sg_copy_views = sg_copy
                .each_ref()
                .map(|t| t.create_view(&Default::default()));
            let pt_copy_views = pt_copy
                .each_ref()
                .map(|t| t.create_view(&Default::default()));

            for (label, pkt) in [("full", &full), ("low", &low)] {
                sg_dec.clear();
                pt_dec.clear();
                sg_dec.push_packet(pkt).expect("sg copy push");
                pt_dec.push_packet(pkt).expect("pt copy push");
                sg_dec
                    .decode_assembled_to_plane_textures(sg_copy_views.each_ref())
                    .expect("sg copy planes");
                pt_dec
                    .decode_assembled_to_plane_textures(pt_copy_views.each_ref())
                    .expect("pt copy planes");

                sg_dec.clear();
                pt_dec.clear();
                sg_dec.push_packet(pkt).expect("sg push");
                pt_dec.push_packet(pkt).expect("pt push");
                sg_dec
                    .decode_assembled_to_plane_textures(sg_views.each_ref())
                    .expect("sg planes");
                pt_dec
                    .decode_assembled_to_plane_textures(pt_views.each_ref())
                    .expect("pt planes");

                for (i, c) in Component::ALL.into_iter().enumerate() {
                    let sg_c = read_r8(sg_ctx, &sg_copy[i]);
                    let pt_c = read_r8(&portable_ctx, &pt_copy[i]);
                    let sg_s = read_r8(sg_ctx, &sg_tex[i]);
                    let pt_s = read_r8(&portable_ctx, &pt_tex[i]);
                    assert_eq!(
                        pt_c, sg_c,
                        "packed texture mismatch {width}x{height} {chroma:?} {label} {c:?}"
                    );
                    assert_eq!(
                        pt_s, sg_s,
                        "direct store mismatch {width}x{height} {chroma:?} {label} {c:?}"
                    );
                    assert_eq!(
                        sg_s, sg_c,
                        "store vs copy mismatch {width}x{height} {chroma:?} {label} {c:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn wg128_texture_inverse_matches_wg64_bit_for_bit() {
        let Some(base_ctx) = test_context() else {
            return;
        };
        if base_ctx.supports_f16() {
            return;
        }
        let mut wg64_opts = crate::gpu::GpuOptions::from_env().unwrap_or_default();
        wg64_opts.subgroup_quads = false;
        wg64_opts.texture_wg128 = Some(false);
        let wg64_ctx = GpuContext::new(&wg64_opts).expect("wg64 context");
        assert!(!wg64_ctx.texture_wg128());

        let mut wg128_opts = crate::gpu::GpuOptions::from_env().unwrap_or_default();
        wg128_opts.subgroup_quads = false;
        wg128_opts.texture_wg128 = Some(true);
        let wg128_ctx = GpuContext::new(&wg128_opts).expect("wg128 context");
        if !wg128_ctx.texture_wg128() {
            return;
        }

        for (width, height, chroma) in [
            (256u32, 128u32, ChromaSubsampling::Yuv420),
            (320u32, 192u32, ChromaSubsampling::Yuv420),
            (1280u32, 720u32, ChromaSubsampling::Yuv420),
            (2560u32, 1440u32, ChromaSubsampling::Yuv420),
            (256u32, 128u32, ChromaSubsampling::Yuv444),
        ] {
            let mut encoder = crate::encode::Encoder::new(
                width,
                height,
                chroma,
                crate::encode::Signalling::default(),
            )
            .expect("encoder");
            let y: Vec<u8> = (0..height)
                .flat_map(|row| {
                    (0..width).map(move |col| {
                        let ramp = (col * 255 / (width - 1)) as u8;
                        let tex = ((col.wrapping_mul(17) ^ row.wrapping_mul(11)) & 63) as u8;
                        ramp.wrapping_add(tex)
                    })
                })
                .collect();
            let (cw, ch) = match chroma {
                ChromaSubsampling::Yuv420 => (width / 2, height / 2),
                ChromaSubsampling::Yuv444 => (width, height),
            };
            let cb: Vec<u8> = (0..ch)
                .flat_map(|row| (0..cw).map(move |col| ((col * 7 + row * 13 + 64) & 255) as u8))
                .collect();
            let cr: Vec<u8> = (0..ch)
                .flat_map(|row| (0..cw).map(move |col| ((col * 19 + row * 5 + 128) & 255) as u8))
                .collect();
            let full = encoder.encode([&y, &cb, &cr], 4_000_000).expect("full");
            let low = encoder.encode([&y, &cb, &cr], 20_000).expect("low");
            let ll_only = encoder.encode([&y, &cb, &cr], 1_000).expect("ll_only");

            let mut d64 = Decoder::new(&wg64_ctx, width, height, chroma).expect("wg64 decoder");
            let mut d128 = Decoder::new(&wg128_ctx, width, height, chroma).expect("wg128 decoder");
            assert!(d64.texture_idwt);
            assert!(d128.texture_idwt);
            assert!(!d64.texture_wg128);
            assert!(d128.texture_wg128);

            let tex64 = Component::ALL.map(|c| d64.create_plane_texture(c).expect("wg64 plane"));
            let tex128 = Component::ALL.map(|c| d128.create_plane_texture(c).expect("wg128 plane"));
            let copy_usage = wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING;
            let make_copy = |ctx: &GpuContext, c: Component| {
                let (pw, ph) = match c {
                    Component::Y => (width, height),
                    Component::Cb | Component::Cr => (cw, ch),
                };
                ctx.device().create_texture(&wgpu::TextureDescriptor {
                    label: Some("copy plane"),
                    size: wgpu::Extent3d {
                        width: pw,
                        height: ph,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: PLANE_FORMAT,
                    usage: copy_usage,
                    view_formats: &[],
                })
            };
            let copy64 = Component::ALL.map(|c| make_copy(&wg64_ctx, c));
            let copy128 = Component::ALL.map(|c| make_copy(&wg128_ctx, c));
            let views64 = tex64.each_ref().map(|t| t.create_view(&Default::default()));
            let views128 = tex128
                .each_ref()
                .map(|t| t.create_view(&Default::default()));
            let copy_views64 = copy64
                .each_ref()
                .map(|t| t.create_view(&Default::default()));
            let copy_views128 = copy128
                .each_ref()
                .map(|t| t.create_view(&Default::default()));

            for (label, pkt) in [("full", &full), ("low", &low), ("ll_only", &ll_only)] {
                d64.clear();
                d128.clear();
                d64.push_packet(pkt).expect("wg64 copy push");
                d128.push_packet(pkt).expect("wg128 copy push");
                d64.decode_assembled_to_plane_textures(copy_views64.each_ref())
                    .expect("wg64 copy planes");
                d128.decode_assembled_to_plane_textures(copy_views128.each_ref())
                    .expect("wg128 copy planes");

                d64.clear();
                d128.clear();
                d64.push_packet(pkt).expect("wg64 push");
                d128.push_packet(pkt).expect("wg128 push");
                d64.decode_assembled_to_plane_textures(views64.each_ref())
                    .expect("wg64 planes");
                d128.decode_assembled_to_plane_textures(views128.each_ref())
                    .expect("wg128 planes");

                for (i, c) in Component::ALL.into_iter().enumerate() {
                    let c64 = read_r8(&wg64_ctx, &copy64[i]);
                    let c128 = read_r8(&wg128_ctx, &copy128[i]);
                    let s64 = read_r8(&wg64_ctx, &tex64[i]);
                    let s128 = read_r8(&wg128_ctx, &tex128[i]);
                    let pw = if c == Component::Y { width } else { cw } as usize;
                    let check = |a: &[u8], b: &[u8], max_allowed: u8, tag: &str| {
                        let mut diffs = 0usize;
                        let mut max_d = 0u8;
                        let mut sample = Vec::new();
                        for (idx, (&x, &y)) in a.iter().zip(b).enumerate() {
                            let d = x.abs_diff(y);
                            if d > 0 {
                                diffs += 1;
                                max_d = max_d.max(d);
                                if sample.len() < 8 {
                                    sample.push((idx % pw, idx / pw, x, y));
                                }
                            }
                        }
                        assert!(
                            max_d <= max_allowed,
                            "{tag} {width}x{height} {chroma:?} {label} {c:?}: {diffs} diffs, max_diff={max_d} > {max_allowed}, first={sample:?}"
                        );
                    };
                    // `wg128` keeps coarse and masked workgroup intermediates in
                    // packed f16 (3,200 B so 5 workgroups fit in 16 KiB) whereas
                    // `wg64` stages coarse and masked levels in f32 (6,560 B).
                    // That rounding stays within 1 LSB of 8-bit, while `wg128`
                    // direct stores and packed copies must match bit-for-bit.
                    check(&c128, &c64, 1, "wg128 packed mismatch");
                    check(&s128, &s64, 1, "wg128 direct store mismatch");
                    check(&s128, &c128, 0, "wg128 store vs copy mismatch");
                }
            }
        }
    }
}
