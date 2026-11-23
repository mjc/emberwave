//! The wgpu pipelines.
//!
//! [`GpuContext`] creates the device, [`Decoder`] decodes frames on it and
//! [`Encoder`] encodes pictures. The shaders are plain WGSL that uses only what
//! wgpu guarantees on Vulkan, Metal, DX12 and WebGPU: no subgroup operations,
//! no 8 or 16 bit storage and no optional features. One variant of the
//! inverse transform, which stores the planes into 8-bit textures, runs only
//! where the adapter allows it, and the portable one everywhere else
//! (decision D52).
//!
//! In a browser nothing may wait for the GPU, so the calls that do, such as
//! [`Decoder::decode`] and the [`Encoder`]'s encodes, are not built for
//! wasm32; the decoder's `record_*` and `submit_*` calls are.

// The calls left out of the browser build leave their helpers unused there;
// the native builds check for code that is dead everywhere.
#![cfg_attr(target_arch = "wasm32", allow(dead_code, unused_imports))]

mod context;
mod cull;
mod decoder;
mod encoder;
mod error;
mod layout;
mod pipelines;
mod resources;

pub use context::{
    BACKEND_ENV, CallerQueueLock, GpuContext, GpuOptions, QueueTurn, QueueTurns, SubmissionHooks,
    parse_backends,
};
pub use decoder::{
    Decoder, Frame, FramePlane, PLANE_FORMAT, PLANE_FORMAT_R16, PLANE_FORMATS, RgbFrame,
    StageTimings, TEXTURE_FORMATS, TimedOutput, TimedUpload, TimingOptions, Timings,
};
pub use encoder::{EncodeStageTimings, EncodeTimings, Encoder, TexturePicture};
pub use error::GpuError;
#[doc(hidden)]
pub use resources::{CachedUmaAllocator, CachedUmaBuffer};

// What the docs and the C API promise: a context is shared by threads, and
// decoders and encoders move between them. In a browser wgpu's objects stay
// on their thread.
#[cfg(not(target_arch = "wasm32"))]
const _: () = {
    const fn shared<T: Send + Sync>() {}
    const fn movable<T: Send>() {}
    shared::<GpuContext>();
    movable::<Decoder>();
    movable::<Encoder>();
};

/// The WGSL sources of the pipeline stages, for offline validation.
#[doc(hidden)]
pub mod shader_sources {
    /// Coefficient decoding and dequantisation.
    pub const DEQUANT: &str = include_str!("shaders/dequant.wgsl");
    /// Fast 16-bit dequantisation. Packed bands are 2×2 quads in storage
    /// buffers. Not among [`ALL`]: `pack2x16float` needs
    /// `SHADER_FLOAT16_IN_FLOAT32`.
    pub const DEQUANT_QUADS: &str = concat!(
        include_str!("shaders/dequant_quads.wgsl"),
        include_str!("shaders/dequant_publish_buffer.wgsl"),
        include_str!("shaders/dequant_main_portable.wgsl"),
    );
    /// Same dequantisation, storing each quad in one rgba16float/rgba32float
    /// atlas using subgroup prefix scans. Not among [`ALL`].
    pub const DEQUANT_QUADS_TEX: &str = concat!(
        include_str!("shaders/dequant_quads.wgsl"),
        include_str!("shaders/dequant_publish_tex.wgsl"),
        include_str!("shaders/dequant_main_subgroup.wgsl"),
    );
    /// Fast dequantisation storing each quad in one rgba16float/rgba32float
    /// atlas without subgroup operations, for adapters lacking
    /// `wgpu::Features::SUBGROUP`. Not among [`ALL`].
    pub const DEQUANT_QUADS_TEX_PORTABLE: &str = concat!(
        include_str!("shaders/dequant_quads.wgsl"),
        include_str!("shaders/dequant_publish_tex.wgsl"),
        include_str!("shaders/dequant_main_portable.wgsl"),
    );
    /// The blocks of detail a frame drawn in part lacks, after the
    /// dequantisation (decision D66).
    pub const CONCEAL: &str = include_str!("shaders/conceal.wgsl");
    /// Concealment of missing detail blocks on the fast quad-buffer path.
    pub const CONCEAL_QUADS: &str = concat!(
        include_str!("shaders/conceal_quads.wgsl"),
        include_str!("shaders/dequant_publish_buffer.wgsl"),
        include_str!("shaders/conceal_quads_main.wgsl"),
    );
    /// Concealment of missing detail blocks on the fast texture-atlas path.
    pub const CONCEAL_QUADS_TEX: &str = concat!(
        include_str!("shaders/conceal_quads.wgsl"),
        include_str!("shaders/dequant_publish_tex.wgsl"),
        include_str!("shaders/conceal_quads_main.wgsl"),
    );
    /// Inverse wavelet transform of one level, whose last level packs the
    /// planes into a buffer.
    pub const IDWT: &str = concat!(
        include_str!("shaders/idwt.wgsl"),
        include_str!("shaders/idwt_packed.wgsl")
    );
    /// The inverse transform whose last level stores the planes straight into
    /// three 8-bit textures instead, on adapters that can write them
    /// (decision D52). Not among the portable shaders of [`ALL`]: WebGPU does
    /// not guarantee `r8unorm` storage textures.
    pub const IDWT_PLANES: &str = concat!(
        include_str!("shaders/idwt.wgsl"),
        include_str!("shaders/idwt_planes.wgsl")
    );
    /// The inverse transform whose last level stores the planes straight into
    /// three 16-bit normalised textures (`r16unorm`), on devices with
    /// [`wgpu::Features::TEXTURE_FORMAT_16BIT_NORM`]. Not among the portable
    /// shaders of [`ALL`]. Levels are 2×2 quads. One workgroup per tile id.
    /// The neighbour exchange uses workgroup memory, so this variant does not
    /// need subgroups.
    pub const IDWT_PLANES_R16: &str = concat!(
        include_str!("shaders/idwt_quads_lib.wgsl"),
        include_str!("shaders/idwt_planes_r16.wgsl"),
        include_str!("shaders/idwt_quads_main.wgsl"),
    );
    /// 64-thread inverse for the fast texture-schedule path (fine levels < 2).
    /// Coefficients and lowpass images are rgba16float textures, and
    /// overlap/output transposes use subgroup shuffles. Not among [`ALL`].
    /// The subgroup size is a multiple of 4.
    pub const IDWT_SUBGROUP_TEX: &str = include_str!("shaders/idwt_subgroup_tex.wgsl");
    /// Level-1 64-thread inverse with `pack2x16float` workgroup memory (3280 B)
    /// for `ll_out` and `mixed`. Not among [`ALL`].
    pub const IDWT_SUBGROUP_TEX_L1: &str = include_str!("shaders/idwt_subgroup_tex_l1.wgsl");
    /// Dedicated interior-only LL-only level-0 luma inverse shader with
    /// fp16-packed compacted shared memory (`1680 B`).
    pub const IDWT_PLANE_Y_LL: &str = include_str!("shaders/idwt_plane_y_ll.wgsl");
    /// Dedicated interior-only full-detail level-0 luma inverse shader
    /// (`tile_mode == 0`) with fp16-packed shared memory (`3280 B`).
    pub const IDWT_PLANE_Y_FULL: &str = include_str!("shaders/idwt_plane_y_full.wgsl");
    /// Direct `r8unorm` plane-store variants of the fine-level texture inverse
    /// shaders. Compiled only when the adapter supports `r8unorm` storage writes.
    pub const IDWT_SUBGROUP_TEX_R8: &str = concat!(
        include_str!("shaders/idwt_subgroup_tex.wgsl"),
        "\n",
        include_str!("shaders/idwt_subgroup_tex_store.wgsl"),
    );
    pub const IDWT_SUBGROUP_TEX_L1_R8: &str = concat!(
        include_str!("shaders/idwt_subgroup_tex_l1.wgsl"),
        "\n",
        include_str!("shaders/idwt_subgroup_tex_l1_store.wgsl"),
    );
    pub const IDWT_PLANE_Y_LL_R8: &str = concat!(
        include_str!("shaders/idwt_plane_y_ll.wgsl"),
        "\n",
        include_str!("shaders/idwt_plane_y_ll_store.wgsl"),
    );
    pub const IDWT_PLANE_Y_FULL_R8: &str = concat!(
        include_str!("shaders/idwt_plane_y_full.wgsl"),
        "\n",
        include_str!("shaders/idwt_plane_y_full_store.wgsl"),
    );
    /// Merged 64x32 `@workgroup_size(128)` fine-level texture inverse shaders
    /// for 128-wide non-subgroup GPUs (such as PowerVR). Not among [`ALL`].
    pub const IDWT_TEX_L1_WG128: &str = include_str!("shaders/idwt_tex_l1_wg128.wgsl");
    pub const IDWT_PLANE_Y_LL_WG128: &str = include_str!("shaders/idwt_plane_y_ll_wg128.wgsl");
    pub const IDWT_PLANE_Y_LH_WG128: &str = include_str!("shaders/idwt_plane_y_lh_wg128.wgsl");
    pub const IDWT_PLANE_Y_FULL_WG128: &str = include_str!("shaders/idwt_plane_y_full_wg128.wgsl");
    pub const IDWT_TEX_L1_WG128_R8: &str = concat!(
        include_str!("shaders/idwt_tex_l1_wg128.wgsl"),
        "\n",
        include_str!("shaders/idwt_tex_l1_wg128_store.wgsl"),
    );
    pub const IDWT_PLANE_Y_LL_WG128_R8: &str = concat!(
        include_str!("shaders/idwt_plane_y_ll_wg128.wgsl"),
        "\n",
        include_str!("shaders/idwt_plane_y_ll_wg128_store.wgsl"),
    );
    pub const IDWT_PLANE_Y_LH_WG128_R8: &str = concat!(
        include_str!("shaders/idwt_plane_y_lh_wg128.wgsl"),
        "\n",
        include_str!("shaders/idwt_plane_y_lh_wg128_store.wgsl"),
    );
    pub const IDWT_PLANE_Y_FULL_WG128_R8: &str = concat!(
        include_str!("shaders/idwt_plane_y_full_wg128.wgsl"),
        "\n",
        include_str!("shaders/idwt_plane_y_full_wg128_store.wgsl"),
    );
    /// Full-precision coarse-level counterpart (levels >= 2) with rgba32float
    /// storage and f32 workgroup memory. Not among [`ALL`].
    pub const IDWT_SUBGROUP_TEX_F32: &str = include_str!("shaders/idwt_subgroup_tex_f32.wgsl");
    /// Capability-gated `f16` intermediate variants for adapters with
    /// [`wgpu::Features::SHADER_F16`].
    pub const IDWT_F16: &str = concat!(
        include_str!("shaders/idwt_f16.wgsl"),
        include_str!("shaders/idwt_packed_f16.wgsl")
    );
    pub const IDWT_PLANES_F16: &str = concat!(
        include_str!("shaders/idwt_f16.wgsl"),
        include_str!("shaders/idwt_planes.wgsl")
    );
    pub const IDWT_PLANES_R16_F16: &str = concat!(
        include_str!("shaders/idwt_f16.wgsl"),
        include_str!("shaders/idwt_planes_r16.wgsl")
    );
    /// 8-bit YCbCr planes to RGB.
    pub const YUV2RGB: &str = include_str!("shaders/yuv2rgb.wgsl");
    /// The RGB picture drawn into a texture: a vertex and a fragment shader,
    /// `vs` and `fs`, so not among the compute shaders of [`ALL`].
    pub const DRAW: &str = include_str!("shaders/draw.wgsl");
    /// A picture in textures packed into the encoder's planes buffer.
    pub const GATHER: &str = include_str!("shaders/gather.wgsl");
    /// A picture in an RGB texture converted to YCbCr into the encoder's
    /// planes buffer (decision D65).
    pub const GATHER_RGB: &str = include_str!("shaders/gather_rgb.wgsl");
    /// Forward wavelet transform of one level, for the encoder.
    pub const FDWT: &str = include_str!("shaders/fdwt.wgsl");
    /// Quantisation and the cost tables of the rate control, behind the
    /// quantisation it shares with the packing.
    pub const EQUANT: &str = concat!(
        include_str!("shaders/quantise.wgsl"),
        include_str!("shaders/equant.wgsl")
    );
    /// The rate control of the encoder.
    pub const RATE: &str = include_str!("shaders/rate.wgsl");
    /// Prefix sums for the rate control and the packing.
    pub const SCAN: &str = include_str!("shaders/scan.wgsl");
    /// The packing of the encoder's blocks, behind the quantisation.
    pub const PACK: &str = concat!(
        include_str!("shaders/quantise.wgsl"),
        include_str!("shaders/pack.wgsl")
    );

    /// Rewrites a fine-level texture inverse shader to store workgroup pairs
    /// as native `vec2<f16>` with `enable f16;`.
    #[doc(hidden)]
    pub fn texture_shader_with_native_f16(source: &str, count: usize) -> String {
        super::pipelines::texture_shader_with_native_f16(source, count)
    }

    /// Rewrites a 32x32 128-thread texture inverse shader to store workgroup
    /// pairs as native `vec2<f16>` with `enable f16;`.
    #[doc(hidden)]
    pub fn texture_shader_wg128_with_native_f16(source: &str) -> String {
        super::pipelines::texture_shader_wg128_with_native_f16(source)
    }

    /// Derives the coarse-level (`>= 2`) 32x32 128-thread texture inverse shader.
    #[doc(hidden)]
    pub fn texture_shader_wg128_coarse(shader_f16: bool) -> String {
        super::pipelines::texture_shader_wg128_coarse(shader_f16)
    }

    /// Rewrites a texture inverse shader to drop `subgroupShuffleXor` and write
    /// each thread's four contiguous output quads directly.
    #[doc(hidden)]
    pub fn texture_shader_without_subgroups(source: &str) -> String {
        super::pipelines::texture_shader_without_subgroups(source)
    }

    /// Rewrites a direct-store `r8unorm` texture inverse shader to write
    /// `r16unorm` planes without 8-bit pre-quantisation.
    #[doc(hidden)]
    pub fn texture_store_shader_r16(source: &str) -> String {
        super::pipelines::texture_store_shader_r16(source)
    }

    /// Every shader, by name, with its compute entry points.
    pub const ALL: [(&str, &str, &[&str]); 11] = [
        ("dequant", DEQUANT, &["clear_blocks", "main"]),
        ("conceal", CONCEAL, &["main"]),
        ("idwt", IDWT, &["main"]),
        ("yuv2rgb", YUV2RGB, &["main"]),
        ("gather", GATHER, &["main"]),
        ("gather_rgb", GATHER_RGB, &["yuv444", "yuv420"]),
        ("fdwt", FDWT, &["main"]),
        ("equant", EQUANT, &["main"]),
        ("rate", RATE, &["analyse", "cutoff", "ties", "choose"]),
        ("scan", SCAN, &["scan_chunks", "scan_totals", "add_totals"]),
        ("pack", PACK, &["main"]),
    ];
}
