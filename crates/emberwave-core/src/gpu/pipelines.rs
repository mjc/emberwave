//! The compute pipelines, built once per device and shared by all decoders
//! and encoders.
//!
//! Compiling the shaders is the slowest part of creating a decoder (on DX12
//! most of all), so a [`GpuContext`](super::GpuContext) builds them on first
//! use and hands out the same ones afterwards.

use std::borrow::Cow;

use crate::bitstream::ChromaSubsampling;

use super::decoder::PLANE_FORMAT;
use super::error::GpuError;
use super::shader_sources;

/// A compute pipeline with the bind group layout it was created with.
#[derive(Debug)]
pub(crate) struct Stage {
    pub pipeline: wgpu::ComputePipeline,
    pub layout: wgpu::BindGroupLayout,
}

/// The stages of the decoder.
#[derive(Debug)]
pub(crate) struct Pipelines {
    pub dequant: Stage,
    pub dequant_clear: Stage,
    pub idwt: Stage,
    /// The inverse transform that stores the planes into textures, on a
    /// device that can (decision D52).
    pub idwt_planes: Option<Stage>,
    pub yuv2rgb: Stage,
}

impl Pipelines {
    /// The decoder's pipelines, with `idwt_planes` if `plane_stores`: the
    /// device must have the adapter's own format features then, and take
    /// [`PLANE_FORMAT`] as a storage texture. A device that fails to build
    /// it decodes with the copies.
    pub(crate) fn new(
        device: &wgpu::Device,
        plane_stores: bool,
        shader_f16: bool,
    ) -> Result<Self, GpuError> {
        let idwt_entries: &[wgpu::BindGroupLayoutEntry] = if shader_f16 {
            &[
                storage_entry(0, false),
                storage_entry(1, false),
                uniform_entry(2),
                storage_entry(6, false),
            ]
        } else {
            &[
                storage_entry(0, false),
                storage_entry(1, false),
                uniform_entry(2),
            ]
        };
        let idwt_source = if shader_f16 {
            shader_sources::IDWT_F16
        } else {
            shader_sources::IDWT
        };
        let mut pipelines = with_error_scope(device, || {
            let [dequant, dequant_clear] = create_stages(
                device,
                "dequant",
                shader_sources::DEQUANT,
                ["main", "clear_blocks"],
                &[
                    storage_entry(0, true),
                    storage_entry(1, true),
                    storage_entry(2, false),
                    uniform_entry(3),
                    storage_entry(4, false),
                ],
            );
            Self {
                dequant,
                dequant_clear,
                idwt: create_stage(device, "idwt", idwt_source, idwt_entries),
                idwt_planes: None,
                yuv2rgb: create_stage(
                    device,
                    "yuv2rgb",
                    shader_sources::YUV2RGB,
                    &[
                        storage_entry(0, true),
                        storage_entry(1, false),
                        uniform_entry(2),
                    ],
                ),
            }
        })?;
        if plane_stores {
            let plane_entries: &[wgpu::BindGroupLayoutEntry] = if shader_f16 {
                &[
                    storage_entry(0, false),
                    uniform_entry(2),
                    plane_entry(3, PLANE_FORMAT),
                    plane_entry(4, PLANE_FORMAT),
                    plane_entry(5, PLANE_FORMAT),
                    storage_entry(6, false),
                ]
            } else {
                &[
                    storage_entry(0, false),
                    uniform_entry(2),
                    plane_entry(3, PLANE_FORMAT),
                    plane_entry(4, PLANE_FORMAT),
                    plane_entry(5, PLANE_FORMAT),
                ]
            };
            let plane_source = if shader_f16 {
                shader_sources::IDWT_PLANES_F16
            } else {
                shader_sources::IDWT_PLANES
            };
            pipelines.idwt_planes = with_error_scope(device, || {
                create_stage(device, "idwt planes", plane_source, plane_entries)
            })
            .ok();
        }
        Ok(pipelines)
    }
}

/// The fast-path dequantisation, main and clear, sharing one bind group layout.
/// Compiled when a decoder can run the fast 16-bit inverse, not with the
/// portable pipelines: `pack2x16float` is not in the portable set.
pub(crate) struct QuadStages {
    pub main: Stage,
    pub clear: Stage,
}

/// Fast dequantisation that writes the coefficient atlas. The quad
/// buffers stay in the layout because the shared shader still declares them.
pub(crate) fn dequant_quads_tex_stages(device: &wgpu::Device) -> Result<QuadStages, GpuError> {
    dequant_quad_stages(
        device,
        "dequant quads tex",
        shader_sources::DEQUANT_QUADS_TEX,
        true,
    )
}

fn dequant_quad_stages(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    atlas: bool,
) -> Result<QuadStages, GpuError> {
    let mut entries = vec![
        storage_entry(0, true),
        storage_entry(1, true),
        storage_entry(2, false),
        uniform_entry(3),
        storage_entry(4, false),
        storage_entry(7, false),
        storage_entry(8, false),
    ];
    if atlas {
        entries.push(storage_array_entry(10, wgpu::TextureFormat::Rgba16Float));
        entries.push(storage_array_entry(11, wgpu::TextureFormat::Rgba32Float));
    }
    with_error_scope(device, || {
        let [main, clear] =
            create_stages(device, label, source, ["main", "clear_blocks"], &entries);
        QuadStages { main, clear }
    })
}

/// The fine-level texture inverse stages that store directly into plane textures:
/// level 1 without plane writes uses `ll_out`, level 0 uses `plane` (or Y-only
/// `plane_y` / `plane_y_full` / `plane_y_ll` for YUV420), and level 1 with
/// chroma planes uses `mixed` (`main` in `idwt_subgroup_tex_l1_store.wgsl`).
#[derive(Debug)]
pub(crate) struct TextureStages {
    pub ll_out: Stage,
    pub plane: Stage,
    pub mixed: Stage,
    pub plane_y: Stage,
    pub plane_y_ll: Stage,
    pub plane_y_full: Stage,
}

/// The fine-level texture inverse stages that pack 8-bit samples into `self.packed`.
#[derive(Debug)]
pub(crate) struct PackedTextureStages {
    pub ll_out: Stage,
    pub plane_packed: Stage,
    pub mixed: Stage,
    pub plane_y: Stage,
    pub plane_y_ll: Stage,
    pub plane_y_full: Stage,
}

/// Rewrites `shared_block` and its accessors in a fine-level texture iDWT
/// shader from `array<u32, count>` (`pack2x16float`/`unpack2x16float`) to
/// native `array<vec2<f16>, count>` with `enable f16;`.
pub(crate) fn texture_shader_with_native_f16(source: &str, count: usize) -> String {
    let from = format!(
        "var<workgroup> shared_block: array<u32, {count}>;\n\n\
         fn load_shared(row: u32, col: u32) -> vec2<f32> {{\n\
         \x20   return unpack2x16float(shared_block[row * SHARED_STRIDE + col]);\n\
         }}\n\n\
         fn store_shared(row: u32, col: u32, v: vec2<f32>) {{\n\
         \x20   shared_block[row * SHARED_STRIDE + col] = pack2x16float(v);\n\
         }}"
    );
    let to = format!(
        "var<workgroup> shared_block: array<vec2<f16>, {count}>;\n\n\
         fn load_shared(row: u32, col: u32) -> vec2<f32> {{\n\
         \x20   return vec2<f32>(shared_block[row * SHARED_STRIDE + col]);\n\
         }}\n\n\
         fn store_shared(row: u32, col: u32, v: vec2<f32>) {{\n\
         \x20   shared_block[row * SHARED_STRIDE + col] = vec2<f16>(v);\n\
         }}"
    );
    let body = source.replacen(&from, &to, 1);
    let rewritten = format!("enable f16;\n{body}");
    debug_assert_ne!(rewritten, format!("enable f16;\n{source}"));
    rewritten
}

pub(crate) fn idwt_texture_stages(
    device: &wgpu::Device,
    shader_f16: bool,
) -> Result<TextureStages, GpuError> {
    let (l1_source, plane_y_ll_source, plane_y_full_source): (
        Cow<'static, str>,
        Cow<'static, str>,
        Cow<'static, str>,
    ) = if shader_f16 {
        (
            texture_shader_with_native_f16(shader_sources::IDWT_SUBGROUP_TEX_L1_R8, 820).into(),
            texture_shader_with_native_f16(shader_sources::IDWT_PLANE_Y_LL_R8, 420).into(),
            texture_shader_with_native_f16(shader_sources::IDWT_PLANE_Y_FULL_R8, 820).into(),
        )
    } else {
        (
            shader_sources::IDWT_SUBGROUP_TEX_L1_R8.into(),
            shader_sources::IDWT_PLANE_Y_LL_R8.into(),
            shader_sources::IDWT_PLANE_Y_FULL_R8.into(),
        )
    };
    with_error_scope(device, || {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("idwt texture r8"),
            source: wgpu::ShaderSource::Wgsl(shader_sources::IDWT_SUBGROUP_TEX_R8.into()),
        });
        let l1_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("idwt texture r8 l1"),
            source: wgpu::ShaderSource::Wgsl(l1_source),
        });
        let ll_out = create_stage_with_module(
            device,
            &l1_module,
            "idwt texture r8 ll",
            "main_ll_out",
            &[
                uniform_entry(2),
                storage_entry(9, true),
                sampled_array_entry(10),
                sampled_array_entry(11),
                storage_array_entry(12, wgpu::TextureFormat::Rgba16Float),
                uniform_entry(13),
            ],
        );
        let plane = create_stage_with_module(
            device,
            &module,
            "idwt texture r8 plane",
            "main_plane",
            &[
                uniform_entry(2),
                plane_entry(3, PLANE_FORMAT),
                plane_entry(4, PLANE_FORMAT),
                plane_entry(5, PLANE_FORMAT),
                storage_entry(9, true),
                sampled_array_entry(10),
                sampled_array_entry(11),
                uniform_entry(13),
            ],
        );
        let mixed = create_stage_with_module(
            device,
            &l1_module,
            "idwt texture r8",
            "main",
            &[
                uniform_entry(2),
                plane_entry(3, PLANE_FORMAT),
                plane_entry(4, PLANE_FORMAT),
                plane_entry(5, PLANE_FORMAT),
                storage_entry(9, true),
                sampled_array_entry(10),
                sampled_array_entry(11),
                storage_array_entry(12, wgpu::TextureFormat::Rgba16Float),
                uniform_entry(13),
            ],
        );
        let plane_y_entries = [
            uniform_entry(2),
            plane_entry(3, PLANE_FORMAT),
            storage_entry(9, true),
            sampled_array_entry(10),
            sampled_array_entry(11),
            uniform_entry(13),
        ];
        let plane_y = create_stage_with_module(
            device,
            &module,
            "idwt texture r8 plane y",
            "main_plane_y",
            &plane_y_entries,
        );
        let plane_y_ll = create_stage(
            device,
            "idwt texture r8 plane y ll",
            &plane_y_ll_source,
            &plane_y_entries,
        );
        let plane_y_full = create_stage(
            device,
            "idwt texture r8 plane y full",
            &plane_y_full_source,
            &plane_y_entries,
        );
        TextureStages {
            ll_out,
            plane,
            mixed,
            plane_y,
            plane_y_ll,
            plane_y_full,
        }
    })
}

pub(crate) fn idwt_packed_texture_stages(
    device: &wgpu::Device,
    shader_f16: bool,
) -> Result<PackedTextureStages, GpuError> {
    let (l1_source, plane_y_ll_source, plane_y_full_source): (
        Cow<'static, str>,
        Cow<'static, str>,
        Cow<'static, str>,
    ) = if shader_f16 {
        (
            texture_shader_with_native_f16(shader_sources::IDWT_SUBGROUP_TEX_L1, 820).into(),
            texture_shader_with_native_f16(shader_sources::IDWT_PLANE_Y_LL, 420).into(),
            texture_shader_with_native_f16(shader_sources::IDWT_PLANE_Y_FULL, 820).into(),
        )
    } else {
        (
            shader_sources::IDWT_SUBGROUP_TEX_L1.into(),
            shader_sources::IDWT_PLANE_Y_LL.into(),
            shader_sources::IDWT_PLANE_Y_FULL.into(),
        )
    };
    with_error_scope(device, || {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("idwt packed texture"),
            source: wgpu::ShaderSource::Wgsl(shader_sources::IDWT_SUBGROUP_TEX.into()),
        });
        let l1_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("idwt packed texture l1"),
            source: wgpu::ShaderSource::Wgsl(l1_source),
        });
        let ll_out = create_stage_with_module(
            device,
            &l1_module,
            "idwt packed texture ll",
            "main_ll_out",
            &[
                uniform_entry(2),
                storage_entry(9, true),
                sampled_array_entry(10),
                sampled_array_entry(11),
                storage_array_entry(12, wgpu::TextureFormat::Rgba16Float),
                uniform_entry(13),
            ],
        );
        let mixed = create_stage_with_module(
            device,
            &l1_module,
            "idwt packed texture",
            "main_packed",
            &[
                storage_entry(1, false),
                uniform_entry(2),
                storage_entry(9, true),
                sampled_array_entry(10),
                sampled_array_entry(11),
                storage_array_entry(12, wgpu::TextureFormat::Rgba16Float),
                uniform_entry(13),
            ],
        );
        let packed_entries = [
            storage_entry(1, false),
            uniform_entry(2),
            storage_entry(9, true),
            sampled_array_entry(10),
            sampled_array_entry(11),
            uniform_entry(13),
        ];
        let plane_packed = create_stage_with_module(
            device,
            &module,
            "idwt packed texture plane",
            "main_packed",
            &packed_entries,
        );
        let plane_y = create_stage_with_module(
            device,
            &module,
            "idwt packed texture plane y",
            "main_packed_y",
            &packed_entries,
        );
        let plane_y_ll_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("idwt packed texture plane y ll"),
            source: wgpu::ShaderSource::Wgsl(plane_y_ll_source),
        });
        let plane_y_ll = create_stage_with_module(
            device,
            &plane_y_ll_module,
            "idwt packed texture plane y ll",
            "main_packed",
            &packed_entries,
        );
        let plane_y_full_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("idwt packed texture plane y full"),
            source: wgpu::ShaderSource::Wgsl(plane_y_full_source),
        });
        let plane_y_full = create_stage_with_module(
            device,
            &plane_y_full_module,
            "idwt packed texture plane y full",
            "main_packed",
            &packed_entries,
        );
        PackedTextureStages {
            ll_out,
            plane_packed,
            mixed,
            plane_y,
            plane_y_ll,
            plane_y_full,
        }
    })
}

/// The coarse-level texture inverse stages (levels >= 2): `f32_out` writes
/// `rgba32float` lowpass quads (levels 4 and 3), and `f16_out` writes
/// `rgba16float` lowpass quads (level 2) while keeping all lifting math and
/// workgroup memory in `f32`.
#[derive(Debug)]
pub(crate) struct CoarseTextureStages {
    pub f32_out: Stage,
    pub f16_out: Stage,
}

pub(crate) fn idwt_texture_coarse_stages(
    device: &wgpu::Device,
) -> Result<CoarseTextureStages, GpuError> {
    let f16_out_source = shader_sources::IDWT_SUBGROUP_TEX_F32.replacen(
        "texture_storage_2d_array<rgba32float, write>",
        "texture_storage_2d_array<rgba16float, write>",
        1,
    );
    debug_assert_ne!(f16_out_source, shader_sources::IDWT_SUBGROUP_TEX_F32);
    with_error_scope(device, || CoarseTextureStages {
        f32_out: create_stage(
            device,
            "idwt texture f32",
            shader_sources::IDWT_SUBGROUP_TEX_F32,
            &[
                uniform_entry(2),
                storage_entry(9, true),
                sampled_array_entry(10),
                sampled_array_entry(11),
                storage_array_entry(12, wgpu::TextureFormat::Rgba32Float),
                uniform_entry(13),
            ],
        ),
        f16_out: create_stage(
            device,
            "idwt texture f32 to f16",
            &f16_out_source,
            &[
                uniform_entry(2),
                storage_entry(9, true),
                sampled_array_entry(10),
                sampled_array_entry(11),
                storage_array_entry(12, wgpu::TextureFormat::Rgba16Float),
                uniform_entry(13),
            ],
        ),
    })
}

/// The stage of `conceal.wgsl`, the concealment of the blocks a frame drawn
/// in part lacks. A context compiles it when one of its decoders first
/// conceals such a frame, as most never do (decision D66).
pub(crate) fn conceal_stage(device: &wgpu::Device) -> Result<Stage, GpuError> {
    with_error_scope(device, || {
        create_stage(
            device,
            "conceal",
            shader_sources::CONCEAL,
            &[
                storage_entry(0, true),
                storage_entry(1, false),
                uniform_entry(2),
                uniform_entry(3),
                storage_entry(4, true),
            ],
        )
    })
}

/// Concealment stage for the fast texture-atlas dequantisation path.
pub(crate) fn conceal_quads_tex_stage(device: &wgpu::Device) -> Result<Stage, GpuError> {
    with_error_scope(device, || {
        create_stage(
            device,
            "conceal quads tex",
            shader_sources::CONCEAL_QUADS_TEX,
            &[
                storage_entry(0, true),
                storage_entry(1, false),
                uniform_entry(2),
                uniform_entry(3),
                storage_entry(4, true),
                storage_entry(7, false),
                storage_entry(8, false),
                storage_array_entry(10, wgpu::TextureFormat::Rgba16Float),
                storage_array_entry(11, wgpu::TextureFormat::Rgba32Float),
            ],
        )
    })
}

/// The entry points of `rate.wgsl`, which share one bind group layout.
#[derive(Debug)]
pub(crate) struct RateStages {
    pub analyse: Stage,
    pub cutoff: Stage,
    pub ties: Stage,
    pub choose: Stage,
}

/// The entry points of `scan.wgsl`, which share one bind group layout.
#[derive(Debug)]
pub(crate) struct ScanStages {
    pub chunks: Stage,
    pub totals: Stage,
    pub add: Stage,
}

/// The entry points of `gather_rgb.wgsl`, for 4:4:4 and 4:2:0, which share
/// one bind group layout: an encoder's input from an RGB texture (decision
/// D65). A context compiles them when one of its encoders first takes such a
/// picture, as most never do.
#[derive(Debug)]
pub(crate) struct RgbStages {
    pub yuv444: Stage,
    pub yuv420: Stage,
}

impl RgbStages {
    pub(crate) fn new(device: &wgpu::Device) -> Result<Self, GpuError> {
        with_error_scope(device, || {
            let [yuv444, yuv420] = create_stages(
                device,
                "gather rgb",
                shader_sources::GATHER_RGB,
                ["yuv444", "yuv420"],
                &[storage_entry(0, false), uniform_entry(1), texture_entry(2)],
            );
            Self { yuv444, yuv420 }
        })
    }

    /// The stage for pictures of `chroma`.
    pub(crate) fn for_chroma(&self, chroma: ChromaSubsampling) -> &Stage {
        match chroma {
            ChromaSubsampling::Yuv444 => &self.yuv444,
            ChromaSubsampling::Yuv420 => &self.yuv420,
        }
    }
}

/// The stages of the encoder.
#[derive(Debug)]
pub(crate) struct EncoderPipelines {
    pub gather: Stage,
    pub fdwt: Stage,
    pub equant: Stage,
    pub rate: RateStages,
    pub scan: ScanStages,
    pub pack: Stage,
}

impl EncoderPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Result<Self, GpuError> {
        with_error_scope(device, || {
            let [analyse, cutoff, ties, choose] = create_stages(
                device,
                "rate",
                shader_sources::RATE,
                ["analyse", "cutoff", "ties", "choose"],
                &[
                    storage_entry(0, true),
                    storage_entry(1, false),
                    storage_entry(2, false),
                    storage_entry(3, false),
                    storage_entry(4, false),
                    storage_entry(5, false),
                    uniform_entry(6),
                ],
            );
            let [chunks, totals, add] = create_stages(
                device,
                "scan",
                shader_sources::SCAN,
                ["scan_chunks", "scan_totals", "add_totals"],
                &[
                    storage_entry(0, false),
                    storage_entry(1, false),
                    uniform_entry(2),
                ],
            );
            Self {
                gather: create_stage(
                    device,
                    "gather",
                    shader_sources::GATHER,
                    &[
                        storage_entry(0, false),
                        uniform_entry(1),
                        texture_entry(2),
                        texture_entry(3),
                        texture_entry(4),
                        sampler_entry(5),
                    ],
                ),
                fdwt: create_stage(
                    device,
                    "fdwt",
                    shader_sources::FDWT,
                    &[
                        storage_entry(0, false),
                        storage_entry(1, true),
                        uniform_entry(2),
                        storage_entry(3, true),
                    ],
                ),
                equant: create_stage(
                    device,
                    "equant",
                    shader_sources::EQUANT,
                    &[
                        storage_entry(0, true),
                        storage_entry(1, false),
                        uniform_entry(2),
                    ],
                ),
                rate: RateStages {
                    analyse,
                    cutoff,
                    ties,
                    choose,
                },
                scan: ScanStages {
                    chunks,
                    totals,
                    add,
                },
                pack: create_stage(
                    device,
                    "pack",
                    shader_sources::PACK,
                    &[
                        storage_entry(0, true),
                        storage_entry(1, true),
                        storage_entry(2, true),
                        storage_entry(3, true),
                        storage_entry(4, false),
                        uniform_entry(5),
                        uniform_entry(6),
                    ],
                ),
            }
        })
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A plane's texture that `idwt_planes.wgsl` stores into.
fn plane_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn sampled_array_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_array_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2Array,
        },
        count: None,
    }
}

/// A 2D texture of floats, filterable or not, which `gather.wgsl` reads with
/// `textureGather` through a sampler that does not filter.
fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// A sampler that does not filter, for `textureGather`, which takes texels as
/// they are.
fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
        count: None,
    }
}

/// The render pipeline of `draw.wgsl` for targets of one format, with its
/// bind group layout: the RGBA words and the picture's size.
#[derive(Debug)]
pub(crate) struct DrawPipeline {
    pub pipeline: wgpu::RenderPipeline,
    pub layout: wgpu::BindGroupLayout,
    pub format: wgpu::TextureFormat,
}

impl DrawPipeline {
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> Result<Self, GpuError> {
        let fragment = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        with_error_scope(device, || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("draw"),
                source: wgpu::ShaderSource::Wgsl(shader_sources::DRAW.into()),
            });
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("draw"),
                entries: &[
                    fragment(0, wgpu::BufferBindingType::Storage { read_only: true }),
                    fragment(1, wgpu::BufferBindingType::Uniform),
                ],
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("draw"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("draw"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                multiview_mask: None,
                cache: None,
            });
            Self {
                pipeline,
                layout,
                format,
            }
        })
    }
}

/// One entry point of a pre-compiled `module` with its own bind group layout.
fn create_stage_with_module(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    label: &str,
    entry_point: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> Stage {
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        },
        cache: None,
    });
    Stage { pipeline, layout }
}

/// The pipeline of a shader whose entry point is `main`.
fn create_stage(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> Stage {
    let [stage] = create_stages(device, label, source, ["main"], entries);
    stage
}

/// The pipelines of several entry points of one shader, which share the bind
/// group layout made of `entries`: each uses some of its bindings.
fn create_stages<const N: usize>(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    entry_points: [&str; N],
    entries: &[wgpu::BindGroupLayoutEntry],
) -> [Stage; N] {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    entry_points.map(|entry_point| {
        // Named after the shader, and the entry point if there are several,
        // for validation messages and GPU captures.
        let name = if N == 1 {
            label.to_owned()
        } else {
            format!("{label} {entry_point}")
        };
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(&name),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(entry_point),
            // The shaders write every workgroup variable before they read it,
            // so the zeroing WebGPU requires is wasted work. naga does it with
            // one invocation per workgroup, which made the inverse transform
            // take 0.64 instead of 0.38 ms at 4K (ARCHITECTURE.md, decision
            // D25). Browsers zero the memory regardless.
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        Stage {
            pipeline,
            layout: layout.clone(),
        }
    })
}

/// Error captured by [`with_error_scope_kind`], separating wgpu validation
/// errors from device errors such as internal or out-of-memory failures.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) enum ScopedError {
    Validation(String),
    Device(GpuError),
}

/// Runs `body` and turns validation, internal and out-of-memory errors raised
/// inside it into a [`ScopedError`] instead of letting the default handler
/// panic.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn with_error_scope_kind<T>(
    device: &wgpu::Device,
    body: impl FnOnce() -> T,
) -> Result<T, ScopedError> {
    let memory_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    // Internal errors are what a driver's failure to compile a shader or to
    // build a pipeline becomes.
    let internal_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = body();
    // Scopes are popped innermost first.
    let validation = pollster::block_on(validation_scope.pop());
    let internal = pollster::block_on(internal_scope.pop());
    let memory = pollster::block_on(memory_scope.pop());

    if let Some(error) = validation {
        Err(ScopedError::Validation(error.to_string()))
    } else if let Some(error) = internal.or(memory) {
        Err(ScopedError::Device(GpuError::Device(error.to_string())))
    } else {
        Ok(value)
    }
}

/// Runs `body` and turns validation and out-of-memory errors raised inside it
/// into an error value instead of letting the default handler panic.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn with_error_scope<T>(
    device: &wgpu::Device,
    body: impl FnOnce() -> T,
) -> Result<T, GpuError> {
    with_error_scope_kind(device, body).map_err(|error| match error {
        ScopedError::Validation(message) => GpuError::Device(message),
        ScopedError::Device(error) => error,
    })
}

/// In a browser nothing may block, so the scopes cannot be waited for. The
/// work runs as it is; WebGPU reports its errors to the browser's console.
#[cfg(target_arch = "wasm32")]
pub(crate) fn with_error_scope_kind<T>(
    _device: &wgpu::Device,
    body: impl FnOnce() -> T,
) -> Result<T, ScopedError> {
    Ok(body())
}

/// In a browser nothing may block, so the scopes cannot be waited for. The
/// work runs as it is; WebGPU reports its errors to the browser's console.
#[cfg(target_arch = "wasm32")]
pub(crate) fn with_error_scope<T>(
    _device: &wgpu::Device,
    body: impl FnOnce() -> T,
) -> Result<T, GpuError> {
    Ok(body())
}
