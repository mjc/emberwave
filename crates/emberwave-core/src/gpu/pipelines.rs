//! The compute pipelines, built once per device and shared by all decoders
//! and encoders.
//!
//! Compiling the shaders is the slowest part of creating a decoder (on DX12
//! most of all), so a [`GpuContext`](super::GpuContext) builds them on first
//! use and hands out the same ones afterwards.

use std::borrow::Cow;

use crate::bitstream::ChromaSubsampling;

use super::decoder::{PLANE_FORMAT, PLANE_FORMAT_R16};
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
    pub yuv2rgb: Stage,
}

impl Pipelines {
    /// The decoder's core pipelines. The fallback buffer-pyramid plane-store
    /// stage is built lazily by [`idwt_planes_stage`] only when a decoder runs
    /// without the texture inverse.
    pub(crate) fn new(
        device: &wgpu::Device,
        shader_f16: bool,
        cache: Option<&wgpu::PipelineCache>,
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
        with_error_scope(device, || {
            let [dequant, dequant_clear] = create_stages(
                device,
                cache,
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
                idwt: create_stage(device, cache, "idwt", idwt_source, idwt_entries),
                yuv2rgb: create_stage(
                    device,
                    cache,
                    "yuv2rgb",
                    shader_sources::YUV2RGB,
                    &[
                        storage_entry(0, true),
                        storage_entry(1, false),
                        uniform_entry(2),
                    ],
                ),
            }
        })
    }
}

/// The fallback buffer-pyramid inverse transform that stores planes into
/// `r8unorm` textures on a device that supports it (decision D52). Returns
/// `None` if building the stage fails so callers can keep copying planes.
pub(crate) fn idwt_planes_stage(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
    shader_f16: bool,
) -> Option<Stage> {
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
    with_error_scope(device, || {
        create_stage(device, cache, "idwt planes", plane_source, plane_entries)
    })
    .ok()
}

/// The fast-path dequantisation, main and clear, sharing one bind group layout.
/// Compiled when a decoder can run the fast 16-bit inverse, not with the
/// portable pipelines: `pack2x16float` is not in the portable set.
#[derive(Debug)]
pub(crate) struct QuadStages {
    pub main: Stage,
    pub clear: Stage,
}

pub(crate) fn dequant_quads_stages(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
) -> Result<QuadStages, GpuError> {
    dequant_quad_stages(
        device,
        cache,
        "dequant quads",
        shader_sources::DEQUANT_QUADS,
        false,
    )
}

/// The fast dequantisation that writes the coefficient atlas. The quad
/// buffers stay in the layout because the shared shader still declares them.
pub(crate) fn dequant_quads_tex_stages(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
    subgroup_quads: bool,
) -> Result<QuadStages, GpuError> {
    let source = if subgroup_quads {
        shader_sources::DEQUANT_QUADS_TEX
    } else {
        shader_sources::DEQUANT_QUADS_TEX_PORTABLE
    };
    dequant_quad_stages(device, cache, "dequant quads tex", source, true)
}

fn dequant_quad_stages(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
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
        let [main, clear] = create_stages(
            device,
            cache,
            label,
            source,
            ["main", "clear_blocks"],
            &entries,
        );
        QuadStages { main, clear }
    })
}

/// The inverse transform stage that stores decoded planes into `r16unorm`
/// storage textures. Built lazily on first 16-bit plane decode.
///
/// `shader_f16` keeps the scalar `f16` pyramid. Otherwise the stage reads and
/// writes 2×2 quads from storage buffers.
pub(crate) fn idwt_planes_r16_stage(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
    shader_f16: bool,
) -> Result<Stage, GpuError> {
    let entries: &[wgpu::BindGroupLayoutEntry] = if shader_f16 {
        &[
            storage_entry(0, false),
            uniform_entry(2),
            plane_entry(3, PLANE_FORMAT_R16),
            plane_entry(4, PLANE_FORMAT_R16),
            plane_entry(5, PLANE_FORMAT_R16),
            storage_entry(6, false),
        ]
    } else {
        &[
            storage_entry(0, false),
            uniform_entry(2),
            plane_entry(3, PLANE_FORMAT_R16),
            plane_entry(4, PLANE_FORMAT_R16),
            plane_entry(5, PLANE_FORMAT_R16),
            storage_entry(6, false),
            storage_entry(7, false),
            storage_entry(9, true),
        ]
    };
    let source = if shader_f16 {
        shader_sources::IDWT_PLANES_R16_F16
    } else {
        shader_sources::IDWT_PLANES_R16
    };
    with_error_scope(device, || {
        create_stage(device, cache, "idwt planes r16", source, entries)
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
    pub l1_ll_mixed: Option<Stage>,
    pub l1_lh_mixed: Option<Stage>,
    pub l1_full_mixed: Option<Stage>,
    pub plane_y: Stage,
    pub plane_y_ll: Stage,
    pub plane_y_lh: Option<Stage>,
    pub plane_y_full: Stage,
}

/// The fine-level texture inverse stages that pack 8-bit samples into `self.packed`.
#[derive(Debug)]
pub(crate) struct PackedTextureStages {
    pub ll_out: Stage,
    pub plane_packed: Stage,
    pub mixed: Stage,
    pub l1_ll_mixed: Option<Stage>,
    pub l1_lh_mixed: Option<Stage>,
    pub l1_full_mixed: Option<Stage>,
    pub plane_y: Stage,
    pub plane_y_ll: Stage,
    pub plane_y_lh: Option<Stage>,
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

/// Rewrites `smem` / `smem_in` / `smem_out` and their `pack2x16float` /
/// `unpack2x16float` helpers in a 32x32 `@workgroup_size(128)` texture iDWT
/// shader to native `vec2<f16>` workgroup storage with `enable f16;`.
pub(crate) fn texture_shader_wg128_with_native_f16(source: &str) -> String {
    let mut body = source.to_owned();
    if body.contains("var<workgroup> smem: array<u32, 800>;") {
        body = body
            .replacen(
                "var<workgroup> smem: array<u32, 800>;\n\n\
                 fn load_smem(idx: u32) -> vec2<f32> {\n\
                 \x20   return unpack2x16float(smem[idx]);\n\
                 }\n\n\
                 fn store_smem(idx: u32, v: vec2<f32>) {\n\
                 \x20   smem[idx] = pack2x16float(v);\n\
                 }",
                "var<workgroup> smem: array<vec2<f16>, 800>;\n\n\
                 fn load_smem(idx: u32) -> vec2<f32> {\n\
                 \x20   return vec2<f32>(smem[idx]);\n\
                 }\n\n\
                 fn store_smem(idx: u32, v: vec2<f32>) {\n\
                 \x20   smem[idx] = vec2<f16>(v);\n\
                 }",
                1,
            )
            .replacen(
                "struct Strip6x2 {\n\
                 \x20   r0: u32,\n\
                 \x20   r1: u32,\n\
                 \x20   r2: u32,\n\
                 \x20   r3: u32,\n\
                 \x20   r4: u32,\n\
                 \x20   r5: u32,\n\
                 }",
                "struct Strip6x2 {\n\
                 \x20   r0: vec2<f16>,\n\
                 \x20   r1: vec2<f16>,\n\
                 \x20   r2: vec2<f16>,\n\
                 \x20   r3: vec2<f16>,\n\
                 \x20   r4: vec2<f16>,\n\
                 \x20   r5: vec2<f16>,\n\
                 }",
                1,
            )
            .replacen(
                "    return Strip6x2(\n\
                 \x20       pack2x16float(v4),\n\
                 \x20       pack2x16float(v5),\n\
                 \x20       pack2x16float(v6),\n\
                 \x20       pack2x16float(v7),\n\
                 \x20       pack2x16float(v8),\n\
                 \x20       pack2x16float(v9),\n\
                 \x20   );",
                "    return Strip6x2(\n\
                 \x20       vec2<f16>(v4),\n\
                 \x20       vec2<f16>(v5),\n\
                 \x20       vec2<f16>(v6),\n\
                 \x20       vec2<f16>(v7),\n\
                 \x20       vec2<f16>(v8),\n\
                 \x20       vec2<f16>(v9),\n\
                 \x20   );",
                1,
            );
        if body.contains("var r0 = 0u;") {
            body = body
                .replacen(
                    "        var r0 = 0u;\n\
                     \x20       var r1 = 0u;\n\
                     \x20       var r2 = 0u;\n\
                     \x20       var r3 = 0u;",
                    "        var r0 = vec2<f16>(0.0h);\n\
                     \x20       var r1 = vec2<f16>(0.0h);\n\
                     \x20       var r2 = vec2<f16>(0.0h);\n\
                     \x20       var r3 = vec2<f16>(0.0h);",
                    1,
                )
                .replacen(
                    "            r0 = pack2x16float(vec2<f32>(e1, o1));\n\
                     \x20           r1 = pack2x16float(vec2<f32>(e2, o2));\n\
                     \x20           r2 = pack2x16float(vec2<f32>(e3, o3));\n\
                     \x20           r3 = pack2x16float(vec2<f32>(e4, o4));",
                    "            r0 = vec2<f16>(f16(e1), f16(o1));\n\
                     \x20           r1 = vec2<f16>(f16(e2), f16(o2));\n\
                     \x20           r2 = vec2<f16>(f16(e3), f16(o3));\n\
                     \x20           r3 = vec2<f16>(f16(e4), f16(o4));",
                    1,
                )
                .replacen(
                    "            let u0 = unpack2x16float(r0);\n\
                     \x20           let u1 = unpack2x16float(r1);\n\
                     \x20           let u2 = unpack2x16float(r2);\n\
                     \x20           let u3 = unpack2x16float(r3);\n\
                     \x20           store_smem((y0 + 0u) * 20u + cp, vec2<f32>(u0.x, 0.0));\n\
                     \x20           store_smem((y0 + 1u) * 20u + cp, vec2<f32>(u0.y, 0.0));\n\
                     \x20           store_smem((y0 + 2u) * 20u + cp, vec2<f32>(u1.x, 0.0));\n\
                     \x20           store_smem((y0 + 3u) * 20u + cp, vec2<f32>(u1.y, 0.0));\n\
                     \x20           store_smem((y0 + 4u) * 20u + cp, vec2<f32>(u2.x, 0.0));\n\
                     \x20           store_smem((y0 + 5u) * 20u + cp, vec2<f32>(u2.y, 0.0));\n\
                     \x20           store_smem((y0 + 6u) * 20u + cp, vec2<f32>(u3.x, 0.0));\n\
                     \x20           store_smem((y0 + 7u) * 20u + cp, vec2<f32>(u3.y, 0.0));",
                    "            smem[(y0 + 0u) * 20u + cp] = vec2<f16>(r0.x, 0.0h);\n\
                     \x20           smem[(y0 + 1u) * 20u + cp] = vec2<f16>(r0.y, 0.0h);\n\
                     \x20           smem[(y0 + 2u) * 20u + cp] = vec2<f16>(r1.x, 0.0h);\n\
                     \x20           smem[(y0 + 3u) * 20u + cp] = vec2<f16>(r1.y, 0.0h);\n\
                     \x20           smem[(y0 + 4u) * 20u + cp] = vec2<f16>(r2.x, 0.0h);\n\
                     \x20           smem[(y0 + 5u) * 20u + cp] = vec2<f16>(r2.y, 0.0h);\n\
                     \x20           smem[(y0 + 6u) * 20u + cp] = vec2<f16>(r3.x, 0.0h);\n\
                     \x20           smem[(y0 + 7u) * 20u + cp] = vec2<f16>(r3.y, 0.0h);",
                    1,
                );
        }
    } else if body.contains("var<workgroup> smem: array<u32, 400>;") {
        body = body
            .replacen(
                "var<workgroup> smem: array<u32, 400>;\n\n\
                 fn load_smem(idx: u32) -> vec2<f32> {\n\
                 \x20   return unpack2x16float(smem[idx]);\n\
                 }\n\n\
                 fn store_smem(idx: u32, v: vec2<f32>) {\n\
                 \x20   smem[idx] = pack2x16float(v);\n\
                 }",
                "var<workgroup> smem: array<vec2<f16>, 400>;\n\n\
                 fn load_smem(idx: u32) -> vec2<f32> {\n\
                 \x20   return vec2<f32>(smem[idx]);\n\
                 }\n\n\
                 fn store_smem(idx: u32, v: vec2<f32>) {\n\
                 \x20   smem[idx] = vec2<f16>(v);\n\
                 }",
                1,
            )
            .replacen(
                "    var r0 = 0u;\n\
                 \x20   var r1 = 0u;\n\
                 \x20   var r2 = 0u;\n\
                 \x20   var r3 = 0u;",
                "    var r0 = vec2<f16>(0.0h);\n\
                 \x20   var r1 = vec2<f16>(0.0h);\n\
                 \x20   var r2 = vec2<f16>(0.0h);\n\
                 \x20   var r3 = vec2<f16>(0.0h);",
                1,
            )
            .replacen(
                "        r0 = pack2x16float(v4);\n\
                 \x20       r1 = pack2x16float(v5);\n\
                 \x20       r2 = pack2x16float(v6);\n\
                 \x20       r3 = pack2x16float(v7);",
                "        r0 = vec2<f16>(v4);\n\
                 \x20       r1 = vec2<f16>(v5);\n\
                 \x20       r2 = vec2<f16>(v6);\n\
                 \x20       r3 = vec2<f16>(v7);",
                1,
            );
    } else {
        body = body.replacen(
            "var<workgroup> smem_in: array<u32, 200>;\n\
             // 32 rows x 10 even x-pairs = 320 packed f16 pairs (1,280 bytes).\n\
             var<workgroup> smem_out: array<u32, 320>;\n\n\
             fn load_in(idx: u32) -> vec2<f32> {\n\
             \x20   return unpack2x16float(smem_in[idx]);\n\
             }\n\n\
             fn store_in(idx: u32, v: vec2<f32>) {\n\
             \x20   smem_in[idx] = pack2x16float(v);\n\
             }\n\n\
             fn load_out(idx: u32) -> vec2<f32> {\n\
             \x20   return unpack2x16float(smem_out[idx]);\n\
             }\n\n\
             fn store_out(idx: u32, v: vec2<f32>) {\n\
             \x20   smem_out[idx] = pack2x16float(v);\n\
             }",
            "var<workgroup> smem_in: array<vec2<f16>, 200>;\n\
             // 32 rows x 10 even x-pairs = 320 packed f16 pairs (1,280 bytes).\n\
             var<workgroup> smem_out: array<vec2<f16>, 320>;\n\n\
             fn load_in(idx: u32) -> vec2<f32> {\n\
             \x20   return vec2<f32>(smem_in[idx]);\n\
             }\n\n\
             fn store_in(idx: u32, v: vec2<f32>) {\n\
             \x20   smem_in[idx] = vec2<f16>(v);\n\
             }\n\n\
             fn load_out(idx: u32) -> vec2<f32> {\n\
             \x20   return vec2<f32>(smem_out[idx]);\n\
             }\n\n\
             fn store_out(idx: u32, v: vec2<f32>) {\n\
             \x20   smem_out[idx] = vec2<f16>(v);\n\
             }",
            1,
        );
    }
    let rewritten = format!("enable f16;\n{body}");
    debug_assert_ne!(rewritten, format!("enable f16;\n{source}"));
    rewritten
}

/// Derives the coarse-level (`>= 2`) `@workgroup_size(128)` shader from
/// `idwt_tex_l1_wg128.wgsl` by dropping the `packed` plane entry points and
/// keeping `main_ll_out` as `main` targeting `rgba32float`.
pub(crate) fn texture_shader_wg128_coarse(shader_f16: bool) -> String {
    let raw = shader_sources::IDWT_TEX_L1_WG128;
    let i_row8 = raw
        .find("fn lift_row8(")
        .expect("idwt_tex_l1_wg128 has lift_row8");
    let i_ll = raw
        .find("fn finish_ll_out(")
        .expect("idwt_tex_l1_wg128 has finish_ll_out");
    let i_mp = raw
        .find("@compute @workgroup_size(128)\nfn main_packed(")
        .expect("idwt_tex_l1_wg128 has main_packed");
    let i_ml = raw
        .find("@compute @workgroup_size(128)\nfn main_ll_out(")
        .expect("idwt_tex_l1_wg128 has main_ll_out");
    let i_mplane = raw
        .find("@compute @workgroup_size(128)\nfn main_plane(")
        .expect("idwt_tex_l1_wg128 has main_plane");
    let mut s = String::with_capacity(raw.len());
    s.push_str(&raw[..i_row8]);
    s.push_str(&raw[i_ll..i_mp]);
    s.push_str(&raw[i_ml..i_mplane]);
    let s = s
        .replacen(
            "@group(0) @binding(1) var<storage, read_write> packed: array<u32>;\n",
            "",
            1,
        )
        .replacen("const DC_SHIFT: f32 = 0.5;\n", "", 1)
        .replacen(
            "texture_storage_2d_array<rgba16float, write>",
            "texture_storage_2d_array<rgba32float, write>",
            1,
        )
        .replacen("fn main_ll_out(", "fn main(", 1);
    if shader_f16 {
        texture_shader_wg128_with_native_f16(&s)
    } else {
        s
    }
}

/// Rewrites a texture iDWT shader to drop the 4x4 `subgroupShuffleXor` output
/// transpose and store each thread's four contiguous horizontal 2x2 quads
/// directly. Produces bit-for-bit identical output without requiring
/// `wgpu::Features::SUBGROUP`.
pub(crate) fn texture_shader_without_subgroups(source: &str) -> String {
    const SUBGROUP_BLOCK: &str = concat!(
        "    let b0 = (c & 1u) != 0u;\n",
        "    let b1 = (c & 2u) != 0u;\n",
        "    {\n",
        "        let s0 = subgroupShuffleXor(select(q1, q0, b0), 1u);\n",
        "        let s1 = subgroupShuffleXor(select(q3, q2, b0), 1u);\n",
        "        if (b0) {\n",
        "            q0 = s0;\n",
        "            q2 = s1;\n",
        "        } else {\n",
        "            q1 = s0;\n",
        "            q3 = s1;\n",
        "        }\n",
        "    }\n",
        "    {\n",
        "        let t0 = subgroupShuffleXor(select(q2, q0, b1), 2u);\n",
        "        let t1 = subgroupShuffleXor(select(q3, q1, b1), 2u);\n",
        "        if (b1) {\n",
        "            q0 = t0;\n",
        "            q1 = t1;\n",
        "        } else {\n",
        "            q2 = t0;\n",
        "            q3 = t1;\n",
        "        }\n",
        "    }\n",
    );

    let stripped = source.replacen(SUBGROUP_BLOCK, "", 1);
    debug_assert_ne!(
        stripped, source,
        "missing subgroupShuffleXor transpose block"
    );

    const LL_OUT_F32_FROM: &str = concat!(
        "    let qx = (tile_x >> 1u) + c;\n",
        "    let qy = (tile_y >> 1u) + row;\n",
        "    let qw = params.image_width >> 1u;\n",
        "    let qh = params.image_height >> 1u;\n",
        "    if (qy < qh) {\n",
        "        if (qx + 0u < qw) {\n",
        "            textureStore(ll_out, vec2<u32>(qx + 0u, qy), i32(z), q0);\n",
        "        }\n",
        "        if (qx + 4u < qw) {\n",
        "            textureStore(ll_out, vec2<u32>(qx + 4u, qy), i32(z), q1);\n",
        "        }\n",
        "        if (qx + 8u < qw) {\n",
        "            textureStore(ll_out, vec2<u32>(qx + 8u, qy), i32(z), q2);\n",
        "        }\n",
        "        if (qx + 12u < qw) {\n",
        "            textureStore(ll_out, vec2<u32>(qx + 12u, qy), i32(z), q3);\n",
        "        }\n",
        "    }",
    );
    const LL_OUT_F32_TO: &str = concat!(
        "    let qx = (tile_x >> 1u) + 4u * c;\n",
        "    let qy = (tile_y >> 1u) + row;\n",
        "    let qw = params.image_width >> 1u;\n",
        "    let qh = params.image_height >> 1u;\n",
        "    if (qy < qh) {\n",
        "        if (qx + 0u < qw) {\n",
        "            textureStore(ll_out, vec2<u32>(qx + 0u, qy), i32(z), q0);\n",
        "        }\n",
        "        if (qx + 1u < qw) {\n",
        "            textureStore(ll_out, vec2<u32>(qx + 1u, qy), i32(z), q1);\n",
        "        }\n",
        "        if (qx + 2u < qw) {\n",
        "            textureStore(ll_out, vec2<u32>(qx + 2u, qy), i32(z), q2);\n",
        "        }\n",
        "        if (qx + 3u < qw) {\n",
        "            textureStore(ll_out, vec2<u32>(qx + 3u, qy), i32(z), q3);\n",
        "        }\n",
        "    }",
    );

    const LL_OUT_QUADS_FROM: &str = concat!(
        "    let qx = (u32(tile_x) >> 1u) + c;\n",
        "    let qy = (u32(tile_y) >> 1u) + row;\n",
        "    let qw = params.image_width >> 1u;\n",
        "    let qh = params.image_height >> 1u;\n",
        "    if (qy < qh) {\n",
        "        if (qx + 0u < qw) {\n",
        "            textureStore(ll_out, vec2<u32>(qx + 0u, qy), i32(z), quads.q0);\n",
        "        }\n",
        "        if (qx + 4u < qw) {\n",
        "            textureStore(ll_out, vec2<u32>(qx + 4u, qy), i32(z), quads.q1);\n",
        "        }\n",
        "        if (qx + 8u < qw) {\n",
        "            textureStore(ll_out, vec2<u32>(qx + 8u, qy), i32(z), quads.q2);\n",
        "        }\n",
        "        if (qx + 12u < qw) {\n",
        "            textureStore(ll_out, vec2<u32>(qx + 12u, qy), i32(z), quads.q3);\n",
        "        }\n",
        "    }",
    );
    const LL_OUT_QUADS_TO: &str = concat!(
        "    let qx = (u32(tile_x) >> 1u) + 4u * c;\n",
        "    let qy = (u32(tile_y) >> 1u) + row;\n",
        "    let qw = params.image_width >> 1u;\n",
        "    let qh = params.image_height >> 1u;\n",
        "    if (qy < qh) {\n",
        "        if (qx + 0u < qw) {\n",
        "            textureStore(ll_out, vec2<u32>(qx + 0u, qy), i32(z), quads.q0);\n",
        "        }\n",
        "        if (qx + 1u < qw) {\n",
        "            textureStore(ll_out, vec2<u32>(qx + 1u, qy), i32(z), quads.q1);\n",
        "        }\n",
        "        if (qx + 2u < qw) {\n",
        "            textureStore(ll_out, vec2<u32>(qx + 2u, qy), i32(z), quads.q2);\n",
        "        }\n",
        "        if (qx + 3u < qw) {\n",
        "            textureStore(ll_out, vec2<u32>(qx + 3u, qy), i32(z), quads.q3);\n",
        "        }\n",
        "    }",
    );

    let rewritten = stripped
        .replace(LL_OUT_F32_FROM, LL_OUT_F32_TO)
        .replace(LL_OUT_QUADS_FROM, LL_OUT_QUADS_TO)
        .replace(
            "let base_x = u32(tile_x) + 2u * c;",
            "let base_x = u32(tile_x) + 8u * c;",
        )
        .replace(
            "store_plane_quad(z, base_x + 8u,",
            "store_plane_quad(z, base_x + 2u,",
        )
        .replace(
            "store_plane_quad(z, base_x + 16u,",
            "store_plane_quad(z, base_x + 4u,",
        )
        .replace(
            "store_plane_quad(z, base_x + 24u,",
            "store_plane_quad(z, base_x + 6u,",
        )
        .replace(
            "store_plane_quad_y_full(base_x + 8u,",
            "store_plane_quad_y_full(base_x + 2u,",
        )
        .replace(
            "store_plane_quad_y_full(base_x + 16u,",
            "store_plane_quad_y_full(base_x + 4u,",
        )
        .replace(
            "store_plane_quad_y_full(base_x + 24u,",
            "store_plane_quad_y_full(base_x + 6u,",
        )
        .replace(
            "store_plane_quad_y_edge(base_x + 8u,",
            "store_plane_quad_y_edge(base_x + 2u,",
        )
        .replace(
            "store_plane_quad_y_edge(base_x + 16u,",
            "store_plane_quad_y_edge(base_x + 4u,",
        )
        .replace(
            "store_plane_quad_y_edge(base_x + 24u,",
            "store_plane_quad_y_edge(base_x + 6u,",
        );
    debug_assert!(
        !rewritten
            .lines()
            .any(|line| line.split("//").next().unwrap_or("").contains("subgroup")),
        "portable texture shader still contains subgroup token"
    );
    rewritten
}

fn prepare_texture_shader(
    source: &'static str,
    f16_count: Option<usize>,
    subgroup_quads: bool,
) -> Cow<'static, str> {
    let with_f16: Cow<'static, str> = match f16_count {
        Some(count) => texture_shader_with_native_f16(source, count).into(),
        None => source.into(),
    };
    if subgroup_quads {
        with_f16
    } else {
        texture_shader_without_subgroups(&with_f16).into()
    }
}

fn prepare_texture_shader_wg128(source: &'static str, shader_f16: bool) -> Cow<'static, str> {
    if shader_f16 {
        texture_shader_wg128_with_native_f16(source).into()
    } else {
        source.into()
    }
}

/// Rewrites a direct-store `r8unorm` texture iDWT shader to write 16-bit
/// normalised (`r16unorm`) plane textures without 8-bit pre-quantisation.
pub(crate) fn texture_store_shader_r16(source: &str) -> String {
    const R8_NORM: &str = "round(clamp(v + vec4<f32>(DC_SHIFT), vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0) * (1.0 / 255.0)";
    const R16_NORM: &str = "clamp(v + vec4<f32>(DC_SHIFT), vec4<f32>(0.0), vec4<f32>(1.0))";
    let with_fmt = source.replace(
        "texture_storage_2d<r8unorm, write>",
        "texture_storage_2d<r16unorm, write>",
    );
    debug_assert_ne!(with_fmt, source);
    let rewritten = with_fmt.replace(R8_NORM, R16_NORM);
    debug_assert_ne!(rewritten, with_fmt);
    rewritten
}

pub(crate) fn idwt_texture_stages(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
    format: wgpu::TextureFormat,
    shader_f16: bool,
    subgroup_quads: bool,
    texture_wg128: bool,
) -> Result<TextureStages, GpuError> {
    let is_r16 = format == PLANE_FORMAT_R16;
    let label_tag = if is_r16 { "r16" } else { "r8" };
    let build_std = |base: &'static str, f16_count: Option<usize>| -> Cow<'static, str> {
        let with_fmt: Cow<'static, str> = if is_r16 {
            texture_store_shader_r16(base).into()
        } else {
            base.into()
        };
        let with_f16: Cow<'static, str> = match (shader_f16, f16_count) {
            (true, Some(count)) => texture_shader_with_native_f16(&with_fmt, count).into(),
            _ => with_fmt,
        };
        if subgroup_quads {
            with_f16
        } else {
            texture_shader_without_subgroups(&with_f16).into()
        }
    };
    let build_wg128 = |base: &'static str| -> Cow<'static, str> {
        let with_fmt: Cow<'static, str> = if is_r16 {
            texture_store_shader_r16(base).into()
        } else {
            base.into()
        };
        if shader_f16 {
            texture_shader_wg128_with_native_f16(&with_fmt).into()
        } else {
            with_fmt
        }
    };
    let l1_source = if texture_wg128 {
        build_wg128(shader_sources::IDWT_TEX_L1_WG128_R8)
    } else {
        build_std(shader_sources::IDWT_SUBGROUP_TEX_L1_R8, Some(820))
    };
    let plane_y_ll_source = if texture_wg128 {
        build_wg128(shader_sources::IDWT_PLANE_Y_LL_WG128_R8)
    } else {
        build_std(shader_sources::IDWT_PLANE_Y_LL_R8, Some(420))
    };
    let plane_y_lh_source =
        texture_wg128.then(|| build_wg128(shader_sources::IDWT_PLANE_Y_LH_WG128_R8));
    let plane_y_full_source = if texture_wg128 {
        build_wg128(shader_sources::IDWT_PLANE_Y_FULL_WG128_R8)
    } else {
        build_std(shader_sources::IDWT_PLANE_Y_FULL_R8, Some(820))
    };
    let tex_source =
        (!texture_wg128).then(|| build_std(shader_sources::IDWT_SUBGROUP_TEX_R8, None));
    with_error_scope(device, || {
        let l1_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("idwt texture {label_tag} l1")),
            source: wgpu::ShaderSource::Wgsl(l1_source),
        });
        let tex_module = tex_source.map(|source| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&format!("idwt texture {label_tag}")),
                source: wgpu::ShaderSource::Wgsl(source),
            })
        });
        let plane_module = tex_module.as_ref().unwrap_or(&l1_module);
        let ll_out = create_stage_with_module(
            device,
            cache,
            &l1_module,
            &format!("idwt texture {label_tag} ll"),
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
            cache,
            plane_module,
            &format!("idwt texture {label_tag} plane"),
            if texture_wg128 {
                "main_plane_store"
            } else {
                "main_plane"
            },
            &[
                uniform_entry(2),
                plane_entry(3, format),
                plane_entry(4, format),
                plane_entry(5, format),
                storage_entry(9, true),
                sampled_array_entry(10),
                sampled_array_entry(11),
                uniform_entry(13),
            ],
        );
        let mixed_entries = [
            uniform_entry(2),
            plane_entry(3, format),
            plane_entry(4, format),
            plane_entry(5, format),
            storage_entry(9, true),
            sampled_array_entry(10),
            sampled_array_entry(11),
            storage_array_entry(12, wgpu::TextureFormat::Rgba16Float),
            uniform_entry(13),
        ];
        let mixed = create_stage_with_module(
            device,
            cache,
            &l1_module,
            &format!("idwt texture {label_tag}"),
            "main",
            &mixed_entries,
        );
        let plane_y_entries = [
            uniform_entry(2),
            plane_entry(3, format),
            storage_entry(9, true),
            sampled_array_entry(10),
            sampled_array_entry(11),
            uniform_entry(13),
        ];
        let plane_y = create_stage_with_module(
            device,
            cache,
            plane_module,
            &format!("idwt texture {label_tag} plane y"),
            if texture_wg128 {
                "main_plane_y_store"
            } else {
                "main_plane_y"
            },
            &plane_y_entries,
        );
        let plane_y_ll_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("idwt texture {label_tag} plane y ll")),
            source: wgpu::ShaderSource::Wgsl(plane_y_ll_source),
        });
        let plane_y_ll = create_stage_with_module(
            device,
            cache,
            &plane_y_ll_module,
            &format!("idwt texture {label_tag} plane y ll"),
            "main",
            &plane_y_entries,
        );
        let l1_ll_mixed = texture_wg128.then(|| {
            create_stage_with_module(
                device,
                cache,
                &plane_y_ll_module,
                &format!("idwt texture {label_tag} l1 ll mixed"),
                "main_l1_mixed_store",
                &mixed_entries,
            )
        });
        let (plane_y_lh, l1_lh_mixed) = match plane_y_lh_source {
            Some(source) => {
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(&format!("idwt texture {label_tag} plane y lh")),
                    source: wgpu::ShaderSource::Wgsl(source),
                });
                let y_lh = create_stage_with_module(
                    device,
                    cache,
                    &module,
                    &format!("idwt texture {label_tag} plane y lh"),
                    "main",
                    &plane_y_entries,
                );
                let l1_lh = create_stage_with_module(
                    device,
                    cache,
                    &module,
                    &format!("idwt texture {label_tag} l1 lh mixed"),
                    "main_l1_mixed_store",
                    &mixed_entries,
                );
                (Some(y_lh), Some(l1_lh))
            }
            None => (None, None),
        };
        let plane_y_full_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("idwt texture {label_tag} plane y full")),
            source: wgpu::ShaderSource::Wgsl(plane_y_full_source),
        });
        let plane_y_full = create_stage_with_module(
            device,
            cache,
            &plane_y_full_module,
            &format!("idwt texture {label_tag} plane y full"),
            "main",
            &plane_y_entries,
        );
        let l1_full_mixed = texture_wg128.then(|| {
            create_stage_with_module(
                device,
                cache,
                &plane_y_full_module,
                &format!("idwt texture {label_tag} l1 full mixed"),
                "main_l1_mixed_store",
                &mixed_entries,
            )
        });
        TextureStages {
            ll_out,
            plane,
            mixed,
            l1_ll_mixed,
            l1_lh_mixed,
            l1_full_mixed,
            plane_y,
            plane_y_ll,
            plane_y_lh,
            plane_y_full,
        }
    })
}

pub(crate) fn idwt_packed_texture_stages(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
    shader_f16: bool,
    subgroup_quads: bool,
    texture_wg128: bool,
) -> Result<PackedTextureStages, GpuError> {
    let l1_source = if texture_wg128 {
        prepare_texture_shader_wg128(shader_sources::IDWT_TEX_L1_WG128, shader_f16)
    } else {
        prepare_texture_shader(
            shader_sources::IDWT_SUBGROUP_TEX_L1,
            shader_f16.then_some(820),
            subgroup_quads,
        )
    };
    let plane_y_ll_source = if texture_wg128 {
        prepare_texture_shader_wg128(shader_sources::IDWT_PLANE_Y_LL_WG128, shader_f16)
    } else {
        prepare_texture_shader(
            shader_sources::IDWT_PLANE_Y_LL,
            shader_f16.then_some(420),
            subgroup_quads,
        )
    };
    let plane_y_lh_source = texture_wg128
        .then(|| prepare_texture_shader_wg128(shader_sources::IDWT_PLANE_Y_LH_WG128, shader_f16));
    let plane_y_full_source = if texture_wg128 {
        prepare_texture_shader_wg128(shader_sources::IDWT_PLANE_Y_FULL_WG128, shader_f16)
    } else {
        prepare_texture_shader(
            shader_sources::IDWT_PLANE_Y_FULL,
            shader_f16.then_some(820),
            subgroup_quads,
        )
    };
    let tex_source = (!texture_wg128)
        .then(|| prepare_texture_shader(shader_sources::IDWT_SUBGROUP_TEX, None, subgroup_quads));
    with_error_scope(device, || {
        let l1_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("idwt packed texture l1"),
            source: wgpu::ShaderSource::Wgsl(l1_source),
        });
        let tex_module = tex_source.map(|source| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("idwt packed texture"),
                source: wgpu::ShaderSource::Wgsl(source),
            })
        });
        let plane_module = tex_module.as_ref().unwrap_or(&l1_module);
        let ll_out = create_stage_with_module(
            device,
            cache,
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
        let mixed_entries = [
            storage_entry(1, false),
            uniform_entry(2),
            storage_entry(9, true),
            sampled_array_entry(10),
            sampled_array_entry(11),
            storage_array_entry(12, wgpu::TextureFormat::Rgba16Float),
            uniform_entry(13),
        ];
        let mixed = create_stage_with_module(
            device,
            cache,
            &l1_module,
            "idwt packed texture",
            "main_packed",
            &mixed_entries,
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
            cache,
            plane_module,
            "idwt packed texture plane",
            if texture_wg128 {
                "main_plane"
            } else {
                "main_packed"
            },
            &packed_entries,
        );
        let plane_y = create_stage_with_module(
            device,
            cache,
            plane_module,
            "idwt packed texture plane y",
            if texture_wg128 {
                "main_plane_y"
            } else {
                "main_packed_y"
            },
            &packed_entries,
        );
        let plane_y_ll_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("idwt packed texture plane y ll"),
            source: wgpu::ShaderSource::Wgsl(plane_y_ll_source),
        });
        let plane_y_ll = create_stage_with_module(
            device,
            cache,
            &plane_y_ll_module,
            "idwt packed texture plane y ll",
            "main_packed",
            &packed_entries,
        );
        let l1_ll_mixed = texture_wg128.then(|| {
            create_stage_with_module(
                device,
                cache,
                &plane_y_ll_module,
                "idwt packed texture l1 ll mixed",
                "main_l1_mixed",
                &mixed_entries,
            )
        });
        let (plane_y_lh, l1_lh_mixed) = match plane_y_lh_source {
            Some(source) => {
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("idwt packed texture plane y lh"),
                    source: wgpu::ShaderSource::Wgsl(source),
                });
                let y_lh = create_stage_with_module(
                    device,
                    cache,
                    &module,
                    "idwt packed texture plane y lh",
                    "main_packed",
                    &packed_entries,
                );
                let l1_lh = create_stage_with_module(
                    device,
                    cache,
                    &module,
                    "idwt packed texture l1 lh mixed",
                    "main_l1_mixed",
                    &mixed_entries,
                );
                (Some(y_lh), Some(l1_lh))
            }
            None => (None, None),
        };
        let plane_y_full_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("idwt packed texture plane y full"),
            source: wgpu::ShaderSource::Wgsl(plane_y_full_source),
        });
        let plane_y_full = create_stage_with_module(
            device,
            cache,
            &plane_y_full_module,
            "idwt packed texture plane y full",
            "main_packed",
            &packed_entries,
        );
        let l1_full_mixed = texture_wg128.then(|| {
            create_stage_with_module(
                device,
                cache,
                &plane_y_full_module,
                "idwt packed texture l1 full mixed",
                "main_l1_mixed",
                &mixed_entries,
            )
        });
        PackedTextureStages {
            ll_out,
            plane_packed,
            mixed,
            l1_ll_mixed,
            l1_lh_mixed,
            l1_full_mixed,
            plane_y,
            plane_y_ll,
            plane_y_lh,
            plane_y_full,
        }
    })
}

/// The coarse-level texture inverse stages (levels >= 2): `f32_out` writes
/// `rgba32float` lowpass quads (levels 4 and 3), and `f16_out` writes
/// `rgba16float` lowpass quads (level 2).
#[derive(Debug)]
pub(crate) struct CoarseTextureStages {
    pub f32_out: Stage,
    pub f16_out: Stage,
}

pub(crate) fn idwt_texture_coarse_stages(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
    shader_f16: bool,
    subgroup_quads: bool,
    texture_wg128: bool,
) -> Result<CoarseTextureStages, GpuError> {
    let f32_out_source: Cow<'static, str> = if texture_wg128 {
        texture_shader_wg128_coarse(shader_f16).into()
    } else {
        prepare_texture_shader(shader_sources::IDWT_SUBGROUP_TEX_F32, None, subgroup_quads)
    };
    let f16_out_source = f32_out_source.replacen(
        "texture_storage_2d_array<rgba32float, write>",
        "texture_storage_2d_array<rgba16float, write>",
        1,
    );
    debug_assert_ne!(f16_out_source, f32_out_source.as_ref());
    with_error_scope(device, || CoarseTextureStages {
        f32_out: create_stage(
            device,
            cache,
            "idwt texture f32",
            &f32_out_source,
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
            cache,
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
pub(crate) fn conceal_stage(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
) -> Result<Stage, GpuError> {
    with_error_scope(device, || {
        create_stage(
            device,
            cache,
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

/// Concealment stage for the fast quad/atlas dequantisation path.
pub(crate) fn conceal_quads_stage(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
    atlas: bool,
) -> Result<Stage, GpuError> {
    let (label, source) = if atlas {
        ("conceal quads tex", shader_sources::CONCEAL_QUADS_TEX)
    } else {
        ("conceal quads", shader_sources::CONCEAL_QUADS)
    };
    let mut entries = vec![
        storage_entry(0, true),
        storage_entry(1, false),
        uniform_entry(2),
        uniform_entry(3),
        storage_entry(4, true),
        storage_entry(7, false),
        storage_entry(8, false),
    ];
    if atlas {
        entries.push(storage_array_entry(10, wgpu::TextureFormat::Rgba16Float));
        entries.push(storage_array_entry(11, wgpu::TextureFormat::Rgba32Float));
    }
    with_error_scope(device, || {
        create_stage(device, cache, label, source, &entries)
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
    pub(crate) fn new(
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self, GpuError> {
        with_error_scope(device, || {
            let [yuv444, yuv420] = create_stages(
                device,
                cache,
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
    pub(crate) fn new(
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self, GpuError> {
        with_error_scope(device, || {
            let [analyse, cutoff, ties, choose] = create_stages(
                device,
                cache,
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
                cache,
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
                    cache,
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
                    cache,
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
                    cache,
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
                    cache,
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

/// A plane's texture that `idwt_planes.wgsl` or `idwt_planes_r16.wgsl` stores into.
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
        cache: Option<&wgpu::PipelineCache>,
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
            let pipeline = create_render_pipeline(
                device,
                &wgpu::RenderPipelineDescriptor {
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
                    cache,
                },
            );
            Self {
                pipeline,
                layout,
                format,
            }
        })
    }
}

/// Serialises DX12 shader compilation across threads on Windows: `wgpu-hal`
/// shares one `IDxcCompiler3` COM instance per device without a lock, so
/// concurrent pipeline builds on DX12 race and fault (`STATUS_ACCESS_VIOLATION`).
#[cfg(target_os = "windows")]
static PIPELINE_COMPILE: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(crate) fn create_compute_pipeline(
    device: &wgpu::Device,
    descriptor: &wgpu::ComputePipelineDescriptor<'_>,
) -> wgpu::ComputePipeline {
    #[cfg(target_os = "windows")]
    let _guard = PIPELINE_COMPILE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    device.create_compute_pipeline(descriptor)
}

fn create_render_pipeline(
    device: &wgpu::Device,
    descriptor: &wgpu::RenderPipelineDescriptor<'_>,
) -> wgpu::RenderPipeline {
    #[cfg(target_os = "windows")]
    let _guard = PIPELINE_COMPILE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    device.create_render_pipeline(descriptor)
}

/// One entry point of a pre-compiled `module` with its own bind group layout.
fn create_stage_with_module(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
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
    let pipeline = create_compute_pipeline(
        device,
        &wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            module,
            entry_point: Some(entry_point),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache,
        },
    );
    Stage { pipeline, layout }
}

/// The pipeline of a shader whose entry point is `main`.
fn create_stage(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
    label: &str,
    source: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> Stage {
    let [stage] = create_stages(device, cache, label, source, ["main"], entries);
    stage
}

/// The pipelines of several entry points of one shader, which share the bind
/// group layout made of `entries`: each uses some of its bindings.
fn create_stages<const N: usize>(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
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
        let pipeline = create_compute_pipeline(
            device,
            &wgpu::ComputePipelineDescriptor {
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
                cache,
            },
        );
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
