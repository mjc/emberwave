//! Offline validation of the WGSL shaders with naga: no GPU needed.
//!
//! Validating with an empty set of capabilities shows that the shaders use no
//! optional feature: no subgroup operations, no 16-bit floats or integers, no
//! atomics on floats and so on.

#![cfg(feature = "gpu")]

use emberwave_core::gpu::shader_sources;
use naga::valid::{Capabilities, ValidationFlags, Validator};

fn validate(name: &str, source: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("{name} does not parse:\n{}", error.emit_to_string(source)));
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .unwrap_or_else(|error| panic!("{name} does not validate: {error:?}"));
    module
}

#[test]
fn every_shader_validates_without_optional_capabilities() {
    for (name, source, entry_points) in shader_sources::ALL {
        let module = validate(name, source);

        // The compute entry points the pipelines are built from, no others.
        let found: Vec<&str> = module
            .entry_points
            .iter()
            .map(|entry| entry.name.as_str())
            .collect();
        assert_eq!(found, entry_points, "{name}");
        for entry in &module.entry_points {
            assert_eq!(entry.stage, naga::ShaderStage::Compute, "{name}");
        }
    }
}

#[test]
fn workgroup_sizes_and_memory_stay_within_the_portable_limits() {
    // WebGPU guarantees 256 invocations and 16 KiB of workgroup memory.
    const MAX_INVOCATIONS: u32 = 256;
    const MAX_WORKGROUP_BYTES: u32 = 16 * 1024;

    for (name, source, _) in shader_sources::ALL {
        let module = validate(name, source);
        for entry in &module.entry_points {
            let [x, y, z] = entry.workgroup_size;
            assert!(x * y * z <= MAX_INVOCATIONS, "{name}: {x}x{y}x{z}");
        }
        let [x, y, z] = module.entry_points[0].workgroup_size;

        // Sizes of the workgroup variables, in bytes.
        let layouter = {
            let mut layouter = naga::proc::Layouter::default();
            layouter.update(module.to_ctx()).expect("layout");
            layouter
        };
        let total: u32 = module
            .global_variables
            .iter()
            .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
            .map(|(_, variable)| layouter[variable.ty].size)
            .sum();
        assert!(
            total <= MAX_WORKGROUP_BYTES,
            "{name}: {total} bytes of workgroup memory"
        );
        println!("{name}: workgroup {x}x{y}x{z}, {total} bytes of workgroup memory");
    }
}

#[test]
fn the_workgroup_variables_are_the_ones_checked_for_writes_before_reads() {
    // The pipelines do not zero workgroup memory (ARCHITECTURE.md, decision
    // D25). That is only right while every workgroup variable is written
    // before it is read, which was checked for exactly these variables and
    // sizes. A shader that gains, loses or resizes one fails here: check its
    // writes and reads again, then update the list.
    type Variable = (&'static str, u32); // name, size in bytes
    let dequant: &[Variable] = &[
        ("shared_prev_ballot", 4),
        ("block8_meta", 64),
        ("block8_packed_counts", 64),
    ];
    let idwt: &[Variable] = &[
        ("horizontal", 10240),
        ("band_even", 1152),
        ("band_odd", 1152),
        ("levels", 2048),
    ];
    let fdwt: &[Variable] = &[("horizontal", 5120)];
    // quantise.wgsl's, in front of equant.wgsl's and pack.wgsl's.
    let quantise: &[Variable] = &[
        ("subblock_largest", 512),
        ("subblock_largest_magnitude", 512),
    ];
    let equant: &[Variable] = &[
        ("subblock_error", 8192),
        ("subblock_signs", 1024),
        ("subblock_planes", 512),
        ("block8_pairs", 64),
        ("block8_base", 64),
        ("pair_sizes", 1024),
        ("pair_distortion", 1024),
    ];
    let pack: &[Variable] = &[
        ("assembly", 2560),
        ("subblock_kept", 512),
        ("subblock_extra", 512),
        ("subblock_signs", 512),
        ("block8_sent", 64),
        ("block8_plane_bytes", 64),
        ("block8_signs", 64),
    ];
    let lists: [(&str, Vec<Variable>); 11] = [
        ("dequant", dequant.to_vec()),
        (
            "conceal",
            vec![("shared_offset", 4), ("largest", 4), ("moved", 4)],
        ),
        ("idwt", idwt.to_vec()),
        ("yuv2rgb", Vec::new()),
        ("gather", Vec::new()),
        ("gather_rgb", Vec::new()),
        ("fdwt", fdwt.to_vec()),
        ("equant", [quantise, equant].concat()),
        ("rate", Vec::new()),
        ("scan", vec![("sums", 1024)]),
        ("pack", [quantise, pack].concat()),
    ];
    for ((name, source, _), (listed, variables)) in shader_sources::ALL.into_iter().zip(lists) {
        assert_eq!(name, listed, "the lists follow shader_sources::ALL");
        let module = validate(name, source);
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("layout");
        let found: Vec<(String, u32)> = module
            .global_variables
            .iter()
            .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
            .map(|(_, variable)| {
                let name = variable.name.clone().unwrap_or_default();
                (name, layouter[variable.ty].size)
            })
            .collect();
        let variables: Vec<(String, u32)> = variables
            .iter()
            .map(|&(name, size)| (name.to_owned(), size))
            .collect();
        assert_eq!(found, variables, "{name}");
    }
}

/// The storage textures of `module`: name, format and access.
fn storage_textures(
    module: &naga::Module,
) -> Vec<(String, naga::StorageFormat, naga::StorageAccess)> {
    module
        .global_variables
        .iter()
        .filter_map(|(_, variable)| match module.types[variable.ty].inner {
            naga::TypeInner::Image {
                class: naga::ImageClass::Storage { format, access },
                ..
            } => Some((variable.name.clone().unwrap_or_default(), format, access)),
            _ => None,
        })
        .collect()
}

#[test]
fn no_portable_shader_has_a_storage_texture() {
    // WebGPU guarantees storage textures in a few formats only, and the
    // shaders use none.
    for (name, source, _) in shader_sources::ALL {
        let module = validate(name, source);
        assert_eq!(storage_textures(&module), [], "{name}");
    }
}

#[test]
fn the_inverse_transform_that_stores_planes_differs_only_in_its_store() {
    // IDWT_PLANES stores the planes into r8unorm storage textures, which
    // WebGPU does not guarantee: the decoder builds it only where the adapter
    // writes them (decision D52). naga validates the format without a
    // capability, so the checks are on what the module holds: idwt's entry
    // point and workgroup memory, which was checked for writes before reads,
    // and the three textures in place of the packed planes.
    let module = validate("idwt planes", shader_sources::IDWT_PLANES);
    let entry_points: Vec<&str> = module
        .entry_points
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    assert_eq!(entry_points, ["main"]);
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).expect("layout");
    let workgroup: Vec<(String, u32)> = module
        .global_variables
        .iter()
        .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
        .map(|(_, variable)| {
            let name = variable.name.clone().unwrap_or_default();
            (name, layouter[variable.ty].size)
        })
        .collect();
    assert_eq!(
        workgroup,
        [
            ("horizontal".to_owned(), 10240),
            ("band_even".to_owned(), 1152),
            ("band_odd".to_owned(), 1152),
        ]
    );
    let store = naga::StorageAccess::STORE;
    assert_eq!(
        storage_textures(&module),
        ["plane_y", "plane_cb", "plane_cr"].map(|name| (
            name.to_owned(),
            naga::StorageFormat::R8Unorm,
            store
        ))
    );
    let names: Vec<String> = module
        .global_variables
        .iter()
        .filter_map(|(_, variable)| variable.name.clone())
        .collect();
    assert!(!names.contains(&"packed".to_owned()), "{names:?}");
}

#[test]
fn the_r16_plane_shader_requires_only_16bit_norm_storage_textures() {
    let module =
        naga::front::wgsl::parse_str(shader_sources::IDWT_PLANES_R16).unwrap_or_else(|e| {
            panic!(
                "idwt planes r16 does not parse:\n{}",
                e.emit_to_string(shader_sources::IDWT_PLANES_R16)
            )
        });

    // Must fail validation without STORAGE_TEXTURE_16BIT_NORM_FORMATS.
    assert!(
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .is_err(),
        "r16unorm storage shader unexpectedly validated with empty capabilities"
    );

    // pack2x16float needs naga's SHADER_FLOAT16_IN_FLOAT32. wgpu maps that to
    // the downlevel flag SHADER_F16_IN_F32, which Vulkan sets without
    // Features::SHADER_F16. The 16-bit storage format is still required.
    let packed = Capabilities::SHADER_FLOAT16_IN_FLOAT32;
    assert!(
        Validator::new(ValidationFlags::all(), packed)
            .validate(&module)
            .is_err(),
        "r16unorm storage shader unexpectedly validated without 16-bit storage"
    );
    Validator::new(
        ValidationFlags::all(),
        Capabilities::STORAGE_TEXTURE_16BIT_NORM_FORMATS | packed,
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("idwt planes r16 does not validate: {error:?}"));

    let entry_points: Vec<&str> = module
        .entry_points
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    assert_eq!(entry_points, ["main"]);
    assert_eq!(module.entry_points[0].stage, naga::ShaderStage::Compute);
    let [x, y, z] = module.entry_points[0].workgroup_size;
    assert!(x * y * z <= 256, "{x}x{y}x{z}");

    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).expect("layout");
    let workgroup: Vec<(String, u32)> = module
        .global_variables
        .iter()
        .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
        .map(|(_, variable)| {
            let name = variable.name.clone().unwrap_or_default();
            (name, layouter[variable.ty].size)
        })
        .collect();
    // odd_column holds the eight outputs of each odd column (32 rows by 32
    // columns) until the barrier. horizontal is 10240; together they are
    // 14336, under the 16 KiB limit. Both are written before they are read.
    assert_eq!(
        workgroup,
        [
            ("horizontal".to_owned(), 10240),
            ("odd_column".to_owned(), 4096),
        ]
    );
    let total: u32 = workgroup.iter().map(|(_, size)| size).sum();
    assert!(total <= 16 * 1024, "{total}");

    let store = naga::StorageAccess::STORE;
    assert_eq!(
        storage_textures(&module),
        ["plane_y", "plane_cb", "plane_cr"].map(|name| (
            name.to_owned(),
            naga::StorageFormat::R16Unorm,
            store
        ))
    );
    let names: Vec<String> = module
        .global_variables
        .iter()
        .filter_map(|(_, variable)| variable.name.clone())
        .collect();
    assert!(!names.contains(&"packed".to_owned()), "{names:?}");
}

#[test]
fn the_quad_dequant_shader_needs_packed_float16() {
    // Not in ALL: pack2x16float needs SHADER_FLOAT16_IN_FLOAT32. The workgroup
    // variables match dequant.wgsl and are written before they are read.
    let source = shader_sources::DEQUANT_QUADS;
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| {
        panic!(
            "dequant quads does not parse:\n{}",
            e.emit_to_string(source)
        )
    });
    assert!(
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .is_err(),
        "quad dequant unexpectedly validated with empty capabilities"
    );
    Validator::new(
        ValidationFlags::all(),
        Capabilities::SHADER_FLOAT16_IN_FLOAT32,
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("dequant quads does not validate: {e:?}"));
    let found: Vec<&str> = module
        .entry_points
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    assert_eq!(found, ["clear_blocks", "main"]);
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).expect("layout");
    let workgroup: Vec<(String, u32)> = module
        .global_variables
        .iter()
        .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
        .map(|(_, variable)| {
            let name = variable.name.clone().unwrap_or_default();
            (name, layouter[variable.ty].size)
        })
        .collect();
    assert_eq!(
        workgroup,
        [
            ("shared_prev_ballot".to_owned(), 4),
            ("block8_meta".to_owned(), 64),
            ("block8_plane_start".to_owned(), 64),
            ("shared_planes_total".to_owned(), 4),
            ("sb_counts".to_owned(), 512),
            ("block8_sign_prefix".to_owned(), 64),
        ]
    );
}

#[test]
fn the_subgroup_r16_shader_needs_a_subgroup_shuffle() {
    // Not in ALL. 64 threads. The horizontal overlap moves with
    // subgroupShuffle, so the shader needs that capability. coeff is 1600
    // floats and horiz is 1280; together they are 11520 bytes. The subgroup
    // size is a multiple of 4, which includes 32 and 64. Odd frames keep the
    // buffer shader.
    let source = shader_sources::texture_store_shader_r16(shader_sources::IDWT_SUBGROUP_TEX_R8);
    let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| {
        panic!(
            "idwt planes r16 subgroup does not parse:\n{}",
            e.emit_to_string(&source)
        )
    });
    let stored = Capabilities::STORAGE_TEXTURE_16BIT_NORM_FORMATS;
    assert!(
        Validator::new(ValidationFlags::all(), stored)
            .validate(&module)
            .is_err(),
        "subgroup shader unexpectedly validated without SUBGROUP"
    );
    Validator::new(ValidationFlags::all(), stored | Capabilities::SUBGROUP)
        .validate(&module)
        .unwrap_or_else(|e| panic!("idwt planes r16 subgroup does not validate: {e:?}"));
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).expect("layout");
    let workgroup: Vec<(String, u32)> = module
        .global_variables
        .iter()
        .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
        .map(|(_, variable)| {
            let name = variable.name.clone().unwrap_or_default();
            (name, layouter[variable.ty].size)
        })
        .collect();
    assert_eq!(workgroup, [("shared_block".to_owned(), 6560)]);
    let total: u32 = workgroup.iter().map(|(_, size)| size).sum();
    assert!(total <= 16 * 1024, "{total}");
    let entry_names: Vec<&str> = module
        .entry_points
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    assert_eq!(
        entry_names,
        ["main_packed", "main_packed_y", "main_plane", "main_plane_y"]
    );
    for entry in &module.entry_points {
        assert_eq!(entry.workgroup_size, [64, 1, 1]);
    }
    let store = naga::StorageAccess::STORE;
    assert_eq!(
        storage_textures(&module),
        [
            ("plane_y", naga::StorageFormat::R16Unorm, store),
            ("plane_cb", naga::StorageFormat::R16Unorm, store),
            ("plane_cr", naga::StorageFormat::R16Unorm, store),
        ]
        .map(|(name, format, access)| (name.to_owned(), format, access))
    );

    let coarse_source = shader_sources::IDWT_SUBGROUP_TEX_F32;
    let coarse = naga::front::wgsl::parse_str(coarse_source).unwrap_or_else(|e| {
        panic!(
            "idwt planes r16 subgroup f32 does not parse:\n{}",
            e.emit_to_string(coarse_source)
        )
    });
    Validator::new(ValidationFlags::all(), Capabilities::SUBGROUP)
        .validate(&coarse)
        .unwrap_or_else(|e| panic!("idwt planes r16 subgroup f32 does not validate: {e:?}"));
    let mut coarse_layouter = naga::proc::Layouter::default();
    coarse_layouter.update(coarse.to_ctx()).expect("layout");
    let coarse_wg: Vec<(String, u32)> = coarse
        .global_variables
        .iter()
        .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
        .map(|(_, variable)| {
            let name = variable.name.clone().unwrap_or_default();
            (name, coarse_layouter[variable.ty].size)
        })
        .collect();
    assert_eq!(coarse_wg, [("shared_block".to_owned(), 6560)]);
    assert_eq!(coarse.entry_points[0].workgroup_size, [64, 1, 1]);
    assert_eq!(
        storage_textures(&coarse),
        [("ll_out".to_owned(), naga::StorageFormat::Rgba32Float, store)]
    );

    let coarse_f16_source = coarse_source.replacen(
        "texture_storage_2d_array<rgba32float, write>",
        "texture_storage_2d_array<rgba16float, write>",
        1,
    );
    let coarse_f16 = naga::front::wgsl::parse_str(&coarse_f16_source).unwrap_or_else(|e| {
        panic!(
            "idwt planes r16 subgroup f32->f16 does not parse:\n{}",
            e.emit_to_string(&coarse_f16_source)
        )
    });
    Validator::new(ValidationFlags::all(), Capabilities::SUBGROUP)
        .validate(&coarse_f16)
        .unwrap_or_else(|e| panic!("idwt planes r16 subgroup f32->f16 does not validate: {e:?}"));
    assert_eq!(
        storage_textures(&coarse_f16),
        [("ll_out".to_owned(), naga::StorageFormat::Rgba16Float, store)]
    );

    for (name, base, expected_wg_bytes, expected_textures) in [
        (
            "idwt_plane_y_ll",
            shader_sources::IDWT_PLANE_Y_LL_R8,
            1680u32,
            vec![("plane_y".to_owned(), naga::StorageFormat::R16Unorm, store)],
        ),
        (
            "idwt_plane_y_full",
            shader_sources::IDWT_PLANE_Y_FULL_R8,
            3280u32,
            vec![("plane_y".to_owned(), naga::StorageFormat::R16Unorm, store)],
        ),
    ] {
        let source = shader_sources::texture_store_shader_r16(base);
        let m = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{name} does not parse:\n{}", e.emit_to_string(&source)));
        assert!(
            Validator::new(ValidationFlags::all(), stored | Capabilities::SUBGROUP)
                .validate(&m)
                .is_err(),
            "{name} unexpectedly validated without SHADER_FLOAT16_IN_FLOAT32"
        );
        Validator::new(
            ValidationFlags::all(),
            stored | Capabilities::SUBGROUP | Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&m)
        .unwrap_or_else(|e| panic!("{name} does not validate: {e:?}"));
        let mut l = naga::proc::Layouter::default();
        l.update(m.to_ctx()).expect("layout");
        let wg: Vec<(String, u32)> = m
            .global_variables
            .iter()
            .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
            .map(|(_, variable)| {
                (
                    variable.name.clone().unwrap_or_default(),
                    l[variable.ty].size,
                )
            })
            .collect();
        assert_eq!(
            wg,
            [("shared_block".to_owned(), expected_wg_bytes)],
            "{name}"
        );
        let entry_names: Vec<&str> = m
            .entry_points
            .iter()
            .map(|entry| entry.name.as_str())
            .collect();
        assert_eq!(entry_names, ["main_packed", "main"], "{name}");
        for entry in &m.entry_points {
            assert_eq!(entry.workgroup_size, [64, 1, 1], "{name}");
        }
        assert_eq!(storage_textures(&m), expected_textures, "{name}");
    }
}

#[test]
fn the_subgroup_r16_l1_shader_packs_workgroup_memory_as_fp16() {
    let source = shader_sources::texture_store_shader_r16(shader_sources::IDWT_SUBGROUP_TEX_L1_R8);
    let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| {
        panic!(
            "idwt planes r16 subgroup l1 does not parse:\n{}",
            e.emit_to_string(&source)
        )
    });
    let stored = Capabilities::STORAGE_TEXTURE_16BIT_NORM_FORMATS;
    assert!(
        Validator::new(ValidationFlags::all(), stored | Capabilities::SUBGROUP)
            .validate(&module)
            .is_err(),
        "L1 subgroup shader unexpectedly validated without SHADER_FLOAT16_IN_FLOAT32"
    );
    Validator::new(
        ValidationFlags::all(),
        stored | Capabilities::SUBGROUP | Capabilities::SHADER_FLOAT16_IN_FLOAT32,
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("idwt planes r16 subgroup l1 does not validate: {e:?}"));

    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).expect("layout");
    let workgroup: Vec<(String, u32)> = module
        .global_variables
        .iter()
        .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
        .map(|(_, variable)| {
            let name = variable.name.clone().unwrap_or_default();
            (name, layouter[variable.ty].size)
        })
        .collect();
    assert_eq!(workgroup, [("shared_block".to_owned(), 3280)]);
    let entry_points: Vec<&str> = module
        .entry_points
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    assert_eq!(entry_points, ["main_packed", "main_ll_out", "main"]);
    for entry in &module.entry_points {
        assert_eq!(entry.workgroup_size, [64, 1, 1]);
    }
    let store = naga::StorageAccess::STORE;
    assert_eq!(
        storage_textures(&module),
        [
            ("ll_out", naga::StorageFormat::Rgba16Float, store),
            ("plane_y", naga::StorageFormat::R16Unorm, store),
            ("plane_cb", naga::StorageFormat::R16Unorm, store),
            ("plane_cr", naga::StorageFormat::R16Unorm, store),
        ]
        .map(|(name, format, access)| (name.to_owned(), format, access))
    );
}

#[test]
fn the_texture_quad_dequant_shader_stores_split_atlases() {
    // Same prefix as the buffer quad shader, so pack2x16float is still in the
    // module. The atlas store is the suffix.
    let source = shader_sources::DEQUANT_QUADS_TEX;
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| {
        panic!(
            "dequant quads texture does not parse:\n{}",
            e.emit_to_string(source)
        )
    });
    assert!(
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .is_err(),
        "texture quad dequant unexpectedly validated with empty capabilities"
    );
    Validator::new(
        ValidationFlags::all(),
        Capabilities::SHADER_FLOAT16_IN_FLOAT32 | Capabilities::SUBGROUP,
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("dequant quads texture does not validate: {e:?}"));
    let found: Vec<&str> = module
        .entry_points
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    assert_eq!(found, ["clear_blocks", "main"]);
    let store = naga::StorageAccess::STORE;
    assert_eq!(
        storage_textures(&module),
        [
            (
                "coded_f32".to_owned(),
                naga::StorageFormat::Rgba32Float,
                store
            ),
            (
                "coded_f16".to_owned(),
                naga::StorageFormat::Rgba16Float,
                store
            ),
        ]
    );
}

#[test]
fn the_draw_shader_validates_without_optional_capabilities() {
    let module = validate("draw", shader_sources::DRAW);
    let stages: Vec<(&str, naga::ShaderStage)> = module
        .entry_points
        .iter()
        .map(|entry| (entry.name.as_str(), entry.stage))
        .collect();
    assert_eq!(
        stages,
        [
            ("vs", naga::ShaderStage::Vertex),
            ("fs", naga::ShaderStage::Fragment)
        ]
    );
}

#[test]
fn the_f16_inverse_transform_shaders_validate_with_float16_capabilities() {
    for (name, source, extra_caps, expected_workgroup) in [
        (
            "idwt_f16",
            shader_sources::IDWT_F16,
            Capabilities::SHADER_FLOAT16,
            vec![("horizontal", 5120u32), ("levels", 8192u32)],
        ),
        (
            "idwt_planes_f16",
            shader_sources::IDWT_PLANES_F16,
            Capabilities::SHADER_FLOAT16,
            vec![("horizontal", 5120u32)],
        ),
        (
            "idwt_planes_r16_f16",
            shader_sources::IDWT_PLANES_R16_F16,
            Capabilities::SHADER_FLOAT16 | Capabilities::STORAGE_TEXTURE_16BIT_NORM_FORMATS,
            vec![("horizontal", 5120u32)],
        ),
    ] {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{name} does not parse:\n{}", e.emit_to_string(source)));
        assert!(
            Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&module)
                .is_err(),
            "{name} unexpectedly validated with empty capabilities"
        );
        Validator::new(ValidationFlags::all(), extra_caps)
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} does not validate: {e:?}"));

        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("layout");
        let workgroup: Vec<(String, u32)> = module
            .global_variables
            .iter()
            .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
            .map(|(_, variable)| {
                let var_name = variable.name.clone().unwrap_or_default();
                (var_name, layouter[variable.ty].size)
            })
            .collect();
        let expected: Vec<(String, u32)> = expected_workgroup
            .iter()
            .map(|&(k, v)| (k.to_owned(), v))
            .collect();
        assert_eq!(workgroup, expected, "{name}");
        let total_bytes: u32 = workgroup.iter().map(|(_, s)| s).sum();
        assert!(total_bytes <= 16 * 1024, "{name}: {total_bytes}");
    }
}

#[test]
fn the_native_f16_texture_shaders_validate_with_float16_capabilities() {
    let stored = Capabilities::STORAGE_TEXTURE_16BIT_NORM_FORMATS;
    let store = naga::StorageAccess::STORE;
    for (name, base, count, expected_wg_bytes, expected_entries, expected_textures) in [
        (
            "idwt_subgroup_tex_l1_native_f16",
            shader_sources::IDWT_SUBGROUP_TEX_L1_R8,
            820usize,
            3280u32,
            vec!["main_packed", "main_ll_out", "main"],
            vec![
                ("ll_out", naga::StorageFormat::Rgba16Float, store),
                ("plane_y", naga::StorageFormat::R16Unorm, store),
                ("plane_cb", naga::StorageFormat::R16Unorm, store),
                ("plane_cr", naga::StorageFormat::R16Unorm, store),
            ],
        ),
        (
            "idwt_plane_y_full_native_f16",
            shader_sources::IDWT_PLANE_Y_FULL_R8,
            820usize,
            3280u32,
            vec!["main_packed", "main"],
            vec![("plane_y", naga::StorageFormat::R16Unorm, store)],
        ),
        (
            "idwt_plane_y_ll_native_f16",
            shader_sources::IDWT_PLANE_Y_LL_R8,
            420usize,
            1680u32,
            vec!["main_packed", "main"],
            vec![("plane_y", naga::StorageFormat::R16Unorm, store)],
        ),
    ] {
        let r16_source = shader_sources::texture_store_shader_r16(base);
        let source = shader_sources::texture_shader_with_native_f16(&r16_source, count);
        assert!(source.starts_with("enable f16;\n"), "{name}");
        assert!(
            source.contains(&format!("array<vec2<f16>, {count}>")),
            "{name}"
        );
        for (line_no, line) in source.lines().enumerate() {
            let code = line.split("//").next().unwrap_or("");
            assert!(
                !code.contains("pack2x16float") && !code.contains("unpack2x16float"),
                "{name} line {}: unexpected pack/unpack in {code}",
                line_no + 1
            );
        }

        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{name} does not parse:\n{}", e.emit_to_string(&source)));
        assert!(
            Validator::new(ValidationFlags::all(), stored | Capabilities::SUBGROUP)
                .validate(&module)
                .is_err(),
            "{name} unexpectedly validated without SHADER_FLOAT16"
        );
        Validator::new(
            ValidationFlags::all(),
            stored | Capabilities::SUBGROUP | Capabilities::SHADER_FLOAT16,
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name} does not validate: {e:?}"));

        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("layout");
        let workgroup: Vec<(String, u32)> = module
            .global_variables
            .iter()
            .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
            .map(|(_, variable)| {
                let var_name = variable.name.clone().unwrap_or_default();
                (var_name, layouter[variable.ty].size)
            })
            .collect();
        assert_eq!(
            workgroup,
            [("shared_block".to_owned(), expected_wg_bytes)],
            "{name}"
        );
        let entry_points: Vec<&str> = module
            .entry_points
            .iter()
            .map(|entry| entry.name.as_str())
            .collect();
        assert_eq!(entry_points, expected_entries, "{name}");
        let expected_textures: Vec<(String, naga::StorageFormat, naga::StorageAccess)> =
            expected_textures
                .into_iter()
                .map(|(n, f, a)| (n.to_owned(), f, a))
                .collect();
        assert_eq!(storage_textures(&module), expected_textures, "{name}");
    }
}

#[test]
fn the_quad_conceal_shaders_validate() {
    for (name, source, expected_textures) in [
        ("conceal_quads", shader_sources::CONCEAL_QUADS, vec![]),
        (
            "conceal_quads_tex",
            shader_sources::CONCEAL_QUADS_TEX,
            vec![
                (
                    "coded_f16".to_owned(),
                    naga::StorageFormat::Rgba16Float,
                    naga::StorageAccess::STORE,
                ),
                (
                    "coded_f32".to_owned(),
                    naga::StorageFormat::Rgba32Float,
                    naga::StorageAccess::STORE,
                ),
            ],
        ),
    ] {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{name} does not parse:\n{}", e.emit_to_string(source)));
        Validator::new(
            ValidationFlags::all(),
            Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name} does not validate: {e:?}"));
        let entry_points: Vec<&str> = module
            .entry_points
            .iter()
            .map(|entry| entry.name.as_str())
            .collect();
        assert_eq!(entry_points, ["main"], "{name}");
        assert_eq!(module.entry_points[0].workgroup_size, [128, 1, 1], "{name}");
        assert_eq!(storage_textures(&module), expected_textures, "{name}");
    }
}

#[test]
fn the_r8_direct_store_texture_shaders_validate() {
    let store = naga::StorageAccess::STORE;
    let r8 = naga::StorageFormat::R8Unorm;
    let rgba16f = naga::StorageFormat::Rgba16Float;

    for (name, source, caps, expected_wg_bytes, expected_entries, expected_textures) in [
        (
            "idwt_subgroup_tex_r8",
            shader_sources::IDWT_SUBGROUP_TEX_R8,
            Capabilities::SUBGROUP,
            6560u32,
            vec!["main_packed", "main_packed_y", "main_plane", "main_plane_y"],
            vec![
                ("plane_y", r8, store),
                ("plane_cb", r8, store),
                ("plane_cr", r8, store),
            ],
        ),
        (
            "idwt_subgroup_tex_l1_r8",
            shader_sources::IDWT_SUBGROUP_TEX_L1_R8,
            Capabilities::SUBGROUP | Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            3280u32,
            vec!["main_packed", "main_ll_out", "main"],
            vec![
                ("ll_out", rgba16f, store),
                ("plane_y", r8, store),
                ("plane_cb", r8, store),
                ("plane_cr", r8, store),
            ],
        ),
        (
            "idwt_plane_y_ll_r8",
            shader_sources::IDWT_PLANE_Y_LL_R8,
            Capabilities::SUBGROUP | Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            1680u32,
            vec!["main_packed", "main"],
            vec![("plane_y", r8, store)],
        ),
        (
            "idwt_plane_y_full_r8",
            shader_sources::IDWT_PLANE_Y_FULL_R8,
            Capabilities::SUBGROUP | Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            3280u32,
            vec!["main_packed", "main"],
            vec![("plane_y", r8, store)],
        ),
    ] {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{name} does not parse:\n{}", e.emit_to_string(source)));
        Validator::new(ValidationFlags::all(), caps)
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} does not validate: {e:?}"));

        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("layout");
        let workgroup: Vec<(String, u32)> = module
            .global_variables
            .iter()
            .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
            .map(|(_, variable)| {
                let var_name = variable.name.clone().unwrap_or_default();
                (var_name, layouter[variable.ty].size)
            })
            .collect();
        assert_eq!(
            workgroup,
            [("shared_block".to_owned(), expected_wg_bytes)],
            "{name}"
        );
        let entry_points: Vec<&str> = module
            .entry_points
            .iter()
            .map(|entry| entry.name.as_str())
            .collect();
        assert_eq!(entry_points, expected_entries, "{name}");
        for entry in &module.entry_points {
            assert_eq!(entry.workgroup_size, [64, 1, 1], "{name}");
        }
        let expected_textures: Vec<(String, naga::StorageFormat, naga::StorageAccess)> =
            expected_textures
                .into_iter()
                .map(|(n, f, a)| (n.to_owned(), f, a))
                .collect();
        assert_eq!(storage_textures(&module), expected_textures, "{name}");
    }
}

#[test]
fn the_portable_non_subgroup_texture_shaders_validate() {
    // Portable atlas dequant without Capabilities::SUBGROUP.
    let dequant = shader_sources::DEQUANT_QUADS_TEX_PORTABLE;
    assert!(
        !dequant
            .lines()
            .any(|line| line.split("//").next().unwrap_or("").contains("subgroup")),
        "DEQUANT_QUADS_TEX_PORTABLE must not contain subgroup tokens"
    );
    let dequant_module = naga::front::wgsl::parse_str(dequant)
        .unwrap_or_else(|e| panic!("dequant portable parse:\n{}", e.emit_to_string(dequant)));
    Validator::new(
        ValidationFlags::all(),
        Capabilities::SHADER_FLOAT16_IN_FLOAT32,
    )
    .validate(&dequant_module)
    .unwrap_or_else(|e| panic!("dequant portable validate: {e:?}"));

    let f16_in_f32 = Capabilities::SHADER_FLOAT16_IN_FLOAT32;
    let f16_native = Capabilities::SHADER_FLOAT16 | Capabilities::SHADER_FLOAT16_IN_FLOAT32;

    for (name, source, caps, expected_wg_bytes) in [
        (
            "idwt_subgroup_tex_portable",
            shader_sources::texture_shader_without_subgroups(shader_sources::IDWT_SUBGROUP_TEX),
            Capabilities::empty(),
            6560u32,
        ),
        (
            "idwt_subgroup_tex_r8_portable",
            shader_sources::texture_shader_without_subgroups(shader_sources::IDWT_SUBGROUP_TEX_R8),
            Capabilities::empty(),
            6560u32,
        ),
        (
            "idwt_subgroup_tex_l1_portable",
            shader_sources::texture_shader_without_subgroups(shader_sources::IDWT_SUBGROUP_TEX_L1),
            f16_in_f32,
            3280u32,
        ),
        (
            "idwt_subgroup_tex_l1_r8_portable",
            shader_sources::texture_shader_without_subgroups(
                shader_sources::IDWT_SUBGROUP_TEX_L1_R8,
            ),
            f16_in_f32,
            3280u32,
        ),
        (
            "idwt_subgroup_tex_l1_r8_portable_f16",
            shader_sources::texture_shader_without_subgroups(
                &shader_sources::texture_shader_with_native_f16(
                    shader_sources::IDWT_SUBGROUP_TEX_L1_R8,
                    820,
                ),
            ),
            f16_native,
            3280u32,
        ),
        (
            "idwt_plane_y_ll_portable",
            shader_sources::texture_shader_without_subgroups(shader_sources::IDWT_PLANE_Y_LL),
            f16_in_f32,
            1680u32,
        ),
        (
            "idwt_plane_y_ll_r8_portable_f16",
            shader_sources::texture_shader_without_subgroups(
                &shader_sources::texture_shader_with_native_f16(
                    shader_sources::IDWT_PLANE_Y_LL_R8,
                    420,
                ),
            ),
            f16_native,
            1680u32,
        ),
        (
            "idwt_plane_y_full_portable",
            shader_sources::texture_shader_without_subgroups(shader_sources::IDWT_PLANE_Y_FULL),
            f16_in_f32,
            3280u32,
        ),
        (
            "idwt_plane_y_full_r8_portable_f16",
            shader_sources::texture_shader_without_subgroups(
                &shader_sources::texture_shader_with_native_f16(
                    shader_sources::IDWT_PLANE_Y_FULL_R8,
                    820,
                ),
            ),
            f16_native,
            3280u32,
        ),
        (
            "idwt_subgroup_tex_f32_portable",
            shader_sources::texture_shader_without_subgroups(shader_sources::IDWT_SUBGROUP_TEX_F32),
            Capabilities::empty(),
            6560u32,
        ),
        (
            "idwt_subgroup_tex_f32_to_f16_portable",
            shader_sources::texture_shader_without_subgroups(shader_sources::IDWT_SUBGROUP_TEX_F32)
                .replacen(
                    "texture_storage_2d_array<rgba32float, write>",
                    "texture_storage_2d_array<rgba16float, write>",
                    1,
                ),
            Capabilities::empty(),
            6560u32,
        ),
    ] {
        assert!(
            !source
                .lines()
                .any(|line| line.split("//").next().unwrap_or("").contains("subgroup")),
            "{name} must not contain subgroup tokens"
        );
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{name} does not parse:\n{}", e.emit_to_string(&source)));
        Validator::new(ValidationFlags::all(), caps)
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} does not validate: {e:?}"));

        for entry in &module.entry_points {
            assert_eq!(entry.workgroup_size, [64, 1, 1], "{name}::{}", entry.name);
        }
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("layout");
        let workgroup: Vec<(String, u32)> = module
            .global_variables
            .iter()
            .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
            .map(|(_, variable)| {
                let var_name = variable.name.clone().unwrap_or_default();
                (var_name, layouter[variable.ty].size)
            })
            .collect();
        assert_eq!(
            workgroup,
            [("shared_block".to_owned(), expected_wg_bytes)],
            "{name}"
        );
    }
}

#[test]
fn the_wg128_texture_shaders_validate_without_subgroups() {
    let f16_in_f32 = Capabilities::SHADER_FLOAT16_IN_FLOAT32;
    let f16_native = Capabilities::SHADER_FLOAT16 | Capabilities::SHADER_FLOAT16_IN_FLOAT32;

    for (name, source, caps, expected_wg, expected_entries) in [
        (
            "idwt_tex_l1_wg128",
            shader_sources::IDWT_TEX_L1_WG128.to_owned(),
            f16_in_f32,
            &[("smem", 3200u32)][..],
            &["main_packed", "main_ll_out", "main_plane", "main_plane_y"][..],
        ),
        (
            "idwt_tex_l1_wg128_f16",
            shader_sources::texture_shader_wg128_with_native_f16(shader_sources::IDWT_TEX_L1_WG128),
            f16_native,
            &[("smem", 3200u32)][..],
            &["main_packed", "main_ll_out", "main_plane", "main_plane_y"][..],
        ),
        (
            "idwt_tex_l1_wg128_r8",
            shader_sources::IDWT_TEX_L1_WG128_R8.to_owned(),
            f16_in_f32,
            &[("smem", 3200u32)][..],
            &[
                "main_packed",
                "main_ll_out",
                "main_plane",
                "main_plane_y",
                "main",
                "main_plane_store",
                "main_plane_y_store",
            ][..],
        ),
        (
            "idwt_tex_l1_wg128_r8_f16",
            shader_sources::texture_shader_wg128_with_native_f16(
                shader_sources::IDWT_TEX_L1_WG128_R8,
            ),
            f16_native,
            &[("smem", 3200u32)][..],
            &[
                "main_packed",
                "main_ll_out",
                "main_plane",
                "main_plane_y",
                "main",
                "main_plane_store",
                "main_plane_y_store",
            ][..],
        ),
        (
            "idwt_tex_coarse_wg128",
            shader_sources::texture_shader_wg128_coarse(false),
            f16_in_f32,
            &[("smem", 3200u32)][..],
            &["main"][..],
        ),
        (
            "idwt_tex_coarse_wg128_f16",
            shader_sources::texture_shader_wg128_coarse(true),
            f16_native,
            &[("smem", 3200u32)][..],
            &["main"][..],
        ),
        (
            "idwt_plane_y_ll_wg128",
            shader_sources::IDWT_PLANE_Y_LL_WG128.to_owned(),
            f16_in_f32,
            &[("smem_in", 800u32), ("smem_out", 1280u32)][..],
            &["main_packed", "main_l1_mixed"][..],
        ),
        (
            "idwt_plane_y_ll_wg128_f16",
            shader_sources::texture_shader_wg128_with_native_f16(
                shader_sources::IDWT_PLANE_Y_LL_WG128,
            ),
            f16_native,
            &[("smem_in", 800u32), ("smem_out", 1280u32)][..],
            &["main_packed", "main_l1_mixed"][..],
        ),
        (
            "idwt_plane_y_ll_wg128_r8",
            shader_sources::IDWT_PLANE_Y_LL_WG128_R8.to_owned(),
            f16_in_f32,
            &[("smem_in", 800u32), ("smem_out", 1280u32)][..],
            &[
                "main_packed",
                "main_l1_mixed",
                "main",
                "main_l1_mixed_store",
            ][..],
        ),
        (
            "idwt_plane_y_ll_wg128_r8_f16",
            shader_sources::texture_shader_wg128_with_native_f16(
                shader_sources::IDWT_PLANE_Y_LL_WG128_R8,
            ),
            f16_native,
            &[("smem_in", 800u32), ("smem_out", 1280u32)][..],
            &[
                "main_packed",
                "main_l1_mixed",
                "main",
                "main_l1_mixed_store",
            ][..],
        ),
        (
            "idwt_plane_y_lh_wg128",
            shader_sources::IDWT_PLANE_Y_LH_WG128.to_owned(),
            f16_in_f32,
            &[("smem", 1600u32)][..],
            &["main_packed", "main_l1_mixed"][..],
        ),
        (
            "idwt_plane_y_lh_wg128_f16",
            shader_sources::texture_shader_wg128_with_native_f16(
                shader_sources::IDWT_PLANE_Y_LH_WG128,
            ),
            f16_native,
            &[("smem", 1600u32)][..],
            &["main_packed", "main_l1_mixed"][..],
        ),
        (
            "idwt_plane_y_lh_wg128_r8",
            shader_sources::IDWT_PLANE_Y_LH_WG128_R8.to_owned(),
            f16_in_f32,
            &[("smem", 1600u32)][..],
            &[
                "main_packed",
                "main_l1_mixed",
                "main",
                "main_l1_mixed_store",
            ][..],
        ),
        (
            "idwt_plane_y_lh_wg128_r8_f16",
            shader_sources::texture_shader_wg128_with_native_f16(
                shader_sources::IDWT_PLANE_Y_LH_WG128_R8,
            ),
            f16_native,
            &[("smem", 1600u32)][..],
            &[
                "main_packed",
                "main_l1_mixed",
                "main",
                "main_l1_mixed_store",
            ][..],
        ),
        (
            "idwt_plane_y_full_wg128",
            shader_sources::IDWT_PLANE_Y_FULL_WG128.to_owned(),
            f16_in_f32,
            &[("smem", 3200u32)][..],
            &["main_packed", "main_l1_mixed"][..],
        ),
        (
            "idwt_plane_y_full_wg128_f16",
            shader_sources::texture_shader_wg128_with_native_f16(
                shader_sources::IDWT_PLANE_Y_FULL_WG128,
            ),
            f16_native,
            &[("smem", 3200u32)][..],
            &["main_packed", "main_l1_mixed"][..],
        ),
        (
            "idwt_plane_y_full_wg128_r8",
            shader_sources::IDWT_PLANE_Y_FULL_WG128_R8.to_owned(),
            f16_in_f32,
            &[("smem", 3200u32)][..],
            &[
                "main_packed",
                "main_l1_mixed",
                "main",
                "main_l1_mixed_store",
            ][..],
        ),
        (
            "idwt_plane_y_full_wg128_r8_f16",
            shader_sources::texture_shader_wg128_with_native_f16(
                shader_sources::IDWT_PLANE_Y_FULL_WG128_R8,
            ),
            f16_native,
            &[("smem", 3200u32)][..],
            &[
                "main_packed",
                "main_l1_mixed",
                "main",
                "main_l1_mixed_store",
            ][..],
        ),
    ] {
        assert!(
            !source
                .lines()
                .any(|line| line.split("//").next().unwrap_or("").contains("subgroup")),
            "{name} must not contain subgroup tokens"
        );
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{name} does not parse:\n{}", e.emit_to_string(&source)));
        Validator::new(ValidationFlags::all(), caps)
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} does not validate: {e:?}"));

        let found_entries: Vec<&str> = module
            .entry_points
            .iter()
            .map(|e| e.name.as_str())
            .collect();
        assert_eq!(found_entries, expected_entries, "{name}");
        for entry in &module.entry_points {
            assert_eq!(entry.workgroup_size, [128, 1, 1], "{name}::{}", entry.name);
        }
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("layout");
        let workgroup: Vec<(String, u32)> = module
            .global_variables
            .iter()
            .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
            .map(|(_, variable)| {
                let var_name = variable.name.clone().unwrap_or_default();
                (var_name, layouter[variable.ty].size)
            })
            .collect();
        let expected_wg: Vec<(String, u32)> = expected_wg
            .iter()
            .map(|&(k, v)| (k.to_owned(), v))
            .collect();
        assert_eq!(workgroup, expected_wg, "{name}");
    }
}
