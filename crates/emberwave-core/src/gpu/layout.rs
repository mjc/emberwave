//! Buffer layouts and shader parameter blocks of the GPU pipeline.
//!
//! Everything here is plain arithmetic over a [`FrameLayout`], so it is
//! tested without a GPU. The parameter structs mirror the uniform blocks in
//! the WGSL files field for field.

use bytemuck::{Pod, Zeroable};

use crate::bitstream::consts::{BANDS_PER_LEVEL, DECOMPOSITION_LEVELS, NUM_COMPONENTS};
use crate::bitstream::{Band, ChromaSiting, ChromaSubsampling, Component, FrameLayout, YcbcrRange};
use crate::color::{
    CHROMA_CENTRE, CHROMA_SCALE, ColorParams, ForwardMatrix, INV_255, LUMA_BLACK, LUMA_SCALE,
};
use crate::encode::quant::{BandQuant, DROP_STEPS};

use super::GpuError;

/// Largest number of transmitted bands: four at level 4, three at each of the
/// other levels, for three components. Sizes the band tables of
/// `dequant.wgsl` and `quantise.wgsl`.
pub(crate) const MAX_BANDS: usize =
    NUM_COMPONENTS * (BANDS_PER_LEVEL + (DECOMPOSITION_LEVELS - 1) * (BANDS_PER_LEVEL - 1));

/// Largest workgroup grid dimension that every backend supports.
pub(crate) const MAX_GRID_DIMENSION: u32 = 65_535;

/// How the fast 16-bit inverse stores one decomposition level.
///
/// The portable 8-bit path ignores this and keeps every band as scalar
/// row-major floats in the pyramid. The coarsest level stays scalar even on
/// the fast path, and so does any level whose width or height is odd.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum QuadStorage {
    /// Row-major `f32` samples in the pyramid.
    Scalar = 0,
    /// 2×2 quads of `f16` samples, two `u32` words per quad.
    Fp16 = 1,
    /// 2×2 quads of `f32` samples, four floats per quad.
    F32 = 2,
}

/// Where everything lives in the GPU buffers, in elements (floats or words).
#[derive(Debug, Clone)]
pub(crate) struct BufferLayout {
    /// Float offset of band `[component][level][band]` in the pyramid.
    band_offsets: [[[u32; BANDS_PER_LEVEL]; DECOMPOSITION_LEVELS]; NUM_COMPONENTS],
    /// Size of the pyramid in floats.
    pub pyramid_floats: u64,
    /// Element offset of intermediate `f16` LL band `[component][level]`.
    ll_f16_offsets: [[u32; DECOMPOSITION_LEVELS]; NUM_COMPONENTS],
    /// Size of the intermediate `f16` LL buffer in `f16` elements (even, for
    /// 4-byte copy alignment).
    pub ll_f16_elements: u64,
    /// [`QuadStorage`] of `[component][level]` on the fast 16-bit path.
    quad_storage: [[u8; DECOMPOSITION_LEVELS]; NUM_COMPONENTS],
    /// Word offset of an fp16 quad band `[component][level][band]`.
    quad_fp16_offsets: [[[u32; BANDS_PER_LEVEL]; DECOMPOSITION_LEVELS]; NUM_COMPONENTS],
    /// Float offset of an f32 quad band `[component][level][band]`.
    quad_f32_offsets: [[[u32; BANDS_PER_LEVEL]; DECOMPOSITION_LEVELS]; NUM_COMPONENTS],
    /// Size of the fp16 quad buffer in `u32` words.
    pub quad_fp16_words: u64,
    /// Size of the f32 quad buffer in floats.
    pub quad_f32_floats: u64,
    /// Word offset of each packed 8-bit plane.
    pub packed_offsets: [u32; NUM_COMPONENTS],
    /// Words per row of each packed plane.
    pub packed_strides: [u32; NUM_COMPONENTS],
    /// Size of the packed planes in words.
    pub packed_words: u64,
}

/// Marks a band that does not exist in `band_offsets`.
const ABSENT: u32 = u32::MAX;

/// Words per row of a decoder's packed planes are a multiple of this: rows
/// of a multiple of 256 bytes, which a copy from a buffer into a texture
/// takes, so that a plane goes into a texture with a copy (decision D41).
pub(crate) const DECODER_ROW_WORDS: u32 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT / 4;

/// A decoder's packed planes start at a multiple of this many words: 512
/// bytes, `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`, where Direct3D 12 copies
/// into a texture from. From other offsets wgpu copies through a buffer it
/// allocates on the spot, and panics when that fails (decision D41).
pub(crate) const DECODER_PLANE_WORDS: u32 = 512 / 4;

impl BufferLayout {
    /// The layout of an encoder: rows of the packed planes padded to whole
    /// words only, and the planes one after the other.
    pub(crate) fn new(layout: &FrameLayout) -> Result<Self, GpuError> {
        Self::with_alignment(layout, 1, 1)
    }

    /// The layout of a decoder: rows of the packed planes padded to a
    /// multiple of [`DECODER_ROW_WORDS`], planes at multiples of
    /// [`DECODER_PLANE_WORDS`].
    pub(crate) fn for_decoder(layout: &FrameLayout) -> Result<Self, GpuError> {
        Self::with_alignment(layout, DECODER_ROW_WORDS, DECODER_PLANE_WORDS)
    }

    /// The layout with packed rows of a multiple of `row_words` words, and
    /// planes that start at multiples of `plane_words`.
    fn with_alignment(
        layout: &FrameLayout,
        row_words: u32,
        plane_words: u32,
    ) -> Result<Self, GpuError> {
        let mut band_offsets = [[[ABSENT; BANDS_PER_LEVEL]; DECOMPOSITION_LEVELS]; NUM_COMPONENTS];
        let mut pyramid_floats = 0u64;
        let mut ll_f16_offsets = [[ABSENT; DECOMPOSITION_LEVELS]; NUM_COMPONENTS];
        let mut ll_f16_elements = 0u64;
        let mut quad_storage = [[QuadStorage::Scalar as u8; DECOMPOSITION_LEVELS]; NUM_COMPONENTS];
        let mut quad_fp16_offsets =
            [[[ABSENT; BANDS_PER_LEVEL]; DECOMPOSITION_LEVELS]; NUM_COMPONENTS];
        let mut quad_f32_offsets =
            [[[ABSENT; BANDS_PER_LEVEL]; DECOMPOSITION_LEVELS]; NUM_COMPONENTS];
        let mut quad_fp16_words = 0u64;
        let mut quad_f32_floats = 0u64;

        for component in Component::ALL {
            // 4:2:0 chroma has no finest level.
            let finest = layout.finest_level(component);
            for (level, offsets) in band_offsets[component.index()]
                .iter_mut()
                .enumerate()
                .skip(finest)
            {
                let (width, height) = layout.level_size(level);
                for band in Band::ALL {
                    offsets[band.index()] = to_offset(pyramid_floats)?;
                    pyramid_floats += u64::from(width) * u64::from(height);
                }
                if level + 1 < DECOMPOSITION_LEVELS {
                    ll_f16_offsets[component.index()][level] = to_offset(ll_f16_elements)?;
                    ll_f16_elements += (u64::from(width) * u64::from(height)).next_multiple_of(2);
                }
                let storage = quad_storage_of(layout, component, level);
                quad_storage[component.index()][level] = storage as u8;
                match storage {
                    QuadStorage::Scalar => {}
                    QuadStorage::Fp16 => {
                        let words = u64::from(width / 2) * u64::from(height / 2) * 2;
                        for band in Band::ALL {
                            quad_fp16_offsets[component.index()][level][band.index()] =
                                to_offset(quad_fp16_words)?;
                            quad_fp16_words += words;
                        }
                    }
                    QuadStorage::F32 => {
                        let floats = u64::from(width) * u64::from(height);
                        for band in Band::ALL {
                            quad_f32_offsets[component.index()][level][band.index()] =
                                to_offset(quad_f32_floats)?;
                            quad_f32_floats += floats;
                        }
                    }
                }
            }
        }

        let mut packed_offsets = [0; NUM_COMPONENTS];
        let mut packed_strides = [0; NUM_COMPONENTS];
        let mut packed_words = 0u64;
        for component in Component::ALL {
            let (width, height) = layout.plane_size(component);
            let stride = width.div_ceil(4).next_multiple_of(row_words);
            packed_words = packed_words.next_multiple_of(u64::from(plane_words));
            packed_offsets[component.index()] = to_offset(packed_words)?;
            packed_strides[component.index()] = stride;
            packed_words += u64::from(stride) * u64::from(height);
        }

        Ok(Self {
            band_offsets,
            pyramid_floats,
            ll_f16_offsets,
            ll_f16_elements,
            quad_storage,
            quad_fp16_offsets,
            quad_f32_offsets,
            quad_fp16_words,
            quad_f32_floats,
            packed_offsets,
            packed_strides,
            packed_words,
        })
    }

    /// Float offset of a band in the pyramid, if the component has that level.
    pub(crate) fn band_offset(
        &self,
        component: Component,
        level: usize,
        band: Band,
    ) -> Option<u32> {
        let offset = *self
            .band_offsets
            .get(component.index())?
            .get(level)?
            .get(band.index())?;
        (offset != ABSENT).then_some(offset)
    }

    /// Element offset of an intermediate `f16` LL band, if the component has that level
    /// and it is finer than the coarsest level.
    pub(crate) fn ll_f16_offset(&self, component: Component, level: usize) -> Option<u32> {
        let offset = *self.ll_f16_offsets.get(component.index())?.get(level)?;
        (offset != ABSENT).then_some(offset)
    }

    /// How the fast 16-bit path stores `level` of `component`.
    pub(crate) fn quad_storage(&self, component: Component, level: usize) -> QuadStorage {
        match self
            .quad_storage
            .get(component.index())
            .and_then(|levels| levels.get(level))
            .copied()
        {
            Some(1) => QuadStorage::Fp16,
            Some(2) => QuadStorage::F32,
            _ => QuadStorage::Scalar,
        }
    }

    /// Offset of a packed quad band: words in the fp16 buffer, or floats in
    /// the f32 quad buffer. `None` when the level stays scalar.
    pub(crate) fn quad_offset(
        &self,
        component: Component,
        level: usize,
        band: Band,
    ) -> Option<u32> {
        let table = match self.quad_storage(component, level) {
            QuadStorage::Fp16 => &self.quad_fp16_offsets,
            QuadStorage::F32 => &self.quad_f32_offsets,
            QuadStorage::Scalar => return None,
        };
        let offset = *table
            .get(component.index())?
            .get(level)?
            .get(band.index())?;
        (offset != ABSENT).then_some(offset)
    }
}

/// Fast-path storage of one level.
///
/// The two finest even levels of a component are fp16 quads. Coarser even
/// levels below the coarsest are f32 quads. The coarsest level, and any level
/// with an odd side, stay scalar in the pyramid.
fn quad_storage_of(layout: &FrameLayout, component: Component, level: usize) -> QuadStorage {
    if level + 1 >= DECOMPOSITION_LEVELS || level < layout.finest_level(component) {
        return QuadStorage::Scalar;
    }
    let (width, height) = layout.level_size(level);
    if width % 2 != 0 || height % 2 != 0 {
        return QuadStorage::Scalar;
    }
    if level <= layout.finest_level(component) + 1 {
        QuadStorage::Fp16
    } else {
        QuadStorage::F32
    }
}

/// Buffer offsets must fit the `u32` the shaders index with.
fn to_offset(value: u64) -> Result<u32, GpuError> {
    u32::try_from(value).map_err(|_| GpuError::TooLarge)
}

/// A workgroup grid for `count` workgroups that stays within the per-dimension
/// limit: `(x, y)` with `x * y >= count`. Shaders rebuild the linear index as
/// `y * x_dimension + x`.
pub(crate) fn grid_for(count: u64) -> (u32, u32) {
    let max = u64::from(MAX_GRID_DIMENSION);
    let x = count.clamp(1, max);
    let y = count.div_ceil(x).max(1);
    (x as u32, y as u32)
}

/// One transmitted band in the dequantisation band table.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct BandInfo {
    pub first_block: u32,
    pub blocks_x: u32,
    pub width: u32,
    pub height: u32,
    pub dst_offset: u32,
    /// The band's decomposition level and component index, for the
    /// concealment of frames drawn in part (decision D66).
    pub level: u32,
    pub component: u32,
    pub pad: u32,
}

/// Uniform block of `dequant.wgsl`, which `conceal.wgsl` reads as well.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct DequantParams {
    pub band_count: u32,
    pub block_count: u32,
    pub grid_width: u32,
    /// 1 for a frame drawn in part that the decoder conceals: the one word
    /// that changes from frame to frame, at [`DequantParams::CONCEAL_OFFSET`].
    pub conceal: u32,
    pub bands: [BandInfo; MAX_BANDS],
}

impl DequantParams {
    pub(crate) fn new(layout: &FrameLayout, buffers: &BufferLayout) -> Self {
        let mut params = Self::zeroed();
        let mut count = 0;
        for (component, level, band, info) in layout.bands() {
            params.bands[count] = BandInfo {
                first_block: info.first_block,
                blocks_x: info.blocks_x,
                width: info.width,
                height: info.height,
                dst_offset: buffers
                    .band_offset(component, level, band)
                    .expect("a transmitted band has pyramid space"),
                level: level as u32,
                component: component.index() as u32,
                pad: 0,
            };
            count += 1;
        }
        params.band_count = count as u32;
        params.block_count = layout.block_count();
        params.grid_width = grid_for(u64::from(layout.block_count())).0;
        params
    }

    /// Where `conceal` is in the uniform block, in bytes.
    pub(crate) const CONCEAL_OFFSET: u64 = 12;

    /// Workgroup grid of the dispatch: one workgroup per block.
    pub(crate) fn grid(&self) -> (u32, u32) {
        grid_for(u64::from(self.block_count))
    }
}

/// One transmitted band in the fast-path dequantisation table.
///
/// `format` is a [`QuadStorage`] value. `dst_offset` is a pyramid float
/// offset, an fp16 quad word offset, or an f32 quad float offset. Clearing a
/// block that disappeared also zeroes `pyramid_offset`, so a later 8-bit
/// decode still sees scalar zeros in the pyramid.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct QuadBandInfo {
    pub first_block: u32,
    pub blocks_x: u32,
    pub width: u32,
    pub height: u32,
    pub dst_offset: u32,
    pub level: u32,
    pub component: u32,
    pub format: u32,
    pub pyramid_offset: u32,
    pub pad: [u32; 3],
}

/// Uniform block of `dequant_quads.wgsl`. Not the portable dequant block.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct QuadDequantParams {
    pub band_count: u32,
    pub block_count: u32,
    pub grid_width: u32,
    pub conceal: u32,
    pub bands: [QuadBandInfo; MAX_BANDS],
}

impl QuadDequantParams {
    /// Band table for the fast 16-bit dequantisation.
    pub(crate) fn new(layout: &FrameLayout, buffers: &BufferLayout) -> Self {
        let mut params = Self::zeroed();
        let mut count = 0;
        for (component, level, band, info) in layout.bands() {
            let storage = buffers.quad_storage(component, level);
            let pyramid_offset = buffers
                .band_offset(component, level, band)
                .expect("a transmitted band has pyramid space");
            let dst_offset = match storage {
                QuadStorage::Scalar => pyramid_offset,
                QuadStorage::Fp16 | QuadStorage::F32 => buffers
                    .quad_offset(component, level, band)
                    .expect("a packed band has quad space"),
            };
            params.bands[count] = QuadBandInfo {
                first_block: info.first_block,
                blocks_x: info.blocks_x,
                width: info.width,
                height: info.height,
                dst_offset,
                level: level as u32,
                component: component.index() as u32,
                format: u32::from(storage as u8),
                pyramid_offset,
                pad: [0; 3],
            };
            count += 1;
        }
        params.band_count = count as u32;
        params.block_count = layout.block_count();
        params.grid_width = grid_for(u64::from(layout.block_count())).0;
        params
    }

    /// `new`, then the atlas origin of each transmitted band in `pad`.
    ///
    /// `pad[0]` and `pad[1]` are quad coordinates. `pad[2]` is the band index.
    /// Offset 0 is a real origin.
    pub(crate) fn with_atlas(
        layout: &FrameLayout,
        buffers: &BufferLayout,
        atlas: &BandAtlas,
    ) -> Self {
        let mut params = Self::new(layout, buffers);
        for (index, (component, level, band, _)) in layout.bands().enumerate() {
            let Some((x, y)) = atlas.origin[component.index()][level][band.index()] else {
                continue;
            };
            params.bands[index].pad = [x, y, u32::try_from(band.index()).unwrap_or(0)];
            // The texture inverse reads every level from the coded atlases; only
            // the coarsest level keeps scalar `pyramid` writes for concealment.
            if level + 1 < DECOMPOSITION_LEVELS {
                params.bands[index].format = 1;
            }
        }
        params
    }
}

/// Levels below this use `rgba16float` storage in the texture inverse; coarser
/// levels stay in `rgba32float` so multi-level lifting stays within 10-bit
/// precision bounds (matching PyroWave's `WaveletFP16Levels`).
pub(crate) const TEXTURE_FP16_LEVELS: usize = 2;

/// Levels below this keep their transmitted bands in the `rgba16float` atlas.
/// Two levels more than [`TEXTURE_FP16_LEVELS`]: level 2 and level 3 detail
/// bands are zero-mean coefficients small enough for `f16`, while level 4
/// (`LL` and coarse details) and level 4/3 lowpasses stay `f32`.
pub(crate) const CODED_FP16_LEVELS: usize = TEXTURE_FP16_LEVELS + 2;

pub(crate) type AtlasOrigins =
    [[[Option<(u32, u32)>; BANDS_PER_LEVEL]; DECOMPOSITION_LEVELS]; NUM_COMPONENTS];

/// Where the texture inverse stores transmitted bands, and the lowpass images
/// the levels pass to each other.
///
/// Fine levels (`< TEXTURE_FP16_LEVELS`) pack into `rgba16float` (`f16_*`);
/// coarser levels pack into `rgba32float` (`f32_*`). `None` when a non-coarsest
/// transmitted band is odd or an atlas does not fit `max_dimension`.
#[derive(Debug, Clone)]
pub(crate) struct BandAtlas {
    pub f16_width: u32,
    pub f16_height: u32,
    pub f32_width: u32,
    pub f32_height: u32,
    pub lowpass_f16_width: u32,
    pub lowpass_f16_height: u32,
    pub lowpass_f16_l2_width: u32,
    pub lowpass_f16_l2_height: u32,
    pub lowpass_f32_width: u32,
    pub lowpass_f32_height: u32,
    pub origin: AtlasOrigins,
}

fn pack_atlas_shelf(
    layout: &FrameLayout,
    max_dimension: u32,
    width_align: u32,
    select_level: impl Fn(usize) -> bool,
    origin: &mut AtlasOrigins,
) -> Option<(u32, u32)> {
    let mut x = 0u32;
    let mut y = 0u32;
    let mut row_h = 0u32;
    let mut used_w = 0u32;
    for (component, level, band, info) in layout.bands() {
        if !select_level(level) {
            continue;
        }
        if info.width < 2
            || info.height < 2
            || (level + 1 < DECOMPOSITION_LEVELS && (info.width % 2 != 0 || info.height % 2 != 0))
        {
            return None;
        }
        let qw = info.width.div_ceil(2);
        let qh = info.height.div_ceil(2);
        if qw > max_dimension || qh > max_dimension || qw > 0xFFFF || qh > 0xFFFF {
            return None;
        }
        if x > 0 && x + qw > max_dimension {
            x = 0;
            y = y.checked_add(row_h)?;
            row_h = 0;
        }
        if y.checked_add(qh)? > max_dimension || x > 0xFFFF || y > 0xFFFF {
            return None;
        }
        origin[component.index()][level][band.index()] = Some((x, y));
        x += qw;
        used_w = used_w.max(x);
        row_h = row_h.max(qh);
    }
    let height = y.checked_add(row_h)?;
    let width = used_w.next_multiple_of(width_align);
    if height == 0 || width == 0 || width > max_dimension || height > max_dimension {
        return None;
    }
    Some((width, height))
}

pub(crate) fn band_atlas(layout: &FrameLayout, max_dimension: u32) -> Option<BandAtlas> {
    if max_dimension < 32 {
        return None;
    }
    let (band0_w, band0_h) = layout.level_size(0);
    if band0_w < 2 || band0_h < 2 || band0_w % 2 != 0 || band0_h % 2 != 0 {
        return None;
    }
    let lowpass_f16_width = band0_w / 2;
    let lowpass_f16_height = band0_h / 2;
    if lowpass_f16_width > max_dimension || lowpass_f16_height > max_dimension {
        return None;
    }

    let (band1_w, band1_h) = layout.level_size(1);
    if band1_w < 2 || band1_h < 2 || band1_w % 2 != 0 || band1_h % 2 != 0 {
        return None;
    }
    let lowpass_f16_l2_width = band1_w / 2;
    let lowpass_f16_l2_height = band1_h / 2;
    if lowpass_f16_l2_width > max_dimension || lowpass_f16_l2_height > max_dimension {
        return None;
    }

    let (band2_w, band2_h) = layout.level_size(2);
    if band2_w < 2 || band2_h < 2 || band2_w % 2 != 0 || band2_h % 2 != 0 {
        return None;
    }
    let lowpass_f32_width = band2_w / 2;
    let lowpass_f32_height = band2_h / 2;
    if lowpass_f32_width > max_dimension || lowpass_f32_height > max_dimension {
        return None;
    }

    let mut origin = [[[None; BANDS_PER_LEVEL]; DECOMPOSITION_LEVELS]; NUM_COMPONENTS];
    let (f16_width, f16_height) = pack_atlas_shelf(
        layout,
        max_dimension,
        32,
        |level| level < CODED_FP16_LEVELS,
        &mut origin,
    )?;
    let (f32_width, f32_height) = pack_atlas_shelf(
        layout,
        max_dimension,
        16,
        |level| level >= CODED_FP16_LEVELS,
        &mut origin,
    )?;
    Some(BandAtlas {
        f16_width,
        f16_height,
        f32_width,
        f32_height,
        lowpass_f16_width,
        lowpass_f16_height,
        lowpass_f16_l2_width,
        lowpass_f16_l2_height,
        lowpass_f32_width,
        lowpass_f32_height,
        origin,
    })
}

/// Per-level origins for `idwt_subgroup_tex.wgsl`. One `u32` per band is
/// `x | (y << 16)`. `ll_from_image` is 0 only at the coarsest level.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct TexLevelParams {
    pub origin: [u32; 12],
    pub ll_from_image: u32,
    pub ll_end: u32,
    pub pad: [u32; 2],
}

impl TexLevelParams {
    pub(crate) fn new(layout: &FrameLayout, atlas: &BandAtlas, level: usize) -> Self {
        let mut params = Self::zeroed();
        params.ll_from_image = u32::from(level + 1 != DECOMPOSITION_LEVELS);
        let (tiles_x, tiles_y) = super::cull::tile_grid(layout, level);
        let mut active_comps = 0u32;
        for component in Component::ALL {
            if level >= layout.finest_level(component) {
                active_comps += 1;
            }
        }
        params.ll_end = active_comps * tiles_x * tiles_y;
        for component in Component::ALL {
            if level < layout.finest_level(component) {
                continue;
            }
            for band in Band::ALL {
                let Some((x, y)) = atlas.origin[component.index()][level][band.index()] else {
                    continue;
                };
                params.origin[component.index() * 4 + band.index()] = x | (y << 16);
            }
        }
        params
    }
}

/// Uniform block of `conceal.wgsl` (decision D66).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct ConcealParams {
    /// Per component, Y, Cb and Cr (the fourth unused): where the coarsest
    /// level's four bands start, LL, HL, LH and HH one after the other, in
    /// the pyramid and in the copy of the last decode's, in floats.
    pub pyramid_offset: [u32; 4],
    pub last_offset: [u32; 4],
    /// The size of a band of the coarsest level, the same in every
    /// component.
    pub coarse_width: u32,
    pub coarse_height: u32,
    /// [`CONCEALMENT_THRESHOLD`](crate::cpu::CONCEALMENT_THRESHOLD).
    pub threshold: f32,
    pub pad: u32,
}

impl ConcealParams {
    pub(crate) fn new(layout: &FrameLayout, buffers: &BufferLayout) -> Self {
        let coarsest = DECOMPOSITION_LEVELS - 1;
        let (width, height) = layout.level_size(coarsest);
        let floats = width * height;
        let mut params = Self::zeroed();
        for component in Component::ALL {
            let i = component.index();
            params.pyramid_offset[i] = buffers
                .band_offset(component, coarsest, Band::Ll)
                .expect("every component has the coarsest level");
            params.last_offset[i] = i as u32 * BANDS_PER_LEVEL as u32 * floats;
            // The copy takes the four bands as one run.
            for (n, band) in Band::ALL.into_iter().enumerate() {
                debug_assert_eq!(
                    buffers.band_offset(component, coarsest, band),
                    Some(params.pyramid_offset[i] + n as u32 * floats)
                );
                debug_assert_eq!(
                    layout
                        .band(component, coarsest, band)
                        .map(|b| (b.width, b.height)),
                    Some((width, height))
                );
            }
        }
        params.coarse_width = width;
        params.coarse_height = height;
        params.threshold = crate::cpu::CONCEALMENT_THRESHOLD;
        params
    }

    /// Floats of a component's coarsest level: its four bands.
    pub(crate) fn coarse_floats(&self) -> u32 {
        BANDS_PER_LEVEL as u32 * self.coarse_width * self.coarse_height
    }
}

/// One transmitted band in the quantisation table of the encoder.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct QuantBand {
    pub first_block: u32,
    pub blocks_x: u32,
    pub width: u32,
    pub height: u32,
    /// Float offset of the band in the pyramid.
    pub offset: u32,
    /// [`BandQuant::exponent`].
    pub exponent: u32,
    /// [`BandQuant::weight`].
    pub weight: f32,
    /// [`BandQuant::max_drop`].
    pub max_drop: u32,
}

/// Uniform block of `equant.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct QuantParams {
    pub band_count: u32,
    pub block_count: u32,
    pub grid_width: u32,
    /// The blocks every frame carries, even empty: those below this index
    /// (`encode::pristine_blocks`).
    pub pristine_blocks: u32,
    pub bands: [QuantBand; MAX_BANDS],
}

impl QuantParams {
    /// The band table, with the CPU encoder's quantisation of every band.
    pub(crate) fn new(layout: &FrameLayout, buffers: &BufferLayout) -> Self {
        let mut params = Self::zeroed();
        let mut count = 0;
        for (component, level, band, info) in layout.bands() {
            let quant = BandQuant::new(layout.chroma(), component, level, band);
            params.bands[count] = QuantBand {
                first_block: info.first_block,
                blocks_x: info.blocks_x,
                width: info.width,
                height: info.height,
                offset: buffers
                    .band_offset(component, level, band)
                    .expect("a transmitted band has pyramid space"),
                // 7 to 12, positive.
                exponent: quant.exponent as u32,
                weight: quant.weight,
                max_drop: u32::from(quant.max_drop()),
            };
            count += 1;
        }
        params.band_count = count as u32;
        params.block_count = layout.block_count();
        params.grid_width = grid_for(u64::from(layout.block_count())).0;
        params.pristine_blocks = crate::encode::pristine_blocks(layout);
        params
    }

    /// Workgroup grid of the dispatch: one workgroup per block.
    pub(crate) fn grid(&self) -> (u32, u32) {
        grid_for(u64::from(self.block_count))
    }
}

/// What `equant.wgsl` writes for every block: the CPU encoder's
/// [`BlockCost`](crate::encode::rate::BlockCost) in 32-bit words.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct CostRecord {
    pub words: [u32; DROP_STEPS],
    pub distortion: [f32; DROP_STEPS],
    pub max_drop: u32,
}

#[cfg(test)]
impl CostRecord {
    /// The record as the CPU encoder's rate control takes it, or `None` if a
    /// number does not fit its type, which no shader writes.
    pub(crate) fn to_cost(self) -> Option<crate::encode::rate::BlockCost> {
        let mut words = [0u16; DROP_STEPS];
        for (word, &value) in words.iter_mut().zip(&self.words) {
            *word = u16::try_from(value).ok()?;
        }
        Some(crate::encode::rate::BlockCost {
            words,
            distortion: self.distortion,
            max_drop: u8::try_from(self.max_drop).ok()?,
        })
    }

    /// The CPU encoder's record in 32-bit words.
    pub(crate) fn from_cost(cost: &crate::encode::rate::BlockCost) -> Self {
        Self {
            words: cost.words.map(u32::from),
            distortion: cost.distortion,
            max_drop: u32::from(cost.max_drop),
        }
    }
}

/// Blocks per workgroup of the dispatches of `rate.wgsl` over the blocks.
pub(crate) const RATE_GROUP_SIZE: u64 = 64;

/// The most words a block takes: a header and 16 8x8 blocks of 3 bytes of
/// tables, 8 subblocks of at most 18 bit-planes (15 base planes and 3 more)
/// and 64 sign bits. `pack.wgsl` assembles blocks of up to this size.
pub(crate) const MAX_BLOCK_WORDS: u64 = (8 + 16 * (3 + 8 * 18 + 8)) / 4;

/// Values a workgroup of `scan.wgsl` sums, and the most chunks of that many
/// it sums: 2^20 values at most.
pub(crate) const SCAN_CHUNK: u64 = 1024;

/// Uniform block of `rate.wgsl` and `pack.wgsl`, written for every frame.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct FrameParams {
    pub block_count: u32,
    /// Workgroups in x of the dispatches over the blocks, 64 blocks each.
    pub grid_width: u32,
    /// Words the blocks may take: the budget less the start of frame header.
    pub budget_words: u32,
    pub sequence: u32,
    /// Words the payload buffer holds.
    pub capacity_words: u32,
    pub pad: [u32; 3],
}

/// Workgroup grid of the dispatches of `rate.wgsl` over the blocks.
pub(crate) fn rate_grid(layout: &FrameLayout) -> (u32, u32) {
    grid_for(u64::from(layout.block_count()).div_ceil(RATE_GROUP_SIZE))
}

/// Number of keys of the rate control, the size of its histogram.
pub(crate) const RATE_KEYS: u64 = 512;

/// What the CPU reads of `rate.wgsl`'s state, which follows the histogram.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub(crate) struct RateSummary {
    /// Words of all blocks with nothing dropped.
    pub total: u32,
    /// Words of all blocks with all dropped that they may drop.
    pub minimum: u32,
    /// Blocks that are sent.
    pub sent: u32,
    pub cutoff_key: u32,
    pub remaining: u32,
    /// 1 if the frame fits its budget.
    pub fits: u32,
}

/// Bytes of `rate.wgsl`'s state: the histogram and the summary.
pub(crate) const RATE_STATE_BYTES: u64 = RATE_KEYS * 4 + std::mem::size_of::<RateSummary>() as u64;

/// Uniform block of `scan.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct ScanParams {
    pub count: u32,
    pub chunk_count: u32,
    pub grid_width: u32,
    pub pad: u32,
}

impl ScanParams {
    /// The parameters of a scan of `count` values, or an error if they are
    /// more than two passes of the scan can sum.
    pub(crate) fn new(count: u32) -> Result<Self, GpuError> {
        let chunk_count = u64::from(count).div_ceil(SCAN_CHUNK);
        if chunk_count > SCAN_CHUNK {
            return Err(GpuError::TooLarge);
        }
        Ok(Self {
            count,
            chunk_count: chunk_count as u32,
            grid_width: grid_for(chunk_count).0,
            pad: 0,
        })
    }

    /// Workgroup grid of the dispatches over the chunks.
    pub(crate) fn grid(&self) -> (u32, u32) {
        grid_for(u64::from(self.chunk_count))
    }
}

/// Uniform block of `gather.wgsl`: where each component's plane goes in the
/// planes buffer, and which channel of its texture holds it.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct GatherParams {
    /// Per component, Y, Cb and Cr (the fourth is unused): the plane's width
    /// and height in samples.
    pub width: [u32; 4],
    pub height: [u32; 4],
    /// Where the plane's rows start in the planes buffer, and words per row.
    pub offset: [u32; 4],
    pub stride: [u32; 4],
    /// The channel of the component in its texture: 0 red, 1 green.
    pub channel: [u32; 4],
}

impl GatherParams {
    /// The parameters for pictures of `layout`, with Cr in the green channel
    /// of its texture if `cr_in_green`.
    pub(crate) fn new(layout: &FrameLayout, buffers: &BufferLayout, cr_in_green: bool) -> Self {
        let mut params = Self::zeroed();
        for component in Component::ALL {
            let i = component.index();
            (params.width[i], params.height[i]) = layout.plane_size(component);
            params.offset[i] = buffers.packed_offsets[i];
            params.stride[i] = buffers.packed_strides[i];
        }
        params.channel[Component::Cr.index()] = u32::from(cr_in_green);
        params
    }

    /// Workgroups of the dispatch: the words of the longest row in x and the
    /// pairs of rows of the tallest plane in y, 16 of each to a workgroup,
    /// and the components in z.
    pub(crate) fn grid(&self) -> (u32, u32, u32) {
        let words = self.stride.iter().copied().max().unwrap_or(0);
        let rows = self.height.iter().copied().max().unwrap_or(0);
        (words.div_ceil(16), rows.div_ceil(2).div_ceil(16), 3)
    }
}

/// Uniform block of `gather_rgb.wgsl` (decision D65).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct RgbGatherParams {
    /// Per component, Y, Cb and Cr (the fourth is unused), as in
    /// [`GatherParams`].
    pub width: [u32; 4],
    pub height: [u32; 4],
    pub offset: [u32; 4],
    pub stride: [u32; 4],
    /// [`ForwardMatrix`]'s rows for Y, Cb and Cr: the factors of R', G' and
    /// B', and the offset.
    pub rows: [[i32; 4]; 3],
    /// 1 where 4:2:0's chroma is sited on the left.
    pub left: u32,
    pub pad: [u32; 3],
}

impl RgbGatherParams {
    /// The parameters for pictures of `layout` converted as `color` says.
    pub(crate) fn new(layout: &FrameLayout, buffers: &BufferLayout, color: &ColorParams) -> Self {
        let planes = GatherParams::new(layout, buffers, false);
        let forward = ForwardMatrix::new(color.matrix, color.range);
        // Each workgroup of 4:2:0 writes the two luma words over a chroma
        // word: the luma rows' words must not outnumber twice the chroma's.
        debug_assert!(
            layout.chroma() == ChromaSubsampling::Yuv444
                || planes.stride[0] <= 2 * planes.stride[1]
        );
        Self {
            width: planes.width,
            height: planes.height,
            offset: planes.offset,
            stride: planes.stride,
            rows: std::array::from_fn(|i| {
                let [r, g, b] = forward.rows[i];
                [r, g, b, forward.offsets[i]]
            }),
            left: u32::from(color.chroma_siting == ChromaSiting::Left),
            pad: [0; 3],
        }
    }

    /// Workgroups of the dispatch, 16 by 16 invocations each: for 4:4:4 one
    /// invocation per word of a row of the planes, for 4:2:0 per word of a
    /// row of the chroma planes.
    pub(crate) fn grid(&self, chroma: ChromaSubsampling) -> (u32, u32, u32) {
        let component = match chroma {
            ChromaSubsampling::Yuv444 => Component::Y,
            ChromaSubsampling::Yuv420 => Component::Cb,
        }
        .index();
        (
            self.stride[component].div_ceil(16),
            self.height[component].div_ceil(16),
            1,
        )
    }
}

/// Per component part of a transform level's uniform block.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct CompParams {
    /// Float offsets of the LL, HL, LH and HH bands in the pyramid.
    pub band_offset: [u32; 4],
    /// Where the level's image is: at the component's finest level the packed
    /// 8-bit plane, in words, otherwise the LL band of the next finer level,
    /// in floats.
    pub image_offset: u32,
    /// Row length of the image, in the same unit.
    pub image_stride: u32,
    /// Size of the plane at the finest level, the size of the image otherwise.
    pub plane_width: u32,
    pub plane_height: u32,
    /// 1 at the component's finest level, whose image is the packed plane.
    pub is_plane: u32,
    pub pad: [u32; 3],
}

/// Uniform block of `idwt.wgsl` and `fdwt.wgsl` for one decomposition level.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct LevelParams {
    pub band_width: u32,
    pub band_height: u32,
    /// Size of the level's image, twice that of its bands.
    pub image_width: u32,
    pub image_height: u32,
    pub comps: [CompParams; NUM_COMPONENTS],
}

/// One level of the wavelet transform: parameters and dispatch size.
///
/// A level works between its four bands and its image, twice their size: the
/// inverse transform (`idwt.wgsl`) combines the bands into the image and the
/// forward transform (`fdwt.wgsl`) splits the image into the bands, so both
/// take the same parameters.
#[derive(Debug, Clone)]
pub(crate) struct TransformLevel {
    pub params: LevelParams,
    /// Number of components that have this level: the z size of the dispatch.
    pub components: u32,
}

impl TransformLevel {
    /// Parameters for the transform between the bands of `level` and its image.
    ///
    /// The fast inverse packs only the lowpass a plane reads. Coarser images
    /// stay in the f32 pyramid.
    pub(crate) fn new(layout: &FrameLayout, buffers: &BufferLayout, level: usize) -> Self {
        Self::build(layout, buffers, level, false)
    }

    /// Parameters for the fast 16-bit inverse, which reads and writes 2×2 quads.
    ///
    /// `pad[0]` is the input [`QuadStorage`]. `is_plane` is 1 for a final
    /// r16 plane, 2 for an fp16 quad image, 3 for an f32 quad image, and 0
    /// for a scalar pyramid image. `pad[1]` is the quad-buffer offset of a
    /// quad image. These buffers are not the ones the portable inverse binds.
    pub(crate) fn for_quads(layout: &FrameLayout, buffers: &BufferLayout, level: usize) -> Self {
        let (band_width, band_height) = layout.level_size(level);
        let mut params = LevelParams {
            band_width,
            band_height,
            image_width: 2 * band_width,
            image_height: 2 * band_height,
            ..LevelParams::zeroed()
        };
        let mut components = 0;
        for component in Component::ALL {
            if level < layout.finest_level(component) {
                continue;
            }
            let storage = buffers.quad_storage(component, level);
            let comp = &mut params.comps[component.index()];
            comp.band_offset = Band::ALL.map(|band| match storage {
                QuadStorage::Scalar => buffers
                    .band_offset(component, level, band)
                    .expect("the level exists for this component"),
                QuadStorage::Fp16 | QuadStorage::F32 => buffers
                    .quad_offset(component, level, band)
                    .expect("a packed level has quad space"),
            });
            comp.pad[0] = u32::from(storage as u8);
            comp.pad[2] = u32::try_from(component.index()).unwrap_or(0);
            if level == layout.finest_level(component) {
                let (width, height) = layout.plane_size(component);
                comp.image_offset = buffers.packed_offsets[component.index()];
                comp.image_stride = buffers.packed_strides[component.index()];
                comp.plane_width = width;
                comp.plane_height = height;
                comp.is_plane = 1;
            } else {
                comp.plane_width = 2 * band_width;
                comp.plane_height = 2 * band_height;
                match buffers.quad_storage(component, level - 1) {
                    QuadStorage::Scalar => {
                        comp.image_offset = buffers
                            .band_offset(component, level - 1, Band::Ll)
                            .expect("the next finer level exists");
                        comp.image_stride = 2 * band_width;
                        comp.is_plane = 0;
                    }
                    QuadStorage::Fp16 => {
                        comp.is_plane = 2;
                        comp.pad[1] = buffers
                            .quad_offset(component, level - 1, Band::Ll)
                            .expect("the next finer level is packed");
                    }
                    QuadStorage::F32 => {
                        comp.is_plane = 3;
                        comp.pad[1] = buffers
                            .quad_offset(component, level - 1, Band::Ll)
                            .expect("the next finer level is packed");
                    }
                }
            }
            components += 1;
        }
        Self { params, components }
    }

    /// Parameters for `idwt_f16.wgsl`, which stores every intermediate image
    /// as one f16 sample in `ll_f16`.
    pub(crate) fn with_f16_lowpass(
        layout: &FrameLayout,
        buffers: &BufferLayout,
        level: usize,
    ) -> Self {
        Self::build(layout, buffers, level, true)
    }

    fn build(
        layout: &FrameLayout,
        buffers: &BufferLayout,
        level: usize,
        f16_every_level: bool,
    ) -> Self {
        let (band_width, band_height) = layout.level_size(level);
        let mut params = LevelParams {
            band_width,
            band_height,
            image_width: 2 * band_width,
            image_height: 2 * band_height,
            ..LevelParams::zeroed()
        };

        let mut components = 0;
        for component in Component::ALL {
            // Components without this level are skipped; they are always the
            // last ones, so the z index of a dispatch is the component index.
            if level < layout.finest_level(component) {
                continue;
            }

            let offsets = Band::ALL.map(|band| {
                buffers
                    .band_offset(component, level, band)
                    .expect("the level exists for this component")
            });

            let comp = &mut params.comps[component.index()];
            comp.band_offset = offsets;
            comp.pad[0] = buffers.ll_f16_offset(component, level).unwrap_or(ABSENT);
            // The plane store selects Y, Cb or Cr from this, which matches the
            // dispatch z while every missing component is a suffix.
            comp.pad[2] = u32::try_from(component.index()).unwrap_or(0);
            if level == layout.finest_level(component) {
                let (width, height) = layout.plane_size(component);
                comp.image_offset = buffers.packed_offsets[component.index()];
                comp.image_stride = buffers.packed_strides[component.index()];
                comp.plane_width = width;
                comp.plane_height = height;
                comp.is_plane = 1;
            } else {
                // The LL band of the next finer level is twice as wide.
                comp.image_offset = buffers
                    .band_offset(component, level - 1, Band::Ll)
                    .expect("the next finer level exists");
                comp.image_stride = 2 * band_width;
                comp.plane_width = 2 * band_width;
                comp.plane_height = 2 * band_height;
                comp.is_plane = 0;
                // The fast path packs only the lowpass a plane reads. Another
                // packed hop costs more accuracy than bandwidth. `idwt_f16.wgsl`
                // stores every intermediate image, so it needs each offset.
                if f16_every_level || level - 1 == layout.finest_level(component) {
                    comp.pad[1] = buffers
                        .ll_f16_offset(component, level - 1)
                        .unwrap_or(ABSENT);
                } else {
                    comp.pad[1] = ABSENT;
                }
            }
            components += 1;
        }

        Self { params, components }
    }

    /// Workgroup grid: 32x32 tiles of the image in x and y, components in z.
    pub(crate) fn grid(&self) -> (u32, u32, u32) {
        self.grid_for_tile(32, 32)
    }

    /// Workgroup grid for a given `(tile_width, tile_height)` output tile.
    pub(crate) fn grid_for_tile(&self, tile_width: u32, tile_height: u32) -> (u32, u32, u32) {
        (
            self.params.image_width.div_ceil(tile_width),
            self.params.image_height.div_ceil(tile_height),
            self.components,
        )
    }
}

/// Uniform block of `yuv2rgb.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct YuvParams {
    pub width: u32,
    pub height: u32,
    pub chroma_420: u32,
    pub siting_left: u32,
    pub y_offset: u32,
    pub y_stride: u32,
    pub cb_offset: u32,
    pub cb_stride: u32,
    pub cr_offset: u32,
    pub cr_stride: u32,
    pub chroma_width: u32,
    pub chroma_height: u32,
    pub limited: u32,
    pub grid_width: u32,
    /// 1: blue in the low byte of the words, for a copy into a BGRA texture.
    pub bgra: u32,
    pub pad: u32,
    pub coefficients: [f32; 4],
    pub levels: [f32; 4],
    pub scale: [f32; 4],
}

impl YuvParams {
    pub(crate) fn new(layout: &FrameLayout, buffers: &BufferLayout, color: &ColorParams) -> Self {
        let (chroma_width, chroma_height) = layout.plane_size(Component::Cb);
        let mut params = Self {
            width: layout.width(),
            height: layout.height(),
            chroma_420: u32::from(layout.chroma() == ChromaSubsampling::Yuv420),
            siting_left: u32::from(color.chroma_siting == ChromaSiting::Left),
            y_offset: buffers.packed_offsets[Component::Y.index()],
            y_stride: buffers.packed_strides[Component::Y.index()],
            cb_offset: buffers.packed_offsets[Component::Cb.index()],
            cb_stride: buffers.packed_strides[Component::Cb.index()],
            cr_offset: buffers.packed_offsets[Component::Cr.index()],
            cr_stride: buffers.packed_strides[Component::Cr.index()],
            chroma_width,
            chroma_height,
            limited: u32::from(color.range == YcbcrRange::Limited),
            grid_width: 0,
            bgra: 0,
            pad: 0,
            coefficients: color.matrix.coefficients(),
            levels: [LUMA_BLACK, LUMA_SCALE, CHROMA_SCALE, CHROMA_CENTRE],
            scale: [INV_255, 0.0, 0.0, 0.0],
        };
        params.grid_width = params.grid().0;
        params
    }

    /// Workgroup grid: each 16x8 workgroup converts up to 64x16 pixels (4x2 per invocation,
    /// pairing rows `2*gy - 1` and `2*gy` so 4:2:0 shares chroma row fetches).
    pub(crate) fn grid(&self) -> (u32, u32) {
        (self.width.div_ceil(64), (self.height / 2 + 1).div_ceil(8))
    }
}

#[cfg(test)]
mod tests {
    use std::mem::size_of;

    use super::*;
    use crate::bitstream::ChromaSubsampling;

    fn layout_420() -> FrameLayout {
        FrameLayout::new(200, 120, ChromaSubsampling::Yuv420).unwrap()
    }

    #[test]
    fn parameter_blocks_have_uniform_friendly_sizes() {
        // Uniform buffers need struct sizes that are multiples of 16 bytes.
        assert_eq!(size_of::<BandInfo>(), 32);
        assert_eq!(size_of::<DequantParams>(), 16 + 32 * MAX_BANDS);
        assert_eq!(size_of::<QuadBandInfo>(), 48);
        assert_eq!(size_of::<QuadDequantParams>(), 16 + 48 * MAX_BANDS);
        // The decoder writes the one word through the queue by its offset.
        assert_eq!(
            std::mem::offset_of!(DequantParams, conceal) as u64,
            DequantParams::CONCEAL_OFFSET
        );
        assert_eq!(size_of::<ConcealParams>(), 48);
        assert_eq!(size_of::<CompParams>(), 48);
        assert_eq!(size_of::<LevelParams>(), 16 + 3 * 48);
        assert_eq!(size_of::<TexLevelParams>(), 64);
        assert_eq!(size_of::<YuvParams>(), 64 + 3 * 16);
        assert_eq!(size_of::<QuantBand>(), 32);
        assert_eq!(size_of::<QuantParams>(), 16 + 32 * MAX_BANDS);
        assert_eq!(MAX_BANDS, 48);
        // A storage array element in `equant.wgsl`: 33 words, no padding.
        assert_eq!(size_of::<CostRecord>(), 4 * 33);
        assert_eq!(size_of::<FrameParams>(), 32);
        assert_eq!(size_of::<ScanParams>(), 16);
        // RateState in `rate.wgsl`.
        assert_eq!(RATE_STATE_BYTES, 4 * (512 + 6));
        assert_eq!(MAX_BLOCK_WORDS, 622);
    }

    #[test]
    fn band_atlas_packs_common_and_odd_coarsest_frames_and_enforces_max_dimension() {
        // An atlas that cannot fit the device's 2D texture limit stays on the
        // buffer inverse.
        let wide = FrameLayout::new(3840, 2160, ChromaSubsampling::Yuv420).unwrap();
        assert!(band_atlas(&wide, 256).is_none());

        for (width, height) in [
            (128, 128),
            (160, 128),
            (1280, 720),
            (1366, 768),
            (2400, 1080),
            (2560, 1440),
            (3024, 1964),
            (3840, 2160),
        ] {
            let layout = FrameLayout::new(width, height, ChromaSubsampling::Yuv420).unwrap();
            let atlas = band_atlas(&layout, 8192).expect("valid band atlas");
            assert_eq!(atlas.f16_width % 32, 0);
            assert_eq!(atlas.f32_width % 16, 0);
            assert_eq!(atlas.lowpass_f16_width % 8, 0);
            assert_eq!(atlas.lowpass_f16_l2_width, atlas.lowpass_f16_width / 2);
            assert_eq!(atlas.lowpass_f16_l2_height, atlas.lowpass_f16_height / 2);
            assert_eq!(atlas.lowpass_f32_width, atlas.lowpass_f16_l2_width / 2);
            assert_eq!(atlas.lowpass_f32_height, atlas.lowpass_f16_l2_height / 2);
            assert!(atlas.f16_width <= 8192 && atlas.f16_height <= 8192);
            assert!(atlas.f32_width <= 8192 && atlas.f32_height <= 8192);
            let mut placed_f16 = Vec::new();
            let mut placed_f32 = Vec::new();
            for (component, level, band, info) in layout.bands() {
                let (x, y) = atlas.origin[component.index()][level][band.index()]
                    .expect("a transmitted band has an origin");
                let qw = info.width.div_ceil(2);
                let qh = info.height.div_ceil(2);
                let (aw, ah, placed) = if level < CODED_FP16_LEVELS {
                    (atlas.f16_width, atlas.f16_height, &mut placed_f16)
                } else {
                    (atlas.f32_width, atlas.f32_height, &mut placed_f32)
                };
                assert!(x + qw <= aw && y + qh <= ah);
                for &(ox, oy, ow, oh) in placed.iter() {
                    let separate = x + qw <= ox || ox + ow <= x || y + qh <= oy || oy + oh <= y;
                    assert!(separate, "{width}x{height} overlap at {x},{y}");
                }
                placed.push((x, y, qw, qh));
            }
            assert!(atlas.origin[Component::Y.index()][0][Band::Ll.index()].is_none());
        }
    }

    #[test]
    fn every_transform_level_is_at_least_eight_samples_wide() {
        // idwt.wgsl takes a row's even samples from one band and its odd ones
        // from the other, as mirroring keeps a coordinate's parity. Past the
        // level's width less two it does not, and the samples that are stored
        // read up to four past an edge, so levels have to be at least six
        // samples wide (decision D68). The minimum image size makes the
        // smallest frames' coarsest levels eight.
        for chroma in [ChromaSubsampling::Yuv420, ChromaSubsampling::Yuv444] {
            let layout = FrameLayout::new(2, 2, chroma).unwrap();
            let buffers = BufferLayout::new(&layout).unwrap();
            for level in 0..DECOMPOSITION_LEVELS {
                let params = TransformLevel::new(&layout, &buffers, level).params;
                assert!(
                    params.image_width >= 8 && params.image_height >= 8,
                    "{chroma:?} level {level}: {}x{}",
                    params.image_width,
                    params.image_height
                );
            }
        }
    }

    #[test]
    fn the_largest_frame_fits_the_scans_and_32_bit_word_counts() {
        // 16384x16384 at 4:4:4: three components of 262144 blocks.
        let layout = FrameLayout::new(16384, 16384, ChromaSubsampling::Yuv444).unwrap();
        assert_eq!(layout.block_count(), 786_432);
        let scan = ScanParams::new(layout.block_count()).unwrap();
        assert_eq!(scan.chunk_count, 768);
        // The rate control adds up words of every block in 32 bits.
        assert!(u64::from(layout.block_count()) * MAX_BLOCK_WORDS < u64::from(u32::MAX));
        // One value more than two passes of the scan sum is refused.
        assert!(ScanParams::new(1 << 20).is_ok());
        assert!(ScanParams::new((1 << 20) + 1).is_err());
    }

    #[test]
    fn pyramid_regions_tile_the_buffer_without_gaps() {
        for layout in [
            layout_420(),
            FrameLayout::new(131, 67, ChromaSubsampling::Yuv444).unwrap(),
        ] {
            let buffers = BufferLayout::new(&layout).unwrap();
            let mut regions = Vec::new();
            for component in Component::ALL {
                for level in 0..DECOMPOSITION_LEVELS {
                    let (w, h) = layout.level_size(level);
                    for band in Band::ALL {
                        if let Some(offset) = buffers.band_offset(component, level, band) {
                            regions.push((offset as u64, u64::from(w) * u64::from(h)));
                        }
                    }
                }
            }
            regions.sort();
            let mut next = 0;
            for (offset, size) in regions {
                assert_eq!(offset, next, "regions are contiguous and disjoint");
                next = offset + size;
            }
            assert_eq!(next, buffers.pyramid_floats);
        }
    }

    #[test]
    fn four_two_zero_chroma_has_no_finest_level() {
        let layout = layout_420();
        let buffers = BufferLayout::new(&layout).unwrap();
        assert!(buffers.band_offset(Component::Y, 0, Band::Hh).is_some());
        assert!(buffers.band_offset(Component::Cb, 0, Band::Ll).is_none());
        assert!(buffers.band_offset(Component::Cb, 1, Band::Ll).is_some());
    }

    #[test]
    fn packed_plane_sizes() {
        let layout = layout_420(); // 200x120, chroma 100x60
        let buffers = BufferLayout::new(&layout).unwrap();
        assert_eq!(buffers.packed_strides, [50, 25, 25]);
        assert_eq!(buffers.packed_words, 50 * 120 + 2 * 25 * 60);

        // Odd widths round up to whole words.
        let layout = FrameLayout::new(131, 67, ChromaSubsampling::Yuv444).unwrap();
        assert_eq!(
            BufferLayout::new(&layout).unwrap().packed_strides,
            [33, 33, 33]
        );

        // A decoder's rows take 256 bytes or a multiple of it, and its planes
        // start at multiples of 512 bytes.
        let layout = layout_420();
        let buffers = BufferLayout::for_decoder(&layout).unwrap();
        assert_eq!(buffers.packed_strides, [64, 64, 64]);
        assert_eq!(buffers.packed_offsets, [0, 64 * 120, 64 * 120 + 64 * 60]);
        assert_eq!(buffers.packed_words, 64 * 120 + 2 * 64 * 60);
        let layout = FrameLayout::new(3840, 2160, ChromaSubsampling::Yuv420).unwrap();
        assert_eq!(
            BufferLayout::for_decoder(&layout).unwrap().packed_strides,
            [960, 512, 512]
        );
        // Odd heights leave gaps between the planes.
        let layout = FrameLayout::new(131, 67, ChromaSubsampling::Yuv444).unwrap();
        let buffers = BufferLayout::for_decoder(&layout).unwrap();
        assert_eq!(buffers.packed_strides, [64, 64, 64]);
        assert_eq!(buffers.packed_offsets, [0, 64 * 68, 2 * 64 * 68]);
        // Cb ends 256 bytes short of a multiple of 512: Cr starts after a gap.
        let layout = FrameLayout::new(1280, 722, ChromaSubsampling::Yuv420).unwrap();
        let buffers = BufferLayout::for_decoder(&layout).unwrap();
        assert_eq!(buffers.packed_strides, [320, 192, 192]);
        assert_eq!(
            buffers.packed_offsets,
            [0, 320 * 722, 320 * 722 + 192 * 361 + 64]
        );
        for offset in buffers.packed_offsets {
            assert_eq!(offset % DECODER_PLANE_WORDS, 0);
        }
    }

    #[test]
    fn dequant_band_table_follows_block_order() {
        let layout = layout_420();
        let buffers = BufferLayout::new(&layout).unwrap();
        let params = DequantParams::new(&layout, &buffers);

        assert_eq!(params.block_count, layout.block_count());
        let bands: Vec<_> = layout.bands().collect();
        assert_eq!(params.band_count as usize, bands.len());
        for (slot, (component, level, band, info)) in bands.iter().enumerate() {
            let entry = params.bands[slot];
            assert_eq!(entry.first_block, info.first_block);
            assert_eq!((entry.width, entry.height), (info.width, info.height));
            assert_eq!(
                Some(entry.dst_offset),
                buffers.band_offset(*component, *level, *band)
            );
            assert_eq!(entry.level as usize, *level);
            assert_eq!(entry.component as usize, component.index());
        }
        // Sorted by first block, which the shader's search relies on.
        assert!(
            params.bands[..bands.len()]
                .windows(2)
                .all(|pair| pair[0].first_block < pair[1].first_block)
        );
    }

    #[test]
    fn transform_levels_chain_into_each_other() {
        let layout = layout_420();
        let buffers = BufferLayout::new(&layout).unwrap();

        for level in 1..DECOMPOSITION_LEVELS {
            let this = TransformLevel::new(&layout, &buffers, level);
            assert_eq!(this.components, 3);
            let (bw, bh) = layout.level_size(level);
            assert_eq!(
                (this.params.image_width, this.params.image_height),
                (2 * bw, 2 * bh)
            );

            for component in Component::ALL {
                let comp = this.params.comps[component.index()];
                if level == layout.finest_level(component) {
                    // 4:2:0 chroma finishes at level 1.
                    // The image of the finest level is the packed plane, in words.
                    assert_eq!(comp.is_plane, 1);
                    assert_eq!(comp.image_offset, buffers.packed_offsets[component.index()]);
                    assert_eq!(comp.image_stride, buffers.packed_strides[component.index()]);
                } else {
                    // The image is the LL band of the next finer level.
                    let next = buffers.band_offset(component, level - 1, Band::Ll).unwrap();
                    assert_eq!(comp.is_plane, 0);
                    assert_eq!(comp.image_offset, next);
                    assert_eq!(comp.image_stride, 2 * bw);
                }
            }
        }

        // The finest level has luma only in 4:2:0.
        let finest = TransformLevel::new(&layout, &buffers, 0);
        assert_eq!(finest.components, 1);
        assert_eq!(finest.params.comps[0].is_plane, 1);
        assert_eq!(
            (
                finest.params.comps[0].plane_width,
                finest.params.comps[0].plane_height
            ),
            (200, 120)
        );
        assert_eq!(finest.grid(), (7, 4, 1)); // 224 x 128 output: 7 x 4 tiles

        let layout = FrameLayout::new(131, 67, ChromaSubsampling::Yuv444).unwrap();
        let buffers = BufferLayout::new(&layout).unwrap();
        assert_eq!(TransformLevel::new(&layout, &buffers, 0).components, 3);
    }

    #[test]
    fn finest_420_luma_reads_the_lowpass_level_one_writes() {
        let layout = FrameLayout::new(3840, 2160, ChromaSubsampling::Yuv420).unwrap();
        let buffers = BufferLayout::for_decoder(&layout).unwrap();
        let finest = TransformLevel::new(&layout, &buffers, 0);
        // The plane itself is not a packed lowpass. Level 1 writes the band
        // this level reads on even rows.
        assert_eq!(finest.params.comps[0].pad[1], 0);
        assert_eq!(finest.params.comps[0].pad[2], 0);
        assert_eq!(
            finest.params.comps[0].pad[0],
            buffers.ll_f16_offset(Component::Y, 0).unwrap()
        );

        let level1 = TransformLevel::new(&layout, &buffers, 1);
        assert_eq!(level1.params.comps[0].pad[1], finest.params.comps[0].pad[0]);
        let level2 = TransformLevel::new(&layout, &buffers, 2);
        assert_eq!(level2.params.comps[0].pad[1], ABSENT);
        assert_eq!(
            level2.params.comps[1].pad[1],
            buffers.ll_f16_offset(Component::Cb, 1).unwrap()
        );
        assert_eq!(level1.params.comps[1].is_plane, 1);
        assert_eq!(level1.params.comps[1].pad[1], 0);
        assert_eq!(level1.params.comps[1].pad[2], 1);
        assert_eq!(level1.params.comps[2].pad[2], 2);

        let layout = FrameLayout::new(64, 64, ChromaSubsampling::Yuv444).unwrap();
        let buffers = BufferLayout::new(&layout).unwrap();
        let finest = TransformLevel::new(&layout, &buffers, 0);
        assert_eq!(finest.params.comps[0].pad[1], 0);
        assert_eq!(finest.params.comps[2].pad[2], 2);
    }

    #[test]
    fn fast_quads_pack_the_two_finest_levels_and_leave_the_coarsest_scalar() {
        let layout = FrameLayout::new(3840, 2160, ChromaSubsampling::Yuv420).unwrap();
        let buffers = BufferLayout::for_decoder(&layout).unwrap();
        assert_eq!(buffers.quad_storage(Component::Y, 0), QuadStorage::Fp16);
        assert_eq!(buffers.quad_storage(Component::Y, 1), QuadStorage::Fp16);
        assert_eq!(buffers.quad_storage(Component::Y, 2), QuadStorage::F32);
        assert_eq!(buffers.quad_storage(Component::Y, 3), QuadStorage::F32);
        assert_eq!(buffers.quad_storage(Component::Y, 4), QuadStorage::Scalar);
        assert_eq!(buffers.quad_storage(Component::Cb, 1), QuadStorage::Fp16);
        assert_eq!(buffers.quad_storage(Component::Cb, 2), QuadStorage::Fp16);
        assert_eq!(buffers.quad_storage(Component::Cb, 3), QuadStorage::F32);
        assert_eq!(buffers.quad_storage(Component::Cb, 4), QuadStorage::Scalar);
        assert!(buffers.quad_offset(Component::Y, 4, Band::Ll).is_none());
        assert_eq!(buffers.quad_offset(Component::Y, 0, Band::Ll), Some(0));

        let level4 = TransformLevel::for_quads(&layout, &buffers, 4);
        assert_eq!(level4.params.comps[0].pad[0], QuadStorage::Scalar as u32);
        assert_eq!(level4.params.comps[0].is_plane, 3);
        let level0 = TransformLevel::for_quads(&layout, &buffers, 0);
        assert_eq!(level0.params.comps[0].is_plane, 1);
        assert_eq!(level0.params.comps[0].pad[0], QuadStorage::Fp16 as u32);
        // The portable parameters still describe the f32 pyramid.
        let portable = TransformLevel::new(&layout, &buffers, 2);
        assert_eq!(portable.params.comps[0].is_plane, 0);
        assert_eq!(portable.params.comps[0].pad[1], ABSENT);

        let odd = FrameLayout::new(131, 67, ChromaSubsampling::Yuv444).unwrap();
        let odd_buffers = BufferLayout::new(&odd).unwrap();
        assert_eq!(
            odd_buffers.quad_storage(Component::Y, 4),
            QuadStorage::Scalar
        );
        let params = QuadDequantParams::new(&layout, &buffers);
        assert_eq!(params.band_count, layout.bands().count() as u32);
        assert!(params.bands.iter().any(|band| band.format == 1));
        assert!(params.bands.iter().any(|band| band.format == 0));
    }

    #[test]
    fn shader_f16_stores_every_intermediate_lowpass() {
        let layout = FrameLayout::new(3840, 2160, ChromaSubsampling::Yuv420).unwrap();
        let buffers = BufferLayout::for_decoder(&layout).unwrap();
        // Level 2 writes Y's level-1 image. That image is not the plane input,
        // so the fast path leaves it in the f32 pyramid.
        let fast = TransformLevel::new(&layout, &buffers, 2);
        assert_eq!(fast.params.comps[0].pad[1], ABSENT);
        let f16 = TransformLevel::with_f16_lowpass(&layout, &buffers, 2);
        assert_eq!(
            f16.params.comps[0].pad[1],
            buffers.ll_f16_offset(Component::Y, 1).unwrap()
        );
        let coarse = TransformLevel::with_f16_lowpass(&layout, &buffers, 4);
        assert_eq!(
            coarse.params.comps[0].pad[1],
            buffers.ll_f16_offset(Component::Y, 3).unwrap()
        );
        let finest = TransformLevel::with_f16_lowpass(&layout, &buffers, 0);
        assert_eq!(finest.params.comps[0].is_plane, 1);
        assert_eq!(finest.params.comps[0].pad[1], 0);
        assert_eq!(
            finest.params.comps[0].pad[0],
            buffers.ll_f16_offset(Component::Y, 0).unwrap()
        );
    }

    #[test]
    fn grids_stay_within_the_dimension_limit() {
        assert_eq!(grid_for(0), (1, 1));
        assert_eq!(grid_for(1), (1, 1));
        assert_eq!(grid_for(12_429), (12_429, 1));
        assert_eq!(grid_for(65_535), (65_535, 1));
        assert_eq!(grid_for(65_536), (65_535, 2));
        for count in [1u64, 1000, 65_535, 65_536, 1_000_000, 100_000_000] {
            let (x, y) = grid_for(count);
            assert!(x <= MAX_GRID_DIMENSION && y <= MAX_GRID_DIMENSION);
            assert!(u64::from(x) * u64::from(y) >= count);
        }
    }

    #[test]
    fn yuv_params_describe_the_packed_planes_and_the_conversion() {
        use crate::bitstream::{ChromaSiting, YcbcrRange};
        use crate::color::ColorMatrix;

        let layout = layout_420(); // 200x120, chroma 100x60
        let buffers = BufferLayout::new(&layout).unwrap();
        let color = ColorParams {
            matrix: ColorMatrix::Bt2020,
            range: YcbcrRange::Full,
            chroma_siting: ChromaSiting::Left,
        };
        let p = YuvParams::new(&layout, &buffers, &color);

        assert_eq!((p.width, p.height, p.chroma_420), (200, 120, 1));
        assert_eq!((p.siting_left, p.limited), (1, 0));
        assert_eq!((p.chroma_width, p.chroma_height), (100, 60));
        // The packed planes follow each other, rows padded to words.
        assert_eq!((p.y_offset, p.y_stride), (0, 50));
        assert_eq!((p.cb_offset, p.cb_stride), (50 * 120, 25));
        assert_eq!((p.cr_offset, p.cr_stride), (50 * 120 + 25 * 60, 25));
        assert_eq!(p.coefficients, ColorMatrix::Bt2020.coefficients());
        assert_eq!(p.scale[0], 1.0 / 255.0);

        // 200x120 in 64x16 workgroup tiles (16x8 invocations x 4x2 pixels each, height/2 + 1 = 61 row pairs).
        assert_eq!(p.grid(), (4, 8));
        assert_eq!(p.grid_width, 4);

        // 8192x4320 fits directly in a 2D 64x16 tile grid (height/2 + 1 = 2161 row pairs).
        let big = FrameLayout::new(8192, 4320, ChromaSubsampling::Yuv420).unwrap();
        let big_buffers = BufferLayout::new(&big).unwrap();
        let p = YuvParams::new(&big, &big_buffers, &ColorParams::default());
        assert_eq!(p.grid(), (128, 271));
        assert_eq!(p.grid_width, 128);
        assert!(u64::from(p.grid().0) * 64 >= 8192);
        assert!(u64::from(p.grid().1) * 16 >= 4320);

        let planar = FrameLayout::new(131, 67, ChromaSubsampling::Yuv444).unwrap();
        let planar_buffers = BufferLayout::new(&planar).unwrap();
        let p = YuvParams::new(&planar, &planar_buffers, &ColorParams::default());
        assert_eq!(
            (p.chroma_420, p.chroma_width, p.chroma_height),
            (0, 131, 67)
        );
    }

    proptest::proptest! {
        // DequantParams, QuantParams and TransformLevel look bands up in the BufferLayout of the
        // same FrameLayout and `expect` to find them. Every picture size the
        // bitstream allows must keep that promise, so building the parameter
        // blocks never panics.
        #[test]
        fn every_valid_picture_size_builds_its_parameter_blocks(
            width in 1u32..=16384,
            height in 1u32..=16384,
            planar in proptest::bool::ANY,
        ) {
            let (width, height, chroma) = if planar {
                (width, height, ChromaSubsampling::Yuv444)
            } else {
                // 4:2:0 needs even sizes; 16384 is even.
                (width.next_multiple_of(2), height.next_multiple_of(2), ChromaSubsampling::Yuv420)
            };
            let layout = FrameLayout::new(width, height, chroma).unwrap();
            // A picture too large for 32-bit offsets is an error, not a panic.
            let Ok(buffers) = BufferLayout::new(&layout) else {
                return Ok(());
            };
            DequantParams::new(&layout, &buffers);
            let quant = QuantParams::new(&layout, &buffers);
            for band in &quant.bands[..quant.band_count as usize] {
                proptest::prop_assert!((7..=12).contains(&band.exponent));
                proptest::prop_assert!(band.max_drop <= 15);
                proptest::prop_assert!(band.weight > 0.0 && band.weight.is_finite());
            }
            for level in 0..DECOMPOSITION_LEVELS {
                TransformLevel::new(&layout, &buffers, level);
            }
            YuvParams::new(&layout, &buffers, &ColorParams::default());
        }
    }
}
