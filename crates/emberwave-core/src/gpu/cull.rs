//! Which inverse-transform tiles a frame has to run.
//!
//! The encoder repeats nonzero blocks even when their coefficients did not
//! change. A tile is skipped only after those words match the previous frame.
//! The three sequence bits in each block header change every frame and the
//! inverse transform never reads them, so they are left out of the compare.
//! The first frame, a concealed frame and a frame that changes most of its
//! blocks dispatch the whole level.

use crate::bitstream::consts::{BLOCK_SIZE, DECOMPOSITION_LEVELS};
use crate::bitstream::{Band, BandLayout, Component, FrameLayout, MISSING_BLOCK};

/// Output tile of the inverse transform, in samples.
pub(crate) const TILE_W: u32 = 64;
pub(crate) const TILE_H: u32 = 32;
/// Samples of extension the lifting reads past the tile.
const APRON: i32 = 4;
/// Tile rows per strip of the dispatch order. A tile reads apron rows that
/// the tiles above and below it also read. In raster order a whole tile row
/// runs in between, more than the L2 cache holds on small GPUs; inside a
/// strip, walked column by column, those neighbours run back to back.
const STRIP_ROWS: u32 = 8;

/// Tiles of a `tiles_x` by `tiles_y` grid in dispatch order: strips of
/// [`STRIP_ROWS`] rows, each walked column by column.
fn strip_order(tiles_x: u32, tiles_y: u32) -> impl Iterator<Item = (u32, u32)> {
    (0..tiles_y.div_ceil(STRIP_ROWS)).flat_map(move |strip| {
        let y0 = strip * STRIP_ROWS;
        let y1 = (y0 + STRIP_ROWS).min(tiles_y);
        (0..tiles_x).flat_map(move |tx| (y0..y1).map(move |ty| (tx, ty)))
    })
}

const DETAIL: [Band; 3] = [Band::Hl, Band::Lh, Band::Hh];

/// Blocks whose payload differs from the frame already on the GPU.
pub(crate) struct ChangeSet {
    pub bits: Vec<u64>,
    /// Blocks whose payload differed. The dispatch uses [`Self::force_full`]
    /// and [`Self::bits`]; tests read the count.
    #[cfg_attr(not(test), allow(dead_code))]
    pub count: u32,
    /// Dispatch every tile. The bitset is then unused.
    pub force_full: bool,
}

/// Output tiles of one component that this frame must recompute.
#[derive(Clone)]
pub(crate) struct CompCoverage {
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub bits: Vec<u64>,
}

/// Tiles to dispatch, and the output coverage the next finer level reads.
pub(crate) struct Selected {
    pub ids: Vec<u32>,
    pub coverage: Vec<CompCoverage>,
}

/// Where one level's tile ids live in the GPU buffer.
pub(crate) struct TileRegion {
    pub offset: u64,
    pub size: u64,
}

/// Full tile lists for every level, coarse to fine, packed for the GPU.
/// Precomputed block-index spans for one `(level, component)` entry inside the
/// full tile list, used by [`fill_full_ids_masked`] to avoid recomputing
/// mirrored tile bounds on every frame.
#[derive(Debug, Clone)]
pub(crate) struct MaskedBandSpans {
    pub word_offset: usize,
    pub level: u8,
    pub component: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub blocks_x: u32,
    pub n_blocks: usize,
    pub hl_start: Option<usize>,
    pub lh_start: Option<usize>,
    pub hh_start: Option<usize>,
    /// `[lx0, lx1, rx0, rx1]` block bounds for each horizontal tile `tx`.
    pub x_half_spans: Vec<[u16; 4]>,
    /// `[by0, by1]` block bounds for each vertical tile `ty`.
    pub y_spans: Vec<[u16; 2]>,
    pub plane_width: u32,
    pub plane_height: u32,
    /// Precomputed fast-path eligibility: `blocks_x > 0` and every half-tile
    /// spans at most two horizontal blocks inside `0..blocks_x`.
    pub use_fast_row: bool,
}

/// Whether both `32x32` halves (`wg.x` 0 and 1) of a `64x32` level-0 luma tile
/// `(tx, ty)` lie strictly inside the plane with a 4-sample lifting apron on
/// all sides (`tile_x >= 4 && tile_x + 36 <= iw && tile_y >= 4 && tile_y + 36 <= ih`
/// and `tile_x + 32 <= pw && tile_y + 32 <= ph`).
#[inline]
pub(crate) fn is_interior_l0_tile(tx: u32, ty: u32, plane_width: u32, plane_height: u32) -> bool {
    tx >= 1
        && (tx + 1) * TILE_W + (APRON as u32) <= plane_width
        && ty >= 1
        && (ty + 1) * TILE_H + (APRON as u32) <= plane_height
}

/// Counts of partitioned full-detail, masked-detail, and LL-only level-0 luma tile pairs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct L0Partition {
    pub full: u32,
    pub masked: u32,
    pub ll: u32,
}

pub(crate) struct TilePlan {
    pub regions: Vec<TileRegion>,
    pub l0_masked_region: TileRegion,
    pub l1_masked_region: TileRegion,
    pub counts: Vec<u32>,
    pub words: Vec<u32>,
    pub masked_spans: Vec<MaskedBandSpans>,
}

/// Sequence field of a block header (bits 28–30). The inverse transform does
/// not read it.
const SEQUENCE_BITS: u32 = 0x7000_0000;

fn hash_block_words(words: &[u32]) -> u64 {
    let Some((&first, rest)) = words.split_first() else {
        return 0;
    };
    let mut h = u64::from(first & !SEQUENCE_BITS)
        ^ (words.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for &w in rest {
        h = h.rotate_left(13).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ u64::from(w);
    }
    h ^ (h >> 30)
}

/// Previous block payloads, so a repeated block does not redraw its tiles.
#[derive(Debug, Default)]
pub(crate) struct PyramidCull {
    offsets: Vec<u32>,
    payload: Vec<u32>,
    scratch: Vec<u64>,
    sample_hashes: Vec<u64>,
    dense_streak: u32,
    have_full_history: bool,
    have_image: bool,
    /// Frames observed since the last `forget`.
    observed_since_forget: u32,
    /// `forget` calls that each followed at most one frame. A caller that
    /// clears before every frame never compares a snapshot, so taking one
    /// would only copy the payload.
    clears_in_a_row: u32,
}

impl PyramidCull {
    /// The next frame redraws every tile. Used after the decoder is cleared and
    /// after a concealed frame, whose picture is not a function of the
    /// payloads alone.
    pub(crate) fn forget(&mut self) {
        self.clears_in_a_row = if self.observed_since_forget <= 1 {
            self.clears_in_a_row.saturating_add(1)
        } else {
            0
        };
        self.observed_since_forget = 0;
        self.have_image = false;
        self.have_full_history = false;
        self.dense_streak = 0;
    }

    fn record_sample_hashes(&mut self, n: usize, offsets: &[u32], payload: &[u32]) {
        let samples = 64.min(n);
        self.sample_hashes.clear();
        if samples == 0 {
            return;
        }
        let step = (n / samples).max(1);
        for s in 0..samples {
            let idx = (s * step) % n;
            self.sample_hashes
                .push(hash_block_words(block_words(offsets, payload, idx)));
        }
    }

    fn samples_dense_from_hashes(&self, n: usize, offsets: &[u32], payload: &[u32]) -> bool {
        let samples = 64.min(n);
        if samples == 0 || self.sample_hashes.len() != samples {
            return true;
        }
        let step = (n / samples).max(1);
        // Match broad_change (~6.25% for large frames) so sustained medium-rate
        // motion avoids walking and copying the full payload every frame.
        let threshold = if n > 1024 { samples / 16 } else { samples / 4 };
        let mut changed = 0usize;
        for (s, &prev) in self.sample_hashes.iter().enumerate() {
            let idx = (s * step) % n;
            if hash_block_words(block_words(offsets, payload, idx)) != prev {
                changed += 1;
                if changed > threshold {
                    return true;
                }
            }
        }
        false
    }

    /// Compares each block's coefficients with the previous frame and keeps the
    /// new payloads when any differ. `offsets` are word offsets into `payload`,
    /// or [`MISSING_BLOCK`] where a block was not received. A frame that
    /// changes more than half its blocks stops there: the bitset is unused
    /// once every tile is dispatched.
    pub(crate) fn observe_frame(
        &mut self,
        block_count: u32,
        offsets: &[u32],
        payload: &[u32],
    ) -> ChangeSet {
        let n = block_count as usize;
        self.observed_since_forget = self.observed_since_forget.saturating_add(1);
        if !self.have_image || self.offsets.len() != n {
            // The caller clears before every frame: this snapshot would be
            // forgotten unread. A second frame without a clear takes one.
            if self.clears_in_a_row >= 2 && self.observed_since_forget == 1 {
                return ChangeSet {
                    bits: Vec::new(),
                    count: 0,
                    force_full: true,
                };
            }
            self.remember(n, offsets, payload);
            self.record_sample_hashes(n, offsets, payload);
            self.have_image = true;
            self.have_full_history = true;
            self.dense_streak = 0;
            return ChangeSet {
                bits: Vec::new(),
                count: 0,
                force_full: true,
            };
        }

        if !self.have_full_history {
            let still_dense = self.samples_dense_from_hashes(n, offsets, payload);
            if still_dense {
                self.record_sample_hashes(n, offsets, payload);
                self.dense_streak = self.dense_streak.saturating_add(1);
            } else {
                // Motion subsided: snapshot this frame so the next frame can cull.
                self.remember(n, offsets, payload);
                self.record_sample_hashes(n, offsets, payload);
                self.have_full_history = true;
                self.dense_streak = 0;
            }
            return ChangeSet {
                bits: Vec::new(),
                count: block_count,
                force_full: true,
            };
        }

        // A handful of blocks is enough to notice a frame that changes most
        // of them. The full walk then only runs for a sparse change, which is
        // the one where skipping tiles pays for the compare.
        if self.sample_is_dense(n, offsets, payload) {
            self.dense_streak = self.dense_streak.saturating_add(1);
            if self.dense_streak >= 2 {
                self.have_full_history = false;
                self.record_sample_hashes(n, offsets, payload);
            } else {
                self.remember(n, offsets, payload);
            }
            return ChangeSet {
                bits: Vec::new(),
                count: block_count,
                force_full: true,
            };
        }

        self.scratch.resize(n.div_ceil(64), 0);
        self.scratch.fill(0);
        let mut count = 0u32;
        let mut force_full = false;
        for index in 0..n {
            let old = block_words(&self.offsets, &self.payload, index);
            let new = block_words(offsets, payload, index);
            if same_coefficients(old, new) {
                continue;
            }
            self.scratch[index / 64] |= 1u64 << (index % 64);
            count += 1;
            if broad_change(block_count, count) {
                force_full = true;
                break;
            }
        }

        if force_full {
            self.dense_streak = self.dense_streak.saturating_add(1);
            if self.dense_streak >= 2 {
                self.have_full_history = false;
                self.record_sample_hashes(n, offsets, payload);
            } else {
                self.remember(n, offsets, payload);
            }
        } else {
            self.dense_streak = 0;
            if count != 0 {
                self.remember(n, offsets, payload);
            }
        }
        let bits = if force_full || count == 0 {
            Vec::new()
        } else {
            self.scratch.clone()
        };
        ChangeSet {
            bits,
            count,
            force_full,
        }
    }

    /// More than a quarter of 32 evenly spaced blocks differ: redrawing the
    /// frame is cheaper than walking all blocks when dense motion occurs.
    fn sample_is_dense(&self, n: usize, offsets: &[u32], payload: &[u32]) -> bool {
        let samples = 32.min(n);
        if samples == 0 {
            return false;
        }
        let threshold = (samples as u32) / 4;
        let mut changed = 0u32;
        for step in 0..samples {
            let index = step * n / samples;
            let old = block_words(&self.offsets, &self.payload, index);
            let new = block_words(offsets, payload, index);
            if !same_coefficients(old, new) {
                changed += 1;
                if changed > threshold {
                    return true;
                }
            }
        }
        false
    }

    fn remember(&mut self, n: usize, offsets: &[u32], payload: &[u32]) {
        self.offsets.clear();
        let have = n.min(offsets.len());
        self.offsets.extend_from_slice(&offsets[..have]);
        self.offsets.resize(n, MISSING_BLOCK);
        self.payload.clear();
        self.payload.extend_from_slice(payload);
    }
}

/// Words of one block, header included, or empty when it is missing or short.
fn block_words<'a>(offsets: &'a [u32], payload: &'a [u32], index: usize) -> &'a [u32] {
    let Some(&offset) = offsets.get(index) else {
        return &[];
    };
    if offset == MISSING_BLOCK {
        return &[];
    }
    let offset = offset as usize;
    let Some(&header) = payload.get(offset) else {
        return &[];
    };
    let words = ((header >> 16) & 0xfff) as usize;
    match offset.checked_add(words) {
        Some(end) if words > 0 && end <= payload.len() => &payload[offset..end],
        _ => &[],
    }
}

/// More than half the blocks, or more than one in sixteen on a large frame.
///
/// A 4K scene that changes about a thousand blocks still marks every finest
/// tile: the apron and the coarse levels fill the picture, and building that
/// tile list costs more than drawing it.
fn broad_change(block_count: u32, count: u32) -> bool {
    count.saturating_mul(2) > block_count
        || (block_count > 1024 && count.saturating_mul(16) > block_count)
}

/// Coefficient words, ignoring the frame counter in the first header word.
fn same_coefficients(old: &[u32], new: &[u32]) -> bool {
    if old.len() != new.len() {
        return false;
    }
    if old.is_empty() {
        return true;
    }
    if (old[0] ^ new[0]) & !SEQUENCE_BITS != 0 {
        return false;
    }
    old[1..] == new[1..]
}

/// `x | (y << 16) | (component << 28)`, in tile units. Grids of a legal frame
/// fit: the widest tile row is `16384 / 64` and the tallest is `16384 / 32`.
/// Bits 25..27 and 30..31 stay clear. The sparse fast path sets those for a
/// band mask and a load mode; full lists keep this encoding.
pub(crate) fn pack_tile(x: u32, y: u32, component: u32) -> u32 {
    x | (y << 16) | (component << 28)
}

/// Tile id for the fast inverse when `present` says which blocks exist.
///
/// Mode 0 loads every band and leaves both masks clear, so an all-active tile
/// matches [`pack_tile`]. Mode 1 loads only LL in both 32-pixel halves. Mode 2
/// stores per-half masks (bit 0 HL, bit 1 LH, bit 2 HH): `mask_left` in bits
/// 25..27 (`wg.x == 0`) and `mask_right` in bits 12..14 (`wg.x == 1`), while
/// non-subgroup shaders OR both halves.
fn pack_quad_tile(x: u32, y: u32, component: u32, mask_left: u32, mask_right: u32) -> u32 {
    if mask_left == 0 && mask_right == 0 {
        (x & 0xFFF) | (y << 16) | (component << 28) | (1u32 << 30)
    } else if mask_left == 7 && mask_right == 7 {
        pack_tile(x, y, component)
    } else {
        (x & 0xFFF)
            | ((mask_right & 7) << 12)
            | (y << 16)
            | ((mask_left & 7) << 25)
            | (component << 28)
            | (2u32 << 30)
    }
}

fn high_band_mask(
    present: &[u64],
    bands: &[(Band, &BandLayout)],
    bx0: u32,
    by0: u32,
    bx1: u32,
    by1: u32,
) -> u32 {
    let mut mask = 0u32;
    for (band, info) in bands {
        let bit = match band {
            Band::Hl => 0u32,
            Band::Lh => 1,
            Band::Hh => 2,
            Band::Ll => continue,
        };
        if rect_hits(
            present,
            info.first_block,
            info.blocks_x,
            info.blocks_y,
            bx0,
            by0,
            bx1,
            by1,
        ) {
            mask |= 1 << bit;
        }
    }
    mask
}

/// Inclusive band-sample span covered by one tile of size `tile_size` along a
/// single axis (after apron extension and edge mirroring).
fn covered_axis_band(tile: u32, tile_size: u32, band_len: u32) -> (u32, u32) {
    let image_len = (2 * band_len) as i32;
    let start = tile as i32 * tile_size as i32 - APRON;
    let end = start + tile_size as i32 + 2 * APRON;
    let (min_b, max_b) = if start >= 0 && end <= image_len {
        ((start as u32) >> 1, ((end - 1) as u32) >> 1)
    } else {
        let mut lo = u32::MAX;
        let mut hi = 0u32;
        for coord in start..end {
            let b = (mirror(coord, image_len) as u32) >> 1;
            lo = lo.min(b);
            hi = hi.max(b);
        }
        (lo, hi)
    };
    let max_coord = band_len.saturating_sub(1);
    (min_b.min(max_coord), max_b.min(max_coord))
}

/// Inclusive block-index span for one tile along a single axis (after apron
/// extension and edge mirroring).
fn covered_axis_blocks(tile: u32, tile_size: u32, band_len: u32, blocks: u32) -> (u32, u32) {
    let (min_b, max_b) = covered_axis_band(tile, tile_size, band_len);
    let max_blk = blocks.saturating_sub(1);
    (
        (min_b / BLOCK_SIZE).min(max_blk),
        (max_b / BLOCK_SIZE).min(max_blk),
    )
}

const NIBBLE_TO_BYTES: [u32; 16] = [
    0x0000_0000,
    0x0000_0001,
    0x0000_0100,
    0x0000_0101,
    0x0001_0000,
    0x0001_0001,
    0x0001_0100,
    0x0001_0101,
    0x0100_0000,
    0x0100_0001,
    0x0100_0100,
    0x0100_0101,
    0x0101_0000,
    0x0101_0001,
    0x0101_0100,
    0x0101_0101,
];

#[inline(always)]
fn band_word(present_bits: &[u64], start: usize, chunk: usize) -> u64 {
    let bit_pos = start + chunk * 64;
    let word_idx = bit_pos >> 6;
    let shift = bit_pos & 63;
    let lo = present_bits[word_idx];
    if shift == 0 {
        lo
    } else {
        let hi = present_bits.get(word_idx + 1).copied().unwrap_or(0);
        (lo >> shift) | (hi << (64 - shift))
    }
}

/// Fills every level's tile-id region in `dst_words`, optionally partitioning
/// YUV420 level-0 luma tile pairs into a 3-way split: full-detail (`mode == 0`)
/// forward from the front of the L0 region, pure-LL (`mode == 1`) backward from
/// the end of the L0 region, and masked (`mode == 2`) forward in `l0_masked_word_offset`.
pub(crate) fn fill_full_ids_masked_partitioned(
    present_bits: &[u64],
    plans: &[MaskedBandSpans],
    full_words: &[u32],
    dst_words: &mut [u32],
    block_masks: &mut Vec<u8>,
    row_bufs: &mut Vec<u8>,
    l0_masked_word_offset: Option<usize>,
) -> L0Partition {
    let mut partition = L0Partition::default();
    for comp in plans {
        let comp_masked_offset = (comp.level == 0 && comp.component == 0)
            .then_some(l0_masked_word_offset)
            .flatten();
        let part = fill_component_masked(
            present_bits,
            comp,
            full_words,
            dst_words,
            block_masks,
            row_bufs,
            comp_masked_offset,
        );
        if comp_masked_offset.is_some() {
            partition = part;
        }
    }
    partition
}

/// One component's region of [`fill_full_ids_masked_partitioned`], written directly
/// in strip order (or partitioned into `[full | ... | ll]` + `masked` when
/// `l0_masked_word_offset` is set).
fn fill_component_masked(
    present_bits: &[u64],
    comp: &MaskedBandSpans,
    full_words: &[u32],
    dst_words: &mut [u32],
    block_masks: &mut Vec<u8>,
    row_bufs: &mut Vec<u8>,
    l0_masked_word_offset: Option<usize>,
) -> L0Partition {
    let z = comp.component;
    let tiles_x = comp.tiles_x as usize;
    let tiles_y = comp.tiles_y as usize;

    if comp.hl_start.is_none() && comp.lh_start.is_none() && comp.hh_start.is_none() {
        if let Some(masked_offset) = l0_masked_word_offset {
            let count = tiles_x * tiles_y;
            debug_assert!(masked_offset >= comp.word_offset + count);
            let (front, back) = dst_words.split_at_mut(masked_offset);
            let out_slice = &mut front[comp.word_offset..comp.word_offset + count];
            let masked_slice = &mut back[..count];
            return fill_ll_only_partitioned(
                out_slice,
                masked_slice,
                tiles_x,
                tiles_y,
                z,
                comp.plane_width,
                comp.plane_height,
            );
        }
        let count = tiles_x * tiles_y;
        let out_slice = &mut dst_words[comp.word_offset..comp.word_offset + count];
        fill_ll_only_strips(out_slice, tiles_x, tiles_y, z);
        return L0Partition {
            full: 0,
            masked: count as u32,
            ll: 0,
        };
    }

    let n_blocks = comp.n_blocks;
    let full_chunks = n_blocks / 64;
    let rem_bits = n_blocks & 63;
    let word_count = n_blocks.div_ceil(64);
    let mut any_bits = 0u64;
    let mut missing_any = 0u64;
    for chunk in 0..word_count {
        let valid_mask = if chunk == full_chunks && rem_bits != 0 {
            (1u64 << rem_bits) - 1
        } else {
            !0u64
        };
        let hl_w = comp
            .hl_start
            .map_or(0, |s| band_word(present_bits, s, chunk))
            & valid_mask;
        let lh_w = comp
            .lh_start
            .map_or(0, |s| band_word(present_bits, s, chunk))
            & valid_mask;
        let hh_w = comp
            .hh_start
            .map_or(0, |s| band_word(present_bits, s, chunk))
            & valid_mask;
        any_bits |= hl_w | lh_w | hh_w;
        missing_any |= valid_mask & !(hl_w & lh_w & hh_w);
    }

    let any = u8::from(any_bits != 0);
    let all = if missing_any == 0 { 7 } else { 0 };
    if any == 0 || all == 7 {
        return fill_component_tiles(
            comp,
            &[],
            any,
            all,
            full_words,
            dst_words,
            row_bufs,
            l0_masked_word_offset,
        );
    }

    if block_masks.len() < n_blocks {
        block_masks.resize(n_blocks, 0);
    }
    let masks = &mut block_masks[..n_blocks];
    for chunk in 0..full_chunks {
        let hl_w = comp
            .hl_start
            .map_or(0, |s| band_word(present_bits, s, chunk));
        let lh_w = comp
            .lh_start
            .map_or(0, |s| band_word(present_bits, s, chunk));
        let hh_w = comp
            .hh_start
            .map_or(0, |s| band_word(present_bits, s, chunk));
        let dst = &mut masks[chunk * 64..chunk * 64 + 64];
        for (k, out4) in dst.chunks_exact_mut(4).enumerate() {
            let s = k * 4;
            let packed = NIBBLE_TO_BYTES[((hl_w >> s) & 0xF) as usize]
                | (NIBBLE_TO_BYTES[((lh_w >> s) & 0xF) as usize] << 1)
                | (NIBBLE_TO_BYTES[((hh_w >> s) & 0xF) as usize] << 2);
            out4.copy_from_slice(&packed.to_le_bytes());
        }
    }
    if rem_bits != 0 {
        let valid_mask = (1u64 << rem_bits) - 1;
        let hl_w = comp
            .hl_start
            .map_or(0, |s| band_word(present_bits, s, full_chunks))
            & valid_mask;
        let lh_w = comp
            .lh_start
            .map_or(0, |s| band_word(present_bits, s, full_chunks))
            & valid_mask;
        let hh_w = comp
            .hh_start
            .map_or(0, |s| band_word(present_bits, s, full_chunks))
            & valid_mask;
        let base = full_chunks * 64;
        let full_quads = rem_bits / 4;
        for k in 0..full_quads {
            let s = k * 4;
            let packed = NIBBLE_TO_BYTES[((hl_w >> s) & 0xF) as usize]
                | (NIBBLE_TO_BYTES[((lh_w >> s) & 0xF) as usize] << 1)
                | (NIBBLE_TO_BYTES[((hh_w >> s) & 0xF) as usize] << 2);
            masks[base + s..base + s + 4].copy_from_slice(&packed.to_le_bytes());
        }
        for b in (full_quads * 4)..rem_bits {
            masks[base + b] = (((hl_w >> b) & 1) as u8)
                | ((((lh_w >> b) & 1) as u8) << 1)
                | ((((hh_w >> b) & 1) as u8) << 2);
        }
    }
    fill_component_tiles(
        comp,
        masks,
        any,
        all,
        full_words,
        dst_words,
        row_bufs,
        l0_masked_word_offset,
    )
}

fn fill_ll_only_strips(out_slice: &mut [u32], tiles_x: usize, tiles_y: usize, z: u32) {
    let mut out_iter = out_slice.iter_mut();
    let z_bits = (z << 28) | (1u32 << 30);
    for strip_y0 in (0..tiles_y).step_by(STRIP_ROWS as usize) {
        let y1 = (strip_y0 + STRIP_ROWS as usize).min(tiles_y);
        for tx in 0..tiles_x {
            let tx_base = ((tx as u32) & 0xFFF) | z_bits;
            for ty in strip_y0..y1 {
                if let Some(dst) = out_iter.next() {
                    *dst = (tx_base | ((ty as u32) << 16)).to_le();
                }
            }
        }
    }
}

fn fill_ll_only_partitioned(
    out_slice: &mut [u32],
    masked_slice: &mut [u32],
    tiles_x: usize,
    tiles_y: usize,
    z: u32,
    plane_width: u32,
    plane_height: u32,
) -> L0Partition {
    let mut out_iter = out_slice.iter_mut();
    let mut masked_iter = masked_slice.iter_mut();
    let mut ll_count = 0usize;
    let mut masked_idx = 0usize;
    let z_bits = z << 28;
    for strip_y0 in (0..tiles_y).step_by(STRIP_ROWS as usize) {
        let y1 = (strip_y0 + STRIP_ROWS as usize).min(tiles_y);
        for tx in 0..tiles_x {
            let tx_u32 = tx as u32;
            let tx_base = (tx_u32 & 0xFFF) | z_bits;
            for ty in strip_y0..y1 {
                let ty_u32 = ty as u32;
                let id_base = tx_base | (ty_u32 << 16);
                if is_interior_l0_tile(tx_u32, ty_u32, plane_width, plane_height) {
                    if let Some(dst) = out_iter.next_back() {
                        *dst = (id_base | (1u32 << 30)).to_le();
                        ll_count += 1;
                    }
                } else if let Some(dst) = masked_iter.next() {
                    *dst = (id_base | (2u32 << 30)).to_le();
                    masked_idx += 1;
                }
            }
        }
    }
    L0Partition {
        full: 0,
        masked: masked_idx as u32,
        ll: ll_count as u32,
    }
}

fn fill_all_active_partitioned(
    out_slice: &mut [u32],
    masked_slice: &mut [u32],
    tiles_x: usize,
    tiles_y: usize,
    z: u32,
    plane_width: u32,
    plane_height: u32,
) -> L0Partition {
    let mut out_iter = out_slice.iter_mut();
    let mut masked_iter = masked_slice.iter_mut();
    let mut full_idx = 0usize;
    let mut masked_idx = 0usize;
    let z_bits = z << 28;
    let border_mask_bits = (2u32 << 30) | (7u32 << 25) | (7u32 << 12);
    for strip_y0 in (0..tiles_y).step_by(STRIP_ROWS as usize) {
        let y1 = (strip_y0 + STRIP_ROWS as usize).min(tiles_y);
        for tx in 0..tiles_x {
            let tx_u32 = tx as u32;
            let tx_base = (tx_u32 & 0xFFF) | z_bits;
            for ty in strip_y0..y1 {
                let ty_u32 = ty as u32;
                let id_base = tx_base | (ty_u32 << 16);
                if is_interior_l0_tile(tx_u32, ty_u32, plane_width, plane_height) {
                    if let Some(dst) = out_iter.next() {
                        *dst = id_base.to_le();
                        full_idx += 1;
                    }
                } else if let Some(dst) = masked_iter.next() {
                    *dst = (id_base | border_mask_bits).to_le();
                    masked_idx += 1;
                }
            }
        }
    }
    L0Partition {
        full: full_idx as u32,
        masked: masked_idx as u32,
        ll: 0,
    }
}

#[inline(always)]
fn pack_quad_tile_fast(tx: u32, base_y_z: u32, mask_left: u8, mask_right: u8) -> u32 {
    let ml = u32::from(mask_left);
    let mr = u32::from(mask_right);
    let is_ll = u32::from((ml | mr) == 0);
    let not_all = u32::from((ml & mr) != 7);
    let not_all_mask = 0u32.wrapping_sub(not_all);
    let kind = is_ll | ((not_all & (is_ll ^ 1)) << 1);
    (tx & 0xFFF) | base_y_z | (kind << 30) | (((ml << 25) | (mr << 12)) & not_all_mask)
}

/// Partitions all-active level-0 Y tiles in `words` into interior full tiles
/// at `comp.word_offset` and border tiles (`tile_mode == 2`, `mask == 7`) at
/// `l0_masked_word_offset`.
pub(crate) fn partition_all_active_l0_y(
    comp: &MaskedBandSpans,
    words: &mut [u32],
    l0_masked_word_offset: usize,
) -> L0Partition {
    let tiles_x = comp.tiles_x as usize;
    let tiles_y = comp.tiles_y as usize;
    let cap = tiles_x * tiles_y;
    debug_assert!(l0_masked_word_offset >= comp.word_offset + cap);
    let (front, back) = words.split_at_mut(l0_masked_word_offset);
    let out_slice = &mut front[comp.word_offset..comp.word_offset + cap];
    let masked_slice = &mut back[..cap];
    fill_all_active_partitioned(
        out_slice,
        masked_slice,
        tiles_x,
        tiles_y,
        comp.component,
        comp.plane_width,
        comp.plane_height,
    )
}

/// Packs a masked level-0 tile id word in little-endian wire/GPU order.
#[inline(always)]
fn pack_masked_l0_tile(tx_base: u32, ty_bits: u32, mask_l: u8, mask_r: u8) -> u32 {
    (tx_base | ty_bits | (2u32 << 30) | (u32::from(mask_l) << 25) | (u32::from(mask_r) << 12))
        .to_le()
}

/// Fills one strip's contiguous block-mask rows by OR-ing each tile row's
/// covered `by0..=by1` rows from `block_masks`.
#[inline(always)]
fn populate_strip_rows(
    strip_rows: &mut [u8],
    block_masks: &[u8],
    y_span_strip: &[[u16; 2]],
    blocks_x: usize,
) {
    for (row_buf, &[by0, by1]) in strip_rows.chunks_exact_mut(blocks_x).zip(y_span_strip) {
        let start = usize::from(by0) * blocks_x;
        if let Some(first_row) = block_masks.get(start..start + blocks_x) {
            row_buf.copy_from_slice(first_row);
        } else {
            row_buf.fill(0);
            continue;
        }
        if by1 > by0 {
            let end = usize::from(by1) * blocks_x + blocks_x;
            if let Some(extra_rows) = block_masks.get(start + blocks_x..end) {
                for src in extra_rows.chunks_exact(blocks_x) {
                    for (d, &s) in row_buf.iter_mut().zip(src) {
                        *d |= s;
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_component_tiles(
    comp: &MaskedBandSpans,
    block_masks: &[u8],
    any: u8,
    all: u8,
    full_words: &[u32],
    dst_words: &mut [u32],
    row_bufs: &mut Vec<u8>,
    l0_masked_word_offset: Option<usize>,
) -> L0Partition {
    let z = comp.component;
    let tiles_x = comp.tiles_x as usize;
    let tiles_y = comp.tiles_y as usize;
    let cap = tiles_x * tiles_y;
    let region_range = comp.word_offset..comp.word_offset + cap;
    if any == 0 {
        if let Some(masked_offset) = l0_masked_word_offset {
            debug_assert!(masked_offset >= comp.word_offset + cap);
            let (front, back) = dst_words.split_at_mut(masked_offset);
            return fill_ll_only_partitioned(
                &mut front[region_range],
                &mut back[..cap],
                tiles_x,
                tiles_y,
                z,
                comp.plane_width,
                comp.plane_height,
            );
        }
        let out_slice = &mut dst_words[region_range];
        fill_ll_only_strips(out_slice, tiles_x, tiles_y, z);
        return L0Partition {
            full: 0,
            masked: cap as u32,
            ll: 0,
        };
    }
    if all == 7 {
        if let Some(masked_offset) = l0_masked_word_offset {
            return partition_all_active_l0_y(comp, dst_words, masked_offset);
        }
        dst_words[region_range.clone()].copy_from_slice(&full_words[region_range]);
        return L0Partition {
            full: cap as u32,
            masked: 0,
            ll: 0,
        };
    }
    let blocks_x = comp.blocks_x as usize;
    let x_half_spans = &comp.x_half_spans;
    let use_fast_row = comp.use_fast_row && blocks_x > 0;
    let needed_row_bytes = STRIP_ROWS as usize * blocks_x;
    if use_fast_row && row_bufs.len() < needed_row_bytes {
        row_bufs.resize(needed_row_bytes, 0);
    }
    let (out_slice, masked_slice): (&mut [u32], &mut [u32]) =
        if let Some(masked_offset) = l0_masked_word_offset {
            debug_assert!(masked_offset >= comp.word_offset + cap);
            let (front, back) = dst_words.split_at_mut(masked_offset);
            (&mut front[region_range], &mut back[..cap])
        } else {
            (&mut dst_words[region_range], &mut [])
        };
    let mut full_idx = 0usize;
    let mut masked_idx = 0usize;
    let mut ll_count = 0usize;
    if use_fast_row {
        let z_bits = z << 28;
        let pw = comp.plane_width;
        let ph = comp.plane_height;
        let y_spans_all = &comp.y_spans[..tiles_y.min(comp.y_spans.len())];
        if l0_masked_word_offset.is_some() {
            debug_assert_eq!(out_slice.len(), cap);
            debug_assert_eq!(masked_slice.len(), cap);
            let mut out_iter = out_slice.iter_mut();
            let mut masked_iter = masked_slice.iter_mut();
            for (strip_idx, y_span_strip) in y_spans_all.chunks(STRIP_ROWS as usize).enumerate() {
                let strip_y0 = strip_idx * STRIP_ROWS as usize;
                let strip_h = y_span_strip.len();
                let strip_rows = &mut row_bufs[..strip_h * blocks_x];
                populate_strip_rows(strip_rows, block_masks, y_span_strip, blocks_x);
                let mut interior_y = [false; STRIP_ROWS as usize];
                for (local_offset, slot) in interior_y.iter_mut().enumerate().take(strip_h) {
                    let ty_u32 = strip_y0 as u32 + local_offset as u32;
                    *slot = ty_u32 >= 1 && (ty_u32 + 1) * TILE_H + (APRON as u32) <= ph;
                }
                for (tx, &[lx0, lx1, rx0, rx1]) in x_half_spans.iter().enumerate() {
                    let max_bx = lx0.max(lx1).max(rx0).max(rx1);
                    if usize::from(max_bx) >= blocks_x {
                        continue;
                    }
                    let (lx0, lx1, rx0, rx1) = (
                        usize::from(lx0),
                        usize::from(lx1),
                        usize::from(rx0),
                        usize::from(rx1),
                    );
                    let tx_u32 = tx as u32;
                    let tx_interior = tx_u32 >= 1 && (tx_u32 + 1) * TILE_W + (APRON as u32) <= pw;
                    let tx_base = (tx_u32 & 0xFFF) | z_bits;
                    if !tx_interior {
                        for (local_offset, row) in strip_rows.chunks_exact(blocks_x).enumerate() {
                            let mask_l = row[lx0] | row[lx1];
                            let mask_r = row[rx0] | row[rx1];
                            let ty_bits = (strip_y0 as u32 + local_offset as u32) << 16;
                            if let Some(dst) = masked_iter.next() {
                                *dst = pack_masked_l0_tile(tx_base, ty_bits, mask_l, mask_r);
                                masked_idx += 1;
                            }
                        }
                        continue;
                    }
                    for ((local_offset, row), &y_interior) in strip_rows
                        .chunks_exact(blocks_x)
                        .enumerate()
                        .zip(interior_y.iter())
                    {
                        let mask_l = row[lx0] | row[lx1];
                        let mask_r = row[rx0] | row[rx1];
                        let ty_bits = (strip_y0 as u32 + local_offset as u32) << 16;
                        if y_interior {
                            if (mask_l & mask_r) == 7 {
                                if let Some(dst) = out_iter.next() {
                                    *dst = (tx_base | ty_bits).to_le();
                                    full_idx += 1;
                                }
                            } else if (mask_l | mask_r) == 0 {
                                if let Some(dst) = out_iter.next_back() {
                                    *dst = (tx_base | ty_bits | (1u32 << 30)).to_le();
                                    ll_count += 1;
                                }
                            } else if let Some(dst) = masked_iter.next() {
                                *dst = pack_masked_l0_tile(tx_base, ty_bits, mask_l, mask_r);
                                masked_idx += 1;
                            }
                        } else if let Some(dst) = masked_iter.next() {
                            *dst = pack_masked_l0_tile(tx_base, ty_bits, mask_l, mask_r);
                            masked_idx += 1;
                        }
                    }
                }
            }
        } else {
            let mut rem_out = out_slice;
            for (strip_idx, y_span_strip) in y_spans_all.chunks(STRIP_ROWS as usize).enumerate() {
                let strip_y0 = strip_idx * STRIP_ROWS as usize;
                let strip_h = y_span_strip.len();
                let strip_rows = &mut row_bufs[..strip_h * blocks_x];
                populate_strip_rows(strip_rows, block_masks, y_span_strip, blocks_x);
                let strip_len = tiles_x * strip_h;
                if rem_out.len() < strip_len {
                    break;
                }
                let (strip_slice, rest_out) = rem_out.split_at_mut(strip_len);
                rem_out = rest_out;
                for ((tx, &[lx0, lx1, rx0, rx1]), col_dst) in x_half_spans
                    .iter()
                    .enumerate()
                    .zip(strip_slice.chunks_exact_mut(strip_h))
                {
                    let max_bx = lx0.max(lx1).max(rx0).max(rx1);
                    if usize::from(max_bx) >= blocks_x {
                        continue;
                    }
                    let (lx0, lx1, rx0, rx1) = (
                        usize::from(lx0),
                        usize::from(lx1),
                        usize::from(rx0),
                        usize::from(rx1),
                    );
                    let tx_u32 = tx as u32;
                    for (local_offset, (dst, row)) in col_dst
                        .iter_mut()
                        .zip(strip_rows.chunks_exact(blocks_x))
                        .enumerate()
                    {
                        let base_y_z = ((strip_y0 as u32 + local_offset as u32) << 16) | z_bits;
                        let mask_l = row[lx0] | row[lx1];
                        let mask_r = row[rx0] | row[rx1];
                        *dst = pack_quad_tile_fast(tx_u32, base_y_z, mask_l, mask_r).to_le();
                    }
                }
            }
        }
    } else if l0_masked_word_offset.is_some() {
        let mut out_iter = out_slice.iter_mut();
        let mut masked_iter = masked_slice.iter_mut();
        for strip_y0 in (0..tiles_y).step_by(STRIP_ROWS as usize) {
            let y1 = (strip_y0 + STRIP_ROWS as usize).min(tiles_y);
            for ty in strip_y0..y1 {
                let [by0, by1] = comp.y_spans[ty];
                let base_y_z = ((ty as u32) << 16) | (z << 28);
                let by_start = usize::from(by0);
                let by_end = usize::from(by1);
                for (tx, &[lx0, lx1, rx0, rx1]) in x_half_spans.iter().enumerate() {
                    let mut mask_l = 0u8;
                    let mut mask_r = 0u8;
                    for by in by_start..=by_end {
                        let row = &block_masks[by * blocks_x..];
                        for bx in lx0..=lx1 {
                            mask_l |= row[usize::from(bx)];
                        }
                        for bx in rx0..=rx1 {
                            mask_r |= row[usize::from(bx)];
                        }
                    }
                    let tx_u32 = tx as u32;
                    let ty_u32 = ty as u32;
                    let tx_base = (tx_u32 & 0xFFF) | base_y_z;
                    if is_interior_l0_tile(tx_u32, ty_u32, comp.plane_width, comp.plane_height) {
                        if (mask_l & mask_r) == 7 {
                            if let Some(dst) = out_iter.next() {
                                *dst = tx_base.to_le();
                                full_idx += 1;
                            }
                        } else if (mask_l | mask_r) == 0 {
                            if let Some(dst) = out_iter.next_back() {
                                *dst = (tx_base | (1u32 << 30)).to_le();
                                ll_count += 1;
                            }
                        } else if let Some(dst) = masked_iter.next() {
                            *dst = pack_masked_l0_tile(tx_base, 0, mask_l, mask_r);
                            masked_idx += 1;
                        }
                    } else if let Some(dst) = masked_iter.next() {
                        *dst = pack_masked_l0_tile(tx_base, 0, mask_l, mask_r);
                        masked_idx += 1;
                    }
                }
            }
        }
    } else {
        let mut strip_base = 0usize;
        for strip_y0 in (0..tiles_y).step_by(STRIP_ROWS as usize) {
            let y1 = (strip_y0 + STRIP_ROWS as usize).min(tiles_y);
            let strip_h = y1 - strip_y0;
            for (local_y, ty) in (strip_y0..y1).enumerate() {
                let [by0, by1] = comp.y_spans[ty];
                let base_y_z = ((ty as u32) << 16) | (z << 28);
                let by_start = usize::from(by0);
                let by_end = usize::from(by1);
                for (tx, &[lx0, lx1, rx0, rx1]) in x_half_spans.iter().enumerate() {
                    let mut mask_l = 0u8;
                    let mut mask_r = 0u8;
                    for by in by_start..=by_end {
                        let row = &block_masks[by * blocks_x..];
                        for bx in lx0..=lx1 {
                            mask_l |= row[usize::from(bx)];
                        }
                        for bx in rx0..=rx1 {
                            mask_r |= row[usize::from(bx)];
                        }
                    }
                    out_slice[strip_base + tx * strip_h + local_y] =
                        pack_quad_tile_fast(tx as u32, base_y_z, mask_l, mask_r).to_le();
                }
            }
            strip_base += tiles_x * strip_h;
        }
    }
    if l0_masked_word_offset.is_some() {
        L0Partition {
            full: full_idx as u32,
            masked: masked_idx as u32,
            ll: ll_count as u32,
        }
    } else {
        L0Partition {
            full: 0,
            masked: cap as u32,
            ll: 0,
        }
    }
}

/// Every tile of `level`, coarse levels included. `skip` is left out of the
/// list (luma at level 1 when that lowpass is built inside the finest level).
pub(crate) fn full_ids(layout: &FrameLayout, level: usize, skip: Option<Component>) -> Vec<u32> {
    let (tiles_x, tiles_y) = tile_grid(layout, level);
    let mut ids = Vec::new();
    for component in Component::ALL {
        if level < layout.finest_level(component) || skip == Some(component) {
            continue;
        }
        let z = component.index() as u32;
        for (x, y) in strip_order(tiles_x, tiles_y) {
            ids.push(pack_tile(x, y, z));
        }
    }
    ids
}

/// Tile lists for the fast inverse transform, one region per level from coarse
/// to fine. Regions start on `align` so each can be bound on its own.
#[cfg(test)]
pub(crate) fn plan_tiles(layout: &FrameLayout, align: u64, fuse_y_l1: bool) -> TilePlan {
    plan_tiles_with_wg128(layout, align, fuse_y_l1, false)
}

pub(crate) fn plan_tiles_with_wg128(
    layout: &FrameLayout,
    align: u64,
    fuse_y_l1: bool,
    wg128_halves: bool,
) -> TilePlan {
    let align = align.max(4);
    let mut offset = 0u64;
    let mut words = Vec::new();
    let mut regions = Vec::with_capacity(DECOMPOSITION_LEVELS);
    let mut counts = Vec::with_capacity(DECOMPOSITION_LEVELS);
    let mut masked_spans = Vec::with_capacity(DECOMPOSITION_LEVELS * 3);
    let half_w = TILE_W / 2;
    for level in (0..DECOMPOSITION_LEVELS).rev() {
        let skip = (fuse_y_l1 && level == 1).then_some(Component::Y);
        let ids = full_ids(layout, level, skip);
        let word_offset_base = (offset / 4) as usize;
        if words.len() < word_offset_base {
            words.resize(word_offset_base, 0);
        }
        words.extend(ids.iter().map(|id| id.to_le()));

        let (band_w, band_h) = layout.level_size(level);
        let (tiles_x, tiles_y) = tile_grid(layout, level);
        let mut comp_word_offset = word_offset_base;
        for component in Component::ALL {
            if level < layout.finest_level(component) || skip == Some(component) {
                continue;
            }
            let hl = layout.band(component, level, Band::Hl);
            let lh = layout.band(component, level, Band::Lh);
            let hh = layout.band(component, level, Band::Hh);
            let (blocks_x, blocks_y, x_half_spans, y_spans) =
                if let Some(ref_band) = hl.or(lh).or(hh) {
                    let bx = ref_band.blocks_x;
                    let by = ref_band.blocks_y;
                    let xs = (0..tiles_x)
                        .map(|tx| {
                            let (lx0, lx1) = covered_axis_blocks(2 * tx, half_w, band_w, bx);
                            let (rx0, rx1) = covered_axis_blocks(2 * tx + 1, half_w, band_w, bx);
                            [lx0 as u16, lx1 as u16, rx0 as u16, rx1 as u16]
                        })
                        .collect();
                    let ys = (0..tiles_y)
                        .map(|ty| {
                            let (by0, by1) = covered_axis_blocks(ty, TILE_H, band_h, by);
                            [by0 as u16, by1 as u16]
                        })
                        .collect();
                    (bx, by, xs, ys)
                } else {
                    (0, 0, Vec::new(), Vec::new())
                };
            let (plane_width, plane_height) = layout.plane_size(component);
            let blocks_x_usize = blocks_x as usize;
            let use_fast_row = blocks_x_usize > 0
                && x_half_spans.iter().all(|&[lx0, lx1, rx0, rx1]| {
                    usize::from(lx1) <= usize::from(lx0) + 1
                        && usize::from(rx1) <= usize::from(rx0) + 1
                        && usize::from(lx0) < blocks_x_usize
                        && usize::from(lx1) < blocks_x_usize
                        && usize::from(rx0) < blocks_x_usize
                        && usize::from(rx1) < blocks_x_usize
                });
            masked_spans.push(MaskedBandSpans {
                word_offset: comp_word_offset,
                level: level as u8,
                component: component.index() as u32,
                tiles_x,
                tiles_y,
                blocks_x,
                n_blocks: blocks_x as usize * blocks_y as usize,
                hl_start: hl.map(|b| b.first_block as usize),
                lh_start: lh.map(|b| b.first_block as usize),
                hh_start: hh.map(|b| b.first_block as usize),
                x_half_spans,
                y_spans,
                plane_width,
                plane_height,
                use_fast_row,
            });
            comp_word_offset += tiles_x as usize * tiles_y as usize;
        }

        // A binding size of zero is not a buffer binding. An empty level still
        // occupies one word and dispatches nothing.
        let cap_words = if wg128_halves && level <= 1 {
            (ids.len() as u64) * 2
        } else {
            ids.len() as u64
        };
        let size = (cap_words * 4).max(4);
        regions.push(TileRegion { offset, size });
        counts.push(ids.len() as u32);
        offset = align_up(offset + size, align);
    }
    let l0_words = counts.last().copied().unwrap_or(0) as u64;
    let l0_masked_size = ((if wg128_halves { l0_words * 2 } else { l0_words }) * 4).max(4);
    let l0_masked_region = TileRegion {
        offset,
        size: l0_masked_size,
    };
    offset = align_up(offset + l0_masked_size, align);
    let l1_masked_region = if wg128_halves && counts.len() >= 2 {
        let l1_words = counts[counts.len() - 2] as u64;
        let l1_masked_size = (l1_words * 2 * 4).max(4);
        let region = TileRegion {
            offset,
            size: l1_masked_size,
        };
        offset = align_up(offset + l1_masked_size, align);
        region
    } else {
        TileRegion { offset: 0, size: 4 }
    };
    let total_words = (offset / 4) as usize;
    if words.len() < total_words {
        words.resize(total_words, 0);
    }
    TilePlan {
        regions,
        l0_masked_region,
        l1_masked_region,
        counts,
        words,
        masked_spans,
    }
}

/// Tiles of `level` whose inputs differ in `changed`. `parent` is the coarser
/// level's output coverage; the coarsest level has none. `skip` is computed
/// into `coverage` and left out of `ids`. `present` is the blocks this frame
/// received. `None` keeps every id in [`pack_tile`] form. `Some` stores a load
/// mode for the fast inverse: a high band with no received block in the
/// window is not loaded.
pub(crate) fn select_tiles(
    layout: &FrameLayout,
    level: usize,
    changed: &[u64],
    parent: Option<&[CompCoverage]>,
    skip: Option<Component>,
    present: Option<&[u64]>,
) -> Selected {
    let (band_w, band_h) = layout.level_size(level);
    let (tiles_x, tiles_y) = tile_grid(layout, level);
    let bands: &[Band] = if level + 1 == DECOMPOSITION_LEVELS {
        Band::ALL.as_slice()
    } else {
        &DETAIL
    };
    let mut ids = Vec::new();
    let mut coverage = Vec::with_capacity(Component::ALL.len());
    for component in Component::ALL {
        if level < layout.finest_level(component) {
            coverage.push(CompCoverage {
                tiles_x: 0,
                tiles_y: 0,
                bits: Vec::new(),
            });
            continue;
        }
        let mut bits = vec![0u64; (tiles_x as usize * tiles_y as usize).div_ceil(64)];
        let info: Vec<(Band, &BandLayout)> = bands
            .iter()
            .filter_map(|band| {
                layout
                    .band(component, level, *band)
                    .map(|info| (*band, info))
            })
            .collect();
        let parent_comp = parent.and_then(|levels| levels.get(component.index()));
        for (tx, ty) in strip_order(tiles_x, tiles_y) {
            let (bx0, by0, bx1, by1) = covered_band(tx, ty, band_w, band_h, 2 * band_w, 2 * band_h);
            let detail = info.iter().any(|(_, band)| {
                rect_hits(
                    changed,
                    band.first_block,
                    band.blocks_x,
                    band.blocks_y,
                    bx0,
                    by0,
                    bx1,
                    by1,
                )
            });
            let from_parent =
                parent_comp.is_some_and(|parent| parent_hits(parent, bx0, by0, bx1, by1));
            if !detail && !from_parent {
                continue;
            }
            let index = ty * tiles_x + tx;
            bits[index as usize / 64] |= 1u64 << (index % 64);
            if skip != Some(component) {
                let id = match present {
                    Some(present) => {
                        let (lx0, lx1) = covered_axis_band(tx * 2, TILE_W / 2, band_w);
                        let (rx0, rx1) = covered_axis_band(tx * 2 + 1, TILE_W / 2, band_w);
                        pack_quad_tile(
                            tx,
                            ty,
                            component.index() as u32,
                            high_band_mask(present, &info, lx0, by0, lx1, by1),
                            high_band_mask(present, &info, rx0, by0, rx1, by1),
                        )
                    }
                    None => pack_tile(tx, ty, component.index() as u32),
                };
                ids.push(id);
            }
        }
        coverage.push(CompCoverage {
            tiles_x,
            tiles_y,
            bits,
        });
    }
    Selected { ids, coverage }
}

pub(crate) fn tile_grid(layout: &FrameLayout, level: usize) -> (u32, u32) {
    let (band_w, band_h) = layout.level_size(level);
    ((2 * band_w).div_ceil(TILE_W), (2 * band_h).div_ceil(TILE_H))
}

/// Inclusive band-coordinate span of the tile's neighbourhood, after mirroring
/// into the image. The lowpass the coarser level wrote uses the same span.
fn covered_band(
    tx: u32,
    ty: u32,
    band_w: u32,
    band_h: u32,
    image_w: u32,
    image_h: u32,
) -> (u32, u32, u32, u32) {
    let tile_x = tx as i32 * TILE_W as i32;
    let tile_y = ty as i32 * TILE_H as i32;
    let x0 = tile_x - APRON;
    let x1 = tile_x + TILE_W as i32 + APRON;
    let y0 = tile_y - APRON;
    let y1 = tile_y + TILE_H as i32 + APRON;
    let interior = x0 >= 0 && x1 <= image_w as i32 && y0 >= 0 && y1 <= image_h as i32;
    let (min_x, max_x, min_y, max_y) = if interior {
        (
            (x0 as u32) >> 1,
            ((x1 - 1) as u32) >> 1,
            (y0 as u32) >> 1,
            ((y1 - 1) as u32) >> 1,
        )
    } else {
        covered_band_edges(x0, x1, y0, y1, image_w, image_h)
    };
    // A neighbourhood that the image cannot contain still has to name a block.
    let max_bx = band_w.saturating_sub(1);
    let max_by = band_h.saturating_sub(1);
    (
        min_x.min(max_bx),
        min_y.min(max_by),
        max_x.min(max_bx),
        max_y.min(max_by),
    )
}

/// Band span of a tile whose apron crosses the picture edge, where samples mirror.
fn covered_band_edges(
    x0: i32,
    x1: i32,
    y0: i32,
    y1: i32,
    image_w: u32,
    image_h: u32,
) -> (u32, u32, u32, u32) {
    let mut min_x = u32::MAX;
    let mut max_x = 0u32;
    let mut min_y = u32::MAX;
    let mut max_y = 0u32;
    for x in x0..x1 {
        let bx = (mirror(x, image_w as i32) as u32) >> 1;
        min_x = min_x.min(bx);
        max_x = max_x.max(bx);
    }
    for y in y0..y1 {
        let by = (mirror(y, image_h as i32) as u32) >> 1;
        min_y = min_y.min(by);
        max_y = max_y.max(by);
    }
    (min_x, max_x, min_y, max_y)
}

#[allow(clippy::too_many_arguments)]
fn rect_hits(
    changed: &[u64],
    first_block: u32,
    blocks_x: u32,
    blocks_y: u32,
    bx0: u32,
    by0: u32,
    bx1: u32,
    by1: u32,
) -> bool {
    if blocks_x == 0 || blocks_y == 0 {
        return false;
    }
    let x0 = (bx0 / BLOCK_SIZE).min(blocks_x - 1);
    let x1 = (bx1 / BLOCK_SIZE).min(blocks_x - 1);
    let y0 = (by0 / BLOCK_SIZE).min(blocks_y - 1);
    let y1 = (by1 / BLOCK_SIZE).min(blocks_y - 1);
    for by in y0..=y1 {
        for bx in x0..=x1 {
            let index = first_block + by * blocks_x + bx;
            if bit(changed, index) {
                return true;
            }
        }
    }
    false
}

fn parent_hits(parent: &CompCoverage, bx0: u32, by0: u32, bx1: u32, by1: u32) -> bool {
    if parent.tiles_x == 0 || parent.tiles_y == 0 {
        return false;
    }
    let x0 = (bx0 / TILE_W).min(parent.tiles_x - 1);
    let x1 = (bx1 / TILE_W).min(parent.tiles_x - 1);
    let y0 = (by0 / TILE_H).min(parent.tiles_y - 1);
    let y1 = (by1 / TILE_H).min(parent.tiles_y - 1);
    for py in y0..=y1 {
        for px in x0..=x1 {
            let index = py * parent.tiles_x + px;
            if bit(&parent.bits, index) {
                return true;
            }
        }
    }
    false
}

fn bit(bits: &[u64], index: u32) -> bool {
    let index = index as usize;
    bits.get(index / 64)
        .is_some_and(|word| word & (1u64 << (index % 64)) != 0)
}

fn mirror(index: i32, n: i32) -> i32 {
    if n <= 1 {
        return 0;
    }
    let mut m = index;
    if m < 0 {
        m = -m;
    }
    if m > n - 1 {
        m = 2 * (n - 1) - m;
    }
    m.clamp(0, n - 1)
}

fn align_up(value: u64, align: u64) -> u64 {
    value.div_ceil(align) * align
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::ChromaSubsampling;

    fn layout_512() -> FrameLayout {
        FrameLayout::new(512, 256, ChromaSubsampling::Yuv420).unwrap()
    }

    fn bitset(block_count: u32, indexes: &[u32]) -> Vec<u64> {
        let mut bits = vec![0u64; (block_count as usize).div_ceil(64)];
        for index in indexes {
            bits[*index as usize / 64] |= 1u64 << (*index % 64);
        }
        bits
    }

    /// `blocks[i] == None` is a block that was not received. The words are the
    /// coefficient payload after the two header words.
    fn frame(blocks: &[Option<&[u32]>], sequence: u8) -> (Vec<u32>, Vec<u32>) {
        let mut offsets = vec![MISSING_BLOCK; blocks.len()];
        let mut payload = Vec::new();
        for (index, block) in blocks.iter().enumerate() {
            let Some(coeffs) = block else {
                continue;
            };
            offsets[index] = payload.len() as u32;
            let words = (2 + coeffs.len()) as u32;
            payload.push((words << 16) | (u32::from(sequence) << 28));
            payload.push((index as u32) << 8);
            payload.extend_from_slice(coeffs);
        }
        (offsets, payload)
    }

    fn watch(cull: &mut PyramidCull, blocks: &[Option<&[u32]>], sequence: u8) -> ChangeSet {
        let (offsets, payload) = frame(blocks, sequence);
        cull.observe_frame(blocks.len() as u32, &offsets, &payload)
    }

    #[test]
    fn repeated_payloads_select_nothing() {
        let mut cull = PyramidCull::default();
        let none = [None, None, None, None];
        let first = watch(&mut cull, &none, 0);
        assert!(first.force_full);
        let second = watch(&mut cull, &none, 1);
        assert!(!second.force_full);
        assert_eq!(second.count, 0);

        let mut blocks = [None, Some(&[7, 8][..]), None, None];
        let changed = watch(&mut cull, &blocks, 2);
        assert!(!changed.force_full);
        assert_eq!(changed.count, 1);
        assert!(bit(&changed.bits, 1));
        assert!(!bit(&changed.bits, 0));

        // The frame counter moved and the coefficients did not.
        let same = watch(&mut cull, &blocks, 3);
        assert_eq!(same.count, 0);
        assert!(!same.force_full);
        blocks[1] = Some(&[7, 9][..]);
        let edited = watch(&mut cull, &blocks, 4);
        assert_eq!(edited.count, 1);
        assert!(bit(&edited.bits, 1));

        // More than half the blocks is a full dispatch: building the tile list
        // costs more than running the level.
        let many = watch(
            &mut cull,
            &[Some(&[1][..]), Some(&[1][..]), Some(&[1][..]), None],
            5,
        );
        assert!(many.force_full);

        cull.forget();
        let after_clear = watch(&mut cull, &none, 6);
        assert!(after_clear.force_full);
    }

    #[test]
    fn one_block_off_the_sample_stays_sparse() {
        let mut cull = PyramidCull::default();
        let blank = vec![None; 64];
        assert!(watch(&mut cull, &blank, 0).force_full);
        let mut blocks = blank.clone();
        // Samples for 64 blocks are the even indexes.
        blocks[1] = Some(&[4, 5][..]);
        let changed = watch(&mut cull, &blocks, 1);
        assert!(!changed.force_full);
        assert_eq!(changed.count, 1);
        assert!(bit(&changed.bits, 1));

        let mut dense = vec![None; 64];
        for block in dense.iter_mut().step_by(2) {
            *block = Some(&[9][..]);
        }
        assert!(watch(&mut cull, &dense, 2).force_full);
    }

    #[test]
    fn a_wide_change_on_a_large_frame_redraws_everything() {
        let mut cull = PyramidCull::default();
        let blank = vec![None; 2048];
        assert!(watch(&mut cull, &blank, 0).force_full);

        let mut few = blank.clone();
        for block in few.iter_mut().take(10) {
            *block = Some(&[1][..]);
        }
        let sparse = watch(&mut cull, &few, 1);
        assert!(!sparse.force_full);
        assert_eq!(sparse.count, 10);

        let mut many = blank;
        for block in many.iter_mut().take(200) {
            *block = Some(&[2][..]);
        }
        assert!(watch(&mut cull, &many, 2).force_full);
    }

    #[test]
    fn one_detail_block_marks_nearby_tiles_only() {
        let layout = layout_512();
        let hl = layout.band(Component::Y, 0, Band::Hl).unwrap();
        // Block (0, 0) of luma's finest horizontal detail.
        let block = hl.first_block;
        let changed = bitset(layout.block_count(), &[block]);
        let selected = select_tiles(&layout, 0, &changed, None, None, None);
        let (tiles_x, tiles_y) = tile_grid(&layout, 0);

        assert!(selected.ids.contains(&pack_tile(0, 0, 0)));
        assert!(selected.ids.contains(&pack_tile(1, 1, 0)));
        // Tile (6, 5) sits inside the picture and its neighbourhood does not
        // reach block (0, 0).
        assert!(!selected.ids.contains(&pack_tile(6, 5, 0)));
        assert!(selected.ids.len() < (tiles_x * tiles_y) as usize);
        assert!(selected.coverage[1].bits.is_empty());
    }

    #[test]
    fn a_coarse_change_reaches_the_finest_level() {
        let layout = FrameLayout::new(3840, 2160, ChromaSubsampling::Yuv420).unwrap();
        let ll = layout.band(Component::Y, 4, Band::Ll).unwrap();
        let changed = bitset(layout.block_count(), &[ll.first_block]);
        let mut parent = None;
        let mut finest = None;
        for level in (0..DECOMPOSITION_LEVELS).rev() {
            let selected = select_tiles(&layout, level, &changed, parent.as_deref(), None, None);
            parent = Some(selected.coverage);
            if level == 0 {
                finest = Some(selected.ids);
            }
        }
        let ids = finest.expect("finest level");
        let (tiles_x, tiles_y) = tile_grid(&layout, 0);
        assert!(ids.contains(&pack_tile(0, 0, 0)));
        assert!(ids.len() < (tiles_x * tiles_y) as usize);
    }

    #[test]
    fn skipped_luma_stays_in_the_parent_coverage() {
        let layout = FrameLayout::new(3840, 2160, ChromaSubsampling::Yuv420).unwrap();
        let hl = layout.band(Component::Y, 1, Band::Hl).unwrap();
        let changed = bitset(layout.block_count(), &[hl.first_block]);
        let level1 = select_tiles(&layout, 1, &changed, None, Some(Component::Y), None);
        assert!(level1.ids.iter().all(|id| id >> 28 != 0));
        assert!(bit(&level1.coverage[0].bits, 0));

        let level0 = select_tiles(&layout, 0, &changed, Some(&level1.coverage), None, None);
        assert!(level0.ids.contains(&pack_tile(0, 0, 0)));
        assert!(level0.ids.iter().all(|id| id >> 28 == 0));
    }

    #[test]
    fn sparse_tiles_record_which_high_bands_are_present() {
        let layout = layout_512();
        let y = Component::Y;
        let hl = layout.band(y, 0, Band::Hl).unwrap().first_block;
        let lh = layout.band(y, 0, Band::Lh).unwrap().first_block;
        let hh = layout.band(y, 0, Band::Hh).unwrap().first_block;
        let changed = bitset(layout.block_count(), &[hl]);

        let absent = vec![0u64; (layout.block_count() as usize).div_ceil(64)];
        let empty = select_tiles(&layout, 0, &changed, None, None, Some(&absent));
        let ll_only = empty
            .ids
            .iter()
            .copied()
            .find(|id| id & 0xFFF == 0 && (id >> 16) & 0x1FF == 0)
            .expect("tile (0, 0)");
        assert_eq!(ll_only >> 30, 1);
        assert_eq!((ll_only >> 28) & 3, 0);
        assert_eq!((ll_only >> 25) & 7, 0);
        assert_eq!((ll_only >> 12) & 7, 0);

        let hl_only = bitset(layout.block_count(), &[hl]);
        let mixed = select_tiles(&layout, 0, &changed, None, None, Some(&hl_only));
        let mixed_id = mixed
            .ids
            .iter()
            .copied()
            .find(|id| id & 0xFFF == 0 && (id >> 16) & 0x1FF == 0)
            .expect("tile (0, 0)");
        assert_eq!(mixed_id >> 30, 2);
        assert_eq!((mixed_id >> 25) & 7, 1);
        assert_eq!((mixed_id >> 12) & 7, 1);

        let all = bitset(layout.block_count(), &[hl, lh, hh]);
        let active = select_tiles(&layout, 0, &all, None, None, Some(&all));
        assert!(active.ids.contains(&pack_tile(0, 0, 0)));
    }

    #[test]
    fn full_lists_leave_fused_luma_out_of_level_one() {
        let layout = FrameLayout::new(3840, 2160, ChromaSubsampling::Yuv420).unwrap();
        let plan = plan_tiles(&layout, 256, true);
        assert_eq!(plan.regions.len(), DECOMPOSITION_LEVELS);
        assert_eq!(plan.counts.len(), DECOMPOSITION_LEVELS);
        // Coarse to fine: index 3 is level 1, index 4 is level 0.
        let level1 = &plan.counts[3];
        let (tiles_x, tiles_y) = tile_grid(&layout, 1);
        assert_eq!(*level1, tiles_x * tiles_y * 2);
        let level0 = plan.counts[4];
        let (x0, y0) = tile_grid(&layout, 0);
        assert_eq!(level0, x0 * y0);
        for region in &plan.regions {
            assert_eq!(region.offset % 256, 0);
        }
        assert!(!plan.words.is_empty());
    }

    #[test]
    fn interior_tiles_cover_the_same_band_as_the_mirror_walk() {
        for (width, height) in [(3840, 2160), (1920, 1080), (64, 64), (40, 48)] {
            let layout = FrameLayout::new(width, height, ChromaSubsampling::Yuv420).unwrap();
            for level in 0..DECOMPOSITION_LEVELS {
                let (band_w, band_h) = layout.level_size(level);
                let (tiles_x, tiles_y) = tile_grid(&layout, level);
                for ty in 0..tiles_y {
                    for tx in 0..tiles_x {
                        let fast = covered_band(tx, ty, band_w, band_h, 2 * band_w, 2 * band_h);
                        let tile_x = tx as i32 * TILE_W as i32;
                        let tile_y = ty as i32 * TILE_H as i32;
                        let slow = covered_band_edges(
                            tile_x - APRON,
                            tile_x + TILE_W as i32 + APRON,
                            tile_y - APRON,
                            tile_y + TILE_H as i32 + APRON,
                            2 * band_w,
                            2 * band_h,
                        );
                        let max_bx = band_w.saturating_sub(1);
                        let max_by = band_h.saturating_sub(1);
                        let slow = (
                            slow.0.min(max_bx),
                            slow.2.min(max_by),
                            slow.1.min(max_bx),
                            slow.3.min(max_by),
                        );
                        assert_eq!(fast, slow, "{width}x{height} L{level} tile {tx},{ty}");
                    }
                }
            }
        }
    }

    #[test]
    fn mirror_matches_the_shader() {
        assert_eq!(mirror(-1, 10), 1);
        assert_eq!(mirror(-4, 10), 4);
        assert_eq!(mirror(10, 10), 8);
        assert_eq!(mirror(3, 10), 3);
    }

    #[test]
    fn clearing_before_every_frame_takes_no_snapshot() {
        let mut cull = PyramidCull::default();
        let blocks = 128u32;
        let offsets: Vec<u32> = (0..blocks).map(|i| i * 2).collect();
        let payload: Vec<u32> = (0..blocks).flat_map(|i| [0x0001_0000 | i, i]).collect();

        for frame in 0..4 {
            cull.forget();
            let change = cull.observe_frame(blocks, &offsets, &payload);
            assert!(change.force_full);
            if frame >= 2 {
                assert!(cull.payload.is_empty(), "frame {frame} copied the payload");
            }
            // The first two frames cannot tell yet; drop their snapshots.
            cull.payload.clear();
        }

        // Without a clear, the next frame takes the snapshot and the one after culls.
        assert!(cull.observe_frame(blocks, &offsets, &payload).force_full);
        assert!(!cull.payload.is_empty());
        let settled = cull.observe_frame(blocks, &offsets, &payload);
        assert!(!settled.force_full);
        assert_eq!(settled.count, 0);
    }

    #[test]
    fn sustained_motion_recovers_static_cull() {
        let mut cull = PyramidCull::default();
        let blocks = 128u32;
        let offsets: Vec<u32> = (0..blocks).map(|i| i * 2).collect();
        let make_payload = |tag: u32| -> Vec<u32> {
            (0..blocks)
                .flat_map(|i| [0x0001_0000 | (i + tag), tag ^ i])
                .collect()
        };

        // Initial frame + 3 consecutive dense frames enter the lightweight
        // fingerprint path without retaining the full payload copy.
        assert!(
            cull.observe_frame(blocks, &offsets, &make_payload(0))
                .force_full
        );
        assert!(
            cull.observe_frame(blocks, &offsets, &make_payload(1))
                .force_full
        );
        assert!(
            cull.observe_frame(blocks, &offsets, &make_payload(2))
                .force_full
        );
        assert!(
            cull.observe_frame(blocks, &offsets, &make_payload(3))
                .force_full
        );
        assert!(!cull.have_full_history);

        // Stepping to p4 is still a dense motion change; the first repeated p4
        // sees stillness and snapshots full history, and the next p4 culls.
        let p4 = make_payload(4);
        assert!(cull.observe_frame(blocks, &offsets, &p4).force_full);
        assert!(!cull.have_full_history);
        assert!(cull.observe_frame(blocks, &offsets, &p4).force_full);
        assert!(cull.have_full_history);
        let settle = cull.observe_frame(blocks, &offsets, &p4);
        assert!(!settle.force_full);
        assert_eq!(settle.count, 0);
    }

    fn offsets_to_presence_bits(offsets: &[u32]) -> Vec<u64> {
        let mut bits = vec![0u64; offsets.len().div_ceil(64)];
        for (i, &off) in offsets.iter().enumerate() {
            if off != MISSING_BLOCK {
                bits[i >> 6] |= 1u64 << (i & 63);
            }
        }
        bits
    }

    fn fill_full_ids_masked(
        offsets: &[u32],
        plans: &[MaskedBandSpans],
        full_words: &[u32],
        dst_words: &mut [u32],
        block_masks: &mut Vec<u8>,
    ) {
        let bits = offsets_to_presence_bits(offsets);
        let mut row_bufs = Vec::new();
        fill_full_ids_masked_partitioned(
            &bits,
            plans,
            full_words,
            dst_words,
            block_masks,
            &mut row_bufs,
            None,
        );
    }

    #[test]
    fn fast_row_or_masks_match_pack_quad_tile() {
        let layout = FrameLayout::new(3840, 2160, ChromaSubsampling::Yuv420).unwrap();
        let plan = plan_tiles(&layout, 256, false);
        let mut offsets = vec![MISSING_BLOCK; layout.block_count() as usize];
        let mut masks = Vec::new();
        let mut out_a = vec![0u32; plan.words.len()];
        // Spot-check partial presence across HL0 and HH1 blocks.
        let hl0 = layout.band(Component::Y, 0, Band::Hl).unwrap();
        let hh1 = layout.band(Component::Cb, 1, Band::Hh).unwrap();
        offsets[hl0.first_block as usize] = 0;
        offsets[hh1.first_block as usize + hh1.blocks_x as usize + 1] = 0;
        fill_full_ids_masked(
            &offsets,
            &plan.masked_spans,
            &plan.words,
            &mut out_a,
            &mut masks,
        );

        // First L0 Y tile touches block (0, 0) in HL0 -> both halves have HL (mask 1).
        let l0_start = (plan.regions[4].offset / 4) as usize;
        assert_eq!(out_a[l0_start], pack_quad_tile(0, 0, 0, 1, 1));
        // Far tile at L0 Y has no high bands -> mode 1 (ll_only).
        assert_eq!(
            out_a[l0_start + 59 * STRIP_ROWS as usize],
            pack_quad_tile(59, 0, 0, 0, 0)
        );
    }

    #[test]
    fn partitioned_l0_y_covers_exact_same_tiles_as_unpartitioned() {
        let layout = FrameLayout::new(3840, 2160, ChromaSubsampling::Yuv420).unwrap();
        let plan = plan_tiles(&layout, 256, false);
        let mut offsets = vec![MISSING_BLOCK; layout.block_count() as usize];
        // Block (0, 0) covers border full tiles (which route to `masked`), and
        // block (1, 1) covers interior full tile(s) (which route to `full`).
        // Additional HL-only block -> masked tile(s), remaining tiles -> pure-LL.
        for band in [Band::Hl, Band::Lh, Band::Hh] {
            let info = layout.band(Component::Y, 0, band).unwrap();
            offsets[info.first_block as usize] = 0;
            offsets[info.first_block as usize + info.blocks_x as usize + 1] = 0;
        }
        let hl0 = layout.band(Component::Y, 0, Band::Hl).unwrap();
        offsets[hl0.first_block as usize + hl0.blocks_x as usize + 5] = 0;

        let mut masks = Vec::new();
        let mut row_bufs = Vec::new();
        let mut plain = vec![0u32; plan.words.len()];
        let mut partitioned = vec![0u32; plan.words.len()];
        let l0_masked_start = (plan.l0_masked_region.offset / 4) as usize;
        fill_full_ids_masked(
            &offsets,
            &plan.masked_spans,
            &plan.words,
            &mut plain,
            &mut masks,
        );
        let bits = offsets_to_presence_bits(&offsets);
        let part = fill_full_ids_masked_partitioned(
            &bits,
            &plan.masked_spans,
            &plan.words,
            &mut partitioned,
            &mut masks,
            &mut row_bufs,
            Some(l0_masked_start),
        );
        let l0_start = (plan.regions[4].offset / 4) as usize;
        let l0_count = plan.counts[4] as usize;
        assert_eq!(
            part.full as usize + part.masked as usize + part.ll as usize,
            l0_count
        );
        assert!(part.full > 0 && part.masked > 0 && part.ll > 0);
        for &id in &partitioned[l0_start..l0_start + part.full as usize] {
            let raw = u32::from_le(id);
            assert_eq!(raw >> 30, 0);
            assert!(is_interior_l0_tile(
                raw & 0xFFF,
                (raw >> 16) & 0x1FF,
                3840,
                2160
            ));
        }
        for &id in &partitioned[l0_masked_start..l0_masked_start + part.masked as usize] {
            assert_eq!(u32::from_le(id) >> 30, 2);
        }
        for k in 0..part.ll as usize {
            let raw = u32::from_le(partitioned[l0_start + l0_count - 1 - k]);
            assert_eq!(raw >> 30, 1);
            assert!(is_interior_l0_tile(
                raw & 0xFFF,
                (raw >> 16) & 0x1FF,
                3840,
                2160
            ));
        }
        let decode_tile = |id: u32| -> (u32, u32, u32, u32, u32) {
            let raw = u32::from_le(id);
            let tx = raw & 0xFFF;
            let ty = (raw >> 16) & 0x1FF;
            let comp = (raw >> 28) & 3;
            let (ml, mr) = match raw >> 30 {
                0 => (7, 7),
                1 => (0, 0),
                2 => ((raw >> 25) & 7, (raw >> 12) & 7),
                mode => panic!("unexpected tile mode {mode}"),
            };
            (tx, ty, comp, ml, mr)
        };
        let mut a: Vec<_> = plain[l0_start..l0_start + l0_count]
            .iter()
            .copied()
            .map(decode_tile)
            .collect();
        let mut b = Vec::with_capacity(l0_count);
        b.extend(
            partitioned[l0_start..l0_start + part.full as usize]
                .iter()
                .copied()
                .map(decode_tile),
        );
        b.extend(
            partitioned[l0_masked_start..l0_masked_start + part.masked as usize]
                .iter()
                .copied()
                .map(decode_tile),
        );
        b.extend(
            partitioned[l0_start + l0_count - part.ll as usize..l0_start + l0_count]
                .iter()
                .copied()
                .map(decode_tile),
        );
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b);

        let (tiles_x, tiles_y) = tile_grid(&layout, 0);
        let interior_count = (0..tiles_y)
            .flat_map(|ty| (0..tiles_x).map(move |tx| (tx, ty)))
            .filter(|&(tx, ty)| is_interior_l0_tile(tx, ty, 3840, 2160))
            .count();
        let border_count = l0_count - interior_count;

        // When every L0 Y detail block is present, interior tiles land in `full`
        // and border tiles route to `masked`.
        for band in [Band::Hl, Band::Lh, Band::Hh] {
            let info = layout.band(Component::Y, 0, band).unwrap();
            let start = info.first_block as usize;
            let count = (info.blocks_x * info.blocks_y) as usize;
            offsets[start..start + count].fill(0);
        }
        let full_bits = offsets_to_presence_bits(&offsets);
        let full_part = fill_full_ids_masked_partitioned(
            &full_bits,
            &plan.masked_spans,
            &plan.words,
            &mut partitioned,
            &mut masks,
            &mut row_bufs,
            Some(l0_masked_start),
        );
        assert_eq!(full_part.full as usize, interior_count);
        assert_eq!(full_part.masked as usize, border_count);
        assert_eq!(full_part.ll, 0);

        // When no L0 Y detail block is present, interior tiles land in `ll`
        // and border tiles route to `masked` with mask == 0.
        for band in [Band::Hl, Band::Lh, Band::Hh] {
            let info = layout.band(Component::Y, 0, band).unwrap();
            let start = info.first_block as usize;
            let count = (info.blocks_x * info.blocks_y) as usize;
            offsets[start..start + count].fill(MISSING_BLOCK);
        }
        let ll_bits = offsets_to_presence_bits(&offsets);
        let ll_part = fill_full_ids_masked_partitioned(
            &ll_bits,
            &plan.masked_spans,
            &plan.words,
            &mut partitioned,
            &mut masks,
            &mut row_bufs,
            Some(l0_masked_start),
        );
        assert_eq!(ll_part.full, 0);
        assert_eq!(ll_part.masked as usize, border_count);
        assert_eq!(ll_part.ll as usize, interior_count);
    }

    #[test]
    fn presence_bitset_masked_matches_offsets_across_arbitrary_band_alignments() {
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u64 = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // Test arbitrary non-multiple-of-64 band starts and block counts, including partial bands.
        for start_offset in [0usize, 1, 31, 61, 63, 64, 65, 127] {
            for n_blocks in [1usize, 3, 4, 7, 63, 64, 65, 130] {
                let total_bits = start_offset + n_blocks * 3 + 17;
                let mut offsets = vec![MISSING_BLOCK; total_bits];
                let mut expected_masks = vec![0u8; n_blocks];
                let hl_start = start_offset;
                let lh_start = start_offset + n_blocks + 3;
                let hh_start = start_offset + 2 * n_blocks + 7;
                for i in 0..n_blocks {
                    let r = next_u64();
                    let h = (r & 1) != 0;
                    let l = (r & 2) != 0;
                    let hh = (r & 4) != 0;
                    if h {
                        offsets[hl_start + i] = 0;
                    }
                    if l {
                        offsets[lh_start + i] = 0;
                    }
                    if hh {
                        offsets[hh_start + i] = 0;
                    }
                    expected_masks[i] = u8::from(h) | (u8::from(l) << 1) | (u8::from(hh) << 2);
                }

                let bits = offsets_to_presence_bits(&offsets);
                let plan_full = vec![MaskedBandSpans {
                    word_offset: 0,
                    level: 0,
                    component: 0,
                    tiles_x: 1,
                    tiles_y: 1,
                    blocks_x: 1,
                    n_blocks,
                    hl_start: Some(hl_start),
                    lh_start: Some(lh_start),
                    hh_start: Some(hh_start),
                    x_half_spans: vec![[0, 0, 0, 0]],
                    y_spans: vec![[0, 0]],
                    plane_width: 64,
                    plane_height: 32,
                    use_fast_row: true,
                }];
                let full_words = vec![pack_quad_tile(0, 0, 0, 7, 7)];
                let mut dst_bits = vec![0u32; 2];
                let mut masks = Vec::new();
                let mut row_bufs = Vec::new();
                fill_full_ids_masked_partitioned(
                    &bits,
                    &plan_full,
                    &full_words,
                    &mut dst_bits,
                    &mut masks,
                    &mut row_bufs,
                    None,
                );
                let expected_any = expected_masks.iter().fold(0u8, |acc, &m| acc | m);
                let expected_all = expected_masks.iter().fold(7u8, |acc, &m| acc & m);
                let expected_word = if expected_any == 0 {
                    pack_quad_tile(0, 0, 0, 0, 0).to_le()
                } else if expected_all == 7 {
                    full_words[0]
                } else {
                    assert_eq!(&masks[..n_blocks], &expected_masks[..n_blocks]);
                    let m = u32::from(expected_masks[0]);
                    pack_quad_tile(0, 0, 0, m, m).to_le()
                };
                assert_eq!(
                    dst_bits[0], expected_word,
                    "start={start_offset} n_blocks={n_blocks}"
                );
            }
        }

        // Also test a realistic 1920x1080 YUV420 layout with mixed sparse/full/empty bands and L0 partition.
        let layout = FrameLayout::new(1920, 1080, ChromaSubsampling::Yuv420).unwrap();
        let plan = plan_tiles(&layout, 256, false);
        let l0_masked_start = (plan.l0_masked_region.offset / 4) as usize;
        let mut offsets = vec![MISSING_BLOCK; layout.block_count() as usize];
        for (i, off) in offsets.iter_mut().enumerate() {
            if (next_u64() & 3) != 0 {
                *off = i as u32;
            }
        }
        // Force L1 Y all present and L2 Cb empty to cover all three branches in one layout.
        for band in [Band::Hl, Band::Lh, Band::Hh] {
            let l1_y = layout.band(Component::Y, 1, band).unwrap();
            let start = l1_y.first_block as usize;
            offsets[start..start + l1_y.block_count() as usize].fill(0);
            if let Some(l2_cb) = layout.band(Component::Cb, 2, band) {
                let s = l2_cb.first_block as usize;
                offsets[s..s + l2_cb.block_count() as usize].fill(MISSING_BLOCK);
            }
        }

        let reference_masked = |offsets: &[u32]| -> (Vec<u32>, L0Partition) {
            let mut out = vec![0u32; plan.words.len()];
            let mut part = L0Partition::default();
            let mut row_bufs = Vec::new();
            for comp in &plan.masked_spans {
                let comp_masked =
                    (comp.level == 0 && comp.component == 0).then_some(l0_masked_start);
                let mut block_masks = vec![0u8; comp.n_blocks];
                let mut any = 0u8;
                let mut all = if comp.hl_start.is_some()
                    && comp.lh_start.is_some()
                    && comp.hh_start.is_some()
                {
                    7u8
                } else {
                    0u8
                };
                for i in 0..comp.n_blocks {
                    let h = comp
                        .hl_start
                        .is_some_and(|s| offsets[s + i] != MISSING_BLOCK);
                    let l = comp
                        .lh_start
                        .is_some_and(|s| offsets[s + i] != MISSING_BLOCK);
                    let hh = comp
                        .hh_start
                        .is_some_and(|s| offsets[s + i] != MISSING_BLOCK);
                    let m = u8::from(h) | (u8::from(l) << 1) | (u8::from(hh) << 2);
                    any |= m;
                    all &= m;
                    block_masks[i] = m;
                }
                let p = fill_component_tiles(
                    comp,
                    &block_masks,
                    any,
                    all,
                    &plan.words,
                    &mut out,
                    &mut row_bufs,
                    comp_masked,
                );
                if comp_masked.is_some() {
                    part = p;
                }
            }
            (out, part)
        };

        let (expected_words, expected_part) = reference_masked(&offsets);
        let bits = offsets_to_presence_bits(&offsets);
        let mut actual_words = vec![0u32; plan.words.len()];
        let mut masks = Vec::new();
        let mut row_bufs = Vec::new();
        let actual_part = fill_full_ids_masked_partitioned(
            &bits,
            &plan.masked_spans,
            &plan.words,
            &mut actual_words,
            &mut masks,
            &mut row_bufs,
            Some(l0_masked_start),
        );
        assert_eq!(actual_part.full, expected_part.full);
        assert_eq!(actual_part.masked, expected_part.masked);
        assert_eq!(actual_part.ll, expected_part.ll);
        assert_eq!(actual_words, expected_words);
    }
}
