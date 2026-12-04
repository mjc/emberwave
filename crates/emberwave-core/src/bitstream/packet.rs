//! Collecting the blocks of a frame from packets.
//!
//! This is the part of decoding that runs on the CPU in the original
//! implementation. It turns a stream of packets into the two flat arrays the
//! dequantisation stage consumes: a table with the position of every 32x32
//! block in the payload, and the payload words themselves. The behaviour
//! follows upstream's `Decoder::push_packet` (sequence handling, first copy of
//! a duplicate block wins) with one deliberate difference: upstream starts the
//! new frame as soon as a header of a newer frame arrives and validates it
//! afterwards, so a corrupt packet can discard the frame being assembled.
//! Here a header or block is validated first, and one that is rejected changes
//! nothing.

use super::block::BlockStructure;
use super::consts::{
    DECOMPOSITION_LEVELS, HEADER_BYTES, SEQUENCE_COUNT_MASK, SEQUENCE_MAX_FORWARD_DISTANCE,
};
use super::error::Error;
use super::header::{BlockHeader, Header, SequenceHeader, peek_sequence, read_words};
use super::layout::{Band, Component, FrameLayout};

/// First word of an RTP packetization padding record (`8 + 4 * word1` bytes to skip).
const PADDING_RECORD_MARKER: u32 = u32::MAX;

/// Value in the block offset table for a block that has not been received.
pub const MISSING_BLOCK: u32 = u32::MAX;

/// Zero words kept immediately past the active payload so GPU reads past the
/// last block remain deterministic without a separate upload write.
pub(crate) const PAYLOAD_PADDING_WORDS: usize = 4;

/// Default number of coarse bands that must be complete before a partial
/// frame may be decoded (the next-to-final LL band).
///
/// Source: upstream `Decoder::decode_is_ready`.
pub const DEFAULT_PRISTINE_BANDS: usize = 2;

/// Default fraction of the announced blocks that must have arrived before a
/// partial frame may be decoded.
///
/// Source: upstream `Decoder::decode_is_ready`.
pub const DEFAULT_MINIMUM_PACKET_RATIO: f32 = 0.9;

/// How a sequence number relates to the frame being assembled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Freshness {
    /// Belongs to an older frame: ignore.
    Stale,
    /// Belongs to the frame being assembled.
    Same,
    /// Starts a new frame (or is the very first packet).
    Newer,
}

/// Caller-owned payload slice (such as a persistently mapped cached-UMA buffer)
/// that [`FrameAssembler`] writes directly into while the current frame fits.
#[cfg_attr(not(all(feature = "gpu", target_endian = "little")), allow(dead_code))]
pub(crate) struct DirectPayloadTarget<'a> {
    pub words: &'a mut [u32],
    /// Whether `words[..payload_len]` currently holds the active frame's payload
    /// (`true`), or becomes active once `restart()` resets `payload_len` to 0
    /// (`false`). Cleared to `false` if the frame spills into `Vec<u32>`.
    pub active: &'a mut bool,
}

/// Assembles the blocks of one frame at a time from packets.
#[derive(Debug, Clone)]
pub struct FrameAssembler {
    layout: FrameLayout,
    block_offsets: Vec<u32>,
    /// The indices of the blocks in `block_offsets`, in the order they came:
    /// a new frame resets those slots alone, so that a stream of tiny blocks
    /// of ever newer frames costs no more than their bytes. Once a frame fills
    /// at least a quarter of `block_offsets`, `filled_dense` switches `clear()`
    /// to a bulk `fill(MISSING_BLOCK)` while keeping `filled` populated for
    /// callers such as `FrameView::filled()`.
    filled: Vec<u32>,
    filled_dense: bool,
    /// Stored block words; [`padded_payload`](Self::padded_payload) appends
    /// [`PAYLOAD_PADDING_WORDS`] trailing zero words before GPU upload.
    payload: Vec<u32>,
    payload_len: usize,
    received_blocks: u32,
    total_blocks: u32,
    last_sequence: Option<u8>,
    frame_decoded: bool,
    start_of_frame: Option<SequenceHeader>,
    span_scratch: Vec<u8>,
}

impl FrameAssembler {
    /// Creates an assembler for frames with the given layout.
    pub fn new(layout: FrameLayout) -> Self {
        let block_count = layout.block_count();
        let initial_payload_words = if block_count >= 1024 {
            (block_count as usize * 8).min(64 * 1024)
        } else {
            PAYLOAD_PADDING_WORDS
        };
        let payload = Vec::with_capacity(initial_payload_words);
        Self {
            block_offsets: vec![MISSING_BLOCK; block_count as usize],
            filled: Vec::new(),
            filled_dense: false,
            payload,
            payload_len: 0,
            received_blocks: 0,
            total_blocks: block_count,
            last_sequence: None,
            frame_decoded: false,
            start_of_frame: None,
            span_scratch: Vec::new(),
            layout,
        }
    }

    /// The layout frames are assembled for.
    pub fn layout(&self) -> &FrameLayout {
        &self.layout
    }

    /// Drops everything received so far. Allocated memory is kept.
    pub fn clear(&mut self) {
        if self.filled_dense {
            self.block_offsets.fill(MISSING_BLOCK);
            self.filled_dense = false;
        } else {
            for &index in &self.filled {
                self.block_offsets[index as usize] = MISSING_BLOCK;
            }
        }
        self.filled.clear();
        self.payload_len = 0;
        self.received_blocks = 0;
        self.total_blocks = self.layout.block_count();
        self.last_sequence = None;
        self.frame_decoded = false;
        self.start_of_frame = None;
    }

    /// Number of distinct blocks received for the current frame.
    pub fn received_blocks(&self) -> u32 {
        self.received_blocks
    }

    /// Number of blocks the current frame is announced to have.
    ///
    /// Before a start of frame header arrives this is the number of blocks
    /// the layout can hold.
    pub fn total_blocks(&self) -> u32 {
        self.total_blocks
    }

    /// Sequence number (modulo 8) of the frame being assembled.
    pub fn sequence(&self) -> Option<u8> {
        self.last_sequence
    }

    /// The most recent start of frame header of the current frame.
    pub fn start_of_frame(&self) -> Option<&SequenceHeader> {
        self.start_of_frame.as_ref()
    }

    fn reserve_payload_bytes(&mut self, bytes: usize, direct_active: bool) {
        #[cfg(all(feature = "gpu", target_endian = "little"))]
        if !direct_active {
            let reserve_words = self.payload_len + bytes / 4;
            if reserve_words > self.payload.len() {
                self.payload.resize(reserve_words, 0);
            }
        }
        #[cfg(not(all(feature = "gpu", target_endian = "little")))]
        let _ = (bytes, direct_active);
    }

    fn update_filled_dense(&mut self) {
        if !self.filled_dense && self.filled.len() * 4 >= self.block_offsets.len() {
            self.filled_dense = true;
        }
    }

    /// Feeds one packet: a start of frame header and/or any number of whole
    /// blocks back to back.
    ///
    /// Packets of an older frame are ignored. A packet of a newer frame
    /// discards what was collected so far. Blocks that were already received
    /// are ignored.
    ///
    /// A header or block that is rejected changes nothing, even if it belongs
    /// to a newer frame; blocks of the same packet that came before it are
    /// kept.
    pub fn push_packet(&mut self, data: &[u8]) -> Result<(), Error> {
        self.reserve_payload_bytes(data.len(), false);
        let result = self.push_packet_inner(data, &mut None);
        self.update_filled_dense();
        result
    }

    #[cfg(all(feature = "gpu", target_endian = "little"))]
    pub(crate) fn push_packet_direct(
        &mut self,
        data: &[u8],
        direct: DirectPayloadTarget<'_>,
    ) -> Result<(), Error> {
        self.reserve_payload_bytes(data.len(), *direct.active);
        let mut target = Some(direct);
        let result = self.push_packet_inner(data, &mut target);
        self.update_filled_dense();
        result
    }

    /// Feeds contiguous spans of record-framed packet bytes as one stream.
    ///
    /// Each record in the byte stream is either a start-of-frame header, a coded
    /// 32x32 block, or a padding record (`0xFFFFFFFF` followed by a `u32` word
    /// count and that many 32-bit padding words to skip). Records may straddle
    /// span boundaries.
    ///
    /// Rejection and stale-frame semantics match [`push_packet`](Self::push_packet).
    pub fn push_record_spans(&mut self, spans: &[&[u8]]) -> Result<(), Error> {
        let total_bytes = spans
            .iter()
            .try_fold(0usize, |acc, span| acc.checked_add(span.len()))
            .ok_or(Error::FrameTooLarge)?;
        self.reserve_payload_bytes(total_bytes, false);
        let result = self.push_record_spans_inner(spans, total_bytes, &mut None);
        self.update_filled_dense();
        result
    }

    #[cfg(all(feature = "gpu", target_endian = "little"))]
    pub(crate) fn push_record_spans_direct(
        &mut self,
        spans: &[&[u8]],
        direct: DirectPayloadTarget<'_>,
    ) -> Result<(), Error> {
        let total_bytes = spans
            .iter()
            .try_fold(0usize, |acc, span| acc.checked_add(span.len()))
            .ok_or(Error::FrameTooLarge)?;
        self.reserve_payload_bytes(total_bytes, *direct.active);
        let mut target = Some(direct);
        let result = self.push_record_spans_inner(spans, total_bytes, &mut target);
        self.update_filled_dense();
        result
    }

    fn apply_start_of_frame(
        &mut self,
        header: SequenceHeader,
        direct: &mut Option<DirectPayloadTarget<'_>>,
    ) -> Result<bool, Error> {
        // A header of an older frame is ignored, with the rest of
        // the packet, whatever else is wrong with it.
        let freshness = self.freshness(header.sequence);
        if freshness == Freshness::Stale {
            return Ok(false);
        }

        if header.chroma != self.layout.chroma() {
            return Err(Error::ChromaMismatch {
                stream: header.chroma,
                expected: self.layout.chroma(),
            });
        }

        let stream = (header.width, header.height);
        let expected = (self.layout.width(), self.layout.height());
        if stream != expected {
            return Err(Error::DimensionMismatch { stream, expected });
        }

        if freshness == Freshness::Newer {
            self.restart(header.sequence, direct);
        }
        self.total_blocks = header.total_blocks;
        self.start_of_frame = Some(header);
        Ok(true)
    }

    fn apply_block_checked(
        &mut self,
        header: BlockHeader,
        freshness: Freshness,
        block: &[u8],
        direct: &mut Option<DirectPayloadTarget<'_>>,
    ) -> Result<(), Error> {
        // Validate before anything is changed, so a rejected block
        // never discards the frame being assembled.
        BlockStructure::check_bytes_with_ballot(header.ballot, block)?;

        if freshness == Freshness::Newer {
            self.restart(header.sequence, direct);
        }

        self.insert_block(header.block_index, block, direct)
    }

    fn push_packet_inner(
        &mut self,
        mut data: &[u8],
        direct: &mut Option<DirectPayloadTarget<'_>>,
    ) -> Result<(), Error> {
        while data.len() >= HEADER_BYTES {
            let header = match Header::parse(data) {
                Ok(header) => header,
                // Like any other header of an old frame, one whose kind this
                // decoder does not know is ignored together with the rest of
                // the packet.
                Err(Error::UnknownExtendedCode(code)) => {
                    let stale = peek_sequence(data)
                        .is_some_and(|sequence| self.freshness(sequence) == Freshness::Stale);
                    return if stale {
                        Ok(())
                    } else {
                        Err(Error::UnknownExtendedCode(code))
                    };
                }
                Err(error) => return Err(error),
            };

            match header {
                Header::StartOfFrame(header) => {
                    if !self.apply_start_of_frame(header, direct)? {
                        return Ok(());
                    }
                    data = &data[HEADER_BYTES..];
                }
                Header::Block(header) => {
                    // A block of an older frame is ignored, with the rest of
                    // the packet, whatever else is wrong with it, as upstream
                    // ignores it: a late packet cut short included.
                    let freshness = self.freshness(header.sequence);
                    if freshness == Freshness::Stale {
                        return Ok(());
                    }
                    let size = header.payload_bytes();
                    if size > data.len() {
                        return Err(Error::TruncatedBlock {
                            claimed: size,
                            available: data.len(),
                        });
                    }
                    // Before the data moves on: a block shorter than its
                    // header would not move it.
                    if size < HEADER_BYTES {
                        return Err(Error::BlockTooSmall {
                            words: usize::from(header.payload_words),
                        });
                    }

                    let count = self.layout.block_count();
                    if header.block_index >= count {
                        return Err(Error::BlockIndexOutOfRange {
                            index: header.block_index,
                            count,
                        });
                    }

                    self.apply_block_checked(header, freshness, &data[..size], direct)?;
                    data = &data[size..];
                }
            }
        }

        if data.is_empty() {
            Ok(())
        } else {
            Err(Error::TrailingBytes(data.len()))
        }
    }

    fn push_record_spans_inner(
        &mut self,
        spans: &[&[u8]],
        total_bytes: usize,
        direct: &mut Option<DirectPayloadTarget<'_>>,
    ) -> Result<(), Error> {
        let mut cursor = SpanCursor::new(spans, total_bytes);
        let mut hdr_buf = [0u8; HEADER_BYTES];
        let block_count = self.layout.block_count();

        while cursor.remaining() >= HEADER_BYTES {
            let mut slice = cursor.current();
            if slice.len() >= HEADER_BYTES {
                while let Some(head) = slice.first_chunk::<HEADER_BYTES>() {
                    let word0 = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
                    let word1 = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);

                    if word0 == PADDING_RECORD_MARKER {
                        let pad_payload = (word1 as usize).checked_mul(4);
                        let claimed = pad_payload.and_then(|bytes| bytes.checked_add(HEADER_BYTES));
                        match claimed {
                            Some(total) if total <= slice.len() => {
                                slice = &slice[total..];
                                continue;
                            }
                            _ => {
                                cursor.sync_current(slice);
                                let available = cursor.remaining();
                                if claimed.is_none_or(|total| total > available) {
                                    return Err(Error::TruncatedBlock {
                                        claimed: claimed.unwrap_or(usize::MAX),
                                        available,
                                    });
                                }
                                cursor.advance(claimed.unwrap());
                                slice = cursor.current();
                                continue;
                            }
                        }
                    }

                    let header = match Header::from_parsed_words(word0, word1) {
                        Ok(header) => header,
                        Err(Error::UnknownExtendedCode(code)) => {
                            let sequence = ((word0 >> 28) & 0x7) as u8;
                            return if self.freshness(sequence) == Freshness::Stale {
                                Ok(())
                            } else {
                                Err(Error::UnknownExtendedCode(code))
                            };
                        }
                        Err(error) => return Err(error),
                    };

                    match header {
                        Header::StartOfFrame(header) => {
                            if !self.apply_start_of_frame(header, direct)? {
                                return Ok(());
                            }
                            slice = &slice[HEADER_BYTES..];
                        }
                        Header::Block(header) => {
                            let freshness = self.freshness(header.sequence);
                            if freshness == Freshness::Stale {
                                return Ok(());
                            }
                            let size = header.payload_bytes();
                            if size <= slice.len() {
                                if size < HEADER_BYTES {
                                    return Err(Error::BlockTooSmall {
                                        words: usize::from(header.payload_words),
                                    });
                                }
                                if header.block_index >= block_count {
                                    return Err(Error::BlockIndexOutOfRange {
                                        index: header.block_index,
                                        count: block_count,
                                    });
                                }
                                self.apply_block_checked(
                                    header,
                                    freshness,
                                    &slice[..size],
                                    direct,
                                )?;
                                slice = &slice[size..];
                            } else {
                                cursor.sync_current(slice);
                                let available = cursor.remaining();
                                if size > available {
                                    return Err(Error::TruncatedBlock {
                                        claimed: size,
                                        available,
                                    });
                                }
                                if header.block_index >= block_count {
                                    return Err(Error::BlockIndexOutOfRange {
                                        index: header.block_index,
                                        count: block_count,
                                    });
                                }
                                self.push_straddling_block(
                                    header,
                                    freshness,
                                    size,
                                    None,
                                    &mut cursor,
                                    direct,
                                )?;
                                slice = cursor.current();
                            }
                        }
                    }
                }
                cursor.sync_current(slice);
                continue;
            }

            cursor.read_exact(&mut hdr_buf);
            let (word0, word1) = read_words(&hdr_buf)?;
            let available_from_header = cursor.remaining() + HEADER_BYTES;

            if word0 == PADDING_RECORD_MARKER {
                let pad_payload = (word1 as usize).checked_mul(4);
                let claimed = pad_payload.and_then(|bytes| bytes.checked_add(HEADER_BYTES));
                if claimed.is_none_or(|total| total > available_from_header) {
                    return Err(Error::TruncatedBlock {
                        claimed: claimed.unwrap_or(usize::MAX),
                        available: available_from_header,
                    });
                }
                cursor.advance(pad_payload.unwrap());
                continue;
            }

            let header = match Header::from_parsed_words(word0, word1) {
                Ok(header) => header,
                Err(Error::UnknownExtendedCode(code)) => {
                    let sequence = ((word0 >> 28) & 0x7) as u8;
                    return if self.freshness(sequence) == Freshness::Stale {
                        Ok(())
                    } else {
                        Err(Error::UnknownExtendedCode(code))
                    };
                }
                Err(error) => return Err(error),
            };

            match header {
                Header::StartOfFrame(header) => {
                    if !self.apply_start_of_frame(header, direct)? {
                        return Ok(());
                    }
                }
                Header::Block(header) => {
                    let freshness = self.freshness(header.sequence);
                    if freshness == Freshness::Stale {
                        return Ok(());
                    }
                    let size = header.payload_bytes();
                    if size > available_from_header {
                        return Err(Error::TruncatedBlock {
                            claimed: size,
                            available: available_from_header,
                        });
                    }
                    if size < HEADER_BYTES {
                        return Err(Error::BlockTooSmall {
                            words: usize::from(header.payload_words),
                        });
                    }
                    if header.block_index >= block_count {
                        return Err(Error::BlockIndexOutOfRange {
                            index: header.block_index,
                            count: block_count,
                        });
                    }
                    self.push_straddling_block(
                        header,
                        freshness,
                        size,
                        Some(&hdr_buf),
                        &mut cursor,
                        direct,
                    )?;
                }
            }
        }

        if cursor.remaining() == 0 {
            Ok(())
        } else {
            Err(Error::TrailingBytes(cursor.remaining()))
        }
    }

    fn push_straddling_block<'a>(
        &mut self,
        header: BlockHeader,
        freshness: Freshness,
        size: usize,
        header_prefix: Option<&[u8; HEADER_BYTES]>,
        cursor: &mut SpanCursor<'a>,
        direct: &mut Option<DirectPayloadTarget<'_>>,
    ) -> Result<(), Error> {
        #[cfg(all(feature = "gpu", target_endian = "little"))]
        if freshness == Freshness::Same {
            debug_assert!(size.is_multiple_of(4));
            let old_len = self.payload_len;
            let words = size / 4;
            let new_len = old_len.checked_add(words).ok_or(Error::FrameTooLarge)?;

            let used_direct = match direct.as_mut() {
                Some(target) if *target.active => {
                    if new_len <= target.words.len() {
                        let dst = bytemuck::cast_slice_mut::<u32, u8>(
                            &mut target.words[old_len..new_len],
                        );
                        match header_prefix {
                            Some(prefix) => {
                                dst[..HEADER_BYTES].copy_from_slice(prefix);
                                cursor.read_exact(&mut dst[HEADER_BYTES..]);
                            }
                            None => cursor.read_exact(dst),
                        }
                        let staged =
                            bytemuck::cast_slice::<u32, u8>(&target.words[old_len..new_len]);
                        BlockStructure::check_bytes_with_ballot(header.ballot, staged)?;
                        true
                    } else {
                        self.spill_direct_to_vec(target, old_len, new_len);
                        false
                    }
                }
                _ => false,
            };

            if !used_direct {
                if new_len > self.payload.len() {
                    self.payload.resize(new_len, 0);
                }
                {
                    let dst =
                        bytemuck::cast_slice_mut::<u32, u8>(&mut self.payload[old_len..new_len]);
                    match header_prefix {
                        Some(prefix) => {
                            dst[..HEADER_BYTES].copy_from_slice(prefix);
                            cursor.read_exact(&mut dst[HEADER_BYTES..]);
                        }
                        None => cursor.read_exact(dst),
                    }
                }
                let staged = bytemuck::cast_slice::<u32, u8>(&self.payload[old_len..new_len]);
                BlockStructure::check_bytes_with_ballot(header.ballot, staged)?;
            }

            let Some(slot) = self.block_offsets.get_mut(header.block_index as usize) else {
                return Ok(());
            };
            if *slot != MISSING_BLOCK {
                return Ok(());
            }
            let offset = u32::try_from(old_len).map_err(|_| Error::FrameTooLarge)?;
            self.payload_len = new_len;
            *slot = offset;
            self.filled.push(header.block_index);
            self.received_blocks += 1;
            return Ok(());
        }

        let mut scratch = std::mem::take(&mut self.span_scratch);
        scratch.resize(size, 0);
        match header_prefix {
            Some(prefix) => {
                scratch[..HEADER_BYTES].copy_from_slice(prefix);
                cursor.read_exact(&mut scratch[HEADER_BYTES..]);
            }
            None => cursor.read_exact(&mut scratch),
        }
        let result = self.apply_block_checked(header, freshness, &scratch, direct);
        self.span_scratch = scratch;
        result
    }

    /// Marks the current frame as decoded so it is not decoded twice.
    pub fn mark_frame_decoded(&mut self) {
        self.frame_decoded = true;
    }

    /// Whether the current frame can be decoded, using the default
    /// thresholds for partial frames.
    ///
    /// A complete frame is always ready. If `allow_partial_frame` is set, a
    /// frame that lost packets is ready once the coarsest bands are complete
    /// and more than 90 percent of the blocks have arrived.
    pub fn is_ready(&self, allow_partial_frame: bool) -> bool {
        self.is_ready_with(
            allow_partial_frame,
            DEFAULT_PRISTINE_BANDS,
            DEFAULT_MINIMUM_PACKET_RATIO,
            None,
        )
    }

    /// Like [`is_ready`](Self::is_ready) with explicit thresholds.
    ///
    /// `pristine_bands` is how many of the coarsest bands must be complete
    /// (1 is the lowest resolution LL band, 2 adds the detail bands needed
    /// for the next resolution, and so on; values above 4 count as 4).
    /// `active_block_mask` has one bit per block index; a missing block whose
    /// bit is clear is not expected and does not count against the frame.
    /// Without a mask every block is expected.
    pub fn is_ready_with(
        &self,
        allow_partial_frame: bool,
        pristine_bands: usize,
        minimum_packet_ratio: f32,
        active_block_mask: Option<&[u32]>,
    ) -> bool {
        if self.frame_decoded || self.last_sequence.is_none() {
            return false;
        }

        if self.received_blocks < self.total_blocks {
            if !allow_partial_frame || !self.has_pristine_bands(pristine_bands, active_block_mask) {
                return false;
            }
            if self.received_blocks as f32 <= self.total_blocks as f32 * minimum_packet_ratio {
                return false;
            }
        }

        true
    }

    /// The blocks collected for the current frame.
    pub fn frame(&self) -> FrameView<'_> {
        self.frame_with_payload(&self.payload)
    }

    /// A read-only view of the assembled frame using `payload` as the backing
    /// word storage (either `self.payload` or an active cached-UMA slot).
    #[cfg_attr(any(target_arch = "wasm32", not(feature = "gpu")), allow(dead_code))]
    pub(crate) fn frame_with_payload<'a>(&'a self, payload: &'a [u32]) -> FrameView<'a> {
        FrameView {
            layout: &self.layout,
            block_offsets: &self.block_offsets,
            filled: &self.filled,
            payload: &payload[..self.payload_len],
            start_of_frame: self.start_of_frame.as_ref(),
        }
    }

    #[cfg_attr(any(target_arch = "wasm32", not(feature = "gpu")), allow(dead_code))]
    pub(crate) fn payload_len(&self) -> usize {
        self.payload_len
    }

    #[cfg_attr(any(target_arch = "wasm32", not(feature = "gpu")), allow(dead_code))]
    pub(crate) fn block_offsets(&self) -> &[u32] {
        &self.block_offsets
    }

    #[cfg_attr(any(target_arch = "wasm32", not(feature = "gpu")), allow(dead_code))]
    pub(crate) fn filled(&self) -> &[u32] {
        &self.filled
    }

    #[cfg_attr(any(target_arch = "wasm32", not(feature = "gpu")), allow(dead_code))]
    pub(crate) fn adopt_payload(&mut self, words: &[u32]) {
        if self.payload.len() < words.len() {
            self.payload.resize(words.len(), 0);
        }
        self.payload[..words.len()].copy_from_slice(words);
    }

    /// Total payload words once [`PAYLOAD_PADDING_WORDS`] zero words are appended.
    #[cfg_attr(any(target_arch = "wasm32", not(feature = "gpu")), allow(dead_code))]
    pub(crate) fn payload_padded_len(&self) -> usize {
        self.payload_len + PAYLOAD_PADDING_WORDS
    }

    /// Appends [`PAYLOAD_PADDING_WORDS`] zero words once and returns
    /// `(block_offsets, padded_payload)` for GPU upload.
    #[cfg_attr(any(target_arch = "wasm32", not(feature = "gpu")), allow(dead_code))]
    pub(crate) fn padded_payload(&mut self) -> (&[u32], &[u32]) {
        let target = self.payload_len + PAYLOAD_PADDING_WORDS;
        let prev = self.payload.len();
        if prev < target {
            if prev > self.payload_len {
                self.payload[self.payload_len..prev].fill(0);
            }
            self.payload.resize(target, 0);
        } else {
            self.payload[self.payload_len..target].fill(0);
        }
        (&self.block_offsets, &self.payload[..target])
    }

    fn freshness(&self, sequence: u8) -> Freshness {
        match self.last_sequence {
            None => Freshness::Newer,
            Some(last) => match sequence.wrapping_sub(last) & SEQUENCE_COUNT_MASK {
                0 => Freshness::Same,
                distance if distance > SEQUENCE_MAX_FORWARD_DISTANCE => Freshness::Stale,
                _ => Freshness::Newer,
            },
        }
    }

    fn restart(&mut self, sequence: u8, direct: &mut Option<DirectPayloadTarget<'_>>) {
        self.clear();
        self.last_sequence = Some(sequence);
        #[cfg(all(feature = "gpu", target_endian = "little"))]
        if let Some(target) = direct.as_mut() {
            *target.active = true;
        }
        #[cfg(not(all(feature = "gpu", target_endian = "little")))]
        let _ = direct;
    }

    #[cfg(all(feature = "gpu", target_endian = "little"))]
    fn spill_direct_to_vec(
        &mut self,
        target: &mut DirectPayloadTarget<'_>,
        copy_len: usize,
        resize_len: usize,
    ) {
        if self.payload.len() < resize_len {
            self.payload.resize(resize_len, 0);
        }
        if copy_len > 0 {
            self.payload[..copy_len].copy_from_slice(&target.words[..copy_len]);
        }
        *target.active = false;
    }

    /// Appends a block that has been validated, unless its index was seen before.
    fn insert_block(
        &mut self,
        block_index: u32,
        block: &[u8],
        direct: &mut Option<DirectPayloadTarget<'_>>,
    ) -> Result<(), Error> {
        if self.block_offsets.get(block_index as usize) != Some(&MISSING_BLOCK) {
            return Ok(());
        }

        let old_len = self.payload_len;
        let offset = u32::try_from(old_len).map_err(|_| Error::FrameTooLarge)?;
        #[cfg(all(feature = "gpu", target_endian = "little"))]
        {
            debug_assert!(block.len().is_multiple_of(4));
            let words = block.len() / 4;
            let new_len = old_len.checked_add(words).ok_or(Error::FrameTooLarge)?;
            let wrote_direct = match direct.as_mut() {
                Some(target) if *target.active => {
                    if new_len <= target.words.len() {
                        bytemuck::cast_slice_mut::<u32, u8>(&mut target.words[old_len..new_len])
                            .copy_from_slice(block);
                        true
                    } else {
                        self.spill_direct_to_vec(target, old_len, new_len);
                        false
                    }
                }
                _ => false,
            };
            if !wrote_direct {
                if new_len > self.payload.len() {
                    self.payload.resize(new_len, 0);
                }
                bytemuck::cast_slice_mut::<u32, u8>(&mut self.payload[old_len..new_len])
                    .copy_from_slice(block);
            }
            self.payload_len = new_len;
        }
        #[cfg(not(all(feature = "gpu", target_endian = "little")))]
        {
            let _ = direct;
            if self.payload.len() != old_len {
                self.payload.truncate(old_len);
            }
            self.payload.extend(
                block
                    .chunks_exact(4)
                    .map(|src| u32::from_le_bytes([src[0], src[1], src[2], src[3]])),
            );
            self.payload_len = self.payload.len();
        }
        self.block_offsets[block_index as usize] = offset;
        self.filled.push(block_index);
        self.received_blocks += 1;
        Ok(())
    }

    fn block_is_missing(&self, block_index: u32, active_block_mask: Option<&[u32]>) -> bool {
        if self.block_offsets.get(block_index as usize) != Some(&MISSING_BLOCK) {
            return false;
        }

        let word = active_block_mask.and_then(|mask| mask.get(block_index as usize / 32));
        match word {
            // Without usable mask information every block is expected.
            None => true,
            Some(word) => (word >> (block_index % 32)) & 1 != 0,
        }
    }

    fn has_pristine_bands(&self, bands: usize, active_block_mask: Option<&[u32]>) -> bool {
        // Upstream asserts bands < DECOMPOSITION_LEVELS; clamp instead of panicking.
        let bands = bands.min(DECOMPOSITION_LEVELS - 1);

        let all_present = |component: Component, level: usize, band: Band| {
            self.layout
                .band(component, level, band)
                .is_none_or(|layout| {
                    (layout.first_block..layout.first_block + layout.block_count())
                        .all(|index| !self.block_is_missing(index, active_block_mask))
                })
        };

        (0..bands).all(|band| {
            Component::ALL.into_iter().all(|component| {
                if band == 0 {
                    all_present(component, DECOMPOSITION_LEVELS - 1, Band::Ll)
                } else {
                    // The three detail bands of this level are enough to
                    // rebuild the LL band of the next finer level.
                    [Band::Hl, Band::Lh, Band::Hh]
                        .into_iter()
                        .all(|detail| all_present(component, DECOMPOSITION_LEVELS - band, detail))
                }
            })
        })
    }
}

struct SpanCursor<'a> {
    spans: &'a [&'a [u8]],
    current: &'a [u8],
    remaining: usize,
}

impl<'a> SpanCursor<'a> {
    fn new(spans: &'a [&'a [u8]], remaining: usize) -> Self {
        let mut cursor = Self {
            spans,
            current: &[],
            remaining,
        };
        cursor.refill();
        cursor
    }

    fn refill(&mut self) {
        while self.current.is_empty() {
            let Some((head, tail)) = self.spans.split_first() else {
                return;
            };
            self.spans = tail;
            self.current = head;
        }
    }

    fn remaining(&self) -> usize {
        self.remaining
    }

    fn current(&self) -> &'a [u8] {
        self.current
    }

    fn sync_current(&mut self, tail: &'a [u8]) {
        let consumed = self.current.len() - tail.len();
        debug_assert!(consumed <= self.remaining);
        self.remaining -= consumed;
        self.current = tail;
        if tail.is_empty() {
            self.refill();
        }
    }

    fn advance(&mut self, mut count: usize) {
        debug_assert!(count <= self.remaining);
        self.remaining -= count;
        while count > 0 {
            if count < self.current.len() {
                self.current = &self.current[count..];
                return;
            }
            count -= self.current.len();
            self.current = &[];
            self.refill();
        }
    }

    fn read_exact(&mut self, mut dst: &mut [u8]) {
        debug_assert!(dst.len() <= self.remaining);
        self.remaining -= dst.len();
        while !dst.is_empty() {
            let take = dst.len().min(self.current.len());
            dst[..take].copy_from_slice(&self.current[..take]);
            dst = &mut dst[take..];
            if take == self.current.len() {
                self.current = &[];
                self.refill();
            } else {
                self.current = &self.current[take..];
            }
        }
    }
}

/// A read-only view of the blocks collected for a frame.
#[derive(Debug, Clone, Copy)]
pub struct FrameView<'a> {
    layout: &'a FrameLayout,
    block_offsets: &'a [u32],
    filled: &'a [u32],
    payload: &'a [u32],
    start_of_frame: Option<&'a SequenceHeader>,
}

impl<'a> FrameView<'a> {
    /// The frame layout.
    pub fn layout(&self) -> &'a FrameLayout {
        self.layout
    }

    /// Word offset of every block in [`payload`](Self::payload), indexed by
    /// block index; [`MISSING_BLOCK`] for blocks that were not received.
    pub fn block_offsets(&self) -> &'a [u32] {
        self.block_offsets
    }

    /// Distinct block indices received for this frame, in arrival order.
    pub fn filled(&self) -> &'a [u32] {
        self.filled
    }

    /// The received blocks back to back, headers included.
    pub fn payload(&self) -> &'a [u32] {
        self.payload
    }

    /// The start of frame header that came with this frame, if any.
    pub fn start_of_frame(&self) -> Option<&'a SequenceHeader> {
        self.start_of_frame
    }

    /// The words of one block, header included, or `None` if it was not
    /// received.
    pub fn block(&self, block_index: u32) -> Option<&'a [u32]> {
        let offset = *self.block_offsets.get(block_index as usize)?;
        if offset == MISSING_BLOCK {
            return None;
        }

        let offset = offset as usize;
        let words = ((self.payload.get(offset)? >> 16) & 0xfff) as usize;
        self.payload.get(offset..offset.checked_add(words)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::header::ChromaSubsampling;

    fn layout() -> FrameLayout {
        // 160x96 4:2:0 has 66 blocks; indices 0..12 are the level 4 blocks.
        FrameLayout::new(160, 96, ChromaSubsampling::Yuv420).unwrap()
    }

    fn start_of_frame(sequence: u8, total_blocks: u32) -> Vec<u8> {
        let word0 = (159u32) | (95 << 14) | (u32::from(sequence) << 28) | (1 << 31);
        let word1 = total_blocks; // 4:2:0, code 0
        [word0.to_le_bytes(), word1.to_le_bytes()].concat()
    }

    /// A block with an empty ballot: just the 2 header words plus `extra` words.
    fn block(index: u32, sequence: u8, extra_words: u16) -> Vec<u8> {
        let words = 2 + u32::from(extra_words);
        let word0 = (words << 16) | (u32::from(sequence) << 28);
        let word1 = index << 8;
        let mut bytes = [word0.to_le_bytes(), word1.to_le_bytes()].concat();
        bytes.resize(words as usize * 4, 0xAA);
        bytes
    }

    fn assembler() -> FrameAssembler {
        FrameAssembler::new(layout())
    }

    #[test]
    fn complete_frame_is_ready_and_incomplete_is_not() {
        let mut a = assembler();
        assert!(!a.is_ready(false));

        a.push_packet(&start_of_frame(1, 3)).unwrap();
        assert_eq!((a.sequence(), a.total_blocks()), (Some(1), 3));
        assert!(!a.is_ready(false));

        a.push_packet(&[block(0, 1, 0), block(5, 1, 3)].concat())
            .unwrap();
        assert_eq!(a.received_blocks(), 2);
        assert!(!a.is_ready(false));

        a.push_packet(&block(40, 1, 1)).unwrap();
        assert!(a.is_ready(false));

        let frame = a.frame();
        assert_eq!(frame.filled(), [0, 5, 40]);
        assert_eq!(frame.block(0).map(<[u32]>::len), Some(2));
        assert_eq!(frame.block(5).map(<[u32]>::len), Some(5));
        assert_eq!(frame.block(40).map(<[u32]>::len), Some(3));
        assert_eq!(frame.block(1), None);
        assert_eq!(frame.block(10_000), None);
        assert_eq!(frame.payload().len(), 2 + 5 + 3);
        assert_eq!(frame.start_of_frame().map(|h| h.total_blocks), Some(3));

        a.mark_frame_decoded();
        assert!(!a.is_ready(false));
    }

    #[test]
    fn blocks_may_arrive_before_the_start_of_frame_header() {
        let mut a = assembler();
        a.push_packet(&block(2, 4, 0)).unwrap();
        assert_eq!(a.total_blocks(), a.layout().block_count());
        a.push_packet(&start_of_frame(4, 1)).unwrap();
        assert_eq!(a.received_blocks(), 1);
        assert!(a.is_ready(false));
    }

    #[test]
    fn first_copy_of_a_duplicate_block_wins() {
        let mut a = assembler();
        let mut first = block(7, 2, 1);
        first[8] = 0x11;
        let mut second = block(7, 2, 1);
        second[8] = 0x22;
        a.push_packet(&first).unwrap();
        a.push_packet(&second).unwrap();

        assert_eq!(a.received_blocks(), 1);
        let words = a.frame().block(7).unwrap();
        assert_eq!(words[2] & 0xff, 0x11);
        assert_eq!(a.frame().payload().len(), 3);
    }

    #[test]
    fn a_block_of_an_older_frame_is_ignored_even_when_malformed() {
        // As upstream: whether a block is stale comes before its own checks.
        let mut a = assembler();
        a.push_packet(&block(0, 3, 0)).unwrap();
        // One word, shorter than its own header.
        let tiny = |sequence: u8| {
            let word0 = (1u32 << 16) | (u32::from(sequence) << 28);
            [word0.to_le_bytes(), 0u32.to_le_bytes()].concat()
        };
        assert!(a.push_packet(&tiny(0)).is_ok(), "frame 0 is older than 3");
        assert_eq!((a.sequence(), a.received_blocks()), (Some(3), 1));
        assert!(matches!(
            a.push_packet(&tiny(3)),
            Err(Error::BlockTooSmall { words: 1 })
        ));
        assert_eq!((a.sequence(), a.received_blocks()), (Some(3), 1));
        // Cut short, as a late packet can come: a block that claims more
        // bytes than the packet has.
        let mut cut = block(1, 0, 100);
        cut.truncate(8);
        assert!(
            a.push_packet(&cut).is_ok(),
            "a late packet cut short is ignored"
        );
        // A start of frame header of an older frame, even of another chroma
        // format.
        let mut other_chroma = start_of_frame(0, 66);
        other_chroma[4..8].copy_from_slice(&(66u32 | (1 << 26)).to_le_bytes());
        assert!(a.push_packet(&other_chroma).is_ok());
        assert_eq!((a.sequence(), a.received_blocks()), (Some(3), 1));
    }

    #[test]
    fn a_new_frame_resets_only_the_blocks_that_came() {
        let mut a = assembler();
        a.push_packet(&[block(0, 1, 0), block(5, 1, 0), block(9, 1, 0)].concat())
            .unwrap();
        // A packet of tiny blocks, each of the frame after the one before.
        let packet: Vec<u8> = (0..64u32)
            .flat_map(|i| block(i, ((2 + i) % 8) as u8, 0))
            .collect();
        a.push_packet(&packet).unwrap();
        // The last block alone is left, of the last frame.
        assert_eq!((a.sequence(), a.received_blocks()), (Some(1), 1));
        let left: Vec<u32> = (0..66).filter(|&i| a.frame().block(i).is_some()).collect();
        assert_eq!(left, [63]);
        a.clear();
        assert!((0..66).all(|i| a.frame().block(i).is_none()));
    }

    #[test]
    fn newer_frame_discards_and_older_frame_is_ignored() {
        let mut a = assembler();
        a.push_packet(&[block(0, 1, 0), block(1, 1, 0)].concat())
            .unwrap();
        assert_eq!(a.received_blocks(), 2);

        // Sequence 2 is newer: starts over.
        a.push_packet(&block(3, 2, 0)).unwrap();
        assert_eq!((a.sequence(), a.received_blocks()), (Some(2), 1));
        assert!(a.frame().block(0).is_none());

        // Sequence 7 is 5 behind 2 (modulo 8): stale, ignored, rest of packet dropped.
        a.push_packet(&[block(9, 7, 0), block(10, 2, 0)].concat())
            .unwrap();
        assert_eq!((a.sequence(), a.received_blocks()), (Some(2), 1));
    }

    #[test]
    fn sequence_counter_wraps() {
        let mut a = assembler();
        a.push_packet(&block(0, 7, 0)).unwrap();
        a.push_packet(&block(1, 0, 0)).unwrap();
        assert_eq!((a.sequence(), a.received_blocks()), (Some(0), 1));
    }

    #[test]
    fn malformed_blocks_are_rejected_without_side_effects() {
        let mut a = assembler();
        a.push_packet(&block(0, 1, 0)).unwrap();

        // Index out of range.
        assert_eq!(
            a.push_packet(&block(66, 1, 0)),
            Err(Error::BlockIndexOutOfRange {
                index: 66,
                count: 66
            })
        );

        // Claims 6 words but only 4 follow.
        let mut truncated = block(1, 1, 4);
        truncated.truncate(16);
        assert_eq!(
            a.push_packet(&truncated),
            Err(Error::TruncatedBlock {
                claimed: 24,
                available: 16
            })
        );

        // Smaller than its own header.
        let mut tiny = block(1, 1, 0);
        tiny[2] = 1; // payload_words = 1
        tiny[3] = 0x10;
        assert_eq!(a.push_packet(&tiny), Err(Error::BlockTooSmall { words: 1 }));

        // Ballot promises data that is not there.
        let mut hollow = block(1, 1, 0);
        hollow[0] = 0xFF;
        hollow[1] = 0xFF;
        assert!(matches!(
            a.push_packet(&hollow),
            Err(Error::BlockContentOverrun { .. })
        ));

        // Trailing bytes after a block.
        assert_eq!(
            a.push_packet(&[block(2, 1, 0), vec![0; 5]].concat()),
            Err(Error::TrailingBytes(5))
        );

        // The good blocks before the failure stay, the bad ones left no trace.
        assert_eq!(a.received_blocks(), 2);
        assert_eq!(a.frame().payload().len(), 4);
        assert!(a.frame().block(1).is_none());
    }

    #[test]
    fn a_rejected_block_of_a_newer_frame_leaves_the_frame_in_place() {
        let mut a = assembler();
        a.push_packet(&[start_of_frame(1, 2), block(0, 1, 0), block(5, 1, 0)].concat())
            .unwrap();
        assert!(a.is_ready(false));

        // Sequence 2 is newer, but the block promises data it does not have.
        let mut hollow = block(1, 2, 0);
        hollow[0] = 0xFF;
        hollow[1] = 0xFF;
        assert!(matches!(
            a.push_packet(&hollow),
            Err(Error::BlockContentOverrun { .. })
        ));
        // Sequence 3, index out of range.
        assert!(matches!(
            a.push_packet(&block(66, 3, 0)),
            Err(Error::BlockIndexOutOfRange { .. })
        ));
        // Sequence 4, smaller than its header.
        let mut tiny = block(1, 4, 0);
        tiny[2] = 1;
        tiny[3] = 0x40;
        assert!(matches!(
            a.push_packet(&tiny),
            Err(Error::BlockTooSmall { .. })
        ));
        // A start of frame of a newer frame with the wrong size.
        let mut wrong = start_of_frame(2, 9);
        wrong[0] = 0;
        assert!(matches!(
            a.push_packet(&wrong),
            Err(Error::DimensionMismatch { .. })
        ));

        // The first frame survived all of that.
        assert_eq!((a.sequence(), a.received_blocks()), (Some(1), 2));
        assert!(a.is_ready(false));
        assert!(a.frame().block(0).is_some() && a.frame().block(5).is_some());
    }

    #[test]
    fn an_old_header_of_an_unknown_kind_is_ignored_but_a_current_one_is_an_error() {
        let mut a = assembler();
        a.push_packet(&[block(0, 3, 0)].concat()).unwrap();

        // Extended header with code 2 and sequence 3 + 5 = 0 (mod 8): stale,
        // so it is dropped together with the rest of the packet.
        let unknown = |sequence: u8| {
            let word0 = (u32::from(sequence) << 28) | (1 << 31);
            let word1 = 2u32 << 24;
            [word0.to_le_bytes(), word1.to_le_bytes()].concat()
        };
        assert_eq!(
            a.push_packet(&[unknown(0), block(7, 3, 0)].concat()),
            Ok(())
        );
        assert_eq!(a.received_blocks(), 1);

        // The same kind of header for the current or a newer frame is an error
        // and changes nothing.
        for sequence in [3, 4] {
            assert_eq!(
                a.push_packet(&unknown(sequence)),
                Err(Error::UnknownExtendedCode(2))
            );
        }
        assert_eq!((a.sequence(), a.received_blocks()), (Some(3), 1));
    }

    #[test]
    fn start_of_frame_must_match_the_layout() {
        let mut a = assembler();

        let mut wrong_size = start_of_frame(1, 5);
        wrong_size[0] = 0x00; // width 1 instead of 160 (low bits)
        assert!(matches!(
            a.push_packet(&wrong_size),
            Err(Error::DimensionMismatch { .. })
        ));

        let mut wrong_chroma = start_of_frame(1, 5);
        wrong_chroma[7] |= 0x04; // chroma_resolution = 4:4:4
        assert_eq!(
            a.push_packet(&wrong_chroma),
            Err(Error::ChromaMismatch {
                stream: ChromaSubsampling::Yuv444,
                expected: ChromaSubsampling::Yuv420,
            })
        );

        let mut unknown = start_of_frame(1, 5);
        unknown[7] |= 0x02; // code = 2
        assert_eq!(a.push_packet(&unknown), Err(Error::UnknownExtendedCode(2)));
    }

    #[test]
    fn partial_frames_need_pristine_coarse_bands_and_enough_blocks() {
        let mut a = assembler();
        a.push_packet(&start_of_frame(1, 20)).unwrap();

        // All 12 level 4 blocks (the two coarsest bands) are present, but that is
        // 60 percent of the 20 announced blocks.
        let level4: Vec<u8> = (0..12).flat_map(|i| block(i, 1, 0)).collect();
        a.push_packet(&level4).unwrap();

        assert!(!a.is_ready(false));
        assert!(!a.is_ready(true));
        assert!(a.is_ready_with(true, 2, 0.5, None));
        assert!(!a.is_ready_with(false, 2, 0.5, None));
        assert!(!a.is_ready_with(true, 2, 0.7, None));

        // Pristine bands beyond what has arrived (level 3 detail is missing).
        assert!(!a.is_ready_with(true, 3, 0.5, None));
        // A mask that does not expect the missing blocks lets that pass.
        let mut mask = [0u32; 3];
        for i in 0..12 {
            mask[i / 32] |= 1 << (i % 32);
        }
        assert!(a.is_ready_with(true, 3, 0.5, Some(&mask)));
        // Out-of-range band counts are clamped rather than panicking.
        assert!(!a.is_ready_with(true, 99, 0.5, None));
    }

    #[test]
    fn a_partial_frame_needs_more_than_the_share() {
        let mut a = assembler();
        a.push_packet(&start_of_frame(1, 24)).unwrap();
        // The 12 blocks of level 4 are half of the 24 announced: not more.
        let level4: Vec<u8> = (0..12).flat_map(|i| block(i, 1, 0)).collect();
        a.push_packet(&level4).unwrap();
        assert!(!a.is_ready_with(true, 2, 0.5, None));
        a.push_packet(&block(12, 1, 0)).unwrap();
        assert!(a.is_ready_with(true, 2, 0.5, None));
    }

    #[test]
    fn missing_coarse_block_blocks_partial_decode() {
        let mut a = assembler();
        a.push_packet(&start_of_frame(1, 20)).unwrap();
        let blocks: Vec<u8> = (0..12)
            .filter(|&i| i != 5)
            .flat_map(|i| block(i, 1, 0))
            .collect();
        a.push_packet(&blocks).unwrap();
        assert!(!a.is_ready_with(true, 2, 0.1, None));
        // One band only needs the LL blocks (0, 4 and 8).
        assert!(a.is_ready_with(true, 1, 0.1, None));
    }

    #[test]
    fn clear_resets_everything() {
        let mut a = assembler();
        a.push_packet(&[start_of_frame(3, 1), block(0, 3, 2)].concat())
            .unwrap();
        assert!(a.is_ready(false));
        a.clear();
        assert_eq!(a.received_blocks(), 0);
        assert_eq!(a.sequence(), None);
        assert!(a.start_of_frame().is_none());
        assert!(a.frame().payload().is_empty());
        assert!(!a.is_ready(false));
    }

    #[test]
    fn dense_clear_resets_after_filling_more_than_a_quarter_of_blocks() {
        let mut a = assembler();
        let count = a.layout().block_count();
        assert!(count > 16);
        let fill_count = count / 4 + 2;
        for index in 0..fill_count {
            a.push_packet(&block(index, 1, 0)).unwrap();
        }
        assert!(a.filled_dense);
        assert_eq!(a.received_blocks(), fill_count);

        // A newer frame clears densely and resets every slot.
        a.push_packet(&block(0, 2, 1)).unwrap();
        assert!(!a.filled_dense);
        assert_eq!(a.received_blocks(), 1);
        assert!(a.frame().block(0).is_some());
        for index in 1..fill_count {
            assert!(a.frame().block(index).is_none());
        }
    }

    #[test]
    fn padded_payload_appends_zero_words_once_and_preserves_frame_payload() {
        let mut a = assembler();
        a.push_packet(&block(0, 1, 0)).unwrap();
        let unpadded_len = a.frame().payload().len();
        assert_eq!(a.payload_padded_len(), unpadded_len + PAYLOAD_PADDING_WORDS);

        {
            let (_, padded) = a.padded_payload();
            assert_eq!(padded.len(), unpadded_len + PAYLOAD_PADDING_WORDS);
            assert_eq!(&padded[unpadded_len..], &[0; PAYLOAD_PADDING_WORDS]);
        }
        // `frame().payload()` stays exact, and subsequent block inserts truncate trailing pad before extending.
        assert_eq!(a.frame().payload().len(), unpadded_len);
        a.push_packet(&block(1, 1, 2)).unwrap();
        assert_eq!(a.frame().payload().len(), unpadded_len + 4);
        let (_, padded) = a.padded_payload();
        assert_eq!(padded.len(), unpadded_len + 4 + PAYLOAD_PADDING_WORDS);
        assert_eq!(&padded[unpadded_len + 4..], &[0; PAYLOAD_PADDING_WORDS]);
    }

    fn padding_record(words: u32) -> Vec<u8> {
        let mut bytes = [u32::MAX.to_le_bytes(), words.to_le_bytes()].concat();
        bytes.resize(HEADER_BYTES + words as usize * 4, 0x55);
        bytes
    }

    #[test]
    fn push_record_spans_matches_push_packet_across_padding_and_splits() {
        let sof = start_of_frame(2, 3);
        let b0 = block(0, 2, 1);
        let b1 = block(5, 2, 7);
        let b2 = block(40, 2, 3);

        let mut expected = assembler();
        expected.push_packet(&sof).unwrap();
        expected.push_packet(&b0).unwrap();
        expected.push_packet(&b1).unwrap();
        expected.push_packet(&b2).unwrap();

        let stream = [
            padding_record(0),
            sof,
            padding_record(3),
            b0,
            b1,
            padding_record(11),
            b2,
            padding_record(1),
        ]
        .concat();

        // Split across arbitrary span boundaries including 1-byte and empty slices,
        // so both headers and blocks straddle spans.
        for stride in [1usize, 3, 5, 7, 13, 29, stream.len()] {
            let mut spans: Vec<&[u8]> = Vec::new();
            spans.push(&[]);
            for chunk in stream.chunks(stride) {
                spans.push(chunk);
                spans.push(&[]);
            }
            let mut actual = assembler();
            actual.push_record_spans(&spans).unwrap();
            assert_eq!(actual.sequence(), expected.sequence(), "stride {stride}");
            assert_eq!(
                actual.total_blocks(),
                expected.total_blocks(),
                "stride {stride}"
            );
            assert_eq!(
                actual.frame().filled(),
                expected.frame().filled(),
                "stride {stride}"
            );
            assert_eq!(
                actual.frame().payload(),
                expected.frame().payload(),
                "stride {stride}"
            );
            assert!(actual.is_ready(false), "stride {stride}");
        }
    }

    #[test]
    fn push_record_spans_handles_stale_sequence_advance_and_errors() {
        let mut a = assembler();
        a.push_record_spans(&[&start_of_frame(3, 2), &block(0, 3, 1)])
            .unwrap();

        // Older sequence (2) is ignored even with truncated tail.
        let mut stale = block(1, 2, 4);
        stale.truncate(10);
        a.push_record_spans(&[&stale[..5], &stale[5..]]).unwrap();
        assert_eq!(a.sequence(), Some(3));
        assert_eq!(a.received_blocks(), 1);

        // Newer sequence (4) restarts cleanly across padding.
        let b_new = block(4, 4, 2);
        a.push_record_spans(&[&padding_record(2), &b_new[..4], &b_new[4..]])
            .unwrap();
        assert_eq!(a.sequence(), Some(4));
        assert_eq!(a.received_blocks(), 1);
        assert!(a.frame().block(0).is_none());
        assert!(a.frame().block(4).is_some());

        // Truncated padding record fails.
        let mut bad_pad = padding_record(5);
        bad_pad.truncate(16);
        let err = a
            .push_record_spans(&[&bad_pad[..5], &bad_pad[5..]])
            .unwrap_err();
        assert!(matches!(err, Error::TruncatedBlock { .. }));

        // Trailing bytes across spans fail.
        let err = a.push_record_spans(&[&[1, 2], &[3, 4]]).unwrap_err();
        assert_eq!(err, Error::TrailingBytes(4));
    }

    #[test]
    fn push_record_spans_handles_straddling_blocks_across_freshness_rejects_and_duplicates() {
        let mut a = assembler();
        a.push_record_spans(&[&start_of_frame(1, 3), &block(0, 1, 2)])
            .unwrap();
        let initial_payload_len = a.frame().payload().len();

        // Valid Freshness::Same body-split block.
        let mut same_body = block(1, 1, 6);
        same_body[8] = 0x42;
        a.push_record_spans(&[&same_body[..12], &same_body[12..]])
            .unwrap();
        assert_eq!(a.received_blocks(), 2);
        assert_eq!(a.frame().block(1).unwrap()[2] & 0xff, 0x42);

        // Valid Freshness::Same header-split block.
        let mut same_hdr = block(2, 1, 5);
        same_hdr[8] = 0x77;
        a.push_record_spans(&[&same_hdr[..3], &same_hdr[3..]])
            .unwrap();
        assert_eq!(a.received_blocks(), 3);
        assert_eq!(a.frame().block(2).unwrap()[2] & 0xff, 0x77);
        let payload_len_before_dup = a.frame().payload().len();

        // Duplicate Freshness::Same straddling block: first copy wins, payload unchanged.
        let mut dup_same = block(1, 1, 6);
        dup_same[8] = 0x99;
        a.push_record_spans(&[&dup_same[..10], &dup_same[10..]])
            .unwrap();
        assert_eq!(a.received_blocks(), 3);
        assert_eq!(a.frame().payload().len(), payload_len_before_dup);
        assert_eq!(a.frame().block(1).unwrap()[2] & 0xff, 0x42);

        // Malformed duplicate straddling block still fails without changing payload.
        let mut bad_dup = block(1, 1, 0);
        bad_dup[0] = 0xFF;
        bad_dup[1] = 0xFF;
        assert!(matches!(
            a.push_record_spans(&[&bad_dup[..5], &bad_dup[5..]]),
            Err(Error::BlockContentOverrun { .. })
        ));
        assert_eq!(a.received_blocks(), 3);
        assert_eq!(a.frame().payload().len(), payload_len_before_dup);

        // Rejected Freshness::Same straddling block (ballot overrun) leaves frame intact.
        let mut bad_same_hdr = block(3, 1, 0);
        bad_same_hdr[0] = 0xFF;
        bad_same_hdr[1] = 0xFF;
        assert!(matches!(
            a.push_record_spans(&[&bad_same_hdr[..4], &bad_same_hdr[4..]]),
            Err(Error::BlockContentOverrun { .. })
        ));
        let mut bad_same_body = block(3, 1, 2);
        bad_same_body[0] = 0xFF;
        bad_same_body[1] = 0xFF;
        assert!(matches!(
            a.push_record_spans(&[&bad_same_body[..10], &bad_same_body[10..]]),
            Err(Error::BlockContentOverrun { .. })
        ));
        assert_eq!(a.received_blocks(), 3);
        assert_eq!(a.frame().payload().len(), payload_len_before_dup);
        assert!(a.frame().block(3).is_none());

        // Rejected Freshness::Newer straddling block leaves prior frame intact.
        let mut bad_newer_hdr = block(4, 2, 0);
        bad_newer_hdr[0] = 0xFF;
        bad_newer_hdr[1] = 0xFF;
        assert!(matches!(
            a.push_record_spans(&[&bad_newer_hdr[..4], &bad_newer_hdr[4..]]),
            Err(Error::BlockContentOverrun { .. })
        ));
        let mut bad_newer_body = block(4, 2, 2);
        bad_newer_body[0] = 0xFF;
        bad_newer_body[1] = 0xFF;
        assert!(matches!(
            a.push_record_spans(&[&bad_newer_body[..12], &bad_newer_body[12..]]),
            Err(Error::BlockContentOverrun { .. })
        ));
        assert_eq!((a.sequence(), a.received_blocks()), (Some(1), 3));
        assert_eq!(a.frame().payload().len(), payload_len_before_dup);
        assert!(a.frame().block(0).is_some());
        assert!(a.frame().block(1).is_some());
        assert!(a.frame().block(2).is_some());

        // Valid Freshness::Newer straddling blocks (header-split and body-split).
        let newer_hdr = block(5, 2, 4);
        a.push_record_spans(&[&newer_hdr[..3], &newer_hdr[3..]])
            .unwrap();
        assert_eq!((a.sequence(), a.received_blocks()), (Some(2), 1));
        assert!(a.frame().block(0).is_none());
        assert!(a.frame().block(5).is_some());

        let newer_body = block(6, 3, 5);
        a.push_record_spans(&[&newer_body[..11], &newer_body[11..]])
            .unwrap();
        assert_eq!((a.sequence(), a.received_blocks()), (Some(3), 1));
        assert!(a.frame().block(5).is_none());
        assert!(a.frame().block(6).is_some());
        assert!(initial_payload_len > 0);
    }

    #[test]
    fn push_record_spans_matches_push_packet_across_udp_sized_splits() {
        let sof = start_of_frame(5, 40);
        let blocks: Vec<Vec<u8>> = (0..40u32)
            .map(|i| block(i, 5, ((i * 17 + 3) % 97) as u16))
            .collect();

        let mut expected = assembler();
        expected.push_packet(&sof).unwrap();
        for b in &blocks {
            expected.push_packet(b).unwrap();
        }

        let mut stream = Vec::new();
        stream.extend_from_slice(&sof);
        for (i, b) in blocks.iter().enumerate() {
            if i % 7 == 0 {
                stream.extend_from_slice(&padding_record((i % 5) as u32));
            }
            stream.extend_from_slice(b);
        }

        for split in [1400usize, 1392, 1408, 701] {
            let spans: Vec<&[u8]> = stream.chunks(split).collect();
            let mut actual = assembler();
            actual.push_record_spans(&spans).unwrap();
            assert_eq!(actual.sequence(), expected.sequence(), "split {split}");
            assert_eq!(
                actual.frame().filled(),
                expected.frame().filled(),
                "split {split}"
            );
            assert_eq!(
                actual.frame().payload(),
                expected.frame().payload(),
                "split {split}"
            );
        }
    }

    #[cfg(all(feature = "gpu", target_endian = "little"))]
    #[test]
    fn direct_payload_assembly_matches_vec_handles_spill_and_preserves_rejects() {
        let sof = start_of_frame(2, 4);
        let b0 = block(0, 2, 3);
        let b1 = block(1, 2, 4);
        let b2 = block(2, 2, 5);
        let b3 = block(3, 2, 6);

        let mut expected = assembler();
        expected.push_packet(&sof).unwrap();
        expected.push_packet(&b0).unwrap();
        expected.push_packet(&b1).unwrap();
        expected.push_packet(&b2).unwrap();
        expected.push_packet(&b3).unwrap();

        // Fits entirely in direct buffer across both push_packet_direct and push_record_spans_direct.
        let mut direct_buf = vec![0u32; 64];
        let mut active = true;
        let mut actual = assembler();
        actual
            .push_packet_direct(
                &[sof.clone(), b0.clone()].concat(),
                DirectPayloadTarget {
                    words: &mut direct_buf,
                    active: &mut active,
                },
            )
            .unwrap();
        assert!(active);

        let rest = [b1.clone(), b2.clone(), b3.clone()].concat();
        let spans: Vec<&[u8]> = rest.chunks(7).collect();
        actual
            .push_record_spans_direct(
                &spans,
                DirectPayloadTarget {
                    words: &mut direct_buf,
                    active: &mut active,
                },
            )
            .unwrap();
        assert!(active);
        assert_eq!(
            actual.frame_with_payload(&direct_buf).payload(),
            expected.frame().payload()
        );
        assert_eq!(
            actual.frame_with_payload(&direct_buf).block_offsets(),
            expected.frame().block_offsets()
        );

        // Rejected newer block leaves prior assembled frame and active state intact.
        let mut bad_newer = block(4, 3, 0);
        bad_newer[0] = 0xFF;
        bad_newer[1] = 0xFF;
        assert!(matches!(
            actual.push_packet_direct(
                &bad_newer,
                DirectPayloadTarget {
                    words: &mut direct_buf,
                    active: &mut active,
                }
            ),
            Err(Error::BlockContentOverrun { .. })
        ));
        assert!(active);
        assert_eq!(actual.sequence(), Some(2));
        assert_eq!(
            actual.frame_with_payload(&direct_buf).payload(),
            expected.frame().payload()
        );

        // Overflowing the direct slice spills cleanly to Vec<u32> and reactivates on restart.
        let mut tiny_buf = vec![0u32; 6];
        let mut tiny_active = true;
        let mut spilled = assembler();
        spilled
            .push_packet_direct(
                &[sof.clone(), b0.clone()].concat(),
                DirectPayloadTarget {
                    words: &mut tiny_buf,
                    active: &mut tiny_active,
                },
            )
            .unwrap();
        assert!(tiny_active);
        // Next block exceeds 6 words -> spills to Vec<u32> and clears tiny_active.
        spilled
            .push_record_spans_direct(
                &[&b1[..5], &b1[5..], &b2, &b3],
                DirectPayloadTarget {
                    words: &mut tiny_buf,
                    active: &mut tiny_active,
                },
            )
            .unwrap();
        assert!(!tiny_active);
        assert_eq!(spilled.frame().payload(), expected.frame().payload());

        // Newer sequence restarts and reactivates direct writes from word 0.
        let b_next = block(0, 3, 2);
        spilled
            .push_packet_direct(
                &b_next,
                DirectPayloadTarget {
                    words: &mut tiny_buf,
                    active: &mut tiny_active,
                },
            )
            .unwrap();
        assert!(tiny_active);
        assert_eq!(spilled.payload_len(), b_next.len() / 4);
        assert_eq!(
            bytemuck::cast_slice::<u32, u8>(spilled.frame_with_payload(&tiny_buf).payload()),
            b_next.as_slice()
        );
    }
}
