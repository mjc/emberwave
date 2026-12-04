//! Buffers, bind groups and read-backs: what the decoder and the encoder share.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use super::context::{QueueTurns, submit, take_turn};
use super::error::GpuError;
use super::pipelines::{Stage, with_error_scope};

/// Maximum number of upload ring slots a decoder keeps for pipelined
/// non-blocking submissions. Slot 0 is created upfront; extra slots are added
/// lazily only when earlier slots are still in flight on the GPU.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) const MAX_UPLOAD_RING_SLOTS: usize = 4;

/// Persistently CPU-mapped unified-memory GPU buffer backed by an external
/// allocator (for example Vulkan `HOST_CACHED` UMA memory).
#[doc(hidden)]
pub trait CachedUmaBuffer: Send + Sync + std::fmt::Debug {
    /// Underlying `wgpu` buffer bound by GPU passes.
    fn buffer(&self) -> &wgpu::Buffer;
    /// Read-only slice over the persistently mapped CPU backing memory.
    fn as_bytes(&self) -> &[u8];
    /// Mutable slice over the persistently mapped CPU backing memory.
    fn as_mut_bytes(&mut self) -> &mut [u8];
    /// Flushes `[offset, offset + len)` CPU writes so the GPU observes them.
    ///
    /// Implementations backed by host-coherent memory may treat this as a no-op.
    fn flush_ranges(&self, ranges: &[(u64, u64)]) -> Result<(), GpuError>;
}

/// Allocator for persistently CPU-mapped cached-UMA buffers.
#[doc(hidden)]
pub trait CachedUmaAllocator: Send + Sync + std::fmt::Debug {
    /// Allocates a persistently mapped buffer of `size` bytes with `usage`.
    fn allocate(
        &self,
        label: &str,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> Result<Box<dyn CachedUmaBuffer>, GpuError>;
}

/// Backing buffer inside a [`UmaSlot`]: either standard `wgpu` memory or a
/// persistently mapped [`CachedUmaBuffer`].
pub(crate) enum SlotBuffer {
    Wgpu(wgpu::Buffer),
    Cached(Box<dyn CachedUmaBuffer>),
}

impl SlotBuffer {
    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        match self {
            Self::Wgpu(buffer) => buffer,
            Self::Cached(cached) => cached.buffer(),
        }
    }

    pub(crate) fn destroy(&self) {
        self.buffer().destroy();
    }

    pub(crate) fn is_cached(&self) -> bool {
        matches!(self, Self::Cached(_))
    }

    pub(crate) fn cached(&self) -> Option<&dyn CachedUmaBuffer> {
        match self {
            Self::Wgpu(_) => None,
            Self::Cached(cached) => Some(cached.as_ref()),
        }
    }

    pub(crate) fn cached_mut(&mut self) -> Option<&mut dyn CachedUmaBuffer> {
        match self {
            Self::Wgpu(_) => None,
            Self::Cached(cached) => Some(cached.as_mut()),
        }
    }
}

const MAP_PENDING: u8 = 0;
const MAP_ERR_BIT: u8 = 0x80;

/// Mapping state of one upload slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotMapState {
    Mapped,
    Pending { expected: u8 },
    Unmapped,
}

/// Zero-allocation tracker for asynchronous `MAP_WRITE` buffer remapping.
///
/// Reuses one `Arc<AtomicU8>` across the lifetime of an upload slot so steady-
/// state frames neither allocate channels nor block when an earlier slot is
/// ready.
#[derive(Debug)]
pub(crate) struct MapTracker {
    state: SlotMapState,
    flag: Arc<AtomicU8>,
}

impl MapTracker {
    pub(crate) fn mapped() -> Self {
        Self {
            state: SlotMapState::Mapped,
            flag: Arc::new(AtomicU8::new(0)),
        }
    }

    pub(crate) fn is_mapped(&self) -> bool {
        self.state == SlotMapState::Mapped
    }

    pub(crate) fn is_pending(&self) -> bool {
        matches!(self.state, SlotMapState::Pending { .. })
    }

    pub(crate) fn mark_mapped(&mut self) {
        self.state = SlotMapState::Mapped;
    }

    pub(crate) fn mark_unmapped(&mut self) {
        self.state = SlotMapState::Unmapped;
    }

    /// Checks whether a pending `map_async` has completed without polling.
    pub(crate) fn poll_ready(&mut self) -> Result<bool, GpuError> {
        match self.state {
            SlotMapState::Mapped => Ok(true),
            SlotMapState::Unmapped => Ok(false),
            SlotMapState::Pending { expected } => {
                let value = self.flag.load(Ordering::Acquire);
                if value & MAP_ERR_BIT != 0 {
                    self.state = SlotMapState::Unmapped;
                    Err(GpuError::Device(
                        "mapping the upload buffer failed".to_owned(),
                    ))
                } else if value >= expected {
                    self.state = SlotMapState::Mapped;
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
        }
    }

    /// Schedules asynchronous write mapping for `buffers` after a submission.
    pub(crate) fn begin_remap(&mut self, buffers: &[&wgpu::Buffer]) {
        self.flag.store(MAP_PENDING, Ordering::Release);
        for buffer in buffers {
            let flag = Arc::clone(&self.flag);
            buffer
                .slice(..)
                .map_async(wgpu::MapMode::Write, move |result| match result {
                    Ok(()) => {
                        flag.fetch_add(1, Ordering::Release);
                    }
                    Err(_) => {
                        flag.fetch_or(MAP_ERR_BIT, Ordering::Release);
                    }
                });
        }
        self.state = SlotMapState::Pending {
            expected: buffers.len() as u8,
        };
    }

    /// Ensures `buffers` are mapped for writing, waiting only if still in flight.
    pub(crate) fn ensure_mapped(
        &mut self,
        device: &wgpu::Device,
        buffers: &[&wgpu::Buffer],
    ) -> Result<(), GpuError> {
        if self.poll_ready()? {
            return Ok(());
        }
        if self.state == SlotMapState::Unmapped {
            self.begin_remap(buffers);
        }
        // When tests or callers share one device across threads, another
        // thread's `device.poll` can dequeue our `map_async` callback and be
        // milliseconds/microseconds away from running it when our own `poll`
        // returns. Yield and re-poll before failing.
        for _ in 0..1024 {
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|error| {
                    GpuError::Device(format!("mapping the upload buffer failed: {error}"))
                })?;
            if self.poll_ready()? {
                return Ok(());
            }
            std::thread::yield_now();
        }
        self.state = SlotMapState::Unmapped;
        Err(GpuError::Device(
            "mapping the upload buffer failed".to_owned(),
        ))
    }
}

/// Quad buffers and pipeline for the fast 16-bit dequantisation.
///
/// Absent on the portable path. Present, a slot also binds these so a payload
/// resize rebuilds that group with the new payload buffer.
#[derive(Clone, Copy)]
pub(crate) struct QuadBind<'a> {
    pub stage: &'a Stage,
    pub params: &'a wgpu::Buffer,
    pub dirty_ballots: &'a wgpu::Buffer,
    pub quads_f16: &'a wgpu::Buffer,
    pub quads_f32: &'a wgpu::Buffer,
    /// Fine (`rgba16float`) and coarse (`rgba32float`) coefficient atlases.
    /// Present only on the texture dequantisation layout.
    pub coded: Option<(&'a wgpu::TextureView, &'a wgpu::TextureView)>,
}

/// Shared dequantisation bindings needed when constructing or resizing upload slots.
#[derive(Clone, Copy)]
pub(crate) struct DequantTarget<'a> {
    pub stage: &'a Stage,
    pub pyramid: &'a wgpu::Buffer,
    pub params: &'a wgpu::Buffer,
    pub dirty_ballots: &'a wgpu::Buffer,
    pub quad: Option<QuadBind<'a>>,
}

/// Shared concealment bindings needed when building per-slot concealment bind groups.
#[derive(Clone, Copy)]
pub(crate) struct ConcealTarget<'a> {
    pub layout: &'a wgpu::BindGroupLayout,
    pub pyramid: &'a wgpu::Buffer,
    pub dequant_params: &'a wgpu::Buffer,
    pub uniform: &'a wgpu::Buffer,
    pub last: &'a wgpu::Buffer,
}

/// Shared fast-path concealment bindings needed for per-slot quad/atlas conceal groups.
#[derive(Clone, Copy)]
pub(crate) struct QuadConcealTarget<'a> {
    pub layout: &'a wgpu::BindGroupLayout,
    pub pyramid: &'a wgpu::Buffer,
    pub dequant_params: &'a wgpu::Buffer,
    pub uniform: &'a wgpu::Buffer,
    pub last: &'a wgpu::Buffer,
    pub quads_f16: &'a wgpu::Buffer,
    pub quads_f32: &'a wgpu::Buffer,
    pub coded: Option<(&'a wgpu::TextureView, &'a wgpu::TextureView)>,
}

/// Framed byte slices and sizing bounds for mapped upload paths.
#[derive(Clone, Copy)]
pub(crate) struct FrameUpload<'a> {
    pub table: &'a [u8],
    pub work: &'a [u8],
    pub payload: &'a [u8],
    pub tiles: &'a [u8],
    pub table_capacity_bytes: u64,
    pub base_work_capacity_bytes: u64,
    pub needed_words: usize,
    pub min_payload_words: usize,
}

/// One UMA upload slot whose primary buffers are directly writable by the CPU
/// and bound directly by the dequantisation shader.
///
/// `storage` packs `[dequant_work | (aligned) tile_ids | (aligned) payload]` into
/// one buffer so shared-memory frames only map, write, unmap, and remap one
/// upload buffer per submission instead of two, and iDWT binds `tile_ids`
/// directly at `tiles_offset` without a GPU buffer copy.
pub(crate) struct UmaSlot {
    pub block_offsets: SlotBuffer,
    pub storage: SlotBuffer,
    pub work_binding_bytes: u64,
    pub tiles_offset: u64,
    pub payload_offset: u64,
    pub payload_capacity_words: usize,
    pub storage_generation: u64,
    pub dequant_bind_group: wgpu::BindGroup,
    /// Fast 16-bit dequantisation. `None` on the portable path.
    pub quad_dequant_bind_group: Option<wgpu::BindGroup>,
    pub conceal_bind_group: Option<wgpu::BindGroup>,
    pub quad_conceal_bind_group: Option<wgpu::BindGroup>,
    pub tracker: MapTracker,
    /// Separate mapping state for `block_offsets` so non-concealed frames
    /// avoid mapping and unmapping it every frame.
    pub table_tracker: MapTracker,
    /// Submission index tracking GPU completion for persistently mapped
    /// `CachedUmaBuffer` slots without registering `on_submitted_work_done`.
    pub last_submission: Option<wgpu::SubmissionIndex>,
    /// Set when `record_*` or `QueueWrite` wrote this cached slot through the
    /// queue without attaching a submission completion fence.
    pub record_used: bool,
}

pub(crate) fn align_up_u64(value: u64, align: u64) -> u64 {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

fn build_slot_bind_groups(
    device: &wgpu::Device,
    dequant: DequantTarget<'_>,
    storage: &wgpu::Buffer,
    work_binding_bytes: u64,
    payload_offset: u64,
) -> (wgpu::BindGroup, Option<wgpu::BindGroup>) {
    let dequant_bg = dequant_bind_group(
        device,
        dequant.stage,
        storage,
        work_binding_bytes,
        payload_offset,
        dequant.pyramid,
        dequant.params,
        dequant.dirty_ballots,
    );
    let quad_bg = dequant.quad.map(|quad| {
        quad_dequant_bind_group(
            device,
            quad,
            storage,
            work_binding_bytes,
            payload_offset,
            dequant.pyramid,
        )
    });
    (dequant_bg, quad_bg)
}

impl UmaSlot {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        dequant: DequantTarget<'_>,
        table_bytes: u64,
        base_work_bytes: u64,
        tile_capacity_bytes: u64,
        payload_capacity_words: usize,
        shared_uploads: bool,
        cached_uma: Option<&dyn CachedUmaAllocator>,
    ) -> Result<Self, GpuError> {
        let use_cached = shared_uploads && cached_uma.is_some();
        let usage = frame_buffer_usage(shared_uploads, use_cached);
        let align = u64::from(device.limits().min_storage_buffer_offset_alignment.max(16));
        let work_binding_bytes = base_work_bytes.max(16);
        let tiles_offset = align_up_u64(work_binding_bytes, align);
        let work_and_tiles_end = if tile_capacity_bytes > 0 {
            tiles_offset + tile_capacity_bytes
        } else {
            work_binding_bytes
        };
        let payload_offset = align_up_u64(work_and_tiles_end, align);
        let total_size = payload_offset + (payload_capacity_words as u64 * 4).max(16);
        let (block_offsets, storage) = match (shared_uploads, cached_uma) {
            (true, Some(allocator)) => (
                SlotBuffer::Cached(allocator.allocate(
                    "block offsets",
                    table_bytes.max(16),
                    usage,
                )?),
                SlotBuffer::Cached(allocator.allocate("dequant storage", total_size, usage)?),
            ),
            _ => (
                SlotBuffer::Wgpu(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("block offsets"),
                    size: table_bytes.max(16),
                    usage,
                    mapped_at_creation: false,
                })),
                SlotBuffer::Wgpu(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("dequant storage"),
                    size: total_size,
                    usage,
                    mapped_at_creation: shared_uploads,
                })),
            ),
        };
        let (dequant_bind_group, quad_dequant_bind_group) = build_slot_bind_groups(
            device,
            dequant,
            storage.buffer(),
            work_binding_bytes,
            payload_offset,
        );
        let tracker = if shared_uploads && !use_cached {
            MapTracker::mapped()
        } else {
            MapTracker::mapped_initial_unmapped()
        };
        Ok(Self {
            block_offsets,
            storage,
            work_binding_bytes,
            tiles_offset,
            payload_offset,
            payload_capacity_words,
            storage_generation: 0,
            dequant_bind_group,
            quad_dequant_bind_group,
            conceal_bind_group: None,
            quad_conceal_bind_group: None,
            tracker,
            table_tracker: MapTracker::mapped_initial_unmapped(),
            last_submission: None,
            record_used: false,
        })
    }

    pub(crate) fn is_cached_ready_no_poll(&self) -> bool {
        !self.record_used && self.last_submission.is_none()
    }

    pub(crate) fn poll_cached_ready(&mut self, device: &wgpu::Device) -> Result<bool, GpuError> {
        if self.record_used {
            return Ok(false);
        }
        if let Some(sub) = self.last_submission.clone() {
            match device.poll(wgpu::PollType::Wait {
                submission_index: Some(sub),
                timeout: Some(Duration::ZERO),
            }) {
                Ok(_) => {
                    self.last_submission = None;
                    Ok(true)
                }
                Err(wgpu::PollError::Timeout) => Ok(false),
                Err(error) => Err(GpuError::Device(format!(
                    "polling cached UMA upload slot failed: {error}"
                ))),
            }
        } else {
            Ok(true)
        }
    }

    pub(crate) fn wait_cached_ready(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        turns: Option<&QueueTurns>,
    ) -> Result<(), GpuError> {
        wait_for_record_slot(self, device, queue, turns)?;
        if let Some(sub) = self.last_submission.take() {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(sub),
                    timeout: None,
                })
                .map_err(|error| {
                    GpuError::Device(format!("waiting for upload slot failed: {error}"))
                })?;
        }
        Ok(())
    }

    pub(crate) fn storage_buffer(&self) -> &wgpu::Buffer {
        self.storage.buffer()
    }

    pub(crate) fn block_offsets_buffer(&self) -> &wgpu::Buffer {
        self.block_offsets.buffer()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_payload_capacity(
        &mut self,
        device: &wgpu::Device,
        dequant: DequantTarget<'_>,
        needed_words: usize,
        min_payload_words: usize,
        shared_uploads: bool,
        map_new_buffer: bool,
        cached_uma: Option<&dyn CachedUmaAllocator>,
    ) -> Result<(), GpuError> {
        if needed_words <= self.payload_capacity_words {
            return Ok(());
        }
        let limit_bytes = buffer_limit(device);
        let available_limit = limit_bytes.saturating_sub(self.payload_offset);
        let capacity_bytes =
            payload_capacity_bytes(needed_words, min_payload_words, available_limit).ok_or(
                GpuError::LimitExceeded {
                    what: "the payload of this frame",
                    needed: needed_words as u64 * 4,
                    limit: limit_bytes & !3,
                },
            )?;
        let use_cached = self.storage.is_cached();
        let usage = frame_buffer_usage(shared_uploads, use_cached);
        let total_size = self.payload_offset + capacity_bytes;
        if use_cached {
            let allocator = cached_uma.ok_or_else(|| {
                GpuError::Device("missing cached UMA allocator during resize".to_owned())
            })?;
            let storage = allocator.allocate("dequant storage", total_size, usage)?;
            let (bind_group, quad_bind_group) = with_error_scope(device, || {
                build_slot_bind_groups(
                    device,
                    dequant,
                    storage.buffer(),
                    self.work_binding_bytes,
                    self.payload_offset,
                )
            })?;
            std::mem::replace(&mut self.storage, SlotBuffer::Cached(storage)).destroy();
            self.payload_capacity_words = (capacity_bytes / 4) as usize;
            self.storage_generation = self.storage_generation.wrapping_add(1);
            self.dequant_bind_group = bind_group;
            self.quad_dequant_bind_group = quad_bind_group;
            return Ok(());
        }
        // If `storage` is recreated as `mapped_at_creation`, its tracker stays
        // consistent with `block_offsets` (mapped separately when needed).
        let mapped_at_creation = shared_uploads && map_new_buffer;
        let (storage, bind_group, quad_bind_group) = with_error_scope(device, || {
            let storage = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dequant storage"),
                size: total_size,
                usage,
                mapped_at_creation,
            });
            let (bind_group, quad_bind_group) = build_slot_bind_groups(
                device,
                dequant,
                &storage,
                self.work_binding_bytes,
                self.payload_offset,
            );
            (storage, bind_group, quad_bind_group)
        })?;
        std::mem::replace(&mut self.storage, SlotBuffer::Wgpu(storage)).destroy();
        self.payload_capacity_words = (capacity_bytes / 4) as usize;
        self.storage_generation = self.storage_generation.wrapping_add(1);
        self.dequant_bind_group = bind_group;
        self.quad_dequant_bind_group = quad_bind_group;
        if shared_uploads {
            if mapped_at_creation {
                self.tracker.mark_mapped();
            } else {
                self.tracker.mark_unmapped();
            }
        }
        Ok(())
    }

    pub(crate) fn ensure_unmapped(&mut self, device: &wgpu::Device) -> Result<(), GpuError> {
        if self.storage.is_cached() {
            return Ok(());
        }
        if self.tracker.is_pending() {
            self.tracker
                .ensure_mapped(device, &[self.storage.buffer()])?;
        }
        if self.tracker.is_mapped() {
            self.storage.buffer().unmap();
            self.tracker.mark_unmapped();
        }
        if self.table_tracker.is_pending() {
            self.table_tracker
                .ensure_mapped(device, &[self.block_offsets.buffer()])?;
        }
        if self.table_tracker.is_mapped() {
            self.block_offsets.buffer().unmap();
            self.table_tracker.mark_unmapped();
        }
        Ok(())
    }
}

impl MapTracker {
    fn mapped_initial_unmapped() -> Self {
        Self {
            state: SlotMapState::Unmapped,
            flag: Arc::new(AtomicU8::new(0)),
        }
    }
}

/// One persistent staging slot (`MAP_WRITE | COPY_SRC`) for discrete GPUs.
pub(crate) struct StagingSlot {
    pub buffer: wgpu::Buffer,
    pub tracker: MapTracker,
}

impl StagingSlot {
    pub(crate) fn new(device: &wgpu::Device, capacity_bytes: u64) -> Result<Self, GpuError> {
        let buffer = with_error_scope(device, || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("frame upload"),
                size: capacity_bytes,
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            })
        })?;
        Ok(Self {
            buffer,
            tracker: MapTracker::mapped(),
        })
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        device: &wgpu::Device,
        capacity_bytes: u64,
    ) -> Result<(), GpuError> {
        if self.buffer.size() >= capacity_bytes {
            return Ok(());
        }
        let buffer = with_error_scope(device, || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("frame upload"),
                size: capacity_bytes,
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            })
        })?;
        std::mem::replace(&mut self.buffer, buffer).destroy();
        self.tracker.mark_mapped();
        Ok(())
    }
}

/// Manages frame upload buffers for both UMA shared memory and discrete staging rings.
pub(crate) enum DecoderUploads {
    Uma {
        slots: Vec<UmaSlot>,
        next_slot: usize,
        cached_uma: Option<Arc<dyn CachedUmaAllocator>>,
    },
    Staging {
        slot: UmaSlot,
        staging: Vec<StagingSlot>,
        next_staging: usize,
    },
}

/// Result of preparing and writing a frame upload before GPU command encoding.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PreparedUpload {
    pub slot_index: usize,
    pub table_bytes: u64,
    pub work_bytes: u64,
    pub payload_bytes: u64,
    pub tile_src_offset: u64,
    pub copy_primary: bool,
    pub copy_tiles: bool,
    pub remap_table: bool,
}

impl DecoderUploads {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        dequant: DequantTarget<'_>,
        table_bytes: u64,
        base_work_bytes: u64,
        tile_capacity_bytes: u64,
        min_payload_words: usize,
        shared_uploads: bool,
        cached_uma: Option<Arc<dyn CachedUmaAllocator>>,
    ) -> Result<Self, GpuError> {
        let cached_ref = cached_uma.as_deref().filter(|_| shared_uploads);
        let slot = UmaSlot::new(
            device,
            dequant,
            table_bytes,
            base_work_bytes,
            tile_capacity_bytes,
            min_payload_words,
            shared_uploads,
            cached_ref,
        )?;
        if shared_uploads {
            Ok(Self::Uma {
                slots: vec![slot],
                next_slot: 0,
                cached_uma,
            })
        } else {
            Ok(Self::Staging {
                slot,
                staging: Vec::new(),
                next_staging: 0,
            })
        }
    }

    pub(crate) fn is_shared(&self) -> bool {
        matches!(self, Self::Uma { .. })
    }

    pub(crate) fn preview_slot_index(&self) -> usize {
        match self {
            Self::Uma {
                slots, next_slot, ..
            } => (*next_slot).min(slots.len().saturating_sub(1)),
            Self::Staging { .. } => 0,
        }
    }

    pub(crate) fn uses_cached_uma(&self) -> bool {
        matches!(
            self,
            Self::Uma {
                cached_uma: Some(_),
                ..
            }
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn acquire_ready_cached_slot(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        turns: Option<&QueueTurns>,
        dequant: DequantTarget<'_>,
        table_capacity_bytes: u64,
        base_work_capacity_bytes: u64,
        tile_capacity_bytes: u64,
        min_payload_words: usize,
        allow_ring: bool,
        non_blocking: bool,
    ) -> Result<Option<usize>, GpuError> {
        let Self::Uma {
            slots,
            next_slot,
            cached_uma: Some(cached_uma),
        } = self
        else {
            return Ok(None);
        };
        acquire_cached_uma_slot(
            slots,
            next_slot,
            device,
            queue,
            turns,
            dequant,
            table_capacity_bytes,
            base_work_capacity_bytes,
            tile_capacity_bytes,
            min_payload_words,
            allow_ring,
            non_blocking,
            cached_uma.as_ref(),
        )
    }

    pub(crate) fn slot_work_mut(
        &mut self,
        slot_index: usize,
        max_bytes: u64,
    ) -> Option<&mut [u32]> {
        let Self::Uma { slots, .. } = self else {
            return None;
        };
        let slot = &mut slots[slot_index];
        let limit = (max_bytes as usize).min(slot.tiles_offset as usize);
        let cached = slot.storage.cached_mut()?;
        let bytes = &mut cached.as_mut_bytes()[..limit];
        bytemuck::try_cast_slice_mut::<u8, u32>(bytes).ok()
    }

    pub(crate) fn slot_tiles_mut(&mut self, slot_index: usize) -> Option<&mut [u32]> {
        let Self::Uma { slots, .. } = self else {
            return None;
        };
        let slot = &mut slots[slot_index];
        let start = slot.tiles_offset as usize;
        let end = slot.payload_offset as usize;
        if start > end {
            return None;
        }
        let cached = slot.storage.cached_mut()?;
        let bytes = &mut cached.as_mut_bytes()[start..end];
        bytemuck::try_cast_slice_mut::<u8, u32>(bytes).ok()
    }

    pub(crate) fn slot_payload_mut(&mut self, slot_index: usize) -> Option<&mut [u32]> {
        let Self::Uma { slots, .. } = self else {
            return None;
        };
        let slot = &mut slots[slot_index];
        let p_off = slot.payload_offset as usize;
        let bytes_len = slot.payload_capacity_words * 4;
        let cached = slot.storage.cached_mut()?;
        let bytes = &mut cached.as_mut_bytes()[p_off..p_off + bytes_len];
        bytemuck::try_cast_slice_mut::<u8, u32>(bytes).ok()
    }

    pub(crate) fn slot_payload_words(&self, slot_index: usize, len_words: usize) -> Option<&[u32]> {
        let Self::Uma { slots, .. } = self else {
            return None;
        };
        let slot = &slots[slot_index];
        let p_off = slot.payload_offset as usize;
        let bytes_len = len_words * 4;
        let cached = slot.storage.cached()?;
        let bytes = &cached.as_bytes()[p_off..p_off + bytes_len];
        bytemuck::try_cast_slice::<u8, u32>(bytes).ok()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_direct_uma_slot(
        &mut self,
        slot_index: usize,
        table: &[u8],
        work_bytes: u64,
        tile_ranges: &[(u64, u64)],
        payload_len_words: usize,
        padding_words: usize,
    ) -> Result<PreparedUpload, GpuError> {
        let Self::Uma { slots, .. } = self else {
            return Err(GpuError::Device(
                "write_direct_uma_slot called on non-UMA uploads".to_owned(),
            ));
        };
        let slot = &mut slots[slot_index];
        let tiles_offset = slot.tiles_offset;
        assert!(
            work_bytes <= tiles_offset,
            "dequant work ({work_bytes} bytes) exceeds tiles_offset ({tiles_offset} bytes)",
        );
        let padded_words = payload_len_words + padding_words;
        assert!(
            padded_words <= slot.payload_capacity_words,
            "direct UMA payload ({padded_words} words) exceeds slot capacity ({} words)",
            slot.payload_capacity_words
        );

        let payload_padded_bytes = (padded_words * 4) as u64;
        {
            let storage_buf = slot
                .storage
                .cached_mut()
                .expect("direct UMA slot has cached storage");
            let p_off = slot.payload_offset as usize;
            let pad_start = p_off + payload_len_words * 4;
            let pad_end = p_off + padded_words * 4;
            storage_buf.as_mut_bytes()[pad_start..pad_end].fill(0);
            let mut ranges = [(0u64, 0u64); 10];
            let mut count = 0;
            if work_bytes > 0 {
                ranges[count] = (0, work_bytes);
                count += 1;
            }
            for &(tile_off, tile_len) in tile_ranges {
                if tile_len > 0 {
                    assert!(
                        tiles_offset + tile_off + tile_len <= slot.payload_offset,
                        "staged tile ids ({tiles_offset} + {tile_off} + {tile_len} bytes) overlap payload_offset ({} bytes)",
                        slot.payload_offset
                    );
                    if count < ranges.len() {
                        ranges[count] = (tiles_offset + tile_off, tile_len);
                        count += 1;
                    }
                }
            }
            if payload_padded_bytes > 0 {
                ranges[count] = (slot.payload_offset, payload_padded_bytes);
                count += 1;
            }
            storage_buf.flush_ranges(&ranges[..count])?;
        }

        let remap_table = !table.is_empty();
        if remap_table {
            let table_buf = slot
                .block_offsets
                .cached_mut()
                .expect("direct UMA slot has cached block_offsets");
            table_buf.as_mut_bytes()[..table.len()].copy_from_slice(table);
            table_buf.flush_ranges(&[(0, table.len() as u64)])?;
        }

        Ok(PreparedUpload {
            slot_index,
            table_bytes: 0,
            work_bytes: 0,
            payload_bytes: 0,
            tile_src_offset: tiles_offset,
            copy_primary: false,
            copy_tiles: false,
            remap_table,
        })
    }

    /// Primary slot (`0`) buffers for inspection or `Queue::write_buffer`.
    pub(crate) fn primary_slot(&self) -> &UmaSlot {
        match self {
            Self::Uma { slots, .. } => &slots[0],
            Self::Staging { slot, .. } => slot,
        }
    }

    pub(crate) fn slot(&self, index: usize) -> &UmaSlot {
        match self {
            Self::Uma { slots, .. } => &slots[index],
            Self::Staging { slot, .. } => slot,
        }
    }

    #[cfg(test)]
    pub(crate) fn slot_mut(&mut self, index: usize) -> &mut UmaSlot {
        match self {
            Self::Uma { slots, .. } => &mut slots[index],
            Self::Staging { slot, .. } => slot,
        }
    }

    pub(crate) fn staging_buffer(&self, index: usize) -> Option<&wgpu::Buffer> {
        match self {
            Self::Uma { .. } => None,
            Self::Staging { staging, .. } => staging.get(index).map(|s| &s.buffer),
        }
    }

    /// Ensures the shader-read buffer can hold `needed_words` for `Queue::write_buffer`
    /// paths (`record_assembled` and `TimedUpload::QueueWrite`) and unmaps slot 0.
    pub(crate) fn prepare_queue_write(
        &mut self,
        device: &wgpu::Device,
        dequant: DequantTarget<'_>,
        needed_words: usize,
        min_payload_words: usize,
    ) -> Result<(), GpuError> {
        match self {
            Self::Uma {
                slots, cached_uma, ..
            } => {
                slots[0].ensure_unmapped(device)?;
                slots[0].ensure_payload_capacity(
                    device,
                    dequant,
                    needed_words,
                    min_payload_words,
                    true,
                    false,
                    cached_uma.as_deref(),
                )?;
                if slots[0].storage.is_cached() {
                    slots[0].record_used = true;
                }
                Ok(())
            }
            Self::Staging { slot, .. } => slot.ensure_payload_capacity(
                device,
                dequant,
                needed_words,
                min_payload_words,
                false,
                false,
                None,
            ),
        }
    }

    /// Acquires and maps a UMA slot for CPU writing and ensures its payload
    /// capacity, returning `Ok(Some(slot_index))` on UMA or `Ok(None)` on
    /// discrete staging uploads.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_uma_mapped_slot(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        turns: Option<&QueueTurns>,
        dequant: DequantTarget<'_>,
        table_capacity_bytes: u64,
        base_work_capacity_bytes: u64,
        tile_capacity_bytes: u64,
        needed_words: usize,
        min_payload_words: usize,
        allow_ring: bool,
    ) -> Result<Option<usize>, GpuError> {
        let Self::Uma {
            slots,
            next_slot,
            cached_uma,
        } = self
        else {
            return Ok(None);
        };
        let slot_index = acquire_uma_slot(
            slots,
            next_slot,
            device,
            queue,
            turns,
            dequant,
            table_capacity_bytes,
            base_work_capacity_bytes,
            tile_capacity_bytes,
            min_payload_words,
            allow_ring,
            cached_uma.as_deref(),
        )?;
        let slot = &mut slots[slot_index];
        let is_cached = slot.storage.is_cached();
        if !is_cached && !slot.tracker.is_mapped() {
            slot.tracker
                .ensure_mapped(device, &[slot.storage.buffer()])?;
        }
        slot.ensure_payload_capacity(
            device,
            dequant,
            needed_words,
            min_payload_words,
            true,
            true,
            cached_uma.as_deref(),
        )?;
        Ok(Some(slot_index))
    }

    /// Checks whether UMA slot 0 is already mapped for `record_assembled`,
    /// returning `Ok(Some(0))` after ensuring payload capacity, or `Ok(None)`
    /// if the caller should use `queue.write_buffer`.
    pub(crate) fn prepare_uma_record_slot(
        &mut self,
        device: &wgpu::Device,
        dequant: DequantTarget<'_>,
        needed_words: usize,
        min_payload_words: usize,
    ) -> Result<Option<usize>, GpuError> {
        let Self::Uma {
            slots, cached_uma, ..
        } = self
        else {
            return Ok(None);
        };
        let slot = &mut slots[0];
        // `record_*` leaves submission to the caller, so cached slots use
        // `queue.write_buffer` instead of unsynchronized CPU writes.
        if slot.storage.is_cached() {
            return Ok(None);
        }
        if slot.tracker.is_pending() || slot.table_tracker.is_pending() {
            let _ = device.poll(wgpu::PollType::Poll);
            let _ = slot.tracker.poll_ready()?;
            let _ = slot.table_tracker.poll_ready()?;
        }
        if !slot.tracker.is_mapped() {
            return Ok(None);
        }
        slot.ensure_payload_capacity(
            device,
            dequant,
            needed_words,
            min_payload_words,
            true,
            true,
            cached_uma.as_deref(),
        )?;
        Ok(Some(0))
    }

    /// Writes `table`, `work`, `tiles` (by `(src_off, dst_off, len)` ranges
    /// into `slot.tiles_offset`), and `payload` into the prepared UMA slot,
    /// unmapping or flushing ranges as required.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_uma_mapped_slot(
        &mut self,
        slot_index: usize,
        device: &wgpu::Device,
        table: &[u8],
        work: &[u8],
        tiles: &[u8],
        tile_ranges: &[(u64, u64, u64)],
        payload: &[u8],
    ) -> Result<PreparedUpload, GpuError> {
        let Self::Uma { slots, .. } = self else {
            return Err(GpuError::Device(
                "finish_uma_mapped_slot called on non-UMA uploads".to_owned(),
            ));
        };
        let slot = &mut slots[slot_index];
        let is_cached = slot.storage.is_cached();
        let remap_table = !table.is_empty();
        if !is_cached && remap_table && !slot.table_tracker.is_mapped() {
            slot.table_tracker
                .ensure_mapped(device, &[slot.block_offsets.buffer()])?;
        }
        let written = write_uma_slot_ranges(slot, table, work, tiles, tile_ranges, payload);
        if !is_cached {
            slot.storage.buffer().unmap();
            slot.tracker.mark_unmapped();
            if remap_table {
                slot.block_offsets.buffer().unmap();
                slot.table_tracker.mark_unmapped();
            }
        }
        written?;
        Ok(PreparedUpload {
            slot_index,
            table_bytes: 0,
            work_bytes: 0,
            payload_bytes: 0,
            tile_src_offset: slot.tiles_offset,
            copy_primary: false,
            copy_tiles: false,
            remap_table,
        })
    }

    /// Writes `upload` into a discrete staging slot without touching the queue.
    pub(crate) fn write_staging_mapped(
        &mut self,
        device: &wgpu::Device,
        dequant: DequantTarget<'_>,
        upload: FrameUpload<'_>,
        allow_ring: bool,
    ) -> Result<PreparedUpload, GpuError> {
        let Self::Staging {
            slot,
            staging,
            next_staging,
        } = self
        else {
            return Err(GpuError::Device(
                "write_staging_mapped called on UMA uploads".to_owned(),
            ));
        };
        slot.ensure_payload_capacity(
            device,
            dequant,
            upload.needed_words,
            upload.min_payload_words,
            false,
            false,
            None,
        )?;
        let payload_cap_bytes = slot.payload_capacity_words as u64 * 4;
        let tile_src_offset =
            upload.table_capacity_bytes + upload.base_work_capacity_bytes + payload_cap_bytes;
        let capacity_bytes = tile_src_offset + upload.tiles.len() as u64;
        let slot_index =
            acquire_staging_slot(staging, next_staging, device, capacity_bytes, allow_ring)?;
        let entry = &mut staging[slot_index];
        if !entry.tracker.is_mapped() {
            entry.tracker.ensure_mapped(device, &[&entry.buffer])?;
        }
        entry.ensure_capacity(device, capacity_bytes)?;
        let written = write_staging_slot(
            entry,
            upload.table_capacity_bytes,
            upload.base_work_capacity_bytes,
            tile_src_offset,
            upload.table,
            upload.work,
            upload.payload,
            upload.tiles,
        );
        entry.buffer.unmap();
        entry.tracker.mark_unmapped();
        written?;
        Ok(PreparedUpload {
            slot_index,
            table_bytes: upload.table.len() as u64,
            work_bytes: upload.work.len() as u64,
            payload_bytes: upload.payload.len() as u64,
            tile_src_offset,
            copy_primary: true,
            copy_tiles: !upload.tiles.is_empty(),
            remap_table: false,
        })
    }

    /// Schedules asynchronous remapping (or records `submission` for cached
    /// UMA slots) right after its GPU submission.
    pub(crate) fn begin_remap(
        &mut self,
        slot_index: usize,
        remap_table: bool,
        submission: wgpu::SubmissionIndex,
    ) {
        match self {
            Self::Uma { slots, .. } => {
                let slot = &mut slots[slot_index];
                if slot.storage.is_cached() {
                    slot.last_submission = Some(submission);
                } else {
                    slot.tracker.begin_remap(&[slot.storage.buffer()]);
                    if remap_table {
                        slot.table_tracker
                            .begin_remap(&[slot.block_offsets.buffer()]);
                    }
                }
            }
            Self::Staging { staging, .. } => {
                let entry = &mut staging[slot_index];
                entry.tracker.begin_remap(&[&entry.buffer]);
            }
        }
    }

    /// Ensures the concealment bind group exists for `slot_index` using `conceal`.
    pub(crate) fn ensure_conceal_bind_group(
        &mut self,
        slot_index: usize,
        device: &wgpu::Device,
        conceal: ConcealTarget<'_>,
    ) {
        let slot = match self {
            Self::Uma { slots, .. } => &mut slots[slot_index],
            Self::Staging { slot, .. } => slot,
        };
        if slot.conceal_bind_group.is_none() {
            slot.conceal_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("conceal"),
                layout: conceal.layout,
                entries: &[
                    entry(0, slot.block_offsets.buffer()),
                    entry(1, conceal.pyramid),
                    entry(2, conceal.dequant_params),
                    entry(3, conceal.uniform),
                    entry(4, conceal.last),
                ],
            }));
        }
    }

    pub(crate) fn conceal_bind_group(&self, slot_index: usize) -> Option<&wgpu::BindGroup> {
        self.slot(slot_index).conceal_bind_group.as_ref()
    }

    /// Ensures the fast-path concealment bind group exists for `slot_index`.
    pub(crate) fn ensure_quad_conceal_bind_group(
        &mut self,
        slot_index: usize,
        device: &wgpu::Device,
        conceal: QuadConcealTarget<'_>,
    ) {
        let slot = match self {
            Self::Uma { slots, .. } => &mut slots[slot_index],
            Self::Staging { slot, .. } => slot,
        };
        if slot.quad_conceal_bind_group.is_none() {
            let mut entries = vec![
                entry(0, slot.block_offsets.buffer()),
                entry(1, conceal.pyramid),
                entry(2, conceal.dequant_params),
                entry(3, conceal.uniform),
                entry(4, conceal.last),
                entry(7, conceal.quads_f16),
                entry(8, conceal.quads_f32),
            ];
            if let Some((coded_f16, coded_f32)) = conceal.coded {
                entries.push(texture(10, coded_f16));
                entries.push(texture(11, coded_f32));
            }
            slot.quad_conceal_bind_group =
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("conceal quads"),
                    layout: conceal.layout,
                    entries: &entries,
                }));
        }
    }

    pub(crate) fn quad_conceal_bind_group(&self, slot_index: usize) -> Option<&wgpu::BindGroup> {
        self.slot(slot_index).quad_conceal_bind_group.as_ref()
    }

    /// Destroys all owned upload buffers.
    pub(crate) fn destroy_all(&self) {
        match self {
            Self::Uma { slots, .. } => {
                for slot in slots {
                    slot.block_offsets.destroy();
                    slot.storage.destroy();
                }
            }
            Self::Staging { slot, staging, .. } => {
                slot.block_offsets.destroy();
                slot.storage.destroy();
                for entry in staging {
                    entry.buffer.destroy();
                }
            }
        }
    }
}

fn wait_for_record_slot(
    slot: &mut UmaSlot,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    turns: Option<&QueueTurns>,
) -> Result<(), GpuError> {
    if !slot.record_used {
        return Ok(());
    }
    let done = Arc::new(AtomicBool::new(false));
    let ready = Arc::clone(&done);
    let register = || {
        queue.on_submitted_work_done(move || {
            ready.store(true, Ordering::Release);
        });
    };
    match turns {
        Some(turns) => turns.caller_locked(register),
        None => register(),
    }
    for _ in 0..1024 {
        if done.load(Ordering::Acquire) {
            slot.record_used = false;
            slot.last_submission = None;
            return Ok(());
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| {
                GpuError::Device(format!("waiting for upload slot failed: {error}"))
            })?;
        if done.load(Ordering::Acquire) {
            slot.record_used = false;
            slot.last_submission = None;
            return Ok(());
        }
        std::thread::yield_now();
    }
    Err(GpuError::Device(
        "waiting for queued upload slot failed".to_owned(),
    ))
}

fn find_ready_cached_slot_no_poll(slots: &[UmaSlot], start: usize) -> Option<usize> {
    let len = slots.len();
    for offset in 0..len {
        let idx = (start + offset) % len;
        if slots[idx].is_cached_ready_no_poll() {
            return Some(idx);
        }
    }
    None
}

fn poll_ready_cached_slot(
    slots: &mut [UmaSlot],
    start: usize,
    device: &wgpu::Device,
) -> Result<Option<usize>, GpuError> {
    let len = slots.len();
    for offset in 0..len {
        let idx = (start + offset) % len;
        if slots[idx].poll_cached_ready(device)? {
            return Ok(Some(idx));
        }
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn acquire_cached_uma_slot(
    slots: &mut Vec<UmaSlot>,
    next_slot: &mut usize,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    turns: Option<&QueueTurns>,
    dequant: DequantTarget<'_>,
    table_capacity_bytes: u64,
    base_work_capacity_bytes: u64,
    tile_capacity_bytes: u64,
    min_payload_words: usize,
    allow_ring: bool,
    non_blocking: bool,
    cached_uma: &dyn CachedUmaAllocator,
) -> Result<Option<usize>, GpuError> {
    if !allow_ring {
        slots[0].wait_cached_ready(device, queue, turns)?;
        *next_slot = 0;
        return Ok(Some(0));
    }

    let len = slots.len();
    if let Some(idx) = find_ready_cached_slot_no_poll(slots, *next_slot) {
        *next_slot = (idx + 1) % len;
        return Ok(Some(idx));
    }

    if let Some(idx) = poll_ready_cached_slot(slots, *next_slot, device)? {
        *next_slot = (idx + 1) % len;
        return Ok(Some(idx));
    }

    if len < MAX_UPLOAD_RING_SLOTS {
        let new_slot = with_error_scope(device, || {
            UmaSlot::new(
                device,
                dequant,
                table_capacity_bytes,
                base_work_capacity_bytes,
                tile_capacity_bytes,
                min_payload_words,
                true,
                Some(cached_uma),
            )
        })??;
        let idx = slots.len();
        slots.push(new_slot);
        *next_slot = (idx + 1) % slots.len();
        return Ok(Some(idx));
    }

    if non_blocking {
        return Ok(None);
    }

    let idx = *next_slot % len;
    slots[idx].wait_cached_ready(device, queue, turns)?;
    *next_slot = (idx + 1) % len;
    Ok(Some(idx))
}

#[allow(clippy::too_many_arguments)]
fn acquire_uma_slot(
    slots: &mut Vec<UmaSlot>,
    next_slot: &mut usize,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    turns: Option<&QueueTurns>,
    dequant: DequantTarget<'_>,
    table_capacity_bytes: u64,
    base_work_capacity_bytes: u64,
    tile_capacity_bytes: u64,
    min_payload_words: usize,
    allow_ring: bool,
    cached_uma: Option<&dyn CachedUmaAllocator>,
) -> Result<usize, GpuError> {
    if let Some(allocator) = cached_uma {
        return acquire_cached_uma_slot(
            slots,
            next_slot,
            device,
            queue,
            turns,
            dequant,
            table_capacity_bytes,
            base_work_capacity_bytes,
            tile_capacity_bytes,
            min_payload_words,
            allow_ring,
            false,
            allocator,
        )?
        .ok_or_else(|| GpuError::Device("waiting for cached UMA upload slot failed".to_owned()));
    }
    if !allow_ring {
        if slots[0].tracker.is_pending() || slots[0].table_tracker.is_pending() {
            let _ = device.poll(wgpu::PollType::Poll);
            let _ = slots[0].tracker.poll_ready()?;
            let _ = slots[0].table_tracker.poll_ready()?;
        }
        *next_slot = 0;
        return Ok(0);
    }

    let len = slots.len();
    for slot in slots.iter_mut() {
        if slot.tracker.is_pending() {
            let _ = slot.tracker.poll_ready()?;
        }
        if slot.table_tracker.is_pending() {
            let _ = slot.table_tracker.poll_ready()?;
        }
    }
    for offset in 0..len {
        let idx = (*next_slot + offset) % len;
        if slots[idx].tracker.is_mapped() {
            *next_slot = (idx + 1) % len;
            return Ok(idx);
        }
    }

    if slots
        .iter()
        .any(|slot| slot.tracker.is_pending() || slot.table_tracker.is_pending())
    {
        let _ = device.poll(wgpu::PollType::Poll);
        for slot in slots.iter_mut() {
            if slot.tracker.is_pending() {
                let _ = slot.tracker.poll_ready()?;
            }
            if slot.table_tracker.is_pending() {
                let _ = slot.table_tracker.poll_ready()?;
            }
        }
        for offset in 0..len {
            let idx = (*next_slot + offset) % len;
            if slots[idx].tracker.is_mapped() {
                *next_slot = (idx + 1) % len;
                return Ok(idx);
            }
        }
    }

    if len < MAX_UPLOAD_RING_SLOTS {
        let new_slot = with_error_scope(device, || {
            UmaSlot::new(
                device,
                dequant,
                table_capacity_bytes,
                base_work_capacity_bytes,
                tile_capacity_bytes,
                min_payload_words,
                true,
                None,
            )
        })??;
        let idx = slots.len();
        slots.push(new_slot);
        *next_slot = (idx + 1) % slots.len();
        return Ok(idx);
    }

    let idx = *next_slot % len;
    *next_slot = (idx + 1) % len;
    Ok(idx)
}

fn acquire_staging_slot(
    staging: &mut Vec<StagingSlot>,
    next_staging: &mut usize,
    device: &wgpu::Device,
    capacity_bytes: u64,
    allow_ring: bool,
) -> Result<usize, GpuError> {
    if staging.is_empty() {
        staging.push(StagingSlot::new(device, capacity_bytes)?);
        *next_staging = 0;
        return Ok(0);
    }

    if !allow_ring {
        if staging[0].tracker.is_pending() {
            let _ = device.poll(wgpu::PollType::Poll);
            let _ = staging[0].tracker.poll_ready()?;
        }
        *next_staging = 0;
        return Ok(0);
    }

    let len = staging.len();
    for slot in staging.iter_mut() {
        if slot.tracker.is_pending() {
            let _ = slot.tracker.poll_ready()?;
        }
    }
    for offset in 0..len {
        let idx = (*next_staging + offset) % len;
        if staging[idx].tracker.is_mapped() {
            *next_staging = (idx + 1) % len;
            return Ok(idx);
        }
    }

    if staging.iter().any(|slot| slot.tracker.is_pending()) {
        let _ = device.poll(wgpu::PollType::Poll);
        for slot in staging.iter_mut() {
            if slot.tracker.is_pending() {
                let _ = slot.tracker.poll_ready()?;
            }
        }
        for offset in 0..len {
            let idx = (*next_staging + offset) % len;
            if staging[idx].tracker.is_mapped() {
                *next_staging = (idx + 1) % len;
                return Ok(idx);
            }
        }
    }

    if len < MAX_UPLOAD_RING_SLOTS {
        let new_slot = StagingSlot::new(device, capacity_bytes)?;
        let idx = staging.len();
        staging.push(new_slot);
        *next_staging = (idx + 1) % staging.len();
        return Ok(idx);
    }

    let idx = *next_staging % len;
    *next_staging = (idx + 1) % len;
    Ok(idx)
}

pub(crate) fn write_uma_slot_ranges(
    slot: &mut UmaSlot,
    table: &[u8],
    work: &[u8],
    tiles: &[u8],
    tile_ranges: &[(u64, u64, u64)],
    payload: &[u8],
) -> Result<(), GpuError> {
    let tiles_offset = slot.tiles_offset;
    assert!(
        work.len() as u64 <= tiles_offset,
        "dequant work ({} bytes) exceeds tiles_offset ({tiles_offset} bytes)",
        work.len()
    );
    if let Some(storage_buf) = slot.storage.cached_mut() {
        let p_off = slot.payload_offset as usize;
        let mut ranges = [(0u64, 0u64); 10];
        let mut count = 0;
        {
            let bytes = storage_buf.as_mut_bytes();
            bytes[..work.len()].copy_from_slice(work);
            if !work.is_empty() {
                ranges[count] = (0, work.len() as u64);
                count += 1;
            }
            for &(src_off, dst_off, len) in tile_ranges {
                if len == 0 {
                    continue;
                }
                assert!(
                    tiles_offset + dst_off + len <= slot.payload_offset,
                    "staged tile ids ({tiles_offset} + {dst_off} + {len} bytes) overlap payload_offset ({} bytes)",
                    slot.payload_offset
                );
                let s = src_off as usize;
                let d = (tiles_offset + dst_off) as usize;
                let l = len as usize;
                bytes[d..d + l].copy_from_slice(&tiles[s..s + l]);
                if count < ranges.len() {
                    ranges[count] = (tiles_offset + dst_off, len);
                    count += 1;
                }
            }
            bytes[p_off..p_off + payload.len()].copy_from_slice(payload);
            if !payload.is_empty() && count < ranges.len() {
                ranges[count] = (slot.payload_offset, payload.len() as u64);
                count += 1;
            }
        }
        storage_buf.flush_ranges(&ranges[..count])?;
        if !table.is_empty() {
            let table_buf = slot
                .block_offsets
                .cached_mut()
                .expect("cached UMA slot has cached block_offsets");
            table_buf.as_mut_bytes()[..table.len()].copy_from_slice(table);
            table_buf.flush_ranges(&[(0, table.len() as u64)])?;
        }
        return Ok(());
    }

    if !table.is_empty() {
        let mut table_view = slot
            .block_offsets
            .buffer()
            .slice(..table.len() as u64)
            .get_mapped_range_mut()
            .map_err(|error| GpuError::Device(error.to_string()))?;
        table_view.slice(..).copy_from_slice(table);
    }

    let total_bytes = slot.payload_offset + payload.len() as u64;
    let mut view = slot
        .storage
        .buffer()
        .slice(..total_bytes)
        .get_mapped_range_mut()
        .map_err(|error| GpuError::Device(error.to_string()))?;
    view.slice(..work.len()).copy_from_slice(work);
    for &(src_off, dst_off, len) in tile_ranges {
        if len == 0 {
            continue;
        }
        assert!(
            tiles_offset + dst_off + len <= slot.payload_offset,
            "staged tile ids ({tiles_offset} + {dst_off} + {len} bytes) overlap payload_offset ({} bytes)",
            slot.payload_offset
        );
        let s = src_off as usize;
        let d = (tiles_offset + dst_off) as usize;
        let l = len as usize;
        view.slice(d..d + l).copy_from_slice(&tiles[s..s + l]);
    }
    let p_off = slot.payload_offset as usize;
    view.slice(p_off..p_off + payload.len())
        .copy_from_slice(payload);
    Ok(())
}

#[cfg(test)]
pub(crate) fn write_uma_slot(
    slot: &mut UmaSlot,
    table: &[u8],
    work: &[u8],
    tiles_offset: u64,
    tiles: &[u8],
    payload: &[u8],
) -> Result<(), GpuError> {
    assert_eq!(tiles_offset, slot.tiles_offset);
    let tile_ranges = if tiles.is_empty() {
        [(0u64, 0u64, 0u64); 1]
    } else {
        [(0u64, 0u64, tiles.len() as u64); 1]
    };
    let count = usize::from(!tiles.is_empty());
    write_uma_slot_ranges(slot, table, work, tiles, &tile_ranges[..count], payload)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_staging_slot(
    slot: &StagingSlot,
    work_start: u64,
    work_capacity: u64,
    tile_start: u64,
    table: &[u8],
    work: &[u8],
    payload: &[u8],
    tiles: &[u8],
) -> Result<(), GpuError> {
    let payload_start = work_start + work_capacity;
    assert!(
        payload_start + payload.len() as u64 <= tile_start,
        "staged payload ({payload_start} + {} bytes) overlaps tile_start ({tile_start} bytes)",
        payload.len()
    );
    assert!(
        tile_start + tiles.len() as u64 <= slot.buffer.size(),
        "staged tile ids ({tile_start} + {} bytes) exceed staging buffer size ({} bytes)",
        tiles.len(),
        slot.buffer.size()
    );
    let total_bytes = if tiles.is_empty() {
        payload_start + payload.len() as u64
    } else {
        tile_start + tiles.len() as u64
    };
    let mut view = slot
        .buffer
        .slice(..total_bytes)
        .get_mapped_range_mut()
        .map_err(|error| GpuError::Device(error.to_string()))?;
    if !table.is_empty() {
        view.slice(..table.len()).copy_from_slice(table);
    }
    let w_start = work_start as usize;
    view.slice(w_start..w_start + work.len())
        .copy_from_slice(work);
    let start = payload_start as usize;
    view.slice(start..start + payload.len())
        .copy_from_slice(payload);
    if !tiles.is_empty() {
        let t_start = tile_start as usize;
        view.slice(t_start..t_start + tiles.len())
            .copy_from_slice(tiles);
    }
    Ok(())
}

/// The size in bytes of a payload buffer that holds `needed_words` words on a
/// device whose buffers can be at most `limit_bytes` large, or `None` if even
/// the exact size is too much.
///
/// The size is rounded up to a power of two, so that a stream of slowly
/// growing frames does not reallocate every time, but never beyond the limit.
pub(crate) fn payload_capacity_bytes(
    needed_words: usize,
    min_payload_words: usize,
    limit_bytes: u64,
) -> Option<u64> {
    let limit = limit_bytes & !3;
    let needed = needed_words as u64 * 4;
    if needed > limit {
        return None;
    }
    let rounded = needed_words.next_power_of_two().max(min_payload_words) as u64 * 4;
    Some(rounded.min(limit))
}

/// The usage of the buffers the shaders read a frame from: written through
/// the queue, or with `shared_uploads` also mapped by the CPU (decision D53)
/// and copyable into `tile_ids` on the active command encoder. Persistently
/// mapped cached-UMA buffers omit `MAP_WRITE` because they are created via HAL.
pub(crate) fn frame_buffer_usage(shared_uploads: bool, cached_uma: bool) -> wgpu::BufferUsages {
    let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    if shared_uploads {
        usage |= wgpu::BufferUsages::COPY_SRC;
        if !cached_uma {
            usage |= wgpu::BufferUsages::MAP_WRITE;
        }
    }
    usage
}

fn entry_range(
    binding: u32,
    buffer: &wgpu::Buffer,
    offset: u64,
    size: Option<u64>,
) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset,
            size: size.and_then(std::num::NonZeroU64::new),
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn quad_dequant_bind_group(
    device: &wgpu::Device,
    quad: QuadBind<'_>,
    storage: &wgpu::Buffer,
    work_binding_bytes: u64,
    payload_offset: u64,
    pyramid: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let mut entries = vec![
        entry_range(0, storage, payload_offset, None),
        entry_range(1, storage, 0, Some(work_binding_bytes)),
        entry(2, pyramid),
        entry(3, quad.params),
        entry(4, quad.dirty_ballots),
        entry(7, quad.quads_f16),
        entry(8, quad.quads_f32),
    ];
    if let Some((coded_f16, coded_f32)) = quad.coded {
        entries.push(texture(10, coded_f16));
        entries.push(texture(11, coded_f32));
    }
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dequant quads"),
        layout: &quad.stage.layout,
        entries: &entries,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dequant_bind_group(
    device: &wgpu::Device,
    stage: &Stage,
    storage: &wgpu::Buffer,
    work_binding_bytes: u64,
    payload_offset: u64,
    pyramid: &wgpu::Buffer,
    params: &wgpu::Buffer,
    dirty_ballots: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dequant"),
        layout: &stage.layout,
        entries: &[
            entry_range(0, storage, payload_offset, None),
            entry_range(1, storage, 0, Some(work_binding_bytes)),
            entry(2, pyramid),
            entry(3, params),
            entry(4, dirty_ballots),
        ],
    })
}

/// The most bytes one buffer can have and still be bound as a storage buffer.
pub(crate) fn buffer_limit(device: &wgpu::Device) -> u64 {
    let limits = device.limits();
    limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
}

/// An error unless a buffer of `bytes` bytes fits the device's limit;
/// `what` names it in the error.
pub(crate) fn check_size(
    device: &wgpu::Device,
    what: &'static str,
    bytes: u64,
) -> Result<(), GpuError> {
    let limit = buffer_limit(device);
    if bytes > limit {
        Err(GpuError::LimitExceeded {
            what,
            needed: bytes,
            limit,
        })
    } else {
        Ok(())
    }
}

/// A buffer of at least 16 bytes, uninitialised.
pub(crate) fn buffer(
    device: &wgpu::Device,
    label: &str,
    bytes: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(16),
        usage,
        mapped_at_creation: false,
    })
}

/// A bind group entry for a whole buffer.
pub(crate) fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// A bind group entry for a texture view.
pub(crate) fn texture(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

/// A uniform buffer holding `value`, written through the queue. Not
/// `DeviceExt::create_buffer_init`, which maps the buffer at its creation
/// and panics when the device is lost (issue #35).
pub(crate) fn uniform_buffer<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    value: &T,
) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: std::mem::size_of::<T>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, bytemuck::bytes_of(value));
    buffer
}

/// Maps `buffers` for writing and waits until they are. Callers map buffers
/// the GPU is done with, so this waits for nothing but wgpu's bookkeeping;
/// only a lost device makes it fail.
pub(crate) fn map_for_writing(
    device: &wgpu::Device,
    buffers: &[&wgpu::Buffer],
) -> Result<(), GpuError> {
    let mut tracker = MapTracker::mapped_initial_unmapped();
    tracker.ensure_mapped(device, buffers)
}

/// Waits for the GPU and copies a mappable buffer's first `bytes` bytes out.
pub(crate) fn read_back(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    bytes: u64,
) -> Result<Vec<u8>, GpuError> {
    read_back_with(device, buffer, bytes, <[u8]>::to_vec)
}

/// Waits for the GPU, maps a mappable buffer's first `bytes` bytes and hands
/// them to `consume`, which can take what it needs without a copy of the
/// whole. The buffer is unmapped afterwards, also when `consume` panics.
pub(crate) fn read_back_with<T>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    bytes: u64,
    consume: impl FnOnce(&[u8]) -> T,
) -> Result<T, GpuError> {
    // Mapping and unmapping report errors through the error scopes like the
    // other calls. Waiting cannot: wgpu treats a device error while polling as
    // fatal (decision D22).
    with_error_scope(device, || {
        let slice = buffer.slice(..bytes);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            // The receiver is only gone if this function already returned.
            let _ = sender.send(result);
        });

        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| GpuError::Readback(error.to_string()))?;
        receiver
            .recv()
            .map_err(|error| GpuError::Readback(error.to_string()))?
            .map_err(|error| GpuError::Readback(error.to_string()))?;

        let view = slice
            .get_mapped_range()
            .map_err(|error| GpuError::Readback(error.to_string()))?;
        let mapped = Mapped {
            view: Some(view),
            buffer,
        };
        Ok(consume(mapped.bytes()))
    })?
}

/// A mapped range of a buffer. Dropping it, in the error scope of the read
/// and during a panic too, lets go of the range and then unmaps the buffer,
/// which must not be unmapped while it is not mapped: that is an error.
struct Mapped<'a> {
    view: Option<wgpu::BufferView>,
    buffer: &'a wgpu::Buffer,
}

impl Mapped<'_> {
    fn bytes(&self) -> &[u8] {
        self.view.as_deref().unwrap_or_default()
    }
}

impl Drop for Mapped<'_> {
    fn drop(&mut self) {
        self.view = None;
        self.buffer.unmap();
    }
}

/// Timestamp queries at the boundaries of compute passes: a beginning and an
/// end for each of a number of stages, a stage being one pass or several in
/// a row. Only on a device created with timestamps.
pub(crate) struct StageQueries {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// Nanoseconds per timestamp tick.
    period_ns: f64,
    stages: u32,
}

impl StageQueries {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue, stages: u32) -> Self {
        let bytes = u64::from(2 * stages) * 8;
        Self {
            query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("stage timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2 * stages,
            }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timestamps"),
                size: bytes,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timestamp readback"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            period_ns: f64::from(queue.get_timestamp_period()),
            stages,
        }
    }

    /// The timestamps of a pass that begins stage `begins`, ends stage
    /// `ends`, or both.
    pub(crate) fn writes(
        &self,
        begins: Option<u32>,
        ends: Option<u32>,
    ) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: begins.map(|stage| 2 * stage),
            end_of_pass_write_index: ends.map(|stage| 2 * stage + 1),
        }
    }

    /// The time of each stage, once the work with the timestamps is done:
    /// `None` for a stage whose end came before its beginning, and `None`
    /// altogether if the device wrote no timestamps. A stage shorter than one
    /// tick of the timer is a valid measurement of zero, not a missing one.
    ///
    /// The timestamps are resolved here, in a submission of their own. With
    /// the work, in its command buffer, Metal now and then resolved the last
    /// stages before their timestamps were written, and gave the previous
    /// frame's or an end before the beginning. The submission takes a turn of
    /// `turns`, the context's, if it has any (decision D60).
    pub(crate) fn read(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        turns: Option<&QueueTurns>,
    ) -> Result<Option<Vec<Option<Duration>>>, GpuError> {
        self.read_count(device, queue, turns, self.stages)
    }

    /// Reads the timestamps for the first `stages` stages.
    pub(crate) fn read_count(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        turns: Option<&QueueTurns>,
        stages: u32,
    ) -> Result<Option<Vec<Option<Duration>>>, GpuError> {
        let stages = stages.min(self.stages);
        let bytes = u64::from(2 * stages) * 8;
        let mut recording = take_turn(turns, device, queue);
        with_error_scope(device, || {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("timestamps"),
            });
            encoder.resolve_query_set(&self.query_set, 0..2 * stages, &self.resolve, 0);
            encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.readback, 0, bytes);
            submit(queue, turns, [encoder.finish()]);
        })?;
        recording.submitted();
        drop(recording);
        let bytes = read_back(device, &self.readback, bytes)?;
        let ticks: Vec<u64> = bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        // A device that wrote nothing leaves zeros.
        if ticks.iter().all(|&tick| tick == 0) {
            return Ok(None);
        }
        Ok(Some(
            ticks
                .chunks_exact(2)
                .map(|pair| {
                    (pair[1] >= pair[0]).then(|| {
                        Duration::from_secs_f64((pair[1] - pair[0]) as f64 * self.period_ns * 1e-9)
                    })
                })
                .collect(),
        ))
    }
}
