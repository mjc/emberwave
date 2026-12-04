//! The C API of emberwave: PyroWave decoding and encoding on the GPU for C,
//! and for any language that can call C functions.
//!
//! `include/emberwave.h` is generated from this file by cbindgen, and
//! `tests/header.rs` fails when it is out of date. `examples/c/decode.c` and
//! `examples/c/encode.c` show the API in use, and `README.md` how to build
//! and link it.
//!
//! The conventions, which the header repeats:
//!
//! - Functions that can fail return an [`EmberwaveStatus`]. After a failure,
//!   [`emberwave_last_error`] describes it, on the thread that made the call.
//! - Objects are opaque. `*_create` makes one, `*_destroy` frees it, and
//!   destroying `NULL` does nothing.
//! - A context may be used by several threads at once. A decoder or an
//!   encoder may move between threads, but only one thread may use it at a
//!   time. A context keeps a few hundred bytes for every thread that has
//!   called it or its decoders and encoders, until they are all destroyed,
//!   as wgpu keeps its error scopes by thread: call from a pool of threads,
//!   not from new ones without end.
//! - A panic inside emberwave is caught and reported as
//!   `EMBERWAVE_STATUS_INTERNAL`. Destroy the object it happened in.
//! - Later versions may add statuses: treat any status but
//!   `EMBERWAVE_STATUS_OK` as a failure.
//! - A struct passed by pointer starts with `struct_size`, which the caller
//!   sets to `sizeof` the struct, as its header declares it, before the call:
//!   for the structs it passes in and for those it gets filled in. emberwave
//!   reads and writes no more bytes than that, and takes members a shorter
//!   struct lacks as zeros, their defaults, so that a program built with an
//!   older header works with a newer library (decision D69).
//! - Callbacks the caller gives emberwave must not call emberwave.
//! - `EMBERWAVE_VERSION` is the version of the header,
//!   `emberwave_version_number()` that of the library.
//! - The calls on Metal, Vulkan and Direct3D objects of the caller's are
//!   provisional: until a client has used them, a minor version may change
//!   them (decision D69).

use std::cell::RefCell;
use std::collections::VecDeque;
use std::ffi::{CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use emberwave_core::bitstream::{
    ChromaSiting, ChromaSubsampling, ColorPrimaries, Component, Error as BitstreamError,
    FrameLayout, Header, Pwv1Header, SequenceHeader, TransferFunction, YcbcrRange, YcbcrTransform,
};
use emberwave_core::color::{ColorMatrix, ColorParams, RgbOrder};
use emberwave_core::encode::{self, EncodeError, Signalling};
use emberwave_core::gpu::{
    Decoder, Encoder, GpuContext, GpuError, GpuOptions, PLANE_FORMAT, PLANE_FORMAT_R16, QueueTurns,
    TexturePicture,
};

/// The result of a call. Later versions may add statuses: treat any but
/// `EMBERWAVE_STATUS_OK` as a failure.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmberwaveStatus {
    /// The call succeeded.
    Ok = 0,
    /// A pointer was `NULL`, a value out of range, a struct's `struct_size`
    /// too small, or an object that does not fit the call, such as a texture
    /// of another device, size or kind.
    InvalidArgument = 1,
    /// The data is not a PyroWave stream this decoder can take: malformed, of
    /// another picture size or chroma format, or not a start of frame header
    /// where one was expected.
    Bitstream = 2,
    /// No GPU adapter matched the options, or it refused to create a device.
    NoGpu = 3,
    /// The picture needs more GPU memory than the device allows.
    LimitExceeded = 4,
    /// The GPU reported an error, or reading the picture back failed.
    Gpu = 5,
    /// The GPU device was lost (a driver reset, or a GPU that went away). The
    /// context and its decoders and encoders cannot be used any more; create
    /// new ones.
    DeviceLost = 6,
    /// A bug in emberwave. Destroy the object the call was made on.
    Internal = 7,
    /// The system lacks the graphics API of the call, which makes a context
    /// on it or wraps one of its objects (Metal's off Apple's systems,
    /// Vulkan's off Linux, Android and 64-bit Windows, Direct3D's off
    /// Windows), or the device lacks an optional GPU capability required by
    /// the call, such as `EMBERWAVE_PLANE_FORMAT_R16`
    /// (`EMBERWAVE_CONTEXT_FEATURE_PLANE_R16`). The calls that take what a
    /// platform context made give `EMBERWAVE_STATUS_INVALID_ARGUMENT` for a
    /// context of another kind.
    Unsupported = 8,
    /// An output array or buffer of the caller's, or an encode's budget, is
    /// too small. Where the call can tell how much it needs, it stores that
    /// where its documentation says.
    BufferTooSmall = 9,
}

/// The major version of emberwave that this header belongs to.
pub const EMBERWAVE_VERSION_MAJOR: u32 = 0;
/// The minor version of emberwave that this header belongs to.
pub const EMBERWAVE_VERSION_MINOR: u32 = 19;
/// The patch version of emberwave that this header belongs to.
pub const EMBERWAVE_VERSION_PATCH: u32 = 0;
/// The version this header belongs to as one number, major times 10000 plus
/// minor times 100 plus patch: 1600 for 0.16.0. `emberwave_version_number()`
/// gives the library's, which differs when a program runs with another
/// library than the one it was built for.
pub const EMBERWAVE_VERSION: u32 = 1900;

/// The library's version as `EMBERWAVE_VERSION` numbers it, from the crate's.
const VERSION_NUMBER: u32 = decimal(env!("CARGO_PKG_VERSION_MAJOR")) * 10000
    + decimal(env!("CARGO_PKG_VERSION_MINOR")) * 100
    + decimal(env!("CARGO_PKG_VERSION_PATCH"));

// The header's version is the crate's: a release changes both.
const _: () = assert!(
    VERSION_NUMBER == EMBERWAVE_VERSION
        && EMBERWAVE_VERSION
            == EMBERWAVE_VERSION_MAJOR * 10000
                + EMBERWAVE_VERSION_MINOR * 100
                + EMBERWAVE_VERSION_PATCH,
    "EMBERWAVE_VERSION* is not the crate's version"
);

/// The number written in decimal `digits`.
const fn decimal(digits: &str) -> u32 {
    let bytes = digits.as_bytes();
    let mut value = 0;
    let mut at = 0;
    while at < bytes.len() {
        value = value * 10 + (bytes[at] - b'0') as u32;
        at += 1;
    }
    value
}

/// 4:2:0: the chroma planes have half the width and height of the luma plane,
/// whose width and height are even.
pub const EMBERWAVE_CHROMA_420: u32 = 0;
/// 4:4:4: the chroma planes have the size of the luma plane.
pub const EMBERWAVE_CHROMA_444: u32 = 1;

/// Any backend this build supports: Vulkan, Metal or Direct3D 12.
pub const EMBERWAVE_BACKEND_ANY: u32 = 0;
/// Vulkan.
pub const EMBERWAVE_BACKEND_VULKAN: u32 = 1;
/// Metal.
pub const EMBERWAVE_BACKEND_METAL: u32 = 2;
/// Direct3D 12.
pub const EMBERWAVE_BACKEND_DX12: u32 = 4;

/// Only a software adapter will do: Mesa's lavapipe, or WARP on Windows.
pub const EMBERWAVE_CONTEXT_SOFTWARE: u32 = 1;

/// A GPU of a kind wgpu does not name.
pub const EMBERWAVE_DEVICE_OTHER: u32 = 0;
/// A GPU that shares the CPU's memory, such as Apple silicon's.
pub const EMBERWAVE_DEVICE_INTEGRATED: u32 = 1;
/// A GPU with memory of its own.
pub const EMBERWAVE_DEVICE_DISCRETE: u32 = 2;
/// A virtual GPU, such as a virtual machine's.
pub const EMBERWAVE_DEVICE_VIRTUAL: u32 = 3;
/// A software adapter on the CPU, such as lavapipe or WARP.
pub const EMBERWAVE_DEVICE_CPU: u32 = 4;

/// A context of `emberwave_context_create`, on a device and queue of its own.
pub const EMBERWAVE_CONTEXT_KIND_OWN: u32 = 0;
/// A context of `emberwave_context_create_metal`, on the caller's Metal
/// device and queue.
pub const EMBERWAVE_CONTEXT_KIND_METAL: u32 = 1;
/// A context of `emberwave_context_create_vulkan`, on the caller's Vulkan
/// device and queue.
pub const EMBERWAVE_CONTEXT_KIND_VULKAN: u32 = 2;
/// A context of `emberwave_context_create_d3d12`, on a device of its own on
/// the adapter the caller named, for textures it shares.
pub const EMBERWAVE_CONTEXT_KIND_D3D12: u32 = 3;

/// Bit flag in `EmberwaveContextInfo.features` indicating that the context
/// supports `EMBERWAVE_PLANE_FORMAT_R16` decoded plane textures.
pub const EMBERWAVE_CONTEXT_FEATURE_PLANE_R16: u32 = 1 << 0;
/// Bit flag in `EmberwaveContextInfo.features` indicating that decoders on the
/// context can store 8-bit decoded planes directly into storage-capable plane
/// textures (`VK_IMAGE_USAGE_STORAGE_BIT` on Vulkan,
/// `MTLTextureUsageShaderWrite` on Metal) instead of copying from a packed
/// buffer.
pub const EMBERWAVE_CONTEXT_FEATURE_PLANE_STORES: u32 = 1 << 1;

/// The ITU-R BT.601 matrix.
pub const EMBERWAVE_MATRIX_BT601: u32 = 0;
/// The ITU-R BT.709 matrix.
pub const EMBERWAVE_MATRIX_BT709: u32 = 1;
/// The ITU-R BT.2020 matrix, non-constant luminance.
pub const EMBERWAVE_MATRIX_BT2020: u32 = 2;

/// Video range: luma from 16 to 235, chroma from 16 to 240.
pub const EMBERWAVE_RANGE_LIMITED: u32 = 0;
/// Full range: 0 to 255.
pub const EMBERWAVE_RANGE_FULL: u32 = 1;

/// 4:2:0 chroma sits between the two luma samples it covers.
pub const EMBERWAVE_SITING_CENTER: u32 = 0;
/// 4:2:0 chroma sits on the left one of the two luma samples it covers.
pub const EMBERWAVE_SITING_LEFT: u32 = 1;
/// The primaries of sRGB and BT.709.
pub const EMBERWAVE_PRIMARIES_SRGB: u32 = 0;
/// The primaries of BT.2020.
pub const EMBERWAVE_PRIMARIES_BT2020: u32 = 1;
/// The sRGB transfer function, for standard dynamic range.
pub const EMBERWAVE_TRANSFER_SRGB: u32 = 0;
/// The PQ transfer function of SMPTE ST 2084, for high dynamic range.
pub const EMBERWAVE_TRANSFER_PQ: u32 = 1;

/// A texture of four unsigned normalised 8-bit channels, red first and alpha
/// 255: `MTLPixelFormatRGBA8Unorm` in Metal.
pub const EMBERWAVE_TEXTURE_RGBA8: u32 = 0;
/// A texture of four unsigned normalised 8-bit channels, blue first and alpha
/// 255: `MTLPixelFormatBGRA8Unorm` in Metal, the format of most display
/// surfaces, onto which a copy needs the same order.
pub const EMBERWAVE_TEXTURE_BGRA8: u32 = 1;

/// 8-bit unsigned normalised plane format (`R8Unorm`: `VK_FORMAT_R8_UNORM`,
/// `MTLPixelFormatR8Unorm`, `DXGI_FORMAT_R8_UNORM`), the default.
pub const EMBERWAVE_PLANE_FORMAT_R8: u32 = 0;
/// 16-bit unsigned normalised plane format (`R16Unorm`: `VK_FORMAT_R16_UNORM`,
/// `MTLPixelFormatR16Unorm`, `DXGI_FORMAT_R16_UNORM`), for 10-bit and
/// higher-precision decoded planes.
pub const EMBERWAVE_PLANE_FORMAT_R16: u32 = 1;

/// The luma plane, for `emberwave_texture_create_plane`, the functions that
/// wrap a plane of the caller's for decodes
/// (`emberwave_texture_from_metal_plane`,
/// `emberwave_texture_from_vulkan_plane`), and those that wrap one to encode
/// (`emberwave_texture_from_metal_source`,
/// `emberwave_texture_from_vulkan_source`).
pub const EMBERWAVE_PLANE_Y: u32 = 0;
/// The blue-difference chroma plane, for the same functions as
/// `EMBERWAVE_PLANE_Y`.
pub const EMBERWAVE_PLANE_CB: u32 = 1;
/// The red-difference chroma plane, for the same functions as
/// `EMBERWAVE_PLANE_Y`.
pub const EMBERWAVE_PLANE_CR: u32 = 2;
/// The two chroma planes interleaved in one texture of two unsigned
/// normalised 8-bit channels, Cb in the first and Cr in the second, as the
/// second plane of NV12 holds them: `MTLPixelFormatRG8Unorm` in Metal,
/// `VK_FORMAT_R8G8_UNORM` in Vulkan. Only for the textures encoders read,
/// `emberwave_texture_from_metal_source` and
/// `emberwave_texture_from_vulkan_source` (decision D62).
pub const EMBERWAVE_PLANE_CBCR: u32 = 3;
/// The whole picture as R', G' and B', in one texture of four unsigned
/// normalised 8-bit channels whose fourth is not read, as screen captures
/// hold their pictures: `MTLPixelFormatBGRA8Unorm` or
/// `MTLPixelFormatRGBA8Unorm` in Metal, `VK_FORMAT_B8G8R8A8_UNORM` or
/// `VK_FORMAT_R8G8B8A8_UNORM` in Vulkan, `DXGI_FORMAT_B8G8R8A8_UNORM` or
/// `DXGI_FORMAT_R8G8B8A8_UNORM` in Direct3D. Only for the textures encoders
/// read (`emberwave_texture_from_metal_source`,
/// `emberwave_texture_from_vulkan_source`,
/// `emberwave_texture_from_d3d12_source`), which convert it to Y'CbCr as
/// they read it (decision D65).
pub const EMBERWAVE_PLANE_RGB: u32 = 4;

/// How `emberwave_context_create` chooses the GPU.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmberwaveContextOptions {
    /// `sizeof(EmberwaveContextOptions)` (decision D69).
    pub struct_size: u32,
    /// `EMBERWAVE_BACKEND_*` values combined with `|`, or
    /// `EMBERWAVE_BACKEND_ANY`.
    pub backends: u32,
    /// `EMBERWAVE_CONTEXT_*` flags combined with `|`, or 0.
    pub flags: u32,
}

/// What a stream says about its pictures.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmberwaveStreamInfo {
    /// `sizeof(EmberwaveStreamInfo)`, set by the caller before the call
    /// (decision D69).
    pub struct_size: u32,
    /// Width of the pictures in pixels.
    pub width: u32,
    /// Height of the pictures in pixels.
    pub height: u32,
    /// `EMBERWAVE_CHROMA_420` or `EMBERWAVE_CHROMA_444`.
    pub chroma: u32,
    /// The colour matrix the stream signals: `EMBERWAVE_MATRIX_BT709` or
    /// `EMBERWAVE_MATRIX_BT2020`.
    pub matrix: u32,
    /// `EMBERWAVE_RANGE_LIMITED` or `EMBERWAVE_RANGE_FULL`.
    pub range: u32,
    /// `EMBERWAVE_SITING_CENTER` or `EMBERWAVE_SITING_LEFT`.
    pub chroma_siting: u32,
    /// The frame rate as a fraction, from a PWV1 file header; 0/0 when it is
    /// not known.
    pub frame_rate_num: u32,
    /// See `frame_rate_num`.
    pub frame_rate_den: u32,
}

/// The sizes of the planes a decoder writes or an encoder reads.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmberwaveFrameInfo {
    /// `sizeof(EmberwaveFrameInfo)`, set by the caller before the call
    /// (decision D69).
    pub struct_size: u32,
    /// Width of the luma plane, and of the picture.
    pub width: u32,
    /// Height of the luma plane, and of the picture.
    pub height: u32,
    /// `EMBERWAVE_CHROMA_420` or `EMBERWAVE_CHROMA_444`.
    pub chroma: u32,
    /// Width of each chroma plane.
    pub chroma_width: u32,
    /// Height of each chroma plane.
    pub chroma_height: u32,
}

/// The GPU a context runs on, from `emberwave_context_info`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmberwaveContextInfo {
    /// `sizeof(EmberwaveContextInfo)`, set by the caller before the call
    /// (decision D69).
    pub struct_size: u32,
    /// `EMBERWAVE_BACKEND_VULKAN`, `EMBERWAVE_BACKEND_METAL` or
    /// `EMBERWAVE_BACKEND_DX12`.
    pub backend: u32,
    /// An `EMBERWAVE_DEVICE_*` value: what kind of GPU it is.
    pub device_type: u32,
    /// The adapter's PCI vendor ID, or 0 where the backend gives none, as
    /// Metal does.
    pub vendor_id: u32,
    /// The adapter's PCI device ID, or 0 where the backend gives none.
    pub device_id: u32,
    /// An `EMBERWAVE_CONTEXT_KIND_*` value: which call made the context.
    pub kind: u32,
    /// Optional features supported by the context: `EMBERWAVE_CONTEXT_FEATURE_*`
    /// flags combined with `|`, or 0.
    pub features: u32,
}

/// What a decoder has received of the frame it is assembling, from
/// `emberwave_decoder_reception`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmberwaveReception {
    /// `sizeof(EmberwaveReception)`, set by the caller before the call
    /// (decision D69).
    pub struct_size: u32,
    /// Distinct blocks of the frame that have arrived.
    pub received_blocks: u32,
    /// Blocks the frame has: as many as its start of frame header announced,
    /// or, until that arrives, as many as the picture can hold.
    pub total_blocks: u32,
    /// 1 once the frame's start of frame header has arrived, 0 before.
    pub has_start_of_frame: u32,
}

/// Where a decoder writes one plane or picture.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmberwavePlane {
    /// The first byte of the first row.
    pub data: *mut u8,
    /// Bytes from the start of one row to the start of the next: at least the
    /// width of the plane, or three times the width for RGB.
    pub stride: usize,
    /// Bytes that may be written from `data` on: at least `stride` times the
    /// rows less one, plus a row.
    pub size: usize,
}

/// The colour conversion of `emberwave_decoder_decode_rgb`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmberwaveColor {
    /// `sizeof(EmberwaveColor)` (decision D69).
    pub struct_size: u32,
    /// An `EMBERWAVE_MATRIX_*` value.
    pub matrix: u32,
    /// An `EMBERWAVE_RANGE_*` value.
    pub range: u32,
    /// An `EMBERWAVE_SITING_*` value.
    pub chroma_siting: u32,
}

/// What the frames of an encoder say about their colours, in every start of
/// frame header. A decoder converts to RGB with the matrix, the range and the
/// chroma siting; the primaries and the transfer function are for whatever
/// shows the picture.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmberwaveSignalling {
    /// `sizeof(EmberwaveSignalling)` (decision D69).
    pub struct_size: u32,
    /// `EMBERWAVE_MATRIX_BT709` or `EMBERWAVE_MATRIX_BT2020`: the format
    /// cannot signal BT.601.
    pub matrix: u32,
    /// An `EMBERWAVE_RANGE_*` value.
    pub range: u32,
    /// An `EMBERWAVE_SITING_*` value.
    pub chroma_siting: u32,
    /// An `EMBERWAVE_PRIMARIES_*` value.
    pub primaries: u32,
    /// An `EMBERWAVE_TRANSFER_*` value.
    pub transfer: u32,
}

/// One plane of a picture to encode, in the caller's memory.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmberwaveSourcePlane {
    /// The first byte of the first row.
    pub data: *const u8,
    /// Bytes from the start of one row to the start of the next: at least the
    /// width of the plane.
    pub stride: usize,
    /// Bytes that may be read from `data` on: at least `stride` times the
    /// rows less one, plus a row.
    pub size: usize,
}

/// One packet of a frame: where it starts in the frame and how many bytes it
/// has.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EmberwavePacket {
    /// Bytes before the packet in the frame.
    pub offset: usize,
    /// Bytes of the packet.
    pub size: usize,
}

/// One contiguous span of record-framed packet bytes passed to
/// `emberwave_decoder_push_spans`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmberwaveSpan {
    /// Bytes of the span; may be `NULL` only when `size` is 0.
    pub data: *const u8,
    /// Number of bytes in the span.
    pub size: usize,
}

// The threads the header promises: a context is used by several threads at
// once, and decoders, encoders and textures move between threads. A change
// that broke this would fail to build, not mislead callers (decision D69).
const _: () = {
    const fn shared<T: Send + Sync>() {}
    const fn movable<T: Send>() {}
    shared::<EmberwaveContext>();
    movable::<EmberwaveDecoder>();
    movable::<EmberwaveEncoder>();
    movable::<EmberwaveTexture>();
};

const SUBMISSION_RING_CAPACITY: usize = 128;

enum SubmissionLookup {
    Done,
    Unknown,
    Tracked(wgpu::SubmissionIndex),
}

struct SubmissionRingInner {
    next_id: u64,
    entries: VecDeque<(u64, wgpu::SubmissionIndex)>,
}

struct SubmissionRing {
    inner: Mutex<SubmissionRingInner>,
}

impl SubmissionRing {
    fn new() -> Self {
        Self {
            inner: Mutex::new(SubmissionRingInner {
                next_id: 1,
                entries: VecDeque::with_capacity(SUBMISSION_RING_CAPACITY),
            }),
        }
    }

    fn record(&self, submission: wgpu::SubmissionIndex) -> u64 {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let id = inner.next_id;
        inner.next_id = inner.next_id.wrapping_add(1).max(1);
        if inner.entries.len() >= SUBMISSION_RING_CAPACITY {
            inner.entries.pop_front();
        }
        inner.entries.push_back((id, submission));
        id
    }

    fn lookup(&self, id: u64) -> SubmissionLookup {
        if id == 0 {
            return SubmissionLookup::Done;
        }
        let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, submission)) = inner.entries.iter().find(|(entry_id, _)| *entry_id == id) {
            return SubmissionLookup::Tracked(submission.clone());
        }
        if id < inner.next_id && inner.entries.front().is_some_and(|(front, _)| id < *front) {
            SubmissionLookup::Done
        } else {
            SubmissionLookup::Unknown
        }
    }
}

/// A GPU device, shared by the decoders and encoders created on it. Creating
/// one compiles the shaders, so make one and keep it.
pub struct EmberwaveContext {
    context: GpuContext,
    adapter: CString,
    /// Whether the context runs on the caller's own Metal queue
    /// (`emberwave_context_create_metal`), where decodes need not wait.
    shared_queue: bool,
    /// Whether the context runs on the caller's own Vulkan device
    /// (`emberwave_context_create_vulkan`).
    vulkan: bool,
    /// Whether the context is one of `emberwave_context_create_d3d12`, whose
    /// decoders and encoders take turns at its queue, as the fences of the
    /// `_d3d12` calls need (decision D63).
    d3d12: bool,
    submissions: Arc<SubmissionRing>,
}

impl EmberwaveContext {
    /// A new context of `created`'s, on the caller's Metal queue with
    /// `shared_queue`, on the caller's Vulkan device with `vulkan`, and for
    /// textures shared with Direct3D with `d3d12`.
    fn boxed(created: GpuContext, shared_queue: bool, vulkan: bool, d3d12: bool) -> *mut Self {
        let info = created.adapter_info();
        let adapter = format!("{} ({:?})", info.name, info.backend).replace('\0', "");
        Box::into_raw(Box::new(Self {
            context: created,
            adapter: CString::new(adapter).unwrap_or_default(),
            shared_queue,
            vulkan,
            d3d12,
            submissions: Arc::new(SubmissionRing::new()),
        }))
    }
}

/// Lets go of `object`, made on a context of `turns`, under the caller's lock
/// of the queue if there is one: the last of wgpu's handles to a queue waits
/// for it to be idle (decision D61). A panic is caught.
fn let_go<T>(object: Box<T>, turns: Option<Arc<QueueTurns>>) {
    let _ = catch_unwind(AssertUnwindSafe(move || match turns {
        Some(turns) => turns.caller_locked(move || drop(object)),
        None => drop(object),
    }));
}

/// Decodes the frames of one stream: one picture size and chroma format.
pub struct EmberwaveDecoder {
    decoder: Decoder,
    /// Whether the decoder's context runs on the caller's own Metal queue,
    /// which the decoder keeps when the context is destroyed.
    shared_queue: bool,
    /// Whether the decoder's context runs on the caller's own Vulkan device.
    vulkan: bool,
    /// Whether the decoder's context is one of
    /// `emberwave_context_create_d3d12`.
    d3d12: bool,
    /// The turns at the queue of the decoder's context, if it has any.
    turns: Option<Arc<QueueTurns>>,
    submissions: Arc<SubmissionRing>,
    last_submission: AtomicU64,
}

/// A texture on a decoder's GPU device that the decodes into textures fill
/// with the picture, `emberwave_decoder_decode_texture` and
/// `emberwave_decoder_submit_texture_metal`, or with one of its planes,
/// `emberwave_decoder_decode_plane_textures` and
/// `emberwave_decoder_submit_plane_textures_metal`, and their `_vulkan` and
/// `_d3d12` forms, for the caller's graphics API to read on the GPU.
/// emberwave makes it (`emberwave_texture_create`,
/// `emberwave_texture_create_plane`,
/// `emberwave_texture_create_plane_with_format`), wraps a Metal texture or a
/// Vulkan image of the caller's (`emberwave_texture_from_metal`,
/// `emberwave_texture_from_metal_plane`, `emberwave_texture_from_vulkan`,
/// `emberwave_texture_from_vulkan_plane`), or opens a Direct3D texture the
/// caller shares (`emberwave_texture_from_d3d12`,
/// `emberwave_texture_from_d3d12_plane`).
///
/// Or a texture of the caller's that holds a plane of a picture to encode,
/// for `emberwave_encoder_encode_textures` and its `_vulkan` and `_d3d12`
/// forms to read (`emberwave_texture_from_metal_source`,
/// `emberwave_texture_from_vulkan_source`,
/// `emberwave_texture_from_d3d12_source`, decision D62). An 8-bit plane
/// texture (`EMBERWAVE_PLANE_FORMAT_R8`) serves the decoders and encoders of
/// its context whose pictures have planes of its size, so 8-bit planes a
/// decode put into textures can be encoded again; 16-bit
/// (`EMBERWAVE_PLANE_FORMAT_R16`) plane textures are for decode output only.
///
/// How the decodes and the caller's reads of a texture are ordered:
/// - On a context of `emberwave_context_create`, emberwave works on a queue
///   of its own. A decode that waits returns once the GPU has written the
///   texture, so the caller's work committed afterwards, on any queue of the
///   device, reads the picture. Nothing orders the next decode after the
///   caller's work that may still read the texture: keep a texture for each
///   command buffer of the caller's that may still read one, and one to
///   decode into, three with a display's synchronisation and two frames in
///   flight, and decode only into one whose readers have completed.
/// - On a context of `emberwave_context_create_metal`, emberwave works on the
///   caller's queue, and for a texture whose hazards Metal tracks the queue
///   orders both ways, for the decodes that wait and those that do not: the
///   caller's command buffers committed to it after the call read the
///   picture, and a decode waits for those committed before it. One texture
///   takes every frame (decision D43).
/// - A texture whose hazards Metal does not track, as a caller's from a heap
///   usually is, is ordered by neither: only the decodes that wait take it,
///   and with textures in turn, as on a context of emberwave's own queue.
/// - The queue orders only command buffers that use the texture: one that
///   does not may run beside the decode and finish first. Whatever else reads
///   the memory, such as an `AVSampleBufferDisplayLayer` given the pixel
///   buffer of a texture, or the CPU, waits until the GPU has written it:
///   until a decode that waits returns, or until a command buffer that uses
///   the texture, committed to the queue after a decode that does not wait,
///   has completed.
/// - On a context of `emberwave_context_create_vulkan`, emberwave works on
///   the caller's queue. A decode that waits returns once the GPU has
///   written the image, and nothing orders the next decode after the
///   caller's reads: keep images in turn, as on a context of emberwave's own
///   queue. The decodes that do not wait,
///   `emberwave_decoder_submit_texture_vulkan` and
///   `emberwave_decoder_submit_plane_textures_vulkan`, take semaphores: one
///   that the decode waits for, signalled when the caller's reads of the
///   image end, and one that the caller's reads wait for. With them one
///   image takes every frame. Between calls an image is in
///   `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL` (decision D61).
/// - On a context of `emberwave_context_create_d3d12`, a texture the caller
///   shares from Direct3D takes only the `_d3d12` calls, ordered by the
///   fences of their `EmberwaveD3D12Sync`: one that the call's work waits
///   for, signalled when the caller's reads end, and one it signals when the
///   texture holds the picture. With them one texture takes every frame. The
///   other calls refuse such a texture with
///   `EMBERWAVE_STATUS_INVALID_ARGUMENT` (decision D63).
pub struct EmberwaveTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    /// The context whose device it is on, which decodes into it and encodes
    /// from it must use.
    context_id: u64,
    /// What the texture holds. A plane of 4:4:4 has the size of the others,
    /// so only this tells them apart.
    holds: Holds,
    /// Whether Metal tracks the texture's hazards, which the decodes that do
    /// not wait need (decision D43). Those emberwave makes are tracked, and
    /// a caller's texture from a heap usually is not.
    tracked: bool,
    /// Cached `VkImage` handle for textures on the caller's Vulkan device
    /// (`emberwave_context_create_vulkan`), or 0 otherwise, avoiding per-frame
    /// HAL lock lookups.
    #[cfg_attr(
        not(any(
            target_os = "linux",
            target_os = "android",
            all(windows, target_pointer_width = "64")
        )),
        allow(dead_code)
    )]
    vulkan_image_handle: u64,
    /// Whether the texture is the caller's, shared with its Direct3D 12 or
    /// Direct3D 11 device: only the `_d3d12` calls take it, which leave it in
    /// `D3D12_RESOURCE_STATE_COMMON` (decision D63).
    d3d12: bool,
    /// Duplicated NT handle for a shared Direct3D 12 resource, retained so
    /// `CompareObjectHandles` detects duplicate shared resources after the
    /// caller closes its input handles.
    #[cfg(windows)]
    d3d12_handle: Option<d3d12::SharedHandle>,
}

impl EmberwaveTexture {
    /// A new texture of `decoder`'s, for `plane` or for the RGB picture.
    fn boxed(
        decoder: &EmberwaveDecoder,
        texture: wgpu::Texture,
        plane: Option<Component>,
    ) -> *mut Self {
        let wrapping = Wrapping::decoder(decoder, plane);
        Box::into_raw(Box::new(Self::wrap(&wrapping, texture, true)))
    }

    /// `texture`, on the device of `wrapping` and for what it holds.
    fn wrap(wrapping: &Wrapping<'_>, texture: wgpu::Texture, tracked: bool) -> Self {
        let view = texture.create_view(&Default::default());
        let vulkan_image_handle = if wrapping.vulkan {
            vulkan_raw_image(&texture)
        } else {
            0
        };
        Self {
            texture,
            view,
            context_id: wrapping.context_id,
            holds: wrapping.holds,
            tracked,
            vulkan_image_handle,
            d3d12: false,
            #[cfg(windows)]
            d3d12_handle: None,
        }
    }
}

/// What an `EmberwaveTexture` holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Holds {
    /// The RGB picture, which decodes into a texture put in.
    Picture,
    /// The Y, Cb or Cr plane.
    Plane(Component),
    /// Cb and Cr interleaved, which encoders read (decision D62).
    Chroma,
}

impl Holds {
    /// The texture's size in pictures of `layout`. Read where textures of
    /// the caller's are wrapped, as `Wrapping` is.
    #[cfg_attr(
        not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "linux",
            target_os = "android",
            windows
        )),
        allow(dead_code)
    )]
    fn size(self, layout: &FrameLayout) -> (u32, u32) {
        match self {
            Self::Picture => (layout.width(), layout.height()),
            Self::Plane(component) => layout.plane_size(component),
            Self::Chroma => layout.plane_size(Component::Cb),
        }
    }

    /// The texture, with its owner, for messages: "the plane's" or so.
    /// Read where Metal textures are checked.
    #[cfg_attr(not(any(target_os = "macos", target_os = "ios")), allow(dead_code))]
    fn whose(self) -> &'static str {
        match self {
            Self::Picture => "picture's",
            Self::Plane(_) => "plane's",
            Self::Chroma => "chroma planes'",
        }
    }
}

/// What a texture of the caller's is wrapped for: a decoder that fills it,
/// or an encoder that reads it. Read where textures of the caller's are
/// wrapped: Metal's, Vulkan's and Direct3D's.
#[cfg_attr(
    not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "linux",
        target_os = "android",
        windows
    )),
    allow(dead_code)
)]
struct Wrapping<'a> {
    device: &'a wgpu::Device,
    context_id: u64,
    /// Whether the context runs on the caller's own Vulkan device.
    vulkan: bool,
    /// The block layout of the pictures, whose sizes the texture has.
    layout: &'a FrameLayout,
    holds: Holds,
    /// Whether an encoder reads the texture, rather than a decoder fill it.
    read: bool,
    /// Whether the decoder stores planes into textures (decision D52), as
    /// it does on Metal and Vulkan adapters supporting 8-bit storage textures.
    #[cfg_attr(
        not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "linux",
            target_os = "android",
            all(windows, target_pointer_width = "64")
        )),
        allow(dead_code)
    )]
    stores_planes: bool,
    /// Whether the decoder supports 16-bit normalised plane textures
    /// (`R16Unorm`). Read where textures of the caller's are wrapped.
    #[cfg_attr(
        not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "linux",
            target_os = "android",
            windows
        )),
        allow(dead_code)
    )]
    r16_planes: bool,
}

#[cfg_attr(
    not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "linux",
        target_os = "android",
        windows
    )),
    allow(dead_code)
)]
impl<'a> Wrapping<'a> {
    /// For the decodes of `decoder`, into the picture or `plane`.
    fn decoder(decoder: &'a EmberwaveDecoder, plane: Option<Component>) -> Self {
        Self {
            device: decoder.decoder.device(),
            context_id: decoder.decoder.context_id(),
            vulkan: decoder.vulkan,
            layout: decoder.decoder.layout(),
            holds: plane.map_or(Holds::Picture, Holds::Plane),
            read: false,
            stores_planes: decoder.decoder.stores_planes(),
            r16_planes: decoder.decoder.supports_plane_format(PLANE_FORMAT_R16),
        }
    }

    /// For the encodes of `encoder`, from what `holds` says.
    fn encoder(encoder: &'a EmberwaveEncoder, holds: Holds) -> Self {
        Self {
            device: encoder.encoder.device(),
            context_id: encoder.encoder.context_id(),
            vulkan: encoder.vulkan,
            layout: encoder.encoder.layout(),
            holds,
            read: true,
            stores_planes: false,
            r16_planes: false,
        }
    }

    /// The texture's size.
    fn size(&self) -> (u32, u32) {
        self.holds.size(self.layout)
    }
}

/// Encodes the pictures of one stream on the GPU: one picture size and
/// chroma format.
pub struct EmberwaveEncoder {
    encoder: Encoder,
    /// Whether the encoder's context runs on the caller's own Vulkan device.
    vulkan: bool,
    /// Whether the encoder's context is one of
    /// `emberwave_context_create_d3d12`.
    d3d12: bool,
    /// The turns at the queue of the encoder's context, if it has any.
    turns: Option<Arc<QueueTurns>>,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

/// A failed call: the status to return, and the message for
/// [`emberwave_last_error`].
struct Failure(EmberwaveStatus, String);

impl Failure {
    fn argument(message: impl Into<String>) -> Self {
        Self(EmberwaveStatus::InvalidArgument, message.into())
    }
}

impl From<GpuError> for Failure {
    fn from(error: GpuError) -> Self {
        let status = match &error {
            GpuError::NoAdapter(_) | GpuError::RequestDevice(_) => EmberwaveStatus::NoGpu,
            GpuError::LimitExceeded { .. } | GpuError::TooLarge => EmberwaveStatus::LimitExceeded,
            GpuError::Device(_) | GpuError::Readback(_) => EmberwaveStatus::Gpu,
            GpuError::DeviceLost(_) => EmberwaveStatus::DeviceLost,
            GpuError::IncompleteFrame { .. } | GpuError::Bitstream(_) => EmberwaveStatus::Bitstream,
            GpuError::Encode(EncodeError::BudgetTooSmall { .. }) => EmberwaveStatus::BufferTooSmall,
            GpuError::Unsupported(_) => EmberwaveStatus::Unsupported,
            // Planes the encoder cannot take, from emberwave_encoder_encode;
            // a texture a decode cannot fill.
            GpuError::Encode(_) | GpuError::Texture(_) | GpuError::InvalidArgument(_) => {
                EmberwaveStatus::InvalidArgument
            }
            // A failure this version does not know of yet.
            _ => EmberwaveStatus::Internal,
        };
        Self(status, error.to_string())
    }
}

impl From<BitstreamError> for Failure {
    fn from(error: BitstreamError) -> Self {
        Self(EmberwaveStatus::Bitstream, error.to_string())
    }
}

/// A struct of the C API that starts with `struct_size` (decision D69).
///
/// # Safety
///
/// The type is `repr(C)`, its first member is the `u32` `struct_size`, and
/// any bytes are a value of it, zeros its defaults: its members are
/// integers, raw pointers and optional function pointers.
unsafe trait Versioned: Copy {
    /// The struct's name, for errors.
    const NAME: &'static str;
    /// The least `struct_size` a caller may give: where the last member of
    /// the struct's first layout, that of 0.17.0, ends. A member added later
    /// lies past it.
    const FIRST_SIZE: usize;
}

/// Makes each struct [`Versioned`], given the last member of its first
/// layout, which never changes, and its last member now, which changes when
/// a member is added. It checks at compile time that `struct_size` comes
/// first, and that no padding follows the last member: a member added there
/// would leave the struct's size, and so `struct_size`, as it was, and the
/// library would read it from the padding of an older caller's struct.
macro_rules! versioned {
    ($($name:ident { first_ends_with: $first:ident: $first_ty:ty, ends_with: $last:ident: $last_ty:ty }),* $(,)?) => {$(
        // SAFETY: repr(C), `struct_size` first, which the assertions below
        // check, and integers, raw pointers and optional function pointers
        // only.
        unsafe impl Versioned for $name {
            const NAME: &'static str = stringify!($name);
            const FIRST_SIZE: usize =
                std::mem::offset_of!($name, $first) + std::mem::size_of::<$first_ty>();
        }

        const _: () = {
            assert!(std::mem::offset_of!($name, struct_size) == 0);
            assert!(
                std::mem::offset_of!($name, $last) + std::mem::size_of::<$last_ty>()
                    == std::mem::size_of::<$name>(),
                "padding after the last member"
            );
            assert!(<$name as Versioned>::FIRST_SIZE <= std::mem::size_of::<$name>());
        };

        /// Zeros, the defaults, with `struct_size` set.
        impl Default for $name {
            fn default() -> Self {
                // SAFETY: zeros are a value of a `Versioned` struct.
                let mut value: Self = unsafe { std::mem::MaybeUninit::zeroed().assume_init() };
                value.struct_size = std::mem::size_of::<Self>() as u32;
                value
            }
        }
    )*};
}

versioned!(
    EmberwaveContextOptions { first_ends_with: flags: u32, ends_with: flags: u32 },
    EmberwaveStreamInfo { first_ends_with: frame_rate_den: u32, ends_with: frame_rate_den: u32 },
    EmberwaveFrameInfo { first_ends_with: chroma_height: u32, ends_with: chroma_height: u32 },
    EmberwaveColor { first_ends_with: chroma_siting: u32, ends_with: chroma_siting: u32 },
    EmberwaveSignalling { first_ends_with: transfer: u32, ends_with: transfer: u32 },
    EmberwaveVulkanInstance {
        first_ends_with: extensions: *const *const c_char,
        ends_with: extensions: *const *const c_char
    },
    EmberwaveVulkanDevice { first_ends_with: user: *mut c_void, ends_with: user: *mut c_void },
    EmberwaveVulkanImage { first_ends_with: user: *mut c_void, ends_with: user: *mut c_void },
    EmberwaveVulkanSync { first_ends_with: signal_value: u64, ends_with: end_query: u32 },
    EmberwaveD3D12Sync { first_ends_with: signal_value: u64, ends_with: signal_value: u64 },
    EmberwaveContextInfo { first_ends_with: kind: u32, ends_with: features: u32 },
    EmberwaveReception {
        first_ends_with: has_start_of_frame: u32,
        ends_with: has_start_of_frame: u32
    },
);

/// The `struct_size` of the struct at `ptr`, `what` to the caller, checked
/// to be at least the struct's first size.
///
/// # Safety
///
/// `ptr` points to a struct of `T`'s kind, whose first member is
/// `struct_size`.
unsafe fn struct_size<T: Versioned>(ptr: *const T, what: &str) -> Result<usize, Failure> {
    // SAFETY: an aligned `T` starts with a `u32`, as the caller promises.
    let size = unsafe { ptr.cast::<u32>().read() } as usize;
    if size < T::FIRST_SIZE {
        return Err(Failure::argument(format!(
            "{what}.struct_size is {size}, less than the {} bytes of an {}: set it to sizeof({})",
            T::FIRST_SIZE,
            T::NAME,
            T::NAME
        )));
    }
    Ok(size)
}

/// The struct at `ptr`, `None` for `NULL`: the bytes its `struct_size`
/// covers, up to the size this version knows, and zeros, the defaults, for
/// the members past them, which a caller built with an older header lacks.
///
/// # Safety
///
/// `ptr` is `NULL` or points to `struct_size` readable bytes of a struct of
/// `T`'s kind.
unsafe fn read_struct<T: Versioned>(ptr: *const T, what: &str) -> Result<Option<T>, Failure> {
    if ptr.is_null() {
        return Ok(None);
    }
    // SAFETY: as the caller promises.
    let size = unsafe { struct_size(ptr, what) }?;
    let mut value = std::mem::MaybeUninit::<T>::zeroed();
    // SAFETY: the caller's struct has `size` readable bytes, and as many of
    // them as `T` has go into the zeroed value, which any bytes are a value
    // of (`Versioned`).
    unsafe {
        std::ptr::copy_nonoverlapping(
            ptr.cast::<u8>(),
            value.as_mut_ptr().cast::<u8>(),
            size.min(std::mem::size_of::<T>()),
        );
        Ok(Some(value.assume_init()))
    }
}

/// [`read_struct`] for a struct that may not be `NULL`.
///
/// # Safety
///
/// As for [`read_struct`].
unsafe fn read_given<T: Versioned>(ptr: *const T, what: &str) -> Result<T, Failure> {
    // SAFETY: as the caller promises.
    unsafe { read_struct(ptr, what) }?.ok_or_else(|| Failure::argument(format!("{what} is NULL")))
}

/// Writes `value` to the struct at `out`, `what` to the caller: the members
/// after `struct_size`, which stays the caller's, as far as its size covers.
///
/// # Safety
///
/// `out` is `NULL` or points to `struct_size` writable bytes of a struct of
/// `T`'s kind.
unsafe fn write_struct<T: Versioned>(out: *mut T, what: &str, value: T) -> Result<(), Failure> {
    if out.is_null() {
        return Err(Failure::argument(format!("{what} is NULL")));
    }
    // SAFETY: as the caller promises.
    let size = unsafe { struct_size(out, what) }?.min(std::mem::size_of::<T>());
    let skip = std::mem::size_of::<u32>();
    // SAFETY: `size` is at least the first size, so past `struct_size`, and
    // the caller's struct has that many writable bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&value as *const T).cast::<u8>().add(skip),
            out.cast::<u8>().add(skip),
            size - skip,
        );
    }
    Ok(())
}

/// Runs the body of an API function: keeps the message of a failure for
/// [`emberwave_last_error`] and turns a panic into
/// [`EmberwaveStatus::Internal`].
fn run(body: impl FnOnce() -> Result<(), Failure>) -> EmberwaveStatus {
    run_or_lost(body, || None)
}

/// Like [`run`], but a panic is reported as a lost device if `lost` says the
/// device is lost. wgpu panics when the device fails while it waits for the
/// GPU (decision D22), after it has recorded the loss.
fn run_or_lost(
    body: impl FnOnce() -> Result<(), Failure>,
    lost: impl FnOnce() -> Option<String>,
) -> EmberwaveStatus {
    let Failure(status, message) = match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => return EmberwaveStatus::Ok,
        Ok(Err(failure)) => failure,
        Err(panic) => match lost() {
            Some(reason) => GpuError::DeviceLost(reason).into(),
            None => {
                let detail = panic
                    .downcast_ref::<&str>()
                    .map(|text| (*text).to_owned())
                    .or_else(|| panic.downcast_ref::<String>().cloned())
                    .unwrap_or_default();
                Failure(
                    EmberwaveStatus::Internal,
                    format!("internal error: {detail}"),
                )
            }
        },
    };
    // C strings end at the first NUL, so a message is cut there.
    let bytes: Vec<u8> = message
        .into_bytes()
        .into_iter()
        .take_while(|&b| b != 0)
        .collect();
    let message = CString::new(bytes).unwrap_or_default();
    // Not `with`: from a thread-local destructor that runs after this one's,
    // it would panic outside any `catch_unwind`, and abort the process. Then
    // the message is lost, and the status still returned.
    let _ = LAST_ERROR.try_with(|last| *last.borrow_mut() = message);
    status
}

/// The bytes `data` points to; C may pass `NULL` when `size` is 0.
///
/// # Safety
///
/// `data` is `NULL`, or points to `size` readable bytes that stay unchanged
/// while the returned slice is used.
unsafe fn input<'a>(data: *const u8, size: usize) -> Result<&'a [u8], Failure> {
    if size == 0 {
        return Ok(&[]);
    }
    if data.is_null() {
        return Err(Failure::argument("data is NULL"));
    }
    if size > isize::MAX as usize {
        return Err(Failure::argument("size is too large"));
    }
    // SAFETY: not NULL, not too large, and the caller promises `size` bytes.
    Ok(unsafe { std::slice::from_raw_parts(data, size) })
}

/// Stores `value` where `out` points.
///
/// # Safety
///
/// `out` is `NULL` or points to memory where a `T` may be written.
unsafe fn output<T>(out: *mut T, what: &str, value: T) -> Result<(), Failure> {
    if out.is_null() {
        return Err(Failure::argument(format!("{what} is NULL")));
    }
    // SAFETY: not NULL, and the caller promises that it may be written.
    unsafe { out.write(value) };
    Ok(())
}

/// The decoder `decoder` points to.
///
/// # Safety
///
/// `decoder` is `NULL` or a live decoder.
unsafe fn live<'a>(decoder: *const EmberwaveDecoder) -> Result<&'a EmberwaveDecoder, Failure> {
    // SAFETY: as the caller promises.
    unsafe { decoder.as_ref() }.ok_or_else(|| Failure::argument("decoder is NULL"))
}

/// The decoder `decoder` points to, for a call that changes it.
///
/// # Safety
///
/// `decoder` is `NULL` or a live decoder that no other thread is using.
unsafe fn live_mut<'a>(
    decoder: *mut EmberwaveDecoder,
) -> Result<&'a mut EmberwaveDecoder, Failure> {
    // SAFETY: as the caller promises.
    unsafe { decoder.as_mut() }.ok_or_else(|| Failure::argument("decoder is NULL"))
}

/// Why the device of the decoder `decoder` points to was lost, if it was.
///
/// # Safety
///
/// `decoder` is `NULL` or a live decoder.
unsafe fn lost(decoder: *const EmberwaveDecoder) -> Option<String> {
    // SAFETY: as the caller promises.
    unsafe { decoder.as_ref() }.and_then(|decoder| decoder.decoder.lost())
}

/// The encoder `encoder` points to, for a call that changes it.
///
/// # Safety
///
/// `encoder` is `NULL` or a live encoder that no other thread is using.
unsafe fn live_encoder<'a>(
    encoder: *mut EmberwaveEncoder,
) -> Result<&'a mut EmberwaveEncoder, Failure> {
    // SAFETY: as the caller promises.
    unsafe { encoder.as_mut() }.ok_or_else(|| Failure::argument("encoder is NULL"))
}

/// Why the device of the encoder `encoder` points to was lost, if it was.
///
/// # Safety
///
/// `encoder` is `NULL` or a live encoder.
unsafe fn encoder_lost(encoder: *const EmberwaveEncoder) -> Option<String> {
    // SAFETY: as the caller promises.
    unsafe { encoder.as_ref() }.and_then(|encoder| encoder.encoder.lost())
}

/// The chroma format an `EMBERWAVE_CHROMA_*` value names.
fn chroma_subsampling(chroma: u32) -> Result<ChromaSubsampling, Failure> {
    match chroma {
        EMBERWAVE_CHROMA_420 => Ok(ChromaSubsampling::Yuv420),
        EMBERWAVE_CHROMA_444 => Ok(ChromaSubsampling::Yuv444),
        other => Err(Failure::argument(format!("unknown chroma format {other}"))),
    }
}

/// The conversion to RGB that `color` asks for, or with `NULL` the one the
/// frame's start of frame header signals (BT.709, video range and centred
/// chroma while that header has not arrived).
///
/// # Safety
///
/// `color` is `NULL` or points to an `EmberwaveColor`.
unsafe fn conversion(
    decoder: &EmberwaveDecoder,
    color: *const EmberwaveColor,
) -> Result<ColorParams, Failure> {
    // SAFETY: as the caller promises.
    match unsafe { read_struct(color, "color") }? {
        Some(color) => color_params(&color),
        None => Ok(decoder
            .decoder
            .start_of_frame()
            .map(ColorParams::from_stream)
            .unwrap_or_default()),
    }
}

/// The error of creating a decoder or an encoder of the caller's size: an
/// invalid size is the caller's numbers, not a stream's.
fn creation_failure(error: GpuError) -> Failure {
    match error {
        GpuError::Bitstream(BitstreamError::InvalidDimensions { .. }) => {
            Failure::argument(error.to_string())
        }
        other => other.into(),
    }
}

fn signalling(value: &EmberwaveSignalling) -> Result<Signalling, Failure> {
    Ok({
        let mut signalling = Signalling::default();
        signalling.color_primaries = match value.primaries {
            EMBERWAVE_PRIMARIES_SRGB => ColorPrimaries::Srgb,
            EMBERWAVE_PRIMARIES_BT2020 => ColorPrimaries::Bt2020,
            other => return Err(Failure::argument(format!("unknown primaries {other}"))),
        };
        signalling.transfer_function = match value.transfer {
            EMBERWAVE_TRANSFER_SRGB => TransferFunction::Srgb,
            EMBERWAVE_TRANSFER_PQ => TransferFunction::Pq,
            other => {
                return Err(Failure::argument(format!(
                    "unknown transfer function {other}"
                )));
            }
        };
        signalling.ycbcr_transform = match value.matrix {
            EMBERWAVE_MATRIX_BT709 => YcbcrTransform::Bt709,
            EMBERWAVE_MATRIX_BT2020 => YcbcrTransform::Bt2020,
            EMBERWAVE_MATRIX_BT601 => {
                return Err(Failure::argument(
                    "the format cannot signal the BT.601 matrix",
                ));
            }
            other => return Err(Failure::argument(format!("unknown matrix {other}"))),
        };
        signalling.ycbcr_range = match value.range {
            EMBERWAVE_RANGE_LIMITED => YcbcrRange::Limited,
            EMBERWAVE_RANGE_FULL => YcbcrRange::Full,
            other => return Err(Failure::argument(format!("unknown range {other}"))),
        };
        signalling.chroma_siting = match value.chroma_siting {
            EMBERWAVE_SITING_CENTER => ChromaSiting::Center,
            EMBERWAVE_SITING_LEFT => ChromaSiting::Left,
            other => return Err(Failure::argument(format!("unknown chroma siting {other}"))),
        };
        signalling
    })
}

/// The bytes of a source plane of `rows` rows of `row_bytes` bytes, from the
/// first byte of the first row to the last byte of the last.
///
/// # Safety
///
/// `source.data` is `NULL` or points to `source.size` readable bytes that
/// stay unchanged while the slice is used.
unsafe fn source_plane<'a>(
    source: &EmberwaveSourcePlane,
    name: &str,
    row_bytes: usize,
    rows: usize,
) -> Result<&'a [u8], Failure> {
    if source.data.is_null() {
        return Err(Failure::argument(format!("{name}.data is NULL")));
    }
    if source.stride < row_bytes {
        return Err(Failure::argument(format!(
            "{name}.stride is {}, less than the {row_bytes} bytes of a row",
            source.stride
        )));
    }
    let span = source
        .stride
        .checked_mul(rows.saturating_sub(1))
        .and_then(|bytes| bytes.checked_add(row_bytes))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| {
            Failure::argument(format!(
                "{name} spans more memory than a pointer can address"
            ))
        })?;
    if source.size < span {
        return Err(Failure::argument(format!(
            "{name}.size is {}, less than the {span} bytes its {rows} rows span",
            source.size
        )));
    }
    // SAFETY: not NULL, not too large, and the caller promises the bytes.
    Ok(unsafe { std::slice::from_raw_parts(source.data, span) })
}

fn chroma_code(chroma: ChromaSubsampling) -> u32 {
    match chroma {
        ChromaSubsampling::Yuv420 => EMBERWAVE_CHROMA_420,
        ChromaSubsampling::Yuv444 => EMBERWAVE_CHROMA_444,
    }
}

fn stream_info(stream: &SequenceHeader) -> Result<EmberwaveStreamInfo, Failure> {
    let color = ColorParams::from_stream(stream);
    Ok(EmberwaveStreamInfo {
        struct_size: std::mem::size_of::<EmberwaveStreamInfo>() as u32,
        width: stream.width,
        height: stream.height,
        chroma: chroma_code(stream.chroma),
        matrix: match color.matrix {
            ColorMatrix::Bt601 => EMBERWAVE_MATRIX_BT601,
            ColorMatrix::Bt709 => EMBERWAVE_MATRIX_BT709,
            ColorMatrix::Bt2020 => EMBERWAVE_MATRIX_BT2020,
            // A stream signals BT.709 or BT.2020, one bit: a matrix the C API
            // has no constant for cannot come from one. Should a later
            // version of the core add one without a constant here, the call
            // fails as a bug of emberwave's, not with a wrong matrix.
            other => {
                return Err(Failure(
                    EmberwaveStatus::Internal,
                    format!("the stream's matrix {other:?} has no C constant"),
                ));
            }
        },
        range: match color.range {
            YcbcrRange::Limited => EMBERWAVE_RANGE_LIMITED,
            YcbcrRange::Full => EMBERWAVE_RANGE_FULL,
        },
        chroma_siting: match color.chroma_siting {
            ChromaSiting::Center => EMBERWAVE_SITING_CENTER,
            ChromaSiting::Left => EMBERWAVE_SITING_LEFT,
        },
        frame_rate_num: 0,
        frame_rate_den: 0,
    })
}

fn gpu_options(options: &EmberwaveContextOptions) -> Result<GpuOptions, Failure> {
    const BACKENDS: [(u32, wgpu::Backends); 3] = [
        (EMBERWAVE_BACKEND_VULKAN, wgpu::Backends::VULKAN),
        (EMBERWAVE_BACKEND_METAL, wgpu::Backends::METAL),
        (EMBERWAVE_BACKEND_DX12, wgpu::Backends::DX12),
    ];
    let known = BACKENDS.iter().fold(0, |bits, (bit, _)| bits | bit);
    if options.backends & !known != 0 {
        return Err(Failure::argument(format!(
            "unknown backend bits {:#x}",
            options.backends & !known
        )));
    }
    if options.flags & !EMBERWAVE_CONTEXT_SOFTWARE != 0 {
        return Err(Failure::argument(format!(
            "unknown flags {:#x}",
            options.flags & !EMBERWAVE_CONTEXT_SOFTWARE
        )));
    }
    let mut backends = wgpu::Backends::empty();
    for (bit, backend) in BACKENDS {
        if options.backends & bit != 0 {
            backends |= backend;
        }
    }
    if backends.is_empty() {
        backends = wgpu::Backends::PRIMARY;
    }
    let mut chosen = GpuOptions::default();
    chosen.backends = backends;
    chosen.power_preference = wgpu::PowerPreference::HighPerformance;
    chosen.force_fallback_adapter = options.flags & EMBERWAVE_CONTEXT_SOFTWARE != 0;
    Ok(chosen)
}

fn color_params(color: &EmberwaveColor) -> Result<ColorParams, Failure> {
    Ok(ColorParams::new(
        match color.matrix {
            EMBERWAVE_MATRIX_BT601 => ColorMatrix::Bt601,
            EMBERWAVE_MATRIX_BT709 => ColorMatrix::Bt709,
            EMBERWAVE_MATRIX_BT2020 => ColorMatrix::Bt2020,
            other => return Err(Failure::argument(format!("unknown matrix {other}"))),
        },
        match color.range {
            EMBERWAVE_RANGE_LIMITED => YcbcrRange::Limited,
            EMBERWAVE_RANGE_FULL => YcbcrRange::Full,
            other => return Err(Failure::argument(format!("unknown range {other}"))),
        },
        match color.chroma_siting {
            EMBERWAVE_SITING_CENTER => ChromaSiting::Center,
            EMBERWAVE_SITING_LEFT => ChromaSiting::Left,
            other => return Err(Failure::argument(format!("unknown chroma siting {other}"))),
        },
    ))
}

/// Checks that `target` takes `rows` rows of `row_bytes` bytes: its pointer is
/// not `NULL`, its stride is at least a row, and its size reaches the last
/// byte, which is addressable.
fn check_target(
    target: &EmberwavePlane,
    name: &str,
    row_bytes: usize,
    rows: usize,
) -> Result<(), Failure> {
    if target.data.is_null() {
        return Err(Failure::argument(format!("{name}.data is NULL")));
    }
    if target.stride < row_bytes {
        return Err(Failure::argument(format!(
            "{name}.stride is {}, less than the {row_bytes} bytes of a row",
            target.stride
        )));
    }
    let span = target
        .stride
        .checked_mul(rows.saturating_sub(1))
        .and_then(|bytes| bytes.checked_add(row_bytes))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| {
            Failure::argument(format!(
                "{name} spans more memory than a pointer can address"
            ))
        })?;
    if target.size < span {
        return Err(Failure(
            EmberwaveStatus::BufferTooSmall,
            format!(
                "{name}.size is {}, less than the {span} bytes its {rows} rows span",
                target.size
            ),
        ));
    }
    Ok(())
}

/// Copies `line` into row `row` of `target`, through a pointer rather than a
/// slice: the caller's memory may be uninitialised, which a `&mut [u8]` must
/// not refer to.
///
/// # Safety
///
/// `target` passed [`check_target`] for rows of `line.len()` bytes and more
/// than `row` rows, and the memory it describes may be written and does not
/// overlap `line`.
unsafe fn copy_row(line: &[u8], row: usize, target: &EmberwavePlane) {
    // SAFETY: the row lies within the span check_target accepted, which the
    // caller promises may be written.
    unsafe {
        std::ptr::copy_nonoverlapping(
            line.as_ptr(),
            target.data.add(row * target.stride),
            line.len(),
        );
    }
}

/// The version of emberwave, such as `"0.3.0"`. The string is static.
#[unsafe(no_mangle)]
pub extern "C" fn emberwave_version() -> *const c_char {
    const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), "\0");
    VERSION.as_ptr().cast()
}

/// The version of the library as one number, as `EMBERWAVE_VERSION` numbers
/// the header's: 1600 for 0.16.0. A program compares the two to learn that
/// it runs with another library than the one it was built for.
#[unsafe(no_mangle)]
pub extern "C" fn emberwave_version_number() -> u32 {
    VERSION_NUMBER
}

/// Describes the last failure on the calling thread, or is empty if no call on
/// it has failed. The string stays valid until the next failing call on the
/// same thread, and no longer than the thread: copy it to keep it, or to
/// hand it to another thread. Empty, too, while the thread is ending.
#[unsafe(no_mangle)]
pub extern "C" fn emberwave_last_error() -> *const c_char {
    // Not `with`, for the reason in `run_or_lost`.
    LAST_ERROR
        .try_with(|last| last.borrow().as_ptr())
        .unwrap_or(c"".as_ptr())
}

/// Describes the stream of a PWV1 file from its header, the first 24 bytes:
/// picture size, chroma format, colour signalling and frame rate. Frames
/// follow the header, each a little-endian 32-bit size and that many bytes to
/// give to `emberwave_decoder_push_packet`.
///
/// # Safety
///
/// `data` points to `size` readable bytes, and `info` to an
/// `EmberwaveStreamInfo` to fill in.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_probe_pwv1(
    data: *const u8,
    size: usize,
    info: *mut EmberwaveStreamInfo,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        let bytes = unsafe { input(data, size) }?;
        let header = Pwv1Header::parse(bytes)?;
        let described = EmberwaveStreamInfo {
            frame_rate_num: header.frame_rate_num,
            frame_rate_den: header.frame_rate_den,
            ..stream_info(&header.stream)?
        };
        // SAFETY: as the caller promises.
        unsafe { write_struct(info, "info", described) }
    })
}

/// Describes the stream from a packet that starts with a start of frame
/// header, as the first packet of every frame does: picture size, chroma
/// format and colour signalling. A packet that starts with a block gives
/// `EMBERWAVE_STATUS_BITSTREAM`.
///
/// # Safety
///
/// `data` points to `size` readable bytes, and `info` to an
/// `EmberwaveStreamInfo` to fill in.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_probe_packet(
    data: *const u8,
    size: usize,
    info: *mut EmberwaveStreamInfo,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        let bytes = unsafe { input(data, size) }?;
        match Header::parse(bytes)? {
            // SAFETY: as the caller promises.
            Header::StartOfFrame(stream) => unsafe {
                write_struct(info, "info", stream_info(&stream)?)
            },
            Header::Block(_) => Err(Failure(
                EmberwaveStatus::Bitstream,
                "the packet starts with a block, not with a start of frame header".into(),
            )),
            _ => Err(Failure(
                EmberwaveStatus::Bitstream,
                "the packet starts with a header this version does not know".into(),
            )),
        }
    })
}

/// Creates a context on a GPU that `options` allow, or with `NULL` options on
/// any. With `NULL` options the environment variable `EMBERWAVE_BACKEND` can
/// narrow the choice, as for the command line tool: `vulkan`, `metal`, `dx12`,
/// a comma separated list of them, or `auto`; a value that names no backend is
/// ignored. A discrete GPU is preferred to an integrated one.
///
/// Contexts are created one at a time: calls from several threads wait for
/// each other. On Linux, Vulkan loaders 1.3.284 to 1.4.344 can crash the
/// process when one thread creates a device while another lists the
/// adapters of a new instance (loader 1.4.345 fixed it). The waiting covers
/// the contexts created here, not other users of Vulkan in the process.
///
/// # Safety
///
/// `options` is `NULL` or points to an `EmberwaveContextOptions`. `context`
/// points to where the new context is stored; it is set to `NULL` when the
/// call fails.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_context_create(
    options: *const EmberwaveContextOptions,
    context: *mut *mut EmberwaveContext,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        unsafe { output(context, "context", std::ptr::null_mut()) }?;
        // SAFETY: as the caller promises.
        let gpu_options = match unsafe { read_struct(options, "options") }? {
            Some(options) => gpu_options(&options)?,
            // As the command line tool: the environment may narrow the
            // backends, and a value that names none is ignored.
            None => GpuOptions::from_env().unwrap_or_default(),
        };
        let created = GpuContext::new(&gpu_options)?;
        let created = attach_vulkan_cached_uma(created);
        // SAFETY: checked by the first output() above.
        unsafe { context.write(EmberwaveContext::boxed(created, false, false, false)) };
        Ok(())
    })
}

/// Creates a context on the caller's own Metal device and command queue:
/// `device` is an `id<MTLDevice>` and `queue` an `id<MTLCommandQueue>` of it,
/// which emberwave retains while the context, or anything made on it, lives.
/// emberwave's GPU work then goes onto the caller's queue, and
/// `emberwave_decoder_submit_texture_metal` and
/// `emberwave_decoder_submit_plane_textures_metal` need not wait for it: Metal runs
/// the command buffers the caller commits to the queue after such a call
/// after the decode, and a decode after the command buffers committed before
/// it, for the textures they share (decision D43). Only on iPhones, iPads and
/// Macs; elsewhere `EMBERWAVE_STATUS_UNSUPPORTED` for arguments that are not
/// `NULL`.
///
/// The queue is shared:
/// - Commit the command buffers that read the textures after the call that
///   decoded into them has returned, from whichever thread.
/// - Use the textures in them directly, not through a heap or through an
///   argument buffer without `useResource`: Metal does not track those.
/// - A call makes all its command buffers before it commits them: on an
///   Apple M3 Max, 9 for a decode to a texture or to RGB, 6 to planes or to
///   plane textures and 18 for an encode, as wgpu makes one for each pass
///   and transition. The decoders and encoders of every context made on
///   the queue take turns at this, and hold none between calls. A full
///   queue makes a call wait until one of its command buffers has completed
///   and that buffer's completed handlers have returned; a queue without
///   room for 20 besides those the caller holds uncommitted can wait for
///   good. The default of 64 is plenty.
/// - Do not call emberwave inside a completion handler of a command buffer
///   of this queue. A call that waits for the GPU never returns there: the
///   wait ends in a handler of emberwave's that Metal runs after that one.
///   The others can wait there too, for another thread's call or for room
///   on the queue, and hold up the handlers behind them.
///
/// # Safety
///
/// `device` is `NULL` or an `id<MTLDevice>`, and `queue` is `NULL` or an
/// `id<MTLCommandQueue>`. `context` points to where the new context is
/// stored; it is set to `NULL` when the call fails.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_context_create_metal(
    device: *mut c_void,
    queue: *mut c_void,
    context: *mut *mut EmberwaveContext,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        unsafe { output(context, "context", std::ptr::null_mut()) }?;
        if device.is_null() {
            return Err(Failure::argument("device is NULL"));
        }
        if queue.is_null() {
            return Err(Failure::argument("queue is NULL"));
        }
        // SAFETY: as the caller promises.
        let created = unsafe { metal_context(device, queue) }?;
        // SAFETY: checked by the first output() above.
        unsafe { context.write(EmberwaveContext::boxed(created, true, false, false)) };
        Ok(())
    })
}

/// A context on the `id<MTLDevice>` `device` and its `id<MTLCommandQueue>`
/// `queue`, through wgpu's Metal objects made from them.
///
/// # Safety
///
/// `device` and `queue` are Metal objects of those kinds.
#[cfg(any(target_os = "macos", target_os = "ios"))]
unsafe fn metal_context(device: *mut c_void, queue: *mut c_void) -> Result<GpuContext, Failure> {
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_metal::{MTLCommandQueue, MTLDevice};

    // SAFETY: Metal objects, as the caller promises, retained here for wgpu,
    // which keeps them as long as the device it makes of them.
    let device: Retained<ProtocolObject<dyn MTLDevice>> =
        unsafe { Retained::retain(device.cast()) }.ok_or(Failure::argument("device is NULL"))?;
    // SAFETY: as above.
    let queue: Retained<ProtocolObject<dyn MTLCommandQueue>> =
        unsafe { Retained::retain(queue.cast()) }.ok_or(Failure::argument("queue is NULL"))?;
    if !std::ptr::eq(&*queue.device(), &*device) {
        return Err(Failure::argument("queue is a queue of another device"));
    }
    let queue_address = Retained::as_ptr(&queue) as *const c_void as usize;
    // One at a time: from the making of its device until its first turn, a
    // context holds a command buffer of the queue outside any turn, and
    // several made at once beside a call that waits for room could each hold
    // one while waiting for that call's turn (decision D60).
    static MAKING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _making = MAKING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::METAL;
    let instance = wgpu::Instance::new(descriptor);
    let adapter = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::METAL))
        .into_iter()
        .find(|adapter| {
            // SAFETY: only the adapter's device is looked at, to compare it.
            unsafe { adapter.as_hal::<wgpu::hal::api::Metal>() }
                .is_some_and(|hal| std::ptr::eq(hal.raw_device(), &*device))
        })
        .ok_or(Failure(
            EmberwaveStatus::NoGpu,
            "wgpu offers no Metal adapter on that device".into(),
        ))?;

    let descriptor = GpuContext::device_descriptor(&adapter, &GpuOptions::default());
    // SAFETY: the device is the adapter's, and the queue the device's, as
    // checked above. The timestamp period does not matter: such a context
    // does not ask for timestamps.
    let open: wgpu::hal::OpenDevice<wgpu::hal::api::Metal> = unsafe {
        wgpu::hal::OpenDevice {
            device: wgpu::hal::metal::Device::device_from_raw(
                device,
                descriptor.required_features,
                &descriptor.required_limits,
            ),
            queue: wgpu::hal::metal::Queue::queue_from_raw(queue, 1.0),
        }
    };
    // SAFETY: the device and the queue are the adapter's and have the
    // features and the limits of the descriptor, as above.
    let (device, queue) = unsafe { adapter.create_device_from_hal(open, &descriptor) }
        .map_err(|error| Failure(EmberwaveStatus::NoGpu, error.to_string()))?;
    // Contexts made on one queue share its room for command buffers: their
    // decoders and encoders take turns at it (#126, decision D60).
    let turns = queue_turns(queue_address, None, QueueTurns::new)?;
    Ok(GpuContext::from_device(adapter, device, queue).with_queue_turns(turns))
}

/// The turns of the contexts made on the queue at `address`, a Metal queue
/// or a `VkQueue`: the same for each, while a context, decoder or encoder
/// made on it lives, and made by `make` for the first. Those keep the
/// queue, so that no other queue takes its address meanwhile.
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
))]
fn queue_turns(
    address: usize,
    lock: LockKey,
    make: impl FnOnce() -> QueueTurns,
) -> Result<Arc<QueueTurns>, Failure> {
    use std::sync::{Mutex, PoisonError, Weak};
    static TURNS: Mutex<Vec<(usize, LockKey, Weak<QueueTurns>)>> = Mutex::new(Vec::new());
    let mut all = TURNS.lock().unwrap_or_else(PoisonError::into_inner);
    all.retain(|(_, _, turns)| turns.strong_count() > 0);
    if let Some((key, turns)) = all
        .iter()
        .filter(|&&(at, _, _)| at == address)
        .find_map(|(_, key, turns)| Some((*key, turns.upgrade()?)))
    {
        if key != lock {
            return Err(Failure::argument(
                "another context on this queue was made with other lock_queue, unlock_queue \
                 or user: every context on one queue takes the same",
            ));
        }
        return Ok(turns);
    }
    let turns = Arc::new(make());
    all.push((address, lock, Arc::downgrade(&turns)));
    Ok(turns)
}

/// The caller's lock of a queue, as the contexts on it were given it: the
/// addresses of `lock_queue`, `unlock_queue` and `user`, or none.
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
))]
type LockKey = Option<(usize, usize, usize)>;

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
unsafe fn metal_context(_device: *mut c_void, _queue: *mut c_void) -> Result<GpuContext, Failure> {
    Err(Failure(
        EmberwaveStatus::Unsupported,
        "Metal contexts are made on iPhones, iPads and Macs only".into(),
    ))
}

/// `vkGetInstanceProcAddr` of a Vulkan loader, as the C API takes it: cast
/// the loader's function to this type. Vulkan's calling convention is C's on
/// the 64-bit systems emberwave runs on.
pub type EmberwaveVkGetInstanceProcAddr = Option<
    unsafe extern "C" fn(
        instance: *mut c_void,
        name: *const c_char,
    ) -> Option<unsafe extern "C" fn()>,
>;

/// A Vulkan instance of the caller's (decision D61), made with the
/// extensions of `emberwave_vulkan_instance_extensions` among its own.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmberwaveVulkanInstance {
    /// `sizeof(EmberwaveVulkanInstance)` (decision D69).
    pub struct_size: u32,
    /// The `apiVersion` the instance was made with, such as
    /// `VK_API_VERSION_1_3`: at least the physical device's, up to 1.3,
    /// which wgpu uses.
    pub api_version: u32,
    /// How many names `extensions` holds.
    pub extension_count: u32,
    /// `vkGetInstanceProcAddr` of the loader the instance was made with.
    pub get_instance_proc_addr: EmberwaveVkGetInstanceProcAddr,
    /// The `VkInstance`.
    pub instance: *mut c_void,
    /// The instance extensions it was made with: `extension_count` names, or
    /// `NULL` for none.
    pub extensions: *const *const c_char,
}

/// A Vulkan device of the caller's, and the queue of it that emberwave is to
/// submit to (decision D61).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmberwaveVulkanDevice {
    /// `sizeof(EmberwaveVulkanDevice)` (decision D69).
    pub struct_size: u32,
    /// The instance the device was made with.
    pub instance: *const EmberwaveVulkanInstance,
    /// The `VkPhysicalDevice` the device was made on.
    pub physical_device: *mut c_void,
    /// The `VkDevice`, made with the extensions and features that
    /// `emberwave_vulkan_requirements_create` lists, and more if the caller
    /// needs them.
    pub device: *mut c_void,
    /// The device extensions the device was made with: `extension_count`
    /// names.
    pub extensions: *const *const c_char,
    /// How many names `extensions` holds.
    pub extension_count: u32,
    /// The family of the queue emberwave submits to, one with graphics and
    /// compute, which wgpu records work for.
    pub queue_family_index: u32,
    /// Which queue of that family, as for `vkGetDeviceQueue`.
    pub queue_index: u32,
    /// Takes the caller's lock of the queue, waiting for it to be free:
    /// Vulkan requires the uses of a queue to be externally synchronised.
    /// emberwave calls it with `user` around each submission, and while it
    /// lets go of the queue, never twice without `unlock_queue` between,
    /// from any thread. `NULL`, with `unlock_queue` `NULL` too, if nothing
    /// else uses the queue during emberwave's calls. Every context on one
    /// queue takes the same `lock_queue`, `unlock_queue` and `user`, which
    /// stay valid until everything made on those contexts is destroyed. It
    /// must not call emberwave.
    pub lock_queue: Option<unsafe extern "C" fn(user: *mut c_void)>,
    /// Frees the caller's lock of the queue that `lock_queue` took. It must
    /// not call emberwave.
    pub unlock_queue: Option<unsafe extern "C" fn(user: *mut c_void)>,
    /// Passed to `lock_queue` and `unlock_queue`.
    pub user: *mut c_void,
}

/// An image of the caller's Vulkan device, for
/// `emberwave_texture_from_vulkan` and `emberwave_texture_from_vulkan_plane`
/// (decision D61), and for `emberwave_texture_from_vulkan_source` (decision
/// D62).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmberwaveVulkanImage {
    /// `sizeof(EmberwaveVulkanImage)` (decision D69).
    pub struct_size: u32,
    /// The `VkImage`.
    pub image: u64,
    /// Its `VkFormat`: `VK_FORMAT_B8G8R8A8_UNORM` or
    /// `VK_FORMAT_R8G8B8A8_UNORM` for the picture, `VK_FORMAT_R8_UNORM` or
    /// `VK_FORMAT_R16_UNORM` for a decoded plane, `VK_FORMAT_R8_UNORM` for an
    /// encoded plane, `VK_FORMAT_R8G8_UNORM` for Cb and Cr interleaved.
    pub format: u32,
    /// The `VkImageUsageFlags` it was made with.
    pub usage: u32,
    /// The `VkImageLayout` it is in now: `VK_IMAGE_LAYOUT_UNDEFINED`, whose
    /// contents a decode may discard, or
    /// `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`. For an image to encode,
    /// the layout it is in whenever an encode reads it, which is
    /// `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`.
    pub layout: u32,
    /// Called with `user` once emberwave and the GPU are done with the
    /// image, after the texture is destroyed and the work of every decode
    /// into it or encode from it has completed: from then on the caller may
    /// destroy the image and free its memory. From any thread, perhaps
    /// during another call of emberwave's on the context, or in the destroy
    /// of its last decoder, encoder or context, and so it must not call
    /// emberwave. `NULL` if the caller knows that moment otherwise.
    pub release: Option<unsafe extern "C" fn(user: *mut c_void)>,
    /// Passed to `release`.
    pub user: *mut c_void,
}

/// Semaphores for a decode that does not wait, on a context of
/// `emberwave_context_create_vulkan` (decision D61): binary ones, or
/// timeline ones where `flags` says so.
///
/// A binary semaphore to wait for has a signal submitted already, or the
/// decode never runs, nor does any later work on the queue; one to signal
/// is waited for before it is signalled again. A wait that is never met
/// holds up every later submission to the queue, the caller's too, as the
/// decode's waits at every stage.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmberwaveVulkanSync {
    /// `sizeof(EmberwaveVulkanSync)` (decision D69).
    pub struct_size: u32,
    /// `EMBERWAVE_SYNC_WAIT_TIMELINE` and `EMBERWAVE_SYNC_SIGNAL_TIMELINE`
    /// combined with `|` for timeline semaphores, or 0 for binary ones.
    pub flags: u32,
    /// A `VkSemaphore` the decode's GPU work waits for, such as one the
    /// caller signals once its reads of the textures are done, or 0 for
    /// none.
    pub wait_semaphore: u64,
    /// For a timeline `wait_semaphore`, the value to wait for.
    pub wait_value: u64,
    /// A `VkSemaphore` the decode signals once the textures hold the
    /// picture, for the caller's reads to wait for, or 0 for none.
    pub signal_semaphore: u64,
    /// For a timeline `signal_semaphore`, the value to signal it to.
    pub signal_value: u64,
    /// Optional `VkQueryPool` (`VK_QUERY_TYPE_TIMESTAMP`) reset and written
    /// inside Emberwave's command buffer (`start_query` at `TOP_OF_PIPE`
    /// before passes, `end_query` at `BOTTOM_OF_PIPE` after passes), or 0 for
    /// none.
    pub query_pool: u64,
    /// Query index written at `TOP_OF_PIPE` before the work begins.
    pub start_query: u32,
    /// Query index written at `BOTTOM_OF_PIPE` after the work ends.
    pub end_query: u32,
}

/// `wait_semaphore` of an `EmberwaveVulkanSync` is a timeline semaphore, to
/// wait for at `wait_value`.
pub const EMBERWAVE_SYNC_WAIT_TIMELINE: u32 = 1 << 0;
/// `signal_semaphore` of an `EmberwaveVulkanSync` is a timeline semaphore,
/// to signal to `signal_value`.
pub const EMBERWAVE_SYNC_SIGNAL_TIMELINE: u32 = 1 << 1;

/// A fence of the caller's Direct3D 12 or Direct3D 11 device, opened on the
/// device of a context of `emberwave_context_create_d3d12` from its shared
/// NT handle (`emberwave_d3d12_fence_open`, decision D63), for the waits and
/// signals of an `EmberwaveD3D12Sync`.
pub struct EmberwaveD3D12Fence {
    #[cfg(windows)]
    fence: windows::Win32::Graphics::Direct3D12::ID3D12Fence,
    /// The context whose device opened it, which the calls that take it
    /// must use.
    context_id: u64,
}

/// Fences for a call on textures shared with the caller's Direct3D 12 or
/// Direct3D 11 device (decision D63). Either may be `NULL`, and `sync` too.
///
/// A fence orders work across devices as a semaphore does: the call's GPU
/// work waits until `wait_fence` has reached `wait_value`, all of it, the
/// upload of a frame included, and sets `signal_fence` to `signal_value` once
/// it is done with the textures. A wait that is never met holds up every
/// later submission of the context, and the destroy that lets go of the last
/// hold on the context's queue, which waits for the queue to be idle, never
/// returns.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmberwaveD3D12Sync {
    /// `sizeof(EmberwaveD3D12Sync)` (decision D69).
    pub struct_size: u32,
    /// A fence the call's GPU work waits for, such as one the caller signals
    /// once its own work on the textures is done, or `NULL`.
    pub wait_fence: *const EmberwaveD3D12Fence,
    /// The value `wait_fence` is to reach.
    pub wait_value: u64,
    /// A fence the call's GPU work signals once it is done with the
    /// textures, or `NULL`.
    pub signal_fence: *const EmberwaveD3D12Fence,
    /// The value `signal_fence` is set to.
    pub signal_value: u64,
}

/// What emberwave needs a Vulkan device of the caller's to have enabled:
/// device extensions and features, from
/// `emberwave_vulkan_requirements_create`.
pub struct EmberwaveVulkanRequirements {
    /// The extensions' names, which live as long as the process.
    extensions: Vec<*const c_char>,
    /// A `VkPhysicalDeviceFeatures2`, whose chain `_held` keeps.
    features: *const c_void,
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        all(windows, target_pointer_width = "64")
    ))]
    _held: vulkan::Held,
}

/// The instance extensions that wgpu uses, of those the loader of
/// `get_instance_proc_addr` offers: make the instance with them among its
/// own (decision D61). wgpu uses only those enabled, and without
/// `VK_KHR_get_physical_device_properties2` it learns less of a device and
/// uses fewer of its features. `VK_KHR_surface` goes with the
/// `VK_KHR_swapchain` that `emberwave_vulkan_requirements_create` lists on
/// devices that have it. Stores their number in `*count`, and with `names`
/// not `NULL` writes them there too, which has room for `capacity` names; if
/// that is too few, nothing is written to `names` and the result is
/// `EMBERWAVE_STATUS_BUFFER_TOO_SMALL`, as for `emberwave_frame_packets`.
/// The counts are `uint32_t`, as Vulkan's are. The names stay valid as long
/// as the process. Only where wgpu runs on Vulkan; elsewhere
/// `EMBERWAVE_STATUS_UNSUPPORTED`.
///
/// # Safety
///
/// `get_instance_proc_addr` is `NULL` or a loader's `vkGetInstanceProcAddr`,
/// `names` is `NULL` or points to `capacity` pointers that may be written,
/// and `count` points to a `uint32_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_vulkan_instance_extensions(
    get_instance_proc_addr: EmberwaveVkGetInstanceProcAddr,
    names: *mut *const c_char,
    capacity: u32,
    count: *mut u32,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        unsafe { output(count, "count", 0) }?;
        let wanted = vulkan_instance_extensions(get_instance_proc_addr)?;
        // SAFETY: checked by output() above.
        unsafe { count.write(wanted.len() as u32) };
        if names.is_null() {
            return Ok(());
        }
        if (capacity as usize) < wanted.len() {
            return Err(Failure(
                EmberwaveStatus::BufferTooSmall,
                format!(
                    "capacity is {capacity}, less than the {} names",
                    wanted.len()
                ),
            ));
        }
        for (at, name) in wanted.iter().enumerate() {
            // SAFETY: `at` is below `capacity`, as the caller promises room for.
            unsafe { names.add(at).write(name.as_ptr()) };
        }
        Ok(())
    })
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
))]
fn vulkan_instance_extensions(
    get_instance_proc_addr: EmberwaveVkGetInstanceProcAddr,
) -> Result<Vec<&'static std::ffi::CStr>, Failure> {
    vulkan::instance_extensions(get_instance_proc_addr)
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
)))]
fn vulkan_instance_extensions(
    _get_instance_proc_addr: EmberwaveVkGetInstanceProcAddr,
) -> Result<Vec<&'static std::ffi::CStr>, Failure> {
    Err(vulkan_elsewhere())
}

/// Lists what a Vulkan device of the caller's must have enabled for
/// `emberwave_context_create_vulkan`, on the physical device
/// `physical_device` of `instance` (decision D61): the extensions, which
/// `emberwave_vulkan_requirements_extensions` gives, and the features, which
/// `emberwave_vulkan_requirements_features` gives. Make the device with
/// them, and with whatever else the caller needs. Only where wgpu runs on
/// Vulkan, on Linux, Android and 64-bit Windows; elsewhere
/// `EMBERWAVE_STATUS_UNSUPPORTED`. `EMBERWAVE_STATUS_NO_GPU` for a physical
/// device wgpu cannot use.
///
/// # Safety
///
/// `instance` is `NULL` or points to an `EmberwaveVulkanInstance` that
/// describes a live instance, and `physical_device` is `NULL` or a physical
/// device of it. `requirements` points to where the new requirements are
/// stored; it is set to `NULL` when the call fails.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_vulkan_requirements_create(
    instance: *const EmberwaveVulkanInstance,
    physical_device: *mut c_void,
    requirements: *mut *mut EmberwaveVulkanRequirements,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        unsafe { output(requirements, "requirements", std::ptr::null_mut()) }?;
        // SAFETY: as the caller promises.
        let instance = unsafe { read_given(instance, "instance") }?;
        // SAFETY: as the caller promises.
        let made = unsafe { vulkan_requirements(&instance, physical_device) }?;
        // SAFETY: checked by the first output() above.
        unsafe { requirements.write(Box::into_raw(Box::new(made))) };
        Ok(())
    })
}

/// The names of the device extensions in `requirements`: `*count` of them,
/// in an array that lives as long as `requirements`, of names that live as
/// long as the process. `NULL`, and a count of 0, for `NULL`.
///
/// # Safety
///
/// `requirements` is `NULL` or live requirements, and `count` points to a
/// `uint32_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_vulkan_requirements_extensions(
    requirements: *const EmberwaveVulkanRequirements,
    count: *mut u32,
) -> *const *const c_char {
    // SAFETY: as the caller promises.
    let names = unsafe { requirements.as_ref() }.map_or(&[][..], |r| &r.extensions[..]);
    if !count.is_null() {
        // SAFETY: as the caller promises.
        unsafe { count.write(names.len() as u32) };
    }
    if names.is_empty() {
        std::ptr::null()
    } else {
        names.as_ptr()
    }
}

/// The features in `requirements`: a `VkPhysicalDeviceFeatures2` whose
/// `features`, and the structures of its `pNext` chain, have `VK_TRUE` for
/// each feature emberwave needs. They are what wgpu enables on a device of
/// its own on that physical device, and then counts on: some, such as
/// `robustBufferAccess`, for its own sake, others, such as the robustness of
/// images, for the bounds checks of the shaders it compiles. Set the same members to `VK_TRUE` in the
/// structures that make the device, or chain copies of the structures the
/// caller's chain lacks; where the caller's chain has
/// `VkPhysicalDeviceVulkan11Features`, `VkPhysicalDeviceVulkan12Features` or
/// `VkPhysicalDeviceVulkan13Features`, set the members there that hold the
/// same features instead, as Vulkan allows only one of the two. Valid while
/// `requirements` lives; `NULL` for `NULL`.
///
/// # Safety
///
/// `requirements` is `NULL` or live requirements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_vulkan_requirements_features(
    requirements: *const EmberwaveVulkanRequirements,
) -> *const c_void {
    // SAFETY: as the caller promises.
    unsafe { requirements.as_ref() }.map_or(std::ptr::null(), |r| r.features)
}

/// Destroys requirements. Destroying `NULL` does nothing.
///
/// # Safety
///
/// `requirements` is `NULL`, or requirements from
/// `emberwave_vulkan_requirements_create` that have not been destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_vulkan_requirements_destroy(
    requirements: *mut EmberwaveVulkanRequirements,
) {
    if !requirements.is_null() {
        // SAFETY: it came from Box::into_raw, as the caller promises.
        let boxed = unsafe { Box::from_raw(requirements) };
        let _ = catch_unwind(AssertUnwindSafe(move || drop(boxed)));
    }
}

/// Creates a context on the caller's own Vulkan device, for emberwave to
/// work on the caller's queue (decision D61). The device keeps belonging to
/// the caller, who destroys it after the context and everything made on it.
/// Only where wgpu runs on Vulkan, on Linux, Android and 64-bit Windows;
/// elsewhere `EMBERWAVE_STATUS_UNSUPPORTED`.
///
/// The device must have been made with the extensions and the features of
/// `emberwave_vulkan_requirements_create`. A lacking extension is
/// `EMBERWAVE_STATUS_INVALID_ARGUMENT`, and so are a queue family without
/// graphics and compute, a queue index past the family's queues, and an
/// instance whose `apiVersion` is below the physical device's, up to 1.3. A
/// lacking feature is undefined behaviour, as Vulkan cannot tell which were
/// enabled.
///
/// The queue is shared:
/// - emberwave submits to it during its calls. Either nothing else uses the
///   queue during those, or the caller gives `lock_queue` and
///   `unlock_queue`, which emberwave holds around each submission, and
///   around each destroy of a context, decoder or encoder. The destroy that
///   lets go of the last hold on the queue waits for the queue to be idle
///   meanwhile, which holds up the caller's own submissions until it is. Do
///   not call emberwave while holding that lock; a context on a queue that
///   has contexts with other callbacks is
///   `EMBERWAVE_STATUS_INVALID_ARGUMENT`. A second queue of the family,
///   where the device has one, needs neither.
/// - The decoders and encoders of every context made on the queue take
///   turns at it, as on Metal (decision D60).
/// - The decodes that wait return once the GPU is done. Those that do not
///   wait are `emberwave_decoder_submit_texture_vulkan` and
///   `emberwave_decoder_submit_plane_textures_vulkan`, which order the work
///   with semaphores; `emberwave_decoder_submit_texture_metal` and
///   `emberwave_decoder_submit_plane_textures_metal` are for Metal contexts only.
///
/// # Safety
///
/// `device` is `NULL` or points to an `EmberwaveVulkanDevice` that describes
/// a live device made as above, with a queue of that family and index, and
/// callbacks that may be called from any thread; its `instance` is `NULL`
/// or points to an `EmberwaveVulkanInstance` with its `struct_size` set.
/// `context` points to where
/// the new context is stored; it is set to `NULL` when the call fails.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_context_create_vulkan(
    device: *const EmberwaveVulkanDevice,
    context: *mut *mut EmberwaveContext,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        unsafe { output(context, "context", std::ptr::null_mut()) }?;
        // SAFETY: as the caller promises.
        let device = unsafe { read_given(device, "device") }?;
        // SAFETY: as the caller promises.
        let created = unsafe { vulkan_context(&device) }?;
        // SAFETY: checked by the first output() above.
        unsafe { context.write(EmberwaveContext::boxed(created, false, true, false)) };
        Ok(())
    })
}

/// The `VkImage` of `texture`, a texture on a context of
/// `emberwave_context_create_vulkan`, for the caller to read the picture or
/// the plane from on the GPU; 0 for `NULL` and for a texture on another
/// context (decision D61). The image belongs to the texture, which keeps it
/// until it is destroyed.
///
/// Between emberwave's calls the image is in the layout
/// `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`, from the first decode into it
/// on: a decode leaves it so, and the caller gives it back so before the next
/// call that uses it. It belongs to the context's queue family, and its
/// usage is `VK_IMAGE_USAGE_SAMPLED_BIT`, `VK_IMAGE_USAGE_TRANSFER_SRC_BIT`
/// and what the decodes need (for `emberwave_texture_create_plane_with_format`
/// with `EMBERWAVE_PLANE_FORMAT_R16`, `VK_FORMAT_R16_UNORM` and
/// `VK_IMAGE_USAGE_STORAGE_BIT`).
///
/// # Safety
///
/// `texture` is `NULL` or a live texture.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_texture_vulkan(texture: *const EmberwaveTexture) -> u64 {
    // SAFETY: as the caller promises.
    match unsafe { texture.as_ref() } {
        Some(texture) => catch_unwind(AssertUnwindSafe(|| vulkan_image(texture))).unwrap_or(0),
        None => 0,
    }
}

/// Wraps the caller's own Vulkan image for the decodes of `decoder` to put
/// the picture into, as into one of `emberwave_texture_create`'s, on a
/// context of `emberwave_context_create_vulkan` (decision D61); for a
/// decoder on another context, `EMBERWAVE_STATUS_INVALID_ARGUMENT`.
///
/// The image is on the context's device, 2D, of one level, layer and
/// sample, with optimal tiling and exclusive sharing on the context's queue
/// family, of the picture's size, and as `image` describes it. Its usage
/// has `VK_IMAGE_USAGE_SAMPLED_BIT`, as a decode leaves it in
/// `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`. A decode copies the picture
/// into it with `VK_IMAGE_USAGE_TRANSFER_DST_BIT` when its width is a
/// multiple of 64 pixels, and draws it with
/// `VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT` otherwise. An image that neither
/// can fill gives `EMBERWAVE_STATUS_INVALID_ARGUMENT`, and so does one that is
/// not as above where `image` says so; `texture` is then `NULL`.
///
/// emberwave never destroys the image, nor frees its memory: keep both
/// until `release` is called, or, without it, until the texture is
/// destroyed and the work of every decode into it has completed; a decode
/// that does not wait may still run after `emberwave_texture_destroy` has
/// returned. Between emberwave's calls the image is in
/// `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`, as for
/// `emberwave_texture_vulkan`.
///
/// # Safety
///
/// `decoder` is a live decoder that no other thread is using, `image` is
/// `NULL` or points to an `EmberwaveVulkanImage` that describes a live image
/// made as above, in the layout it gives. `texture` points to where the new
/// texture is stored.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_texture_from_vulkan(
    decoder: *const EmberwaveDecoder,
    image: *const EmberwaveVulkanImage,
    texture: *mut *mut EmberwaveTexture,
) -> EmberwaveStatus {
    // SAFETY: as the caller promises.
    unsafe { texture_from_vulkan(decoder, None, image, texture) }
}

/// Wraps the caller's own Vulkan image for the Y, Cb or Cr plane of the
/// pictures of `decoder`, as `emberwave_texture_create_plane` or
/// `emberwave_texture_create_plane_with_format` makes one: `plane` is
/// `EMBERWAVE_PLANE_Y`, `EMBERWAVE_PLANE_CB` or `EMBERWAVE_PLANE_CR`. As for
/// `emberwave_texture_from_vulkan`, of the plane's size, in
/// `VK_FORMAT_R8_UNORM` with `VK_IMAGE_USAGE_TRANSFER_DST_BIT` (to copy the
/// plane in), `VK_IMAGE_USAGE_STORAGE_BIT` (when
/// `EMBERWAVE_CONTEXT_FEATURE_PLANE_STORES` is set, to store directly from the
/// inverse transform), or both, or in `VK_FORMAT_R16_UNORM` with
/// `VK_IMAGE_USAGE_STORAGE_BIT` (the decode stores the 16-bit normalised
/// plane into it; requires `EMBERWAVE_CONTEXT_FEATURE_PLANE_R16`, else
/// `EMBERWAVE_STATUS_UNSUPPORTED`).
///
/// # Safety
///
/// As for `emberwave_texture_from_vulkan`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_texture_from_vulkan_plane(
    decoder: *const EmberwaveDecoder,
    plane: u32,
    image: *const EmberwaveVulkanImage,
    texture: *mut *mut EmberwaveTexture,
) -> EmberwaveStatus {
    // SAFETY: as the caller promises.
    unsafe { texture_from_vulkan(decoder, Some(plane), image, texture) }
}

/// Wraps the caller's own Vulkan image that holds a plane of a picture for
/// the encodes of `encoder` to read, `emberwave_encoder_encode_textures` and
/// `emberwave_encoder_encode_textures_vulkan`, on a context of
/// `emberwave_context_create_vulkan` (decision D62); for an encoder on
/// another context, `EMBERWAVE_STATUS_INVALID_ARGUMENT`. `plane` is
/// `EMBERWAVE_PLANE_Y`, `EMBERWAVE_PLANE_CB` or `EMBERWAVE_PLANE_CR` for an
/// image in `VK_FORMAT_R8_UNORM`, `EMBERWAVE_PLANE_CBCR` for one in
/// `VK_FORMAT_R8G8_UNORM` with Cb and Cr interleaved, or
/// `EMBERWAVE_PLANE_RGB` for the whole picture in `VK_FORMAT_B8G8R8A8_UNORM`
/// or `VK_FORMAT_R8G8B8A8_UNORM` (decision D65).
///
/// The image is on the context's device, 2D, of one level, layer and
/// sample, with optimal tiling and exclusive sharing on the context's queue
/// family, of the plane's size as `emberwave_encoder_info` gives it (that of
/// Cb for `EMBERWAVE_PLANE_CBCR`, the picture's for `EMBERWAVE_PLANE_RGB`),
/// and as `image` describes it. Its usage has `VK_IMAGE_USAGE_SAMPLED_BIT`,
/// and its layout is `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`, which it is
/// in whenever an encode reads it: from the first encode on, the caller's
/// barriers start from that layout and return the image to it before the
/// next encode. An image that is not as above where `image` says so gives
/// `EMBERWAVE_STATUS_INVALID_ARGUMENT`, and `texture` is then `NULL`.
///
/// emberwave never destroys the image, nor frees its memory: keep both
/// until `release` is called, or, without it, until the texture is
/// destroyed. Every encode waits for the GPU, so none still reads the image
/// then.
///
/// # Safety
///
/// `encoder` is a live encoder that no other thread is using, `image` is
/// `NULL` or points to an `EmberwaveVulkanImage` that describes a live image
/// made as above. `texture` points to where the new texture is stored.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_texture_from_vulkan_source(
    encoder: *const EmberwaveEncoder,
    plane: u32,
    image: *const EmberwaveVulkanImage,
    texture: *mut *mut EmberwaveTexture,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            unsafe { output(texture, "texture", std::ptr::null_mut()) }?;
            let holds = source_holds(plane)?;
            // SAFETY: as the caller promises.
            let encoder =
                unsafe { encoder.as_ref() }.ok_or_else(|| Failure::argument("encoder is NULL"))?;
            // SAFETY: as the caller promises.
            let image = unsafe { read_given(image, "image") }?;
            require_vulkan(encoder.vulkan, "encoder")?;
            // SAFETY: as the caller promises.
            let wrapped = unsafe { vulkan_import(&Wrapping::encoder(encoder, holds), &image) }?;
            // SAFETY: checked by the first output() above.
            unsafe { texture.write(Box::into_raw(Box::new(wrapped))) };
            Ok(())
        },
        // SAFETY: as the caller promises.
        || unsafe { encoder_lost(encoder) },
    )
}

/// The work of `emberwave_texture_from_vulkan` and
/// `emberwave_texture_from_vulkan_plane`.
///
/// # Safety
///
/// As for `emberwave_texture_from_vulkan`.
unsafe fn texture_from_vulkan(
    decoder: *const EmberwaveDecoder,
    plane: Option<u32>,
    image: *const EmberwaveVulkanImage,
    texture: *mut *mut EmberwaveTexture,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            unsafe { output(texture, "texture", std::ptr::null_mut()) }?;
            let plane = plane.map(plane_component).transpose()?;
            // SAFETY: as the caller promises.
            let decoder = unsafe { live(decoder) }?;
            // SAFETY: as the caller promises.
            let image = unsafe { read_given(image, "image") }?;
            require_vulkan(decoder.vulkan, "decoder")?;
            // SAFETY: as the caller promises.
            let wrapped = unsafe { vulkan_import(&Wrapping::decoder(decoder, plane), &image) }?;
            // SAFETY: checked by the first output() above.
            unsafe { texture.write(Box::into_raw(Box::new(wrapped))) };
            Ok(())
        },
        // SAFETY: as the caller promises.
        || unsafe { lost(decoder) },
    )
}

/// Decodes the frame received so far into `texture`, as
/// `emberwave_decoder_decode_texture` does, but returns once the work is
/// submitted to the queue, without waiting for it, on a context of
/// `emberwave_context_create_vulkan` (decision D61). Elsewhere
/// `EMBERWAVE_STATUS_INVALID_ARGUMENT`.
///
/// `sync`, if not `NULL`, has semaphores for the submission. The decode's
/// GPU work waits for `wait_semaphore`, at every stage, before it writes the
/// texture: the caller signals it once its own GPU work that reads the
/// texture is done, unless the queue orders that work before the decode
/// already. The decode signals `signal_semaphore` once the texture holds the
/// picture, in `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`: the caller's work
/// that reads the picture waits for it, unless that work goes to the same
/// queue after the call, with a barrier from all commands. Keep the
/// semaphores until the work that signals them has completed. When the call
/// fails, the semaphores may or may not have been waited for and signalled.
///
/// # Safety
///
/// As for `emberwave_decoder_decode_texture`, and `sync` is `NULL` or points
/// to an `EmberwaveVulkanSync` whose semaphores are of the context's device.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_submit_texture_vulkan(
    decoder: *mut EmberwaveDecoder,
    color: *const EmberwaveColor,
    texture: *const EmberwaveTexture,
    sync: *const EmberwaveVulkanSync,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            let decoder = unsafe { live_mut(decoder) }?;
            require_vulkan(decoder.vulkan, "decoder")?;
            // SAFETY: as the caller promises.
            let texture = unsafe { picture_texture(texture, decoder.decoder.context_id()) }?;
            // SAFETY: as the caller promises.
            let params = unsafe { conversion(decoder, color) }?;
            // SAFETY: as the caller promises.
            let sync = unsafe { vulkan_sync(sync) }?;
            let mut semaphores = CaptureHooks {
                inner: vulkan_semaphores(sync, decoder.decoder.device()),
                submission: None,
            };
            decoder.decoder.submit_assembled_to_texture_with(
                &params,
                &texture.view,
                &mut semaphores,
            )?;
            let id = semaphores
                .submission
                .map_or(0, |sub| decoder.submissions.record(sub));
            decoder.last_submission.store(id, Ordering::Release);
            Ok(())
        },
        // SAFETY: as the caller promises; the body's borrow has ended.
        || unsafe { lost(decoder) },
    )
}

/// Returns the non-zero submission token recorded by the most recent Vulkan
/// submit call on `decoder`, or 0 if none has succeeded or `decoder` is `NULL`.
///
/// # Safety
///
/// `decoder` is `NULL` or a live decoder.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_last_submission(
    decoder: *const EmberwaveDecoder,
) -> u64 {
    // SAFETY: as the caller promises.
    match unsafe { decoder.as_ref() } {
        Some(decoder) => decoder.last_submission.load(Ordering::Acquire),
        None => 0,
    }
}

/// Waits up to `timeout_ns` nanoseconds for a previously submitted Vulkan
/// work token (from `emberwave_decoder_last_submission`) on `context` to
/// finish on the GPU. Sets `*done` to 1 when completed, or 0 on timeout.
/// Passing `UINT64_MAX` for `timeout_ns` waits until completion.
///
/// # Safety
///
/// `context` is a live context, and `done` is a valid pointer to `uint32_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_context_wait_submission(
    context: *const EmberwaveContext,
    submission: u64,
    timeout_ns: u64,
    done: *mut u32,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        unsafe { output(done, "done", 0) }?;
        // SAFETY: as the caller promises.
        let Some(context) = (unsafe { context.as_ref() }) else {
            return Err(Failure::argument("context is NULL"));
        };
        let target = match context.submissions.lookup(submission) {
            SubmissionLookup::Done => {
                // SAFETY: checked by output() above.
                unsafe { done.write(1) };
                return Ok(());
            }
            SubmissionLookup::Unknown => {
                return Err(Failure::argument("unknown submission token"));
            }
            SubmissionLookup::Tracked(idx) => idx,
        };
        let timeout = (timeout_ns != u64::MAX).then(|| Duration::from_nanos(timeout_ns));
        let finished = match context.context.device().poll(wgpu::PollType::Wait {
            submission_index: Some(target),
            timeout,
        }) {
            Ok(wgpu::PollStatus::WaitSucceeded | wgpu::PollStatus::QueueEmpty) => true,
            Ok(wgpu::PollStatus::Poll) | Err(wgpu::PollError::Timeout) => false,
            Err(error) => {
                return Err(Failure(EmberwaveStatus::DeviceLost, error.to_string()));
            }
        };
        // SAFETY: checked by output() above.
        unsafe { done.write(u32::from(finished)) };
        Ok(())
    })
}

/// Decodes the frame received so far into the plane textures `y`, `cb` and
/// `cr`, as `emberwave_decoder_decode_plane_textures` does, but returns once
/// the work is submitted, with the semaphores of `sync`, as
/// `emberwave_decoder_submit_texture_vulkan` does.
///
/// # Safety
///
/// As for `emberwave_decoder_decode_plane_textures`, and `sync` is `NULL` or
/// points to an `EmberwaveVulkanSync` whose semaphores are of the context's
/// device.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_submit_plane_textures_vulkan(
    decoder: *mut EmberwaveDecoder,
    y: *const EmberwaveTexture,
    cb: *const EmberwaveTexture,
    cr: *const EmberwaveTexture,
    sync: *const EmberwaveVulkanSync,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            let decoder = unsafe { live_mut(decoder) }?;
            require_vulkan(decoder.vulkan, "decoder")?;
            let context_id = decoder.decoder.context_id();
            // SAFETY: as the caller promises.
            let textures = unsafe {
                [
                    plane_texture(y, Component::Y, "y", context_id)?,
                    plane_texture(cb, Component::Cb, "cb", context_id)?,
                    plane_texture(cr, Component::Cr, "cr", context_id)?,
                ]
            };
            distinct_images(&textures)?;
            // SAFETY: as the caller promises.
            let sync = unsafe { vulkan_sync(sync) }?;
            let mut semaphores = CaptureHooks {
                inner: vulkan_semaphores(sync, decoder.decoder.device()),
                submission: None,
            };
            let targets = textures.map(|texture| &texture.view);
            decoder
                .decoder
                .submit_assembled_to_plane_textures_with(targets, &mut semaphores)?;
            let id = semaphores
                .submission
                .map_or(0, |sub| decoder.submissions.record(sub));
            decoder.last_submission.store(id, Ordering::Release);
            Ok(())
        },
        // SAFETY: as the caller promises; the body's borrow has ended.
        || unsafe { lost(decoder) },
    )
}

/// Encodes the picture in the textures `y`, `cb` and `cr`, or in RGB in `y`,
/// as `emberwave_encoder_encode_textures` does, with the semaphores of
/// `sync` on its submission, on a context of
/// `emberwave_context_create_vulkan` (decision D62). Elsewhere
/// `EMBERWAVE_STATUS_INVALID_ARGUMENT`.
///
/// `sync`, if not `NULL`, has semaphores for the submission. The encode's
/// GPU work waits for `wait_semaphore`, at every stage, before it reads the
/// images: the caller signals it once its own GPU work that writes them is
/// done, such as the copy of a captured picture, unless the queue orders
/// that work before the encode already. The encode signals
/// `signal_semaphore` once the GPU has read the images and made the frame,
/// for the caller's work on other queues that writes them again. The call
/// waits for the GPU as the other encodes do, so it returns only once its
/// wait is met: by work submitted to the context's queue before the call,
/// by work on another queue, or by `vkSignalSemaphore` on another thread.
/// Work submitted to the context's queue after the call began runs only
/// after the encode, which waits at every stage, so it cannot meet the
/// wait. Keep the semaphores until the work that signals them has
/// completed. When the call fails, the semaphores may or may not have been
/// waited for and signalled. A budget too small for the smallest frame
/// shows only once the GPU has encoded the picture: the semaphores have been
/// waited for and signalled then, so a retry takes others, or new timeline
/// values.
///
/// # Safety
///
/// As for `emberwave_encoder_encode_textures`, and `sync` is `NULL` or
/// points to an `EmberwaveVulkanSync` whose semaphores are of the context's
/// device.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_encoder_encode_textures_vulkan(
    encoder: *mut EmberwaveEncoder,
    y: *const EmberwaveTexture,
    cb: *const EmberwaveTexture,
    cr: *const EmberwaveTexture,
    sync: *const EmberwaveVulkanSync,
    frame: *mut u8,
    budget: usize,
    size: *mut usize,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            unsafe { frame_arguments(frame, budget, size) }?;
            // SAFETY: as the caller promises.
            let encoder = unsafe { live_encoder(encoder) }?;
            require_vulkan(encoder.vulkan, "encoder")?;
            // SAFETY: as the caller promises.
            let picture = unsafe { source_picture(y, cb, cr, encoder.encoder.context_id()) }?;
            // SAFETY: as the caller promises.
            let sync = unsafe { vulkan_sync(sync) }?;
            let mut semaphores = vulkan_semaphores(sync, encoder.encoder.device());
            let encoded = encoder
                .encoder
                .encode_textures_with(picture, budget, &mut semaphores);
            // SAFETY: as the caller promises.
            unsafe { deliver(encoded, frame, size) }
        },
        // SAFETY: as the caller promises; the body's borrow has ended.
        || unsafe { encoder_lost(encoder) },
    )
}

/// Creates a context on the Direct3D 12 adapter whose locally unique
/// identifier is `luid_low` and `luid_high`, the `LowPart` and `HighPart` of
/// a `LUID` (decision D63): the adapter of the caller's Direct3D 12 or
/// Direct3D 11 device whose textures and fences the context is to open, as
/// `ID3D12Device::GetAdapterLuid` or `IDXGIAdapter::GetDesc` gives it. A
/// shared handle opens only on the adapter that made it. Only on Windows;
/// elsewhere, and where no Direct3D 12 adapter has the identifier,
/// `EMBERWAVE_STATUS_NO_GPU`.
///
/// The device is emberwave's own, made by wgpu on that adapter: textures and
/// fences of the caller's come to it through shared NT handles
/// (`emberwave_texture_from_d3d12`, `emberwave_d3d12_fence_open`), as wgpu
/// cannot run on the caller's `ID3D12Device`.
///
/// # Safety
///
/// `context` points to where the new context is stored; it is set to `NULL`
/// when the call fails.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_context_create_d3d12(
    luid_low: u32,
    luid_high: i32,
    context: *mut *mut EmberwaveContext,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        unsafe { output(context, "context", std::ptr::null_mut()) }?;
        let created = d3d12_context(luid_low, luid_high)?;
        // SAFETY: checked by the output() above.
        unsafe { context.write(EmberwaveContext::boxed(created, false, false, true)) };
        Ok(())
    })
}

/// Opens a fence of the caller's Direct3D 12 or Direct3D 11 device on the
/// device of `context`, a context of `emberwave_context_create_d3d12`, from
/// the NT handle `handle` (decision D63): an `ID3D12Fence` made with
/// `D3D12_FENCE_FLAG_SHARED`, or an `ID3D11Fence` made with
/// `D3D11_FENCE_FLAG_SHARED`, and the handle its `CreateSharedHandle` gave.
/// The fence then orders the `_d3d12` calls on the context against the
/// caller's work, through an `EmberwaveD3D12Sync`. emberwave does not close
/// the handle: the caller may close it once this returns. A context that is
/// not one of `emberwave_context_create_d3d12`, or a handle that is not a
/// fence's of the context's adapter, gives
/// `EMBERWAVE_STATUS_INVALID_ARGUMENT`.
///
/// # Safety
///
/// `context` is a live context, `handle` is `NULL` or a handle of the
/// calling process, and `fence` points to where the new fence is stored.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_d3d12_fence_open(
    context: *const EmberwaveContext,
    handle: *mut c_void,
    fence: *mut *mut EmberwaveD3D12Fence,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        unsafe { output(fence, "fence", std::ptr::null_mut()) }?;
        // SAFETY: as the caller promises.
        let Some(context) = (unsafe { context.as_ref() }) else {
            return Err(Failure::argument("context is NULL"));
        };
        require_d3d12(context.d3d12, "the context")?;
        if handle.is_null() {
            return Err(Failure::argument("handle is NULL"));
        }
        // SAFETY: as the caller promises.
        let opened = unsafe { d3d12_fence(&context.context, handle) }?;
        // SAFETY: checked by the output() above.
        unsafe { fence.write(Box::into_raw(Box::new(opened))) };
        Ok(())
    })
}

/// Destroys a fence that `emberwave_d3d12_fence_open` opened; the caller's
/// fence stays. Calls that waited for it or signalled it may still be on
/// the GPU: they keep it until they are done.
///
/// # Safety
///
/// `fence` is `NULL`, or a fence of `emberwave_d3d12_fence_open` that has not
/// been destroyed and that no other thread is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_d3d12_fence_destroy(fence: *mut EmberwaveD3D12Fence) {
    if !fence.is_null() {
        // SAFETY: it came from Box::into_raw, as the caller promises.
        let boxed = unsafe { Box::from_raw(fence) };
        let _ = catch_unwind(AssertUnwindSafe(move || drop(boxed)));
    }
}

/// Wraps a texture of the caller's Direct3D 12 or Direct3D 11 device for the
/// decodes of `decoder` to put the picture into, from the NT handle
/// `handle`, on a context of `emberwave_context_create_d3d12` (decision D63):
/// a Direct3D 12 resource made with `D3D12_HEAP_FLAG_SHARED`, or a Direct3D
/// 11 texture made with `D3D11_RESOURCE_MISC_SHARED_NTHANDLE |
/// D3D11_RESOURCE_MISC_SHARED`, and the handle `CreateSharedHandle` gave.
/// Fences order the work on it, not keyed mutexes. Only
/// `emberwave_decoder_submit_texture_d3d12` takes it.
///
/// The texture is 2D, of one level, layer and sample, of the picture's size,
/// in `DXGI_FORMAT_B8G8R8A8_UNORM` or `DXGI_FORMAT_R8G8B8A8_UNORM`, and can be
/// sampled: without `D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE`. A decode
/// copies the picture into it when its width is a multiple of 64 pixels, and
/// draws it otherwise, which needs `D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET`
/// (`D3D11_BIND_RENDER_TARGET`). emberwave reads all of this from the
/// resource itself. A texture that is not so, or a decoder on another
/// context, gives `EMBERWAVE_STATUS_INVALID_ARGUMENT`, and `texture` is then
/// `NULL`.
///
/// emberwave keeps a reference to the resource until the texture is
/// destroyed and the GPU is done with it, and does not close the handle: the
/// caller may close it once this returns.
///
/// # Safety
///
/// `decoder` is a live decoder that no other thread is using, `handle` is
/// `NULL` or a handle of the calling process, and `texture` points to where
/// the new texture is stored.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_texture_from_d3d12(
    decoder: *const EmberwaveDecoder,
    handle: *mut c_void,
    texture: *mut *mut EmberwaveTexture,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            unsafe { output(texture, "texture", std::ptr::null_mut()) }?;
            // SAFETY: as the caller promises.
            let decoder = unsafe { live(decoder) }?;
            require_d3d12(decoder.d3d12, "the decoder's context")?;
            // SAFETY: as the caller promises.
            let wrapped = unsafe { d3d12_import(&Wrapping::decoder(decoder, None), handle) }?;
            // SAFETY: checked by the first output() above.
            unsafe { texture.write(Box::into_raw(Box::new(wrapped))) };
            Ok(())
        },
        // SAFETY: as the caller promises.
        || unsafe { lost(decoder) },
    )
}

/// Wraps a texture of the caller's Direct3D 12 or Direct3D 11 device for the
/// Y, Cb or Cr plane of the pictures of `decoder`, as
/// `emberwave_texture_from_d3d12` does for the picture: `plane` is
/// `EMBERWAVE_PLANE_Y`, `EMBERWAVE_PLANE_CB` or `EMBERWAVE_PLANE_CR`. As
/// `emberwave_texture_create_plane` or
/// `emberwave_texture_create_plane_with_format` makes one, the texture is of
/// the plane's size, in `DXGI_FORMAT_R8_UNORM` (which a decode copies the
/// plane into) or `DXGI_FORMAT_R16_UNORM` with
/// `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS` (`D3D11_BIND_UNORDERED_ACCESS`,
/// which a decode stores the 16-bit normalised plane into; requires
/// `EMBERWAVE_CONTEXT_FEATURE_PLANE_R16`, else
/// `EMBERWAVE_STATUS_UNSUPPORTED`). Only
/// `emberwave_decoder_submit_plane_textures_d3d12` takes it. Pass handles to
/// three distinct underlying Direct3D resources: reusing a handle or passing a
/// `DuplicateHandle` copy for two planes is rejected with
/// `EMBERWAVE_STATUS_INVALID_ARGUMENT`, whereas separate `CreateSharedHandle`
/// calls on one resource or placed-memory aliases cannot be distinguished by the
/// API and are the caller's responsibility to keep distinct.
///
/// # Safety
///
/// As for `emberwave_texture_from_d3d12`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_texture_from_d3d12_plane(
    decoder: *const EmberwaveDecoder,
    plane: u32,
    handle: *mut c_void,
    texture: *mut *mut EmberwaveTexture,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            unsafe { output(texture, "texture", std::ptr::null_mut()) }?;
            let component = plane_component(plane)?;
            // SAFETY: as the caller promises.
            let decoder = unsafe { live(decoder) }?;
            require_d3d12(decoder.d3d12, "the decoder's context")?;
            // SAFETY: as the caller promises.
            let wrapped =
                unsafe { d3d12_import(&Wrapping::decoder(decoder, Some(component)), handle) }?;
            // SAFETY: checked by the first output() above.
            unsafe { texture.write(Box::into_raw(Box::new(wrapped))) };
            Ok(())
        },
        // SAFETY: as the caller promises.
        || unsafe { lost(decoder) },
    )
}

/// Wraps a texture of the caller's Direct3D 12 or Direct3D 11 device that
/// holds a plane of a picture for the encodes of `encoder` to read, from the
/// NT handle `handle`, as `emberwave_texture_from_d3d12` does for a decoder
/// (decision D63): `plane` is `EMBERWAVE_PLANE_Y`, `EMBERWAVE_PLANE_CB` or
/// `EMBERWAVE_PLANE_CR` for a texture in `DXGI_FORMAT_R8_UNORM`,
/// `EMBERWAVE_PLANE_CBCR` for one in `DXGI_FORMAT_R8G8_UNORM` with Cb and Cr
/// interleaved, or `EMBERWAVE_PLANE_RGB` for the whole picture in
/// `DXGI_FORMAT_B8G8R8A8_UNORM` or `DXGI_FORMAT_R8G8B8A8_UNORM`, as a
/// desktop duplication gives it (decision D65), of the plane's size as
/// `emberwave_encoder_info` gives it (that of Cb for `EMBERWAVE_PLANE_CBCR`,
/// the picture's for `EMBERWAVE_PLANE_RGB`). The texture can be sampled.
/// Only `emberwave_encoder_encode_textures_d3d12` takes it.
///
/// # Safety
///
/// `encoder` is a live encoder that no other thread is using, `handle` is
/// `NULL` or a handle of the calling process, and `texture` points to where
/// the new texture is stored.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_texture_from_d3d12_source(
    encoder: *const EmberwaveEncoder,
    plane: u32,
    handle: *mut c_void,
    texture: *mut *mut EmberwaveTexture,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            unsafe { output(texture, "texture", std::ptr::null_mut()) }?;
            let holds = source_holds(plane)?;
            // SAFETY: as the caller promises.
            let encoder =
                unsafe { encoder.as_ref() }.ok_or_else(|| Failure::argument("encoder is NULL"))?;
            require_d3d12(encoder.d3d12, "the encoder's context")?;
            // SAFETY: as the caller promises.
            let wrapped = unsafe { d3d12_import(&Wrapping::encoder(encoder, holds), handle) }?;
            // SAFETY: checked by the first output() above.
            unsafe { texture.write(Box::into_raw(Box::new(wrapped))) };
            Ok(())
        },
        // SAFETY: as the caller promises.
        || unsafe { encoder_lost(encoder) },
    )
}

/// Decodes the frame received so far into `texture` as
/// `emberwave_decoder_decode_texture` does, but returns once the work is
/// submitted, with the fences of `sync`, on a context of
/// `emberwave_context_create_d3d12` (decision D63); elsewhere
/// `EMBERWAVE_STATUS_INVALID_ARGUMENT`. `texture` may be a texture of the
/// caller's (`emberwave_texture_from_d3d12`) or emberwave's own.
///
/// The decode's GPU work waits until `sync.wait_fence` has reached
/// `wait_value`, all of it, so it does not run beside the caller's reads of
/// the last picture: the caller signals the value once its own work that
/// reads the texture is done. The decode leaves the texture in
/// `D3D12_RESOURCE_STATE_COMMON`, as another device takes it, and then sets
/// `signal_fence` to `signal_value`: the caller's work that reads the picture
/// waits for that value. Keep the fences until the work that signals them is
/// done. When the call fails, the fences may or may not have been waited for
/// and signalled.
///
/// # Safety
///
/// As for `emberwave_decoder_decode_texture`, and `sync` is `NULL` or points
/// to an `EmberwaveD3D12Sync` whose fences are `NULL` or live fences.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_submit_texture_d3d12(
    decoder: *mut EmberwaveDecoder,
    color: *const EmberwaveColor,
    texture: *const EmberwaveTexture,
    sync: *const EmberwaveD3D12Sync,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            let decoder = unsafe { live_mut(decoder) }?;
            let context_id = decoder.decoder.context_id();
            require_d3d12(decoder.d3d12, "the decoder's context")?;
            // SAFETY: as the caller promises.
            let texture = unsafe { picture_texture(texture, context_id) }?;
            // SAFETY: as the caller promises.
            let params = unsafe { conversion(decoder, color) }?;
            // SAFETY: as the caller promises.
            let mut fences = unsafe { d3d12_fences(sync, context_id, &[texture]) }?;
            decoder.decoder.submit_assembled_to_texture_with(
                &params,
                &texture.view,
                &mut *fences,
            )?;
            Ok(())
        },
        // SAFETY: as the caller promises; the body's borrow has ended.
        || unsafe { lost(decoder) },
    )
}

/// Decodes the frame received so far into the plane textures `y`, `cb` and
/// `cr`, as `emberwave_decoder_decode_plane_textures` does, but returns once
/// the work is submitted, with the fences of `sync`, as
/// `emberwave_decoder_submit_texture_d3d12` does. `y`, `cb` and `cr` must
/// refer to three distinct underlying Direct3D resources: reused or duplicated
/// shared NT handles are rejected with `EMBERWAVE_STATUS_INVALID_ARGUMENT`
/// (separate `CreateSharedHandle` handles or placed-memory aliases cannot be
/// distinguished by the API).
///
/// # Safety
///
/// As for `emberwave_decoder_decode_plane_textures`, and `sync` is `NULL` or
/// points to an `EmberwaveD3D12Sync` whose fences are `NULL` or live fences.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_submit_plane_textures_d3d12(
    decoder: *mut EmberwaveDecoder,
    y: *const EmberwaveTexture,
    cb: *const EmberwaveTexture,
    cr: *const EmberwaveTexture,
    sync: *const EmberwaveD3D12Sync,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            let decoder = unsafe { live_mut(decoder) }?;
            let context_id = decoder.decoder.context_id();
            require_d3d12(decoder.d3d12, "the decoder's context")?;
            // SAFETY: as the caller promises.
            let textures = unsafe {
                [
                    plane_texture(y, Component::Y, "y", context_id)?,
                    plane_texture(cb, Component::Cb, "cb", context_id)?,
                    plane_texture(cr, Component::Cr, "cr", context_id)?,
                ]
            };
            if same_texture(textures[0], textures[1])
                || same_texture(textures[0], textures[2])
                || same_texture(textures[1], textures[2])
            {
                return Err(Failure::argument("two of the planes are the same texture"));
            }
            // SAFETY: as the caller promises.
            let mut fences = unsafe { d3d12_fences(sync, context_id, &textures) }?;
            let targets = textures.map(|texture| &texture.view);
            decoder
                .decoder
                .submit_assembled_to_plane_textures_with(targets, &mut *fences)?;
            Ok(())
        },
        // SAFETY: as the caller promises; the body's borrow has ended.
        || unsafe { lost(decoder) },
    )
}

/// Encodes the picture in the textures `y`, `cb` and `cr`, or in RGB in `y`,
/// as `emberwave_encoder_encode_textures` does, with the fences of `sync`, on
/// a context of `emberwave_context_create_d3d12` (decision D63); elsewhere
/// `EMBERWAVE_STATUS_INVALID_ARGUMENT`.
///
/// The encode's GPU work waits until `sync.wait_fence` has reached
/// `wait_value` before it reads the textures: the caller signals it once its
/// own work that writes them, such as the copy of a captured picture, is
/// done. The encode leaves the caller's textures in
/// `D3D12_RESOURCE_STATE_COMMON` and then sets `signal_fence` to
/// `signal_value`, for the caller's work that writes them again. The call
/// waits for the GPU as the other encodes do, so it returns only once its
/// wait is met: by the caller's work submitted before the call, or from
/// another thread during it. When the call fails, the fences may or may not
/// have been waited for and signalled. A budget too small for the smallest
/// frame shows only once the GPU has encoded the picture: the wait has been
/// met and the signal made by then, so a retry takes a new `signal_value`.
///
/// # Safety
///
/// As for `emberwave_encoder_encode_textures`, and `sync` is `NULL` or points
/// to an `EmberwaveD3D12Sync` whose fences are `NULL` or live fences.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_encoder_encode_textures_d3d12(
    encoder: *mut EmberwaveEncoder,
    y: *const EmberwaveTexture,
    cb: *const EmberwaveTexture,
    cr: *const EmberwaveTexture,
    sync: *const EmberwaveD3D12Sync,
    frame: *mut u8,
    budget: usize,
    size: *mut usize,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            unsafe { frame_arguments(frame, budget, size) }?;
            // SAFETY: as the caller promises.
            let encoder = unsafe { live_encoder(encoder) }?;
            let context_id = encoder.encoder.context_id();
            require_d3d12(encoder.d3d12, "the encoder's context")?;
            // SAFETY: as the caller promises.
            let used: Vec<&EmberwaveTexture> = unsafe { [y, cb, cr].map(|t| t.as_ref()) }
                .into_iter()
                .flatten()
                .collect();
            // SAFETY: as the caller promises.
            let picture = unsafe { source_picture(y, cb, cr, context_id) }?;
            // SAFETY: as the caller promises.
            let mut fences = unsafe { d3d12_fences(sync, context_id, &used) }?;
            let encoded = encoder
                .encoder
                .encode_textures_with(picture, budget, &mut *fences);
            // SAFETY: as the caller promises.
            unsafe { deliver(encoded, frame, size) }
        },
        // SAFETY: as the caller promises; the body's borrow has ended.
        || unsafe { encoder_lost(encoder) },
    )
}

/// Whether two textures are the same, or wrap the same texture of the
/// caller's.
fn same_texture(a: &EmberwaveTexture, b: &EmberwaveTexture) -> bool {
    #[cfg(windows)]
    if d3d12::same_resource(a, b) {
        return true;
    }
    a.texture == b.texture
}

/// An error if one of `textures` is shared with the caller's Direct3D
/// device, which only the `_d3d12` calls take.
fn refuse_d3d12(textures: &[&EmberwaveTexture]) -> Result<(), Failure> {
    if textures.iter().any(|texture| texture.d3d12) {
        return Err(Failure::argument(
            "a texture of the caller's Direct3D device takes the _d3d12 calls, which leave it \
             in D3D12_RESOURCE_STATE_COMMON",
        ));
    }
    Ok(())
}

/// An error unless `owner`, a context or that of a decoder or an encoder,
/// is one of `emberwave_context_create_d3d12` (`d3d12`): only those take
/// turns at their queue, which the fences of a call need (decision D63).
fn require_d3d12(d3d12: bool, owner: &str) -> Result<(), Failure> {
    if d3d12 {
        Ok(())
    } else {
        Err(Failure::argument(format!(
            "{owner} is not one of emberwave_context_create_d3d12, whose calls take turns at \
             its queue as their fences need"
        )))
    }
}

/// The hooks of a `_d3d12` call: the fences of `sync`, checked to be of the
/// context `context_id`, and the transitions of the caller's `textures` to
/// `D3D12_RESOURCE_STATE_COMMON`.
///
/// # Safety
///
/// `sync` is `NULL` or points to an `EmberwaveD3D12Sync` whose fences are
/// `NULL` or live fences.
unsafe fn d3d12_fences(
    sync: *const EmberwaveD3D12Sync,
    context_id: u64,
    textures: &[&EmberwaveTexture],
) -> Result<Box<dyn emberwave_core::gpu::SubmissionHooks>, Failure> {
    // SAFETY: as the caller promises.
    let sync = unsafe { read_struct(sync, "sync") }?.unwrap_or_default();
    // SAFETY: as the caller promises.
    let (wait, signal) = unsafe { (sync.wait_fence.as_ref(), sync.signal_fence.as_ref()) };
    for (fence, name) in [(wait, "wait_fence"), (signal, "signal_fence")] {
        if fence.is_some_and(|fence| fence.context_id != context_id) {
            return Err(Failure::argument(format!(
                "sync's {name} was opened on another context"
            )));
        }
    }
    let shared: Vec<wgpu::Texture> = textures
        .iter()
        .filter(|texture| texture.d3d12)
        .map(|texture| texture.texture.clone())
        .collect();
    Ok(d3d12_hooks(
        wait.map(|fence| (fence, sync.wait_value)),
        signal.map(|fence| (fence, sync.signal_value)),
        shared,
    ))
}

#[cfg(windows)]
fn d3d12_hooks(
    wait: Option<(&EmberwaveD3D12Fence, u64)>,
    signal: Option<(&EmberwaveD3D12Fence, u64)>,
    shared: Vec<wgpu::Texture>,
) -> Box<dyn emberwave_core::gpu::SubmissionHooks> {
    Box::new(d3d12::Fences::new(wait, signal, shared))
}

/// Off Windows no context runs on Direct3D 12, and `require_d3d12` refuses
/// every call before this.
#[cfg(not(windows))]
fn d3d12_hooks(
    _wait: Option<(&EmberwaveD3D12Fence, u64)>,
    _signal: Option<(&EmberwaveD3D12Fence, u64)>,
    _shared: Vec<wgpu::Texture>,
) -> Box<dyn emberwave_core::gpu::SubmissionHooks> {
    struct Nothing;
    impl emberwave_core::gpu::SubmissionHooks for Nothing {
        fn before_submit(&mut self, _queue: &wgpu::Queue) {}
        fn after_submit(&mut self, _queue: &wgpu::Queue, _submitted: bool) {}
    }
    Box::new(Nothing)
}

#[cfg(windows)]
fn d3d12_context(luid_low: u32, luid_high: i32) -> Result<GpuContext, Failure> {
    d3d12::context(luid_low, luid_high)
}

#[cfg(not(windows))]
fn d3d12_context(_luid_low: u32, _luid_high: i32) -> Result<GpuContext, Failure> {
    Err(d3d12_elsewhere())
}

/// # Safety
///
/// `handle` is a handle of the calling process.
#[cfg(windows)]
unsafe fn d3d12_fence(
    context: &GpuContext,
    handle: *mut c_void,
) -> Result<EmberwaveD3D12Fence, Failure> {
    // SAFETY: as the caller promises.
    unsafe { d3d12::open_fence(context, handle) }
}

#[cfg(not(windows))]
unsafe fn d3d12_fence(
    _context: &GpuContext,
    _handle: *mut c_void,
) -> Result<EmberwaveD3D12Fence, Failure> {
    Err(d3d12_elsewhere())
}

/// # Safety
///
/// `handle` is `NULL` or a handle of the calling process.
#[cfg(windows)]
unsafe fn d3d12_import(
    wrapping: &Wrapping<'_>,
    handle: *mut c_void,
) -> Result<EmberwaveTexture, Failure> {
    // SAFETY: as the caller promises.
    unsafe { d3d12::import(wrapping, handle) }
}

#[cfg(not(windows))]
unsafe fn d3d12_import(
    _wrapping: &Wrapping<'_>,
    _handle: *mut c_void,
) -> Result<EmberwaveTexture, Failure> {
    Err(d3d12_elsewhere())
}

#[cfg(not(windows))]
fn d3d12_elsewhere() -> Failure {
    Failure(
        EmberwaveStatus::Unsupported,
        "Direct3D 12 exists on Windows only".into(),
    )
}

/// The semaphores of `sync`, none for `NULL`, or an error for unknown flags.
///
/// # Safety
///
/// `sync` is `NULL` or points to an `EmberwaveVulkanSync`.
unsafe fn vulkan_sync(sync: *const EmberwaveVulkanSync) -> Result<EmberwaveVulkanSync, Failure> {
    // SAFETY: as the caller promises.
    let sync = unsafe { read_struct(sync, "sync") }?.unwrap_or_default();
    let known = EMBERWAVE_SYNC_WAIT_TIMELINE | EMBERWAVE_SYNC_SIGNAL_TIMELINE;
    if sync.flags & !known != 0 {
        return Err(Failure::argument(format!(
            "sync's flags {:#x} include unknown ones",
            sync.flags
        )));
    }
    Ok(sync)
}

/// An error unless the context of `owner`, a decoder or an encoder, runs on
/// the caller's own Vulkan device (`vulkan`).
fn require_vulkan(vulkan: bool, owner: &str) -> Result<(), Failure> {
    if vulkan {
        Ok(())
    } else {
        Err(Failure::argument(format!(
            "the {owner}'s context is not on the caller's Vulkan device \
             (emberwave_context_create_vulkan)"
        )))
    }
}

/// An error if two of the planes are the same Vulkan image.
fn distinct_images(textures: &[&EmberwaveTexture; 3]) -> Result<(), Failure> {
    let [y, cb, cr] = textures.map(vulkan_image);
    let same = |a: u64, b: u64| a != 0 && a == b;
    if same(y, cb) || same(y, cr) || same(cb, cr) {
        return Err(Failure::argument(
            "two of the planes are the same Vulkan image",
        ));
    }
    Ok(())
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
))]
fn vulkan_image(texture: &EmberwaveTexture) -> u64 {
    texture.vulkan_image_handle
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
)))]
fn vulkan_image(_texture: &EmberwaveTexture) -> u64 {
    0
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
))]
fn vulkan_raw_image(texture: &wgpu::Texture) -> u64 {
    vulkan::raw_image(texture)
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
)))]
fn vulkan_raw_image(_texture: &wgpu::Texture) -> u64 {
    0
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
))]
unsafe fn vulkan_import(
    wrapping: &Wrapping<'_>,
    image: &EmberwaveVulkanImage,
) -> Result<EmberwaveTexture, Failure> {
    // SAFETY: as the caller promises.
    unsafe { vulkan::import(wrapping, image) }
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
)))]
unsafe fn vulkan_import(
    _wrapping: &Wrapping<'_>,
    _image: &EmberwaveVulkanImage,
) -> Result<EmberwaveTexture, Failure> {
    Err(vulkan_elsewhere())
}

struct CaptureHooks<H> {
    inner: H,
    submission: Option<wgpu::SubmissionIndex>,
}

impl<H: emberwave_core::gpu::SubmissionHooks> emberwave_core::gpu::SubmissionHooks
    for CaptureHooks<H>
{
    fn begin_record(&mut self, device: &wgpu::Device) -> Option<wgpu::CommandBuffer> {
        self.inner.begin_record(device)
    }

    fn record(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.inner.record(encoder);
    }

    fn end_record(&mut self, device: &wgpu::Device) -> Option<wgpu::CommandBuffer> {
        self.inner.end_record(device)
    }

    fn before_submit(&mut self, queue: &wgpu::Queue) {
        self.inner.before_submit(queue);
    }

    fn on_submitted(&mut self, submission: wgpu::SubmissionIndex) {
        self.submission = Some(submission.clone());
        self.inner.on_submitted(submission);
    }

    fn after_submit(&mut self, queue: &wgpu::Queue, submitted: bool) {
        self.inner.after_submit(queue, submitted);
    }
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
))]
fn vulkan_semaphores(sync: EmberwaveVulkanSync, device: &wgpu::Device) -> vulkan::Semaphores {
    vulkan::Semaphores::new(sync, device)
}

/// Where there are no Vulkan contexts, nothing to add to a submission.
#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
)))]
fn vulkan_semaphores(
    _sync: EmberwaveVulkanSync,
    _device: &wgpu::Device,
) -> impl emberwave_core::gpu::SubmissionHooks + use<> {
    struct Nothing;
    impl emberwave_core::gpu::SubmissionHooks for Nothing {
        fn before_submit(&mut self, _queue: &wgpu::Queue) {}
        fn after_submit(&mut self, _queue: &wgpu::Queue, _submitted: bool) {}
    }
    Nothing
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
))]
unsafe fn vulkan_requirements(
    instance: &EmberwaveVulkanInstance,
    physical_device: *mut c_void,
) -> Result<EmberwaveVulkanRequirements, Failure> {
    // SAFETY: as the caller promises.
    unsafe { vulkan::requirements(instance, physical_device) }
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
)))]
unsafe fn vulkan_requirements(
    _instance: &EmberwaveVulkanInstance,
    _physical_device: *mut c_void,
) -> Result<EmberwaveVulkanRequirements, Failure> {
    Err(vulkan_elsewhere())
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
))]
unsafe fn vulkan_context(device: &EmberwaveVulkanDevice) -> Result<GpuContext, Failure> {
    // SAFETY: as the caller promises.
    unsafe { vulkan::context(device) }
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
)))]
unsafe fn vulkan_context(_device: &EmberwaveVulkanDevice) -> Result<GpuContext, Failure> {
    Err(vulkan_elsewhere())
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
)))]
fn vulkan_elsewhere() -> Failure {
    Failure(
        EmberwaveStatus::Unsupported,
        "Vulkan contexts are made on Linux, Android and 64-bit Windows only".into(),
    )
}

/// The Vulkan side of `emberwave_vulkan_requirements_create` and
/// `emberwave_context_create_vulkan`, through wgpu's Vulkan objects made
/// from the caller's (decision D61).
#[cfg(any(
    target_os = "linux",
    target_os = "android",
    all(windows, target_pointer_width = "64")
))]
mod vulkan {
    use std::ffi::{CStr, c_char, c_void};
    use std::ptr::NonNull;
    use std::sync::Arc;

    use ash::vk::{self, Handle};
    use emberwave_core::gpu::{
        CachedUmaAllocator, CachedUmaBuffer, CallerQueueLock, GpuContext, GpuError, GpuOptions,
        PLANE_FORMAT, PLANE_FORMAT_R16, QueueTurns, SubmissionHooks,
    };
    use wgpu::hal::api::Vulkan;

    use super::{
        EmberwaveStatus, EmberwaveTexture, EmberwaveVkGetInstanceProcAddr, EmberwaveVulkanDevice,
        EmberwaveVulkanImage, EmberwaveVulkanInstance, EmberwaveVulkanRequirements,
        EmberwaveVulkanSync, Failure, Holds, Wrapping, queue_turns, read_given,
    };

    /// What keeps the chain of an `EmberwaveVulkanRequirements` alive.
    pub(super) type Held = (
        Box<wgpu::hal::vulkan::PhysicalDeviceFeatures>,
        Box<vk::PhysicalDeviceFeatures2<'static>>,
    );

    /// The `count` names at `names`, none for a count of 0.
    ///
    /// # Safety
    ///
    /// `names` is `NULL` or points to `count` pointers, each `NULL` or a C
    /// string that lives as long as the result.
    unsafe fn names<'a>(
        names: *const *const c_char,
        count: u32,
        what: &str,
    ) -> Result<Vec<&'a CStr>, Failure> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if names.is_null() {
            return Err(Failure::argument(format!(
                "{what} is NULL, with a count of {count}"
            )));
        }
        // SAFETY: `count` pointers, as the caller promises.
        let pointers = unsafe { std::slice::from_raw_parts(names, count as usize) };
        pointers
            .iter()
            .map(|&name| {
                if name.is_null() {
                    Err(Failure::argument(format!("a name in {what} is NULL")))
                } else {
                    // SAFETY: a C string, as the caller promises.
                    Ok(unsafe { CStr::from_ptr(name) })
                }
            })
            .collect()
    }

    /// The instance extensions wgpu uses where the loader of
    /// `get_instance_proc_addr` offers them.
    pub(super) fn instance_extensions(
        get_instance_proc_addr: EmberwaveVkGetInstanceProcAddr,
    ) -> Result<Vec<&'static CStr>, Failure> {
        let Some(get_instance_proc_addr) = get_instance_proc_addr else {
            return Err(Failure::argument("get_instance_proc_addr is NULL"));
        };
        // SAFETY: as in `adapter`.
        let get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr =
            unsafe { std::mem::transmute(get_instance_proc_addr) };
        // SAFETY: a loader's vkGetInstanceProcAddr.
        let entry = unsafe {
            ash::Entry::from_static_fn(ash::StaticFn {
                get_instance_proc_addr,
            })
        };
        wgpu::hal::vulkan::Instance::desired_extensions(&entry, 0, wgpu::InstanceFlags::empty())
            .map_err(no_gpu)
    }

    /// Whether a Vulkan instance `apiVersion` (whose patch bits are 0 in
    /// `VK_API_VERSION_1_x` constants) satisfies `needed`.
    pub(super) fn api_version_supports(instance_api: u32, needed: u32) -> bool {
        vk::api_version_variant(instance_api) == vk::api_version_variant(needed)
            && (
                vk::api_version_major(instance_api),
                vk::api_version_minor(instance_api),
            ) >= (vk::api_version_major(needed), vk::api_version_minor(needed))
    }

    fn no_gpu(error: impl std::fmt::Display) -> Failure {
        Failure(EmberwaveStatus::NoGpu, error.to_string())
    }

    /// wgpu's adapter on `physical_device` of the caller's `instance`.
    ///
    /// # Safety
    ///
    /// As for `emberwave_vulkan_requirements_create`.
    unsafe fn adapter(
        instance: &EmberwaveVulkanInstance,
        physical_device: *mut c_void,
    ) -> Result<wgpu::Adapter, Failure> {
        let Some(get_instance_proc_addr) = instance.get_instance_proc_addr else {
            return Err(Failure::argument("get_instance_proc_addr is NULL"));
        };
        if instance.instance.is_null() {
            return Err(Failure::argument("instance is NULL"));
        }
        if physical_device.is_null() {
            return Err(Failure::argument("physical_device is NULL"));
        }
        // SAFETY: the loader's vkGetInstanceProcAddr, as the caller
        // promises: that signature, with Vulkan's calling convention, which
        // is C's on the 64-bit systems emberwave runs on.
        let get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr =
            unsafe { std::mem::transmute(get_instance_proc_addr) };
        // SAFETY: a loader's vkGetInstanceProcAddr.
        let entry = unsafe {
            ash::Entry::from_static_fn(ash::StaticFn {
                get_instance_proc_addr,
            })
        };
        let raw_instance = vk::Instance::from_raw(instance.instance as usize as u64);
        // SAFETY: a live instance of that loader, as the caller promises.
        let ash_instance = unsafe { ash::Instance::load(entry.static_fn(), raw_instance) };
        let physical = vk::PhysicalDevice::from_raw(physical_device as usize as u64);
        // wgpu takes the version of the physical device, up to 1.3, as the
        // one it may use; the instance's limits what may be used. Vulkan's
        // VkApplicationInfo.apiVersion ignores the patch field (callers pass
        // VK_API_VERSION_1_x with patch 0), so compare major.minor only.
        // SAFETY: a physical device of the instance, as the caller promises.
        let device_version =
            unsafe { ash_instance.get_physical_device_properties(physical) }.api_version;
        let needed = device_version.min(vk::API_VERSION_1_3);
        if !api_version_supports(instance.api_version, needed) {
            return Err(Failure::argument(format!(
                "the instance's apiVersion is {}.{}, below the {}.{} of the physical device that \
                 wgpu uses: make the instance with at least that",
                vk::api_version_major(instance.api_version),
                vk::api_version_minor(instance.api_version),
                vk::api_version_major(needed),
                vk::api_version_minor(needed),
            )));
        }
        // SAFETY: as the caller promises.
        let enabled = unsafe {
            names(
                instance.extensions,
                instance.extension_count,
                "the instance's extensions",
            )
        }?;
        // The instance extensions wgpu uses, where the caller enabled them.
        let flags = wgpu::InstanceFlags::empty();
        let extensions: Vec<&'static CStr> =
            wgpu::hal::vulkan::Instance::desired_extensions(&entry, instance.api_version, flags)
                .map_err(no_gpu)?
                .into_iter()
                .filter(|name| enabled.contains(name))
                .collect();
        // SAFETY: the instance was made from `entry`, with `api_version`
        // and with `extensions` among its extensions, as the caller
        // promises. Given a drop callback, wgpu leaves it to the caller.
        let hal = unsafe {
            wgpu::hal::vulkan::Instance::from_raw(
                entry,
                ash_instance,
                instance.api_version,
                0,
                None,
                extensions,
                flags,
                Default::default(),
                false,
                Some(Box::new(|| {})),
            )
        }
        .map_err(no_gpu)?;
        let exposed = hal
            .expose_adapter(physical)
            .ok_or_else(|| no_gpu("wgpu cannot run on that physical device"))?;
        // SAFETY: an instance of wgpu's Vulkan.
        let wgpu_instance = unsafe { wgpu::Instance::from_hal::<Vulkan>(hal) };
        // SAFETY: an adapter of that instance.
        Ok(unsafe { wgpu_instance.create_adapter_from_hal(exposed) })
    }

    /// Verifies that a Vulkan integrated GPU exposes at least one host-visible,
    /// host-coherent, device-local memory heap large enough for primary frame
    /// buffers (>= 128 MiB) before enabling `MAPPABLE_PRIMARY_BUFFERS`.
    fn vulkan_options(adapter: &wgpu::Adapter) -> GpuOptions {
        let mut options = GpuOptions::default();
        if adapter.get_info().device_type != wgpu::DeviceType::IntegratedGpu {
            options.shared_uploads = false;
            return options;
        }
        // SAFETY: only read.
        let verified_uma = unsafe { adapter.as_hal::<Vulkan>() }.is_some_and(|hal| {
            let instance = hal.shared_instance().raw_instance();
            // SAFETY: `hal.raw_physical_device()` belongs to `instance`.
            let mem_props = unsafe {
                instance.get_physical_device_memory_properties(hal.raw_physical_device())
            };
            let wanted = vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT;
            const MIN_UMA_HEAP_BYTES: u64 = 128 * 1024 * 1024;
            mem_props.memory_types_as_slice().iter().any(|mem_ty| {
                mem_ty.property_flags.contains(wanted)
                    && mem_props
                        .memory_heaps_as_slice()
                        .get(mem_ty.heap_index as usize)
                        .is_some_and(|heap| heap.size >= MIN_UMA_HEAP_BYTES)
            })
        });
        options.shared_uploads = verified_uma;
        options
    }

    /// See `emberwave_vulkan_requirements_create`.
    ///
    /// # Safety
    ///
    /// As for `emberwave_vulkan_requirements_create`.
    pub(super) unsafe fn requirements(
        instance: &EmberwaveVulkanInstance,
        physical_device: *mut c_void,
    ) -> Result<EmberwaveVulkanRequirements, Failure> {
        // SAFETY: as the caller promises.
        let adapter = unsafe { adapter(instance, physical_device) }?;
        let options = vulkan_options(&adapter);
        let descriptor = GpuContext::device_descriptor(&adapter, &options);
        // SAFETY: only read.
        let hal =
            unsafe { adapter.as_hal::<Vulkan>() }.ok_or_else(|| no_gpu("not a Vulkan adapter"))?;
        let names = hal.required_device_extensions(descriptor.required_features);
        let mut features =
            Box::new(hal.physical_device_features(&names, descriptor.required_features));
        // wgpu chains the structures it needs; the boxes keep them where the
        // chain points.
        let chain = features
            .add_to_device_create(vk::DeviceCreateInfo::default())
            .p_next;
        let mut core_features = features.get_core();
        if descriptor.required_features.intersects(
            wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
                | wgpu::Features::TEXTURE_FORMAT_16BIT_NORM,
        ) {
            // wgpu-hal leaves `shaderStorageImageExtendedFormats` disabled in
            // its device-feature table, even though Naga emits
            // `OpCapability StorageImageExtendedFormats` for `r8unorm` (and
            // `r16unorm`) storage textures. Request it when the physical
            // device supports it so callers' Vulkan devices stay compliant.
            let raw_instance = hal.shared_instance().raw_instance();
            // SAFETY: `hal.raw_physical_device()` belongs to `raw_instance`.
            let supported =
                unsafe { raw_instance.get_physical_device_features(hal.raw_physical_device()) };
            if supported.shader_storage_image_extended_formats == vk::TRUE {
                core_features.shader_storage_image_extended_formats = vk::TRUE;
            }
        }
        let mut features2 =
            Box::new(vk::PhysicalDeviceFeatures2::default().features(core_features));
        features2.p_next = chain.cast_mut();
        let pointer = std::ptr::from_ref::<vk::PhysicalDeviceFeatures2<'static>>(&features2).cast();
        Ok(EmberwaveVulkanRequirements {
            extensions: names.iter().map(|name| name.as_ptr()).collect(),
            features: pointer,
            _held: (features, features2),
        })
    }

    /// The caller's lock of a queue, through its callbacks.
    struct Callbacks {
        lock: unsafe extern "C" fn(user: *mut c_void),
        unlock: unsafe extern "C" fn(user: *mut c_void),
        user: *mut c_void,
    }

    // SAFETY: the caller promises that its callbacks may be called with
    // `user` from any thread.
    unsafe impl Send for Callbacks {}
    // SAFETY: as above.
    unsafe impl Sync for Callbacks {}

    impl CallerQueueLock for Callbacks {
        fn lock(&self) {
            // SAFETY: the caller's callback, as it promises.
            unsafe { (self.lock)(self.user) }
        }

        fn unlock(&self) {
            // SAFETY: as above.
            unsafe { (self.unlock)(self.user) }
        }
    }

    /// See `emberwave_context_create_vulkan`.
    ///
    /// # Safety
    ///
    /// As for `emberwave_context_create_vulkan`.
    pub(super) unsafe fn context(device: &EmberwaveVulkanDevice) -> Result<GpuContext, Failure> {
        if device.device.is_null() {
            return Err(Failure::argument("device is NULL"));
        }
        let lock = match (device.lock_queue, device.unlock_queue) {
            (Some(lock), Some(unlock)) => Some(Callbacks {
                lock,
                unlock,
                user: device.user,
            }),
            (None, None) => None,
            _ => {
                return Err(Failure::argument(
                    "lock_queue and unlock_queue are both given or both NULL",
                ));
            }
        };
        // SAFETY: as the caller promises.
        let enabled = unsafe {
            names(
                device.extensions,
                device.extension_count,
                "the device's extensions",
            )
        }?;
        // SAFETY: as the caller promises.
        let instance = unsafe { read_given(device.instance, "device.instance") }?;
        // SAFETY: as the caller promises.
        let adapter = unsafe { adapter(&instance, device.physical_device) }?;
        let options = vulkan_options(&adapter);
        let descriptor = GpuContext::device_descriptor(&adapter, &options);
        let (open, turns) = {
            // SAFETY: only read.
            let hal = unsafe { adapter.as_hal::<Vulkan>() }
                .ok_or_else(|| no_gpu("not a Vulkan adapter"))?;
            let required = hal.required_device_extensions(descriptor.required_features);
            if let Some(missing) = required.iter().find(|name| !enabled.contains(name)) {
                return Err(Failure::argument(format!(
                    "the device lacks {}, which emberwave_vulkan_requirements_extensions lists",
                    missing.to_string_lossy()
                )));
            }
            let instance = hal.shared_instance().raw_instance();
            // wgpu records graphics, compute and copies for any queue: a
            // family without graphics would take stages it cannot run.
            // SAFETY: the adapter's physical device, of that instance.
            let families = unsafe {
                instance.get_physical_device_queue_family_properties(hal.raw_physical_device())
            };
            let family = families
                .get(device.queue_family_index as usize)
                .ok_or_else(|| Failure::argument("the device has no such queue family"))?;
            if !family
                .queue_flags
                .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            {
                return Err(Failure::argument(
                    "the queue family lacks graphics or compute, which wgpu records for",
                ));
            }
            if device.queue_index >= family.queue_count {
                return Err(Failure::argument(format!(
                    "the queue family has {} queues, not one of index {}",
                    family.queue_count, device.queue_index
                )));
            }
            // SAFETY: a live device of that instance, as the caller promises.
            let raw = unsafe {
                ash::Device::load(
                    instance.fp_v1_0(),
                    vk::Device::from_raw(device.device as usize as u64),
                )
            };
            // SAFETY: a queue the device was made with, as the caller
            // promises.
            let queue =
                unsafe { raw.get_device_queue(device.queue_family_index, device.queue_index) };
            // The queue's turns, before anything of wgpu's is made on it: a
            // context refused here makes nothing that would use the queue
            // without the lock as it goes.
            let key = lock
                .as_ref()
                .map(|lock| (lock.lock as usize, lock.unlock as usize, lock.user as usize));
            let turns = queue_turns(queue.as_raw() as usize, key, || match lock {
                Some(lock) => QueueTurns::with_caller_lock(Box::new(lock)),
                None => QueueTurns::new(),
            })?;
            // SAFETY: the device was made on the adapter's physical device,
            // with that queue, the required extensions among its own and
            // the features wgpu needs for these, as the caller promises.
            // Given a drop callback, wgpu leaves it to the caller.
            let open = unsafe {
                hal.device_from_raw(
                    raw,
                    Some(Box::new(|| {})),
                    &required,
                    descriptor.required_features,
                    &descriptor.required_limits,
                    &descriptor.memory_hints,
                    device.queue_family_index,
                    device.queue_index,
                )
            }
            .map_err(no_gpu)?;
            (open, turns)
        };
        // SAFETY: a device opened on this adapter with the descriptor's
        // features and limits.
        let (wgpu_device, wgpu_queue) =
            unsafe { adapter.create_device_from_hal(open, &descriptor) }.map_err(no_gpu)?;
        Ok(attach_cached_uma(
            GpuContext::from_device(adapter, wgpu_device, wgpu_queue).with_queue_turns(turns),
        ))
    }

    /// The `VkImage` of `texture`, or 0 if it is not on the caller's own
    /// Vulkan device.
    pub(super) fn raw_image(texture: &wgpu::Texture) -> u64 {
        // SAFETY: only read.
        unsafe { texture.as_hal::<Vulkan>() }
            // SAFETY: the image of a live texture.
            .map_or(0, |hal| unsafe { hal.raw_handle() }.as_raw())
    }

    /// See `emberwave_texture_from_vulkan`.
    ///
    /// # Safety
    ///
    /// As for `emberwave_texture_from_vulkan`.
    pub(super) unsafe fn import(
        wrapping: &Wrapping<'_>,
        image: &EmberwaveVulkanImage,
    ) -> Result<EmberwaveTexture, Failure> {
        if image.image == 0 {
            return Err(Failure::argument("image is VK_NULL_HANDLE"));
        }
        let (width, height) = wrapping.size();
        let format = match (wrapping.holds, vk::Format::from_raw(image.format as i32)) {
            (Holds::Plane(_), vk::Format::R8_UNORM) => PLANE_FORMAT,
            (Holds::Plane(_), vk::Format::R16_UNORM) if !wrapping.read => {
                if !wrapping.r16_planes {
                    return Err(Failure(
                        EmberwaveStatus::Unsupported,
                        "16-bit normalised plane textures require the TEXTURE_FORMAT_16BIT_NORM \
                         GPU feature, which this device does not support"
                            .into(),
                    ));
                }
                PLANE_FORMAT_R16
            }
            (Holds::Chroma, vk::Format::R8G8_UNORM) => wgpu::TextureFormat::Rg8Unorm,
            (Holds::Picture, vk::Format::R8G8B8A8_UNORM) => wgpu::TextureFormat::Rgba8Unorm,
            (Holds::Picture, vk::Format::B8G8R8A8_UNORM) => wgpu::TextureFormat::Bgra8Unorm,
            (Holds::Plane(_), format) => {
                return Err(Failure::argument(if wrapping.read {
                    format!("the image's format is {format:?}, not VK_FORMAT_R8_UNORM")
                } else {
                    format!(
                        "the image's format is {format:?}, not VK_FORMAT_R8_UNORM or \
                         VK_FORMAT_R16_UNORM"
                    )
                }));
            }
            (Holds::Chroma, format) => {
                return Err(Failure::argument(format!(
                    "the image's format is {format:?}, not VK_FORMAT_R8G8_UNORM"
                )));
            }
            (Holds::Picture, format) => {
                return Err(Failure::argument(format!(
                    "the image's format is {format:?}, not VK_FORMAT_B8G8R8A8_UNORM or \
                     VK_FORMAT_R8G8B8A8_UNORM"
                )));
            }
        };
        let flags = vk::ImageUsageFlags::from_raw(image.usage);
        if !flags.contains(vk::ImageUsageFlags::SAMPLED) {
            return Err(Failure::argument(if wrapping.read {
                "the image lacks VK_IMAGE_USAGE_SAMPLED_BIT, which an encode reads it with"
            } else {
                "the image lacks VK_IMAGE_USAGE_SAMPLED_BIT: a decode leaves it in \
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL"
            }));
        }
        let mut usage = wgpu::TextureUsages::TEXTURE_BINDING;
        for (flag, use_) in [
            (
                vk::ImageUsageFlags::TRANSFER_SRC,
                wgpu::TextureUsages::COPY_SRC,
            ),
            (
                vk::ImageUsageFlags::TRANSFER_DST,
                wgpu::TextureUsages::COPY_DST,
            ),
            (
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ),
        ] {
            if flags.contains(flag) {
                usage |= use_;
            }
        }
        if !wrapping.read
            && matches!(wrapping.holds, Holds::Plane(_))
            && flags.contains(vk::ImageUsageFlags::STORAGE)
            && (format == PLANE_FORMAT_R16 || wrapping.stores_planes)
        {
            usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }
        // An encode only samples the image (decision D62).
        if !wrapping.read {
            if matches!(wrapping.holds, Holds::Plane(_)) && format == PLANE_FORMAT_R16 {
                if !usage.contains(wgpu::TextureUsages::STORAGE_BINDING) {
                    return Err(Failure::argument(
                        "a 16-bit normalised plane image needs VK_IMAGE_USAGE_STORAGE_BIT, \
                         which the decoder stores into",
                    ));
                }
            } else {
                let copies = usage.contains(wgpu::TextureUsages::COPY_DST);
                let stores = usage.contains(wgpu::TextureUsages::STORAGE_BINDING);
                let fillable = match wrapping.holds {
                    Holds::Picture => {
                        (copies && (width * 4).is_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT))
                            || usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
                    }
                    Holds::Plane(_) => copies || stores,
                    Holds::Chroma => copies,
                };
                if !fillable {
                    return Err(Failure::argument(
                        "neither a copy, store nor draw can fill the image: a copy needs \
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT (and for the picture a width of a multiple \
                         of 64 pixels), a plane store VK_IMAGE_USAGE_STORAGE_BIT when supported, \
                         and a draw of the picture VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT",
                    ));
                }
            }
        }
        let state = match vk::ImageLayout::from_raw(image.layout as i32) {
            // What an encode reads is in the image already: its layout is
            // the one every encode reads it in.
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => wgpu::TextureUses::RESOURCE,
            vk::ImageLayout::UNDEFINED if !wrapping.read => wgpu::TextureUses::UNINITIALIZED,
            other if wrapping.read => {
                return Err(Failure::argument(format!(
                    "the image's layout is {other:?}, not \
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, the layout an encode reads it in"
                )));
            }
            other => {
                return Err(Failure::argument(format!(
                    "the image's layout is {other:?}, not VK_IMAGE_LAYOUT_UNDEFINED or \
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL"
                )));
            }
        };
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let device = wrapping.device;
        let hal_texture = {
            // SAFETY: only read.
            let hal = unsafe { device.as_hal::<Vulkan>() }
                .ok_or_else(|| no_gpu("not a Vulkan device"))?;
            // What wgpu-core takes each usage of the texture's for.
            let mut uses = wgpu::TextureUses::RESOURCE;
            for (use_, internal) in [
                (wgpu::TextureUsages::COPY_SRC, wgpu::TextureUses::COPY_SRC),
                (wgpu::TextureUsages::COPY_DST, wgpu::TextureUses::COPY_DST),
                (
                    wgpu::TextureUsages::RENDER_ATTACHMENT,
                    wgpu::TextureUses::COLOR_TARGET,
                ),
                (
                    wgpu::TextureUsages::STORAGE_BINDING,
                    wgpu::TextureUses::STORAGE_WRITE_ONLY,
                ),
            ] {
                if usage.contains(use_) {
                    uses |= internal;
                }
            }
            // wgpu calls a drop callback, rather than destroying the image,
            // once it and the GPU are done with it: the caller's `release`.
            let release = SendPointer(image.user);
            let release: wgpu::hal::DropCallback = match image.release {
                Some(callback) => Box::new(move || {
                    let release = release;
                    // SAFETY: the caller's callback with its `user`, which
                    // it promises may be called from any thread.
                    unsafe { callback(release.0) }
                }),
                None => Box::new(|| {}),
            };
            // SAFETY: an image of the device, made as described, as the
            // caller promises. Given a drop callback and external memory,
            // wgpu leaves both to the caller.
            unsafe {
                hal.texture_from_raw(
                    vk::Image::from_raw(image.image),
                    &wgpu::hal::TextureDescriptor {
                        label: Some("caller's image"),
                        size,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: uses,
                        memory_flags: wgpu::hal::MemoryFlags::empty(),
                        view_formats: Vec::new(),
                    },
                    Some(release),
                    wgpu::hal::vulkan::TextureMemory::External,
                )
            }
        };
        // SAFETY: a texture of the device's, made as described, in the state
        // its layout gives, as the caller promises.
        let texture = unsafe {
            device.create_texture_from_hal::<Vulkan>(
                hal_texture,
                &wgpu::TextureDescriptor {
                    label: Some("caller's image"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                },
                state,
            )
        };
        Ok(EmberwaveTexture::wrap(wrapping, texture, true))
    }

    /// The caller's `user` of an `EmberwaveVulkanImage`, for its `release`
    /// on whichever thread wgpu calls it.
    struct SendPointer(*mut c_void);

    // SAFETY: the caller promises that `release` may be called with `user`
    // from any thread.
    unsafe impl Send for SendPointer {}
    // SAFETY: as above.
    unsafe impl Sync for SendPointer {}

    /// The semaphores and optional timestamp queries of an `EmberwaveVulkanSync`,
    /// added to a decode's submission, and taken back if it was not made.
    pub(super) struct Semaphores {
        wait: Option<(vk::Semaphore, Option<u64>)>,
        signal: Option<(vk::Semaphore, Option<u64>)>,
        query_pool: vk::QueryPool,
        start_query: u32,
        end_query: u32,
    }

    impl Semaphores {
        pub(super) fn new(sync: EmberwaveVulkanSync, _device: &wgpu::Device) -> Self {
            let semaphore = |handle: u64, timeline: bool, value: u64| {
                (handle != 0).then(|| (vk::Semaphore::from_raw(handle), timeline.then_some(value)))
            };
            let timeline = |flag| sync.flags & flag != 0;
            let query_pool = if sync.query_pool != 0 {
                vk::QueryPool::from_raw(sync.query_pool)
            } else {
                vk::QueryPool::null()
            };
            Self {
                wait: semaphore(
                    sync.wait_semaphore,
                    timeline(super::EMBERWAVE_SYNC_WAIT_TIMELINE),
                    sync.wait_value,
                ),
                signal: semaphore(
                    sync.signal_semaphore,
                    timeline(super::EMBERWAVE_SYNC_SIGNAL_TIMELINE),
                    sync.signal_value,
                ),
                query_pool,
                start_query: sync.start_query,
                end_query: sync.end_query,
            }
        }

        fn record_query_cmd(
            &self,
            device: &wgpu::Device,
            label: &str,
            f: impl FnOnce(&ash::Device, vk::CommandBuffer),
        ) -> Option<wgpu::CommandBuffer> {
            if self.query_pool == vk::QueryPool::null() {
                return None;
            }
            // SAFETY: only reads the ash device handle owned by `device`.
            let hal_device = unsafe { device.as_hal::<Vulkan>() }?;
            let raw_device = hal_device.raw_device();
            let mut encoder = device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
            // SAFETY: `encoder` is freshly opened for raw HAL recording only
            // and we do not submit or destroy the underlying command buffer.
            unsafe {
                encoder.as_hal_mut::<Vulkan, _, _>(|hal_enc| {
                    if let Some(enc) = hal_enc {
                        let cb = enc.raw_handle();
                        if cb != vk::CommandBuffer::null() {
                            f(raw_device, cb);
                        }
                    }
                });
            }
            Some(encoder.finish())
        }
    }

    impl SubmissionHooks for Semaphores {
        fn begin_record(&mut self, device: &wgpu::Device) -> Option<wgpu::CommandBuffer> {
            let pool = self.query_pool;
            let start = self.start_query;
            let end = self.end_query;
            self.record_query_cmd(device, "vulkan query begin", |raw_device, cb| {
                // SAFETY: caller ensures `pool`, `start`, and `end` are valid
                // timestamp queries on `raw_device`; `cb` is recording.
                unsafe {
                    if end == start.wrapping_add(1) {
                        raw_device.cmd_reset_query_pool(cb, pool, start, 2);
                    } else {
                        raw_device.cmd_reset_query_pool(cb, pool, start, 1);
                        raw_device.cmd_reset_query_pool(cb, pool, end, 1);
                    }
                    raw_device.cmd_write_timestamp(
                        cb,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        pool,
                        start,
                    );
                }
            })
        }

        fn end_record(&mut self, device: &wgpu::Device) -> Option<wgpu::CommandBuffer> {
            let pool = self.query_pool;
            let end = self.end_query;
            self.record_query_cmd(device, "vulkan query end", |raw_device, cb| {
                // SAFETY: caller ensures `pool` and `end` are valid timestamp
                // queries reset earlier in the same submission; `cb` is recording.
                unsafe {
                    raw_device.cmd_write_timestamp(
                        cb,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        pool,
                        end,
                    );
                }
            })
        }

        fn before_submit(&mut self, queue: &wgpu::Queue) {
            if self.wait.is_none() && self.signal.is_none() {
                return;
            }
            // SAFETY: only adds to the next submission, the decode's.
            if let Some(hal) = unsafe { queue.as_hal::<Vulkan>() } {
                if let Some((semaphore, value)) = self.wait {
                    hal.add_wait_semaphore(semaphore, value, vk::PipelineStageFlags::ALL_COMMANDS);
                }
                if let Some((semaphore, value)) = self.signal {
                    hal.add_signal_semaphore(semaphore, value);
                }
            }
        }

        fn after_submit(&mut self, queue: &wgpu::Queue, _submitted: bool) {
            if self.wait.is_none() && self.signal.is_none() {
                return;
            }
            // Whatever the call says: a submission that took them leaves
            // nothing to take back, and one that did not, as on a device lost
            // meanwhile, must not hand them to another.
            // SAFETY: only takes back what before_submit added.
            if let Some(hal) = unsafe { queue.as_hal::<Vulkan>() } {
                if let Some((semaphore, _)) = self.wait {
                    hal.remove_wait_semaphore(semaphore);
                }
                if let Some((semaphore, _)) = self.signal {
                    hal.remove_signal_semaphore(semaphore);
                }
            }
        }
    }

    const MIN_UMA_HEAP_BYTES: u64 = 128 * 1024 * 1024;

    fn align_up_u64(value: u64, align: u64) -> u64 {
        let rem = value % align;
        if rem == 0 {
            value
        } else {
            value + (align - rem)
        }
    }

    fn select_cached_uma_memory_type(
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        type_bits: u32,
        require_device_local: bool,
    ) -> Option<(u32, vk::MemoryPropertyFlags, u64, bool)> {
        let types = mem_props.memory_types_as_slice();
        let heaps = mem_props.memory_heaps_as_slice();
        let mut base = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED;
        if require_device_local {
            base |= vk::MemoryPropertyFlags::DEVICE_LOCAL;
        }
        let coherent = base | vk::MemoryPropertyFlags::HOST_COHERENT;

        for (wanted, is_coherent) in [(coherent, true), (base, false)] {
            for (index, mem_ty) in types.iter().enumerate() {
                if (type_bits & (1u32 << index)) == 0 {
                    continue;
                }
                if !mem_ty.property_flags.contains(wanted) {
                    continue;
                }
                let Some(heap) = heaps.get(mem_ty.heap_index as usize) else {
                    continue;
                };
                if heap.size >= MIN_UMA_HEAP_BYTES {
                    return Some((index as u32, mem_ty.property_flags, heap.size, is_coherent));
                }
            }
        }
        None
    }

    fn probe_device(
        context: &GpuContext,
    ) -> Option<(
        ash::Device,
        vk::PhysicalDeviceMemoryProperties,
        u64,
        super::VulkanCachedUmaInfo,
    )> {
        let info = context.adapter_info();
        if !context.shares_uploads()
            || info.backend != wgpu::Backend::Vulkan
            || info.device_type != wgpu::DeviceType::IntegratedGpu
        {
            return None;
        }
        // SAFETY: only reads the device, physical device, and instance properties.
        let hal = unsafe { context.device().as_hal::<Vulkan>() }?;
        let raw_device = hal.raw_device().clone();
        let physical = hal.raw_physical_device();
        let instance = hal.shared_instance().raw_instance();
        // SAFETY: `physical` belongs to `instance`.
        let phys_props = unsafe { instance.get_physical_device_properties(physical) };
        // SAFETY: `physical` belongs to `instance`.
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };
        drop(hal);

        let non_coherent_atom_size = phys_props.limits.non_coherent_atom_size.max(1);
        let (memory_type_index, property_flags, heap_size, is_coherent) =
            select_cached_uma_memory_type(&mem_props, u32::MAX, true)?;
        Some((
            raw_device,
            mem_props,
            non_coherent_atom_size,
            super::VulkanCachedUmaInfo {
                memory_type_index,
                property_flags: property_flags.as_raw(),
                heap_size,
                is_coherent,
                non_coherent_atom_size,
            },
        ))
    }

    pub(super) fn probe_info(context: &GpuContext) -> Option<super::VulkanCachedUmaInfo> {
        probe_device(context).map(|(_, _, _, info)| info)
    }

    pub(super) fn attach_cached_uma(context: GpuContext) -> GpuContext {
        let Some((raw_device, mem_props, non_coherent_atom_size, info)) = probe_device(&context)
        else {
            return context;
        };
        let allocator = Arc::new(VulkanCachedUmaAllocator {
            raw_device,
            wgpu_device: context.device().clone(),
            mem_props,
            non_coherent_atom_size,
            info,
            require_device_local: true,
            force_non_coherent: false,
        });
        context.with_cached_uma(allocator)
    }

    struct BufferGuard<'a> {
        device: &'a ash::Device,
        buffer: Option<vk::Buffer>,
    }

    impl Drop for BufferGuard<'_> {
        fn drop(&mut self) {
            if let Some(buffer) = self.buffer.take() {
                // SAFETY: `buffer` was created on `self.device` and ownership was not transferred.
                unsafe { self.device.destroy_buffer(buffer, None) };
            }
        }
    }

    struct MemoryGuard<'a> {
        device: &'a ash::Device,
        memory: Option<vk::DeviceMemory>,
    }

    impl Drop for MemoryGuard<'_> {
        fn drop(&mut self) {
            if let Some(memory) = self.memory.take() {
                // SAFETY: `memory` was allocated on `self.device` and ownership was not transferred.
                unsafe { self.device.free_memory(memory, None) };
            }
        }
    }

    struct VkCachedAllocation {
        raw_device: ash::Device,
        vk_buffer: vk::Buffer,
        vk_memory: vk::DeviceMemory,
        mapped_ptr: NonNull<u8>,
        alloc_size: u64,
        is_coherent: bool,
        non_coherent_atom_size: u64,
    }

    // SAFETY: `VkCachedAllocation` owns a Vulkan buffer, device memory, and persistent
    // mapping. Vulkan destroy/unmap/free calls have no thread affinity, and
    // `mapped_ptr` is only exposed mutably through `&mut VulkanCachedUmaBuffer`.
    unsafe impl Send for VkCachedAllocation {}
    // SAFETY: `VkCachedAllocation` allows no shared interior mutation; `mapped_ptr`
    // requires `&mut VulkanCachedUmaBuffer`, and `vkFlushMappedMemoryRanges` is
    // synchronized against `vkUnmapMemory`/`vkFreeMemory` which only run in `Drop`.
    unsafe impl Sync for VkCachedAllocation {}

    impl Drop for VkCachedAllocation {
        fn drop(&mut self) {
            // SAFETY: `self` owns `vk_buffer`, `vk_memory`, and the persistent
            // mapping until this final Arc drops. `VulkanCachedUmaBuffer` drops
            // `alloc` before `wgpu::Buffer`, and `wgpu_hal`'s drop callback runs
            // before `wgpu_core::Device` destroys `vk::Device`.
            unsafe {
                self.raw_device.unmap_memory(self.vk_memory);
                self.raw_device.destroy_buffer(self.vk_buffer, None);
                self.raw_device.free_memory(self.vk_memory, None);
            }
        }
    }

    struct VulkanCachedUmaBuffer {
        // Field order matters: `alloc` drops before `buffer` so `wgpu::Buffer`
        // keeps `wgpu_core::Device` (`vk::Device`) alive if `buffer.destroy()`
        // already ran `wgpu_hal`'s drop callback.
        alloc: Arc<VkCachedAllocation>,
        buffer: wgpu::Buffer,
        size: u64,
    }

    impl std::fmt::Debug for VulkanCachedUmaBuffer {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("VulkanCachedUmaBuffer")
                .field("size", &self.size)
                .field("alloc_size", &self.alloc.alloc_size)
                .field("is_coherent", &self.alloc.is_coherent)
                .finish_non_exhaustive()
        }
    }

    impl CachedUmaBuffer for VulkanCachedUmaBuffer {
        fn buffer(&self) -> &wgpu::Buffer {
            &self.buffer
        }

        fn as_bytes(&self) -> &[u8] {
            let len = usize::try_from(self.size).expect("cached UMA buffer size fits usize");
            // SAFETY: `mapped_ptr` points to a persistently mapped region of
            // `alloc_size >= size` bytes for the lifetime of `self.alloc`, and
            // `&self` prevents concurrent mutable borrows via `as_mut_bytes`.
            unsafe { std::slice::from_raw_parts(self.alloc.mapped_ptr.as_ptr(), len) }
        }

        fn as_mut_bytes(&mut self) -> &mut [u8] {
            let len = usize::try_from(self.size).expect("cached UMA buffer size fits usize");
            // SAFETY: `mapped_ptr` points to a persistently mapped region of
            // `alloc_size >= size` bytes for the lifetime of `self.alloc`, and
            // `&mut self` guarantees exclusive CPU access while borrowed.
            unsafe { std::slice::from_raw_parts_mut(self.alloc.mapped_ptr.as_ptr(), len) }
        }

        fn flush_ranges(&self, ranges: &[(u64, u64)]) -> Result<(), GpuError> {
            if self.alloc.is_coherent || ranges.is_empty() {
                return Ok(());
            }
            let atom = self.alloc.non_coherent_atom_size;
            let alloc_size = self.alloc.alloc_size;
            let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
            for &(offset, len) in ranges {
                if len == 0 {
                    continue;
                }
                let end = offset.saturating_add(len).min(alloc_size);
                if offset >= end {
                    continue;
                }
                let aligned_start = (offset / atom) * atom;
                let aligned_end = align_up_u64(end, atom).min(alloc_size);
                if aligned_start < aligned_end {
                    intervals.push((aligned_start, aligned_end));
                }
            }
            if intervals.is_empty() {
                return Ok(());
            }
            intervals.sort_unstable_by_key(|&(start, _)| start);
            let mut merged_len = 0usize;
            for i in 0..intervals.len() {
                let (start, end) = intervals[i];
                if merged_len > 0 && start <= intervals[merged_len - 1].1 {
                    intervals[merged_len - 1].1 = intervals[merged_len - 1].1.max(end);
                } else {
                    intervals[merged_len] = (start, end);
                    merged_len += 1;
                }
            }
            let vk_ranges: Vec<vk::MappedMemoryRange<'_>> = intervals[..merged_len]
                .iter()
                .map(|&(start, end)| {
                    vk::MappedMemoryRange::default()
                        .memory(self.alloc.vk_memory)
                        .offset(start)
                        .size(end - start)
                })
                .collect();
            // SAFETY: Each range's offset and size are aligned to
            // `non_coherent_atom_size` within `alloc_size` of `vk_memory`, which
            // remains persistently mapped for the lifetime of `self.alloc`.
            unsafe { self.alloc.raw_device.flush_mapped_memory_ranges(&vk_ranges) }.map_err(
                |error| GpuError::Device(format!("vkFlushMappedMemoryRanges failed: {error}")),
            )
        }
    }

    pub(super) struct VulkanCachedUmaAllocator {
        raw_device: ash::Device,
        wgpu_device: wgpu::Device,
        mem_props: vk::PhysicalDeviceMemoryProperties,
        non_coherent_atom_size: u64,
        info: super::VulkanCachedUmaInfo,
        require_device_local: bool,
        force_non_coherent: bool,
    }

    #[cfg(test)]
    impl VulkanCachedUmaAllocator {
        pub(super) fn new_for_test(context: &GpuContext, force_non_coherent: bool) -> Option<Self> {
            if context.adapter_info().backend != wgpu::Backend::Vulkan {
                return None;
            }
            // SAFETY: only reads device, physical device, and instance properties.
            let hal = unsafe { context.device().as_hal::<Vulkan>() }?;
            let raw_device = hal.raw_device().clone();
            let physical = hal.raw_physical_device();
            let instance = hal.shared_instance().raw_instance();
            // SAFETY: `physical` belongs to `instance`.
            let phys_props = unsafe { instance.get_physical_device_properties(physical) };
            // SAFETY: `physical` belongs to `instance`.
            let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };
            drop(hal);

            let non_coherent_atom_size = phys_props.limits.non_coherent_atom_size.max(1);
            let (memory_type_index, property_flags, heap_size, selected_coherent) =
                select_cached_uma_memory_type(&mem_props, u32::MAX, false)?;
            Some(Self {
                raw_device,
                wgpu_device: context.device().clone(),
                mem_props,
                non_coherent_atom_size,
                info: super::VulkanCachedUmaInfo {
                    memory_type_index,
                    property_flags: property_flags.as_raw(),
                    heap_size,
                    is_coherent: selected_coherent && !force_non_coherent,
                    non_coherent_atom_size,
                },
                require_device_local: false,
                force_non_coherent,
            })
        }
    }

    impl std::fmt::Debug for VulkanCachedUmaAllocator {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("VulkanCachedUmaAllocator")
                .field("info", &self.info)
                .finish_non_exhaustive()
        }
    }

    fn vk_buffer_usage(usage: wgpu::BufferUsages) -> vk::BufferUsageFlags {
        let mut flags = vk::BufferUsageFlags::empty();
        if usage.contains(wgpu::BufferUsages::STORAGE) {
            flags |= vk::BufferUsageFlags::STORAGE_BUFFER;
        }
        if usage.contains(wgpu::BufferUsages::COPY_DST) {
            flags |= vk::BufferUsageFlags::TRANSFER_DST;
        }
        if usage.contains(wgpu::BufferUsages::COPY_SRC) {
            flags |= vk::BufferUsageFlags::TRANSFER_SRC;
        }
        if usage.contains(wgpu::BufferUsages::UNIFORM) {
            flags |= vk::BufferUsageFlags::UNIFORM_BUFFER;
        }
        if usage.contains(wgpu::BufferUsages::INDEX) {
            flags |= vk::BufferUsageFlags::INDEX_BUFFER;
        }
        if usage.contains(wgpu::BufferUsages::VERTEX) {
            flags |= vk::BufferUsageFlags::VERTEX_BUFFER;
        }
        if usage.contains(wgpu::BufferUsages::INDIRECT) {
            flags |= vk::BufferUsageFlags::INDIRECT_BUFFER;
        }
        flags
    }

    impl CachedUmaAllocator for VulkanCachedUmaAllocator {
        fn allocate(
            &self,
            label: &str,
            size: u64,
            usage: wgpu::BufferUsages,
        ) -> Result<Box<dyn CachedUmaBuffer>, GpuError> {
            if size == 0 {
                return Err(GpuError::Device(
                    "cannot allocate zero-sized cached UMA buffer".to_owned(),
                ));
            }
            if usage.contains(wgpu::BufferUsages::MAP_WRITE)
                || usage.contains(wgpu::BufferUsages::MAP_READ)
            {
                return Err(GpuError::Device(
                    "cached UMA buffer must not request MAP_WRITE or MAP_READ".to_owned(),
                ));
            }
            let vk_usage = vk_buffer_usage(usage);
            let create_info = vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk_usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            // SAFETY: `self.raw_device` is a live Vulkan device and `create_info` has non-zero size.
            let vk_buffer = unsafe { self.raw_device.create_buffer(&create_info, None) }
                .map_err(|error| GpuError::Device(format!("vkCreateBuffer failed: {error}")))?;
            let mut buffer_guard = BufferGuard {
                device: &self.raw_device,
                buffer: Some(vk_buffer),
            };
            // SAFETY: `vk_buffer` is a valid buffer created on `self.raw_device`.
            let requirements = unsafe { self.raw_device.get_buffer_memory_requirements(vk_buffer) };
            let (mem_type_index, _, _, selected_coherent) = select_cached_uma_memory_type(
                &self.mem_props,
                requirements.memory_type_bits,
                self.require_device_local,
            )
            .ok_or_else(|| {
                GpuError::Device("buffer requirements exclude cached UMA memory types".to_owned())
            })?;
            let is_coherent = selected_coherent && !self.force_non_coherent;
            let alloc_size = if is_coherent {
                requirements.size
            } else {
                align_up_u64(requirements.size, self.non_coherent_atom_size)
            };
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(alloc_size)
                .memory_type_index(mem_type_index);
            // SAFETY: `alloc_info` uses a valid memory type and non-zero size for `self.raw_device`.
            let vk_memory = unsafe { self.raw_device.allocate_memory(&alloc_info, None) }
                .map_err(|error| GpuError::Device(format!("vkAllocateMemory failed: {error}")))?;
            let mut memory_guard = MemoryGuard {
                device: &self.raw_device,
                memory: Some(vk_memory),
            };
            // SAFETY: `vk_buffer` and `vk_memory` were created on `self.raw_device`
            // with compatible memory type and `alloc_size >= requirements.size`.
            unsafe { self.raw_device.bind_buffer_memory(vk_buffer, vk_memory, 0) }
                .map_err(|error| GpuError::Device(format!("vkBindBufferMemory failed: {error}")))?;
            // SAFETY: `vk_memory` is host-visible and not currently mapped; mapping
            // `[0..alloc_size)` stays valid until `VkCachedAllocation::drop`.
            let ptr = unsafe {
                self.raw_device
                    .map_memory(vk_memory, 0, alloc_size, vk::MemoryMapFlags::empty())
            }
            .map_err(|error| GpuError::Device(format!("vkMapMemory failed: {error}")))?;
            let mapped_ptr = NonNull::new(ptr.cast::<u8>()).ok_or_else(|| {
                // SAFETY: `vk_memory` was just mapped above.
                unsafe { self.raw_device.unmap_memory(vk_memory) };
                GpuError::Device("vkMapMemory returned NULL".to_owned())
            })?;

            // Zero-initialize the logical buffer range so `wgpu`'s `BufferInitTracker::new(0)`
            // contract holds before any shader reads.
            let size_usize = usize::try_from(size)
                .map_err(|_| GpuError::Device("cached UMA buffer size exceeds usize".to_owned()))?;
            // SAFETY: `mapped_ptr` is mapped for `alloc_size >= size` bytes and not yet shared.
            unsafe { std::ptr::write_bytes(mapped_ptr.as_ptr(), 0, size_usize) };
            if !is_coherent {
                let flush_end = align_up_u64(size, self.non_coherent_atom_size).min(alloc_size);
                let range = vk::MappedMemoryRange::default()
                    .memory(vk_memory)
                    .offset(0)
                    .size(flush_end);
                // SAFETY: `[0..flush_end)` is aligned to `non_coherent_atom_size` within `alloc_size`.
                unsafe { self.raw_device.flush_mapped_memory_ranges(&[range]) }.map_err(
                    |error| GpuError::Device(format!("vkFlushMappedMemoryRanges failed: {error}")),
                )?;
            }

            let alloc = Arc::new(VkCachedAllocation {
                raw_device: self.raw_device.clone(),
                vk_buffer: buffer_guard.buffer.take().expect("buffer guard"),
                vk_memory: memory_guard.memory.take().expect("memory guard"),
                mapped_ptr,
                alloc_size,
                is_coherent,
                non_coherent_atom_size: self.non_coherent_atom_size,
            });
            let keep_alive = Arc::clone(&alloc);
            // SAFETY: `vk_buffer` is owned by `alloc`, which outlives `wgpu_hal`'s
            // buffer via `keep_alive` in the drop callback.
            let hal_buffer = unsafe {
                wgpu::hal::vulkan::Buffer::from_raw_externally_owned(
                    alloc.vk_buffer,
                    Box::new(move || drop(keep_alive)),
                )
            };
            // SAFETY: `hal_buffer` was created on `self.wgpu_device`'s raw device
            // matching `size`, `usage` (without `MAP_WRITE`), and initialized above.
            let buffer = unsafe {
                self.wgpu_device.create_buffer_from_hal::<Vulkan>(
                    hal_buffer,
                    &wgpu::BufferDescriptor {
                        label: Some(label),
                        size,
                        usage,
                        mapped_at_creation: false,
                    },
                )
            };
            Ok(Box::new(VulkanCachedUmaBuffer {
                alloc,
                buffer,
                size,
            }))
        }
    }
}

/// Selected Vulkan `HOST_CACHED` UMA memory type metadata for diagnostics and
/// benchmark reporting.
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct VulkanCachedUmaInfo {
    /// Vulkan memory type index chosen for cached UMA upload buffers.
    pub memory_type_index: u32,
    /// Raw `VkMemoryPropertyFlags` bitmask for the chosen memory type.
    pub property_flags: u32,
    /// Size in bytes of the backing Vulkan memory heap.
    pub heap_size: u64,
    /// Whether the chosen memory type includes `HOST_COHERENT`.
    pub is_coherent: bool,
    /// Device `limits.nonCoherentAtomSize` in bytes (clamped to >= 1).
    pub non_coherent_atom_size: u64,
}

/// Probes `context` for a qualifying Vulkan `HOST_CACHED` UMA memory type.
#[doc(hidden)]
pub fn probe_vulkan_cached_uma(context: &GpuContext) -> Option<VulkanCachedUmaInfo> {
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        all(windows, target_pointer_width = "64")
    ))]
    {
        vulkan::probe_info(context)
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        all(windows, target_pointer_width = "64")
    )))]
    {
        let _ = context;
        None
    }
}

/// Attaches the Vulkan `HOST_CACHED` UMA upload allocator to `context` when
/// running on a qualifying integrated GPU.
#[doc(hidden)]
pub fn attach_vulkan_cached_uma(context: GpuContext) -> GpuContext {
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        all(windows, target_pointer_width = "64")
    ))]
    {
        vulkan::attach_cached_uma(context)
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        all(windows, target_pointer_width = "64")
    )))]
    {
        context
    }
}

/// Attaches a `wgpu::PipelineCache` to `context` seeded with `data` when the
/// device enables `wgpu::Features::PIPELINE_CACHE`.
#[doc(hidden)]
pub fn attach_vulkan_pipeline_cache(context: GpuContext, data: Option<&[u8]>) -> GpuContext {
    if !context
        .device()
        .features()
        .contains(wgpu::Features::PIPELINE_CACHE)
    {
        return context;
    }
    // SAFETY: `PIPELINE_CACHE` is enabled on `context.device()` (checked above)
    // and `fallback: true` allows wgpu/driver to ignore stale or corrupt data.
    let cache = unsafe {
        context
            .device()
            .create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some("emberwave pipeline cache"),
                data,
                fallback: true,
            })
    };
    context.with_pipeline_cache(cache)
}

/// Reads an optional pipeline cache file at `path` and attaches a
/// `wgpu::PipelineCache` to `context` when supported.
#[doc(hidden)]
pub fn attach_vulkan_pipeline_cache_file(
    context: GpuContext,
    path: &std::path::Path,
) -> GpuContext {
    let bytes = std::fs::read(path).ok();
    attach_vulkan_pipeline_cache(context, bytes.as_deref())
}

/// Saves `context`'s `wgpu::PipelineCache` bytes atomically to `path`.
/// Returns `Ok(true)` if non-empty bytes were written, or `Ok(false)` when no
/// pipeline cache is attached or its serialized data is empty.
#[doc(hidden)]
pub fn save_vulkan_pipeline_cache_file(
    context: &GpuContext,
    path: &std::path::Path,
) -> std::io::Result<bool> {
    let Some(bytes) = context
        .pipeline_cache()
        .and_then(wgpu::PipelineCache::get_data)
        .filter(|bytes| !bytes.is_empty())
    else {
        return Ok(false);
    };
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(format!(".tmp.{}", std::process::id()));
    let tmp_path = std::path::PathBuf::from(tmp_os);
    if let Err(error) = std::fs::write(&tmp_path, &bytes) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(error);
    }
    if let Err(error) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(error);
    }
    Ok(true)
}

/// The Direct3D 12 side of the `_d3d12` calls: a context on the adapter of
/// the caller's device, and wgpu's objects made from the caller's shared
/// handles (decision D63).
#[cfg(windows)]
mod d3d12 {
    use std::ffi::c_void;
    use std::sync::Arc;

    use emberwave_core::gpu::{
        GpuContext, GpuOptions, PLANE_FORMAT, PLANE_FORMAT_R16, QueueTurns, SubmissionHooks,
    };
    use wgpu::hal::api::Dx12;
    use windows::Win32::Foundation::{
        CloseHandle, CompareObjectHandles, DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE, LUID,
    };
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
        ID3D12Fence, ID3D12Resource,
    };
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16_UNORM,
    };

    use super::{
        EmberwaveD3D12Fence, EmberwaveStatus, EmberwaveTexture, Failure, Holds, Wrapping,
        creation_failure,
    };

    /// A duplicated NT handle to a shared Direct3D 12 resource, retained so
    /// `CompareObjectHandles` recognises wrappers of the same kernel object
    /// even after the caller closes its input handles.
    pub(super) struct SharedHandle(HANDLE);

    // SAFETY: kernel handles in this process are not thread-affine.
    unsafe impl Send for SharedHandle {}
    // SAFETY: read-only handle comparisons and drop-time closing are safe across threads.
    unsafe impl Sync for SharedHandle {}

    impl Drop for SharedHandle {
        fn drop(&mut self) {
            // SAFETY: `self.0` was obtained from `DuplicateHandle` in this process.
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }

    fn raw_resource_ptr(texture: &wgpu::Texture) -> Option<*mut c_void> {
        // SAFETY: only reads the HAL texture resource while the guard is held.
        let hal = unsafe { texture.as_hal::<Dx12>() }?;
        // SAFETY: `hal` is a live HAL texture whose raw resource stays valid for the guard's lifetime.
        let raw = unsafe { hal.raw_resource() };
        Some(windows::core::Interface::as_raw(raw))
    }

    /// Whether `a` and `b` refer to the same underlying Direct3D 12 resource.
    pub(super) fn same_resource(a: &EmberwaveTexture, b: &EmberwaveTexture) -> bool {
        if let (Some(ah), Some(bh)) = (&a.d3d12_handle, &b.d3d12_handle) {
            // SAFETY: both handles are live duplicated handles owned by `SharedHandle`.
            if unsafe { CompareObjectHandles(ah.0, bh.0) }.as_bool() {
                return true;
            }
        }
        if let (Some(a_raw), Some(b_raw)) =
            (raw_resource_ptr(&a.texture), raw_resource_ptr(&b.texture))
        {
            return a_raw == b_raw;
        }
        false
    }

    fn no_gpu(message: impl Into<String>) -> Failure {
        Failure(EmberwaveStatus::NoGpu, message.into())
    }

    /// A context on the Direct3D 12 adapter whose LUID is `low` and `high`.
    /// Its decoders and encoders take turns at the queue (decision D60): the
    /// fences of a call wait in wgpu's queue until a submission takes them,
    /// and another call's submission must not take them first.
    pub(super) fn context(low: u32, high: i32) -> Result<GpuContext, Failure> {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::DX12;
        let instance = wgpu::Instance::new(descriptor);
        let wanted = LUID {
            LowPart: low,
            HighPart: high,
        };
        let adapter = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::DX12))
            .into_iter()
            .find(|adapter| {
                // SAFETY: only reads the adapter's description.
                unsafe { adapter.as_hal::<Dx12>() }.is_some_and(|hal| {
                    // SAFETY: a live DXGI adapter.
                    unsafe { hal.as_raw().GetDesc1() }.is_ok_and(|desc| {
                        (desc.AdapterLuid.LowPart, desc.AdapterLuid.HighPart)
                            == (wanted.LowPart, wanted.HighPart)
                    })
                })
            })
            .ok_or_else(|| {
                no_gpu(format!(
                    "no Direct3D 12 adapter has the LUID {high:#x}:{low:#010x}"
                ))
            })?;
        let created = pollster::block_on(GpuContext::from_adapter(adapter, &GpuOptions::default()))
            .map_err(creation_failure)?;
        Ok(created.with_queue_turns(Arc::new(QueueTurns::new())))
    }

    /// The device of wgpu's `device` that the caller's handles open on.
    fn raw_device(
        device: &wgpu::Device,
        owner: &str,
    ) -> Result<windows::Win32::Graphics::Direct3D12::ID3D12Device, Failure> {
        // SAFETY: only takes a reference to the device, which outlives it.
        unsafe { device.as_hal::<Dx12>() }
            .map(|hal| hal.raw_device().clone())
            .ok_or_else(|| {
                Failure::argument(format!(
                    "the {owner} does not run on Direct3D 12 (emberwave_context_create_d3d12)"
                ))
            })
    }

    /// Opens the caller's shared fence on the device of `context`.
    ///
    /// # Safety
    ///
    /// `handle` is a handle of the calling process.
    pub(super) unsafe fn open_fence(
        context: &GpuContext,
        handle: *mut c_void,
    ) -> Result<EmberwaveD3D12Fence, Failure> {
        let device = raw_device(context.device(), "context")?;
        let mut fence: Option<ID3D12Fence> = None;
        // SAFETY: a handle of the process, as the caller promises. The fence
        // takes a reference of its own and leaves the handle open.
        unsafe { device.OpenSharedHandle(HANDLE(handle), &mut fence) }.map_err(|error| {
            Failure::argument(format!(
                "the handle opens no fence on the context's device: {error}"
            ))
        })?;
        let fence = fence.ok_or_else(|| Failure::argument("the handle opens no fence"))?;
        Ok(EmberwaveD3D12Fence {
            fence,
            context_id: context.id(),
        })
    }

    /// See `emberwave_texture_from_d3d12`.
    ///
    /// # Safety
    ///
    /// `handle` is `NULL` or a handle of the calling process.
    pub(super) unsafe fn import(
        wrapping: &Wrapping<'_>,
        handle: *mut c_void,
    ) -> Result<EmberwaveTexture, Failure> {
        let owner = if wrapping.read {
            "encoder's context"
        } else {
            "decoder's context"
        };
        let device = raw_device(wrapping.device, owner)?;
        if handle.is_null() {
            return Err(Failure::argument("handle is NULL"));
        }
        let mut resource: Option<ID3D12Resource> = None;
        // SAFETY: a handle of the process, as the caller promises. The
        // resource takes a reference of its own and leaves the handle open.
        unsafe { device.OpenSharedHandle(HANDLE(handle), &mut resource) }.map_err(|error| {
            Failure::argument(format!(
                "the handle opens no texture on the {owner}'s device: {error}"
            ))
        })?;
        let resource = resource.ok_or_else(|| Failure::argument("the handle opens no texture"))?;
        // SAFETY: a live resource.
        let description = unsafe { resource.GetDesc() };

        let (width, height) = wrapping.size();
        let found = description.Format;
        let format = match wrapping.holds {
            Holds::Plane(_) if found == DXGI_FORMAT_R8_UNORM => PLANE_FORMAT,
            Holds::Plane(_) if !wrapping.read && found == DXGI_FORMAT_R16_UNORM => {
                if !wrapping.r16_planes {
                    return Err(Failure(
                        EmberwaveStatus::Unsupported,
                        "16-bit normalised plane textures require the TEXTURE_FORMAT_16BIT_NORM \
                         GPU feature, which this device does not support"
                            .into(),
                    ));
                }
                PLANE_FORMAT_R16
            }
            Holds::Chroma if found == DXGI_FORMAT_R8G8_UNORM => wgpu::TextureFormat::Rg8Unorm,
            Holds::Picture if found == DXGI_FORMAT_B8G8R8A8_UNORM => {
                wgpu::TextureFormat::Bgra8Unorm
            }
            Holds::Picture if found == DXGI_FORMAT_R8G8B8A8_UNORM => {
                wgpu::TextureFormat::Rgba8Unorm
            }
            Holds::Plane(_) => {
                return Err(Failure::argument(if wrapping.read {
                    format!(
                        "the texture's format is {}, not DXGI_FORMAT_R8_UNORM",
                        found.0
                    )
                } else {
                    format!(
                        "the texture's format is {}, not DXGI_FORMAT_R8_UNORM or \
                         DXGI_FORMAT_R16_UNORM",
                        found.0
                    )
                }));
            }
            Holds::Chroma => {
                return Err(Failure::argument(format!(
                    "the texture's format is {}, not DXGI_FORMAT_R8G8_UNORM",
                    found.0
                )));
            }
            Holds::Picture => {
                return Err(Failure::argument(format!(
                    "the texture's format is {}, not DXGI_FORMAT_B8G8R8A8_UNORM or \
                     DXGI_FORMAT_R8G8B8A8_UNORM",
                    found.0
                )));
            }
        };
        let flags = description.Flags;
        let has = |flag: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS| {
            flags.0 & flag.0 != 0
        };
        let whose = wrapping.holds.whose();
        let problem = if description.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
            Some("is not 2D".to_owned())
        } else if (
            description.MipLevels,
            description.DepthOrArraySize,
            description.SampleDesc.Count,
        ) != (1, 1, 1)
        {
            Some("has more than one level, layer or sample".to_owned())
        } else if (description.Width, description.Height) != (u64::from(width), height) {
            Some(format!(
                "is {}x{} rather than the {whose} {width}x{height}",
                description.Width, description.Height
            ))
        } else if has(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) {
            Some("cannot be sampled: it has D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE".to_owned())
        } else {
            None
        };
        if let Some(problem) = problem {
            return Err(Failure::argument(format!("the texture {problem}")));
        }

        // Direct3D 12 copies into and out of any texture, and samples one
        // that does not deny it.
        let mut usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST;
        if has(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) {
            usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
        }
        if format == PLANE_FORMAT_R16 && has(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
            usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }
        // An encode only samples the texture (decision D62).
        if !wrapping.read {
            if matches!(wrapping.holds, Holds::Plane(_)) && format == PLANE_FORMAT_R16 {
                if !usage.contains(wgpu::TextureUsages::STORAGE_BINDING) {
                    return Err(Failure::argument(
                        "a 16-bit normalised plane texture needs \
                         D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS (D3D11_BIND_UNORDERED_ACCESS), \
                         which the decoder stores into",
                    ));
                }
            } else {
                let fillable = match wrapping.holds {
                    Holds::Picture => {
                        (width * 4).is_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
                            || usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
                    }
                    Holds::Plane(_) | Holds::Chroma => true,
                };
                if !fillable {
                    return Err(Failure::argument(
                        "a draw fills the picture's texture where its width is not a multiple of \
                         64 pixels, and needs D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET \
                         (D3D11_BIND_RENDER_TARGET)",
                    ));
                }
            }
        }

        let current_process = HANDLE(-1isize as *mut c_void);
        let mut dup = HANDLE::default();
        // SAFETY: `handle` opened a live resource in this process above, and `dup`
        // receives a duplicated handle owned by `SharedHandle`.
        unsafe {
            DuplicateHandle(
                current_process,
                HANDLE(handle),
                current_process,
                &mut dup,
                0,
                false,
                DUPLICATE_SAME_ACCESS,
            )
        }
        .map_err(|error| {
            Failure::argument(format!(
                "failed to duplicate the shared texture handle: {error}"
            ))
        })?;
        let shared_handle = SharedHandle(dup);

        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        // SAFETY: a 2D texture of one level, layer and sample, in the format
        // and of the size given, as checked above.
        let hal_texture = unsafe {
            wgpu::hal::dx12::Device::texture_from_raw(
                resource,
                format,
                wgpu::TextureDimension::D2,
                size,
                1,
                1,
            )
        };
        // SAFETY: as above, and the usage is what the resource allows. A
        // texture shared between devices is in D3D12_RESOURCE_STATE_COMMON
        // when it changes hands, the state wgpu's UNINITIALIZED stands for on
        // Direct3D 12; wgpu takes a texture of the caller's as initialised
        // and never clears it.
        let texture = unsafe {
            wrapping.device.create_texture_from_hal::<Dx12>(
                hal_texture,
                &wgpu::TextureDescriptor {
                    label: Some("caller's shared texture"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                },
                wgpu::TextureUses::UNINITIALIZED,
            )
        };
        let mut wrapped = EmberwaveTexture::wrap(wrapping, texture, true);
        wrapped.d3d12 = true;
        wrapped.d3d12_handle = Some(shared_handle);
        Ok(wrapped)
    }

    /// The fences of an `EmberwaveD3D12Sync`, added to a call's submission
    /// and taken back if it was not made, and the transitions of the
    /// caller's textures to D3D12_RESOURCE_STATE_COMMON at the end of the
    /// call's commands.
    pub(super) struct Fences {
        wait: Option<(ID3D12Fence, u64)>,
        signal: Option<(ID3D12Fence, u64)>,
        shared: Vec<wgpu::Texture>,
    }

    impl Fences {
        pub(super) fn new(
            wait: Option<(&EmberwaveD3D12Fence, u64)>,
            signal: Option<(&EmberwaveD3D12Fence, u64)>,
            shared: Vec<wgpu::Texture>,
        ) -> Self {
            let take = |(fence, value): (&EmberwaveD3D12Fence, u64)| (fence.fence.clone(), value);
            Self {
                wait: wait.map(take),
                signal: signal.map(take),
                shared,
            }
        }
    }

    impl SubmissionHooks for Fences {
        fn record(&mut self, encoder: &mut wgpu::CommandEncoder) {
            // COMMON is the state of PRESENT on Direct3D 12.
            encoder.transition_resources(
                std::iter::empty(),
                self.shared.iter().map(|texture| wgpu::TextureTransition {
                    texture,
                    selector: None,
                    state: wgpu::TextureUses::PRESENT,
                }),
            );
        }

        fn before_submit(&mut self, queue: &wgpu::Queue) {
            // SAFETY: only adds to the next submission, the call's, during
            // its turn.
            if let Some(hal) = unsafe { queue.as_hal::<Dx12>() } {
                if let Some((fence, value)) = &self.wait {
                    hal.add_wait_fence(fence.clone(), *value);
                }
                if let Some((fence, value)) = &self.signal {
                    hal.add_signal_fence(fence.clone(), *value);
                }
            }
        }

        fn after_submit(&mut self, queue: &wgpu::Queue, _submitted: bool) {
            // As for the Vulkan semaphores: a submission that took them
            // leaves nothing to take back, and one that did not must not
            // hand them to another.
            // SAFETY: only takes back what before_submit added.
            if let Some(hal) = unsafe { queue.as_hal::<Dx12>() } {
                if let Some((fence, _)) = &self.wait {
                    hal.remove_wait_fence(fence);
                }
                if let Some((fence, _)) = &self.signal {
                    hal.remove_signal_fence(fence);
                }
            }
        }
    }
}

/// Destroys a context. Decoders and encoders created on it keep working, and
/// keep the GPU device until they are destroyed as well.
///
/// It may wait for the GPU, when it lets go of the last hold on the
/// context's queue. On a context of `emberwave_context_create_metal`, do not
/// call it inside a completion handler of a command buffer of that queue:
/// the wait never ends there.
///
/// # Safety
///
/// `context` is `NULL`, or a context from `emberwave_context_create`,
/// `emberwave_context_create_metal`, `emberwave_context_create_vulkan` or
/// `emberwave_context_create_d3d12` that has not been destroyed and that no
/// other thread is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_context_destroy(context: *mut EmberwaveContext) {
    if !context.is_null() {
        // SAFETY: it came from Box::into_raw, as the caller promises.
        let boxed = unsafe { Box::from_raw(context) };
        let turns = boxed.context.queue_turns().cloned();
        let_go(boxed, turns);
    }
}

/// The name and backend of the context's GPU, such as
/// `"Apple M3 Max (Metal)"`. The string belongs to the context. It is empty
/// for `NULL`.
///
/// # Safety
///
/// `context` is `NULL` or a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_context_adapter(
    context: *const EmberwaveContext,
) -> *const c_char {
    // SAFETY: as the caller promises.
    match unsafe { context.as_ref() } {
        Some(context) => context.adapter.as_ptr(),
        None => c"".as_ptr(),
    }
}

/// Describes the GPU `context` runs on, and which call made the context.
///
/// # Safety
///
/// `context` is `NULL` or a live context, and `info` points to an
/// `EmberwaveContextInfo` to fill in, with its `struct_size` set.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_context_info(
    context: *const EmberwaveContext,
    info: *mut EmberwaveContextInfo,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        let Some(context) = (unsafe { context.as_ref() }) else {
            return Err(Failure::argument("context is NULL"));
        };
        let adapter = context.context.adapter_info();
        let described = EmberwaveContextInfo {
            backend: match adapter.backend {
                wgpu::Backend::Vulkan => EMBERWAVE_BACKEND_VULKAN,
                wgpu::Backend::Metal => EMBERWAVE_BACKEND_METAL,
                wgpu::Backend::Dx12 => EMBERWAVE_BACKEND_DX12,
                other => {
                    return Err(Failure(
                        EmberwaveStatus::Internal,
                        format!("a context on {other:?}, which emberwave does not use"),
                    ));
                }
            },
            device_type: match adapter.device_type {
                wgpu::DeviceType::IntegratedGpu => EMBERWAVE_DEVICE_INTEGRATED,
                wgpu::DeviceType::DiscreteGpu => EMBERWAVE_DEVICE_DISCRETE,
                wgpu::DeviceType::VirtualGpu => EMBERWAVE_DEVICE_VIRTUAL,
                wgpu::DeviceType::Cpu => EMBERWAVE_DEVICE_CPU,
                wgpu::DeviceType::Other => EMBERWAVE_DEVICE_OTHER,
            },
            vendor_id: adapter.vendor,
            device_id: adapter.device,
            kind: if context.shared_queue {
                EMBERWAVE_CONTEXT_KIND_METAL
            } else if context.vulkan {
                EMBERWAVE_CONTEXT_KIND_VULKAN
            } else if context.d3d12 {
                EMBERWAVE_CONTEXT_KIND_D3D12
            } else {
                EMBERWAVE_CONTEXT_KIND_OWN
            },
            features: (if context.context.supports_plane_format(PLANE_FORMAT_R16) {
                EMBERWAVE_CONTEXT_FEATURE_PLANE_R16
            } else {
                0
            }) | (if context.context.stores_planes() {
                EMBERWAVE_CONTEXT_FEATURE_PLANE_STORES
            } else {
                0
            }),
            ..Default::default()
        };
        // SAFETY: as the caller promises.
        unsafe { write_struct(info, "info", described) }
    })
}

/// Loads a Vulkan/driver pipeline cache from `path` onto `context` before
/// decoders or encoders are created. Missing files and devices without
/// `PIPELINE_CACHE` support succeed with `EMBERWAVE_STATUS_OK`.
///
/// # Safety
///
/// `context` is `NULL` or a live context that no other thread is currently
/// using, and `path` is `NULL` or points to a NUL-terminated UTF-8 file path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_context_load_pipeline_cache_file(
    context: *mut EmberwaveContext,
    path: *const c_char,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        let Some(context) = (unsafe { context.as_mut() }) else {
            return Err(Failure::argument("context is NULL"));
        };
        if path.is_null() {
            return Err(Failure::argument("path is NULL"));
        }
        // SAFETY: `path` is non-NULL and NUL-terminated as the caller promises.
        let path = unsafe { std::ffi::CStr::from_ptr(path) }
            .to_str()
            .map_err(|_| Failure::argument("path is not valid UTF-8"))?;
        if path.is_empty() {
            return Err(Failure::argument("path is empty"));
        }
        context.context =
            attach_vulkan_pipeline_cache_file(context.context.clone(), std::path::Path::new(path));
        Ok(())
    })
}

/// Atomically saves `context`'s pipeline cache to `path` after pipelines have
/// been compiled. Does nothing and returns `EMBERWAVE_STATUS_OK` when no
/// pipeline cache is attached or its serialized data is empty.
///
/// # Safety
///
/// `context` is `NULL` or a live context, and `path` is `NULL` or points to a
/// NUL-terminated UTF-8 file path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_context_save_pipeline_cache_file(
    context: *const EmberwaveContext,
    path: *const c_char,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        let Some(context) = (unsafe { context.as_ref() }) else {
            return Err(Failure::argument("context is NULL"));
        };
        if path.is_null() {
            return Err(Failure::argument("path is NULL"));
        }
        // SAFETY: `path` is non-NULL and NUL-terminated as the caller promises.
        let path = unsafe { std::ffi::CStr::from_ptr(path) }
            .to_str()
            .map_err(|_| Failure::argument("path is not valid UTF-8"))?;
        if path.is_empty() {
            return Err(Failure::argument("path is empty"));
        }
        save_vulkan_pipeline_cache_file(&context.context, std::path::Path::new(path)).map_err(
            |error| {
                Failure(
                    EmberwaveStatus::Internal,
                    format!("failed to save pipeline cache: {error}"),
                )
            },
        )?;
        Ok(())
    })
}

/// Creates a decoder on `context` for pictures of `width` x `height` pixels
/// in the chroma format `chroma`, an `EMBERWAVE_CHROMA_*` value. Width and
/// height are from 1 to 16384, and even for 4:2:0; other sizes give
/// `EMBERWAVE_STATUS_INVALID_ARGUMENT`. All the GPU memory the decoder needs is
/// allocated here.
///
/// # Safety
///
/// `context` is a live context. `decoder` points to where the new decoder is
/// stored; it is set to `NULL` when the call fails.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_create(
    context: *const EmberwaveContext,
    width: u32,
    height: u32,
    chroma: u32,
    decoder: *mut *mut EmberwaveDecoder,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        unsafe { output(decoder, "decoder", std::ptr::null_mut()) }?;
        // SAFETY: as the caller promises.
        let Some(context) = (unsafe { context.as_ref() }) else {
            return Err(Failure::argument("context is NULL"));
        };
        let chroma = chroma_subsampling(chroma)?;
        let created =
            Decoder::new(&context.context, width, height, chroma).map_err(creation_failure)?;
        let boxed = Box::new(EmberwaveDecoder {
            decoder: created,
            shared_queue: context.shared_queue,
            vulkan: context.vulkan,
            d3d12: context.d3d12,
            turns: context.context.queue_turns().cloned(),
            submissions: Arc::clone(&context.submissions),
            last_submission: AtomicU64::new(0),
        });
        // SAFETY: checked by the first output() above.
        unsafe { decoder.write(Box::into_raw(boxed)) };
        Ok(())
    })
}

/// Destroys a decoder and frees its GPU memory.
///
/// It may wait for the GPU, when it lets go of the last hold on the
/// context's queue. On a context of `emberwave_context_create_metal`, do not
/// call it inside a completion handler of a command buffer of that queue:
/// the wait never ends there.
///
/// # Safety
///
/// `decoder` is `NULL`, or a decoder from `emberwave_decoder_create` that
/// has not been destroyed and that no other thread is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_destroy(decoder: *mut EmberwaveDecoder) {
    if !decoder.is_null() {
        // SAFETY: it came from Box::into_raw, as the caller promises.
        let boxed = unsafe { Box::from_raw(decoder) };
        let turns = boxed.turns.clone();
        let_go(boxed, turns);
    }
}

/// The sizes of the planes the decoder writes.
///
/// # Safety
///
/// `decoder` is a live decoder that no other thread is using, and `info`
/// points to an `EmberwaveFrameInfo`
/// to fill in.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_info(
    decoder: *const EmberwaveDecoder,
    info: *mut EmberwaveFrameInfo,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        let layout = unsafe { live(decoder) }?.decoder.layout();
        let (chroma_width, chroma_height) = layout.plane_size(Component::Cb);
        let described = EmberwaveFrameInfo {
            struct_size: std::mem::size_of::<EmberwaveFrameInfo>() as u32,
            width: layout.width(),
            height: layout.height(),
            chroma: chroma_code(layout.chroma()),
            chroma_width,
            chroma_height,
        };
        // SAFETY: as the caller promises.
        unsafe { write_struct(info, "info", described) }
    })
}

/// Gives received data to the decoder: one packet, or several back to back,
/// such as a whole frame of a PWV1 file. Packets may come in any order, and a
/// block that arrived already is ignored. A malformed header or block is
/// rejected without changing anything, but blocks before it in the same data
/// are kept.
///
/// Frames are told apart by the bitstream's sequence number, which has three
/// bits: a packet of a frame one to three frames newer discards what was
/// received of the older one and starts its own; one of a frame four to seven
/// frames newer, or one to four frames older, is ignored; one five to seven
/// frames older passes for a newer frame, and one eight frames off for the
/// same frame. So a transport keeps frame numbers of its own: it drops
/// packets of frames older than the one being received, and before it gives
/// the first packet of a newer frame it decodes the current one if it is
/// ready, then calls `emberwave_decoder_clear`, not after, which would
/// discard that packet too.
///
/// # Safety
///
/// `decoder` is a live decoder that no other thread is using, and `data`
/// points to `size` readable bytes (or is `NULL` with `size` 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_push_packet(
    decoder: *mut EmberwaveDecoder,
    data: *const u8,
    size: usize,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        let decoder = unsafe { live_mut(decoder) }?;
        // SAFETY: as the caller promises.
        let bytes = unsafe { input(data, size) }?;
        Ok(decoder.decoder.push_packet(bytes)?)
    })
}

/// Feeds contiguous record-framed spans for the current frame without an
/// intermediate frame copy.
///
/// The spans are read in order as a single record-framed byte stream (start of
/// frame headers, coded 32x32 blocks, and `0xFFFFFFFF` RTP padding records),
/// and records may straddle span boundaries. Semantics on rejected or stale
/// records match `emberwave_decoder_push_packet`.
///
/// # Safety
///
/// `decoder` is a live decoder that no other thread is using, `spans` points
/// to `count` readable `EmberwaveSpan` entries (or is `NULL` when `count` is 0),
/// and each span's `data` points to `size` readable bytes (or is `NULL` when
/// `size` is 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_push_spans(
    decoder: *mut EmberwaveDecoder,
    spans: *const EmberwaveSpan,
    count: usize,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        let decoder = unsafe { live_mut(decoder) }?;
        if count == 0 {
            return Ok(());
        }
        if spans.is_null() {
            return Err(Failure::argument("spans is NULL"));
        }
        if count
            .checked_mul(std::mem::size_of::<EmberwaveSpan>())
            .is_none_or(|bytes| bytes > isize::MAX as usize)
        {
            return Err(Failure::argument("count is too large"));
        }
        // SAFETY: not NULL, within isize::MAX bytes, and the caller promises `count` entries.
        let raw_spans = unsafe { std::slice::from_raw_parts(spans, count) };
        const STACK_SPANS: usize = 512;
        if count <= STACK_SPANS {
            let mut slices = [&[][..]; STACK_SPANS];
            for (dst, span) in slices[..count].iter_mut().zip(raw_spans) {
                // SAFETY: as the caller promises for each span.
                *dst = unsafe { input(span.data, span.size) }?;
            }
            Ok(decoder.decoder.push_record_spans(&slices[..count])?)
        } else {
            let mut slices = Vec::with_capacity(count);
            for span in raw_spans {
                // SAFETY: as the caller promises for each span.
                slices.push(unsafe { input(span.data, span.size) }?);
            }
            Ok(decoder.decoder.push_record_spans(&slices)?)
        }
    })
}

/// Whether the frame being received can be decoded: all its blocks arrived,
/// or, with `allow_partial_frame`, enough of them for a usable picture: every
/// block of the coarsest level, and more than 90 percent of the blocks its
/// start of frame header announced, or the share
/// `emberwave_decoder_set_partial_share` set. Until that header arrives the count is of
/// all the picture's blocks, so a frame without it is ready only if its
/// encoder left out few blocks. emberwave's encoder sends every block of the
/// coarsest level for partial decodes; upstream's leaves out the empty ones,
/// so that a frame of it that lost any packet may never be ready in part.
/// False once the frame has been decoded, and for `NULL`. Any
/// `allow_partial_frame` but 0 allows a partial frame: an integer, not a
/// `bool`, so that no value a caller passes is an invalid one.
///
/// # Safety
///
/// `decoder` is `NULL` or a live decoder that no other thread is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_is_ready(
    decoder: *const EmberwaveDecoder,
    allow_partial_frame: u32,
) -> bool {
    // SAFETY: as the caller promises.
    match unsafe { decoder.as_ref() } {
        Some(decoder) => catch_unwind(AssertUnwindSafe(|| {
            decoder.decoder.is_ready(allow_partial_frame != 0)
        }))
        .unwrap_or(false),
        None => false,
    }
}

/// Describes what has arrived of the frame being assembled: how many of its
/// blocks, of how many, and whether its start of frame header. For a
/// transport that reports its losses, or sets the share of
/// `emberwave_decoder_set_partial_share` from them.
///
/// # Safety
///
/// `decoder` is `NULL` or a live decoder that no other thread is using, and
/// `reception` points to an `EmberwaveReception` to fill in, with its
/// `struct_size` set.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_reception(
    decoder: *const EmberwaveDecoder,
    reception: *mut EmberwaveReception,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        let decoder = &unsafe { live(decoder) }?.decoder;
        let described = EmberwaveReception {
            received_blocks: decoder.received_blocks(),
            total_blocks: decoder.total_blocks(),
            has_start_of_frame: u32::from(decoder.start_of_frame().is_some()),
            ..Default::default()
        };
        // SAFETY: as the caller promises.
        unsafe { write_struct(reception, "reception", described) }
    })
}

/// Sets the share of a frame's announced blocks that must have arrived, with
/// every block of the coarsest level, for `emberwave_decoder_is_ready` with
/// `allow_partial_frame` to accept a frame that lost packets: 0.9 by
/// default, as upstream's decoder has it. A lower share accepts frames that
/// lost more, with more of their detail blank, where a client would skip
/// them; 1 accepts whole frames only. The share stays until it is set again.
/// A share outside 0 to 1, NaN included, gives
/// `EMBERWAVE_STATUS_INVALID_ARGUMENT` and changes nothing.
///
/// # Safety
///
/// `decoder` is `NULL` or a live decoder that no other thread is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_set_partial_share(
    decoder: *mut EmberwaveDecoder,
    share: f32,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        let decoder = unsafe { live_mut(decoder) }?;
        Ok(decoder.decoder.set_partial_share(share)?)
    })
}

/// Sets whether a frame drawn in part conceals the blocks of detail it
/// lacks, off by default (decision D66): `on` other than 0 sets it, 0 clears
/// it. Where the coarsest level around such a block changed by little since
/// the last decode, the picture is taken to be still there, and the block
/// keeps the last decode's coefficients, so that the frame shows the detail
/// it lost; elsewhere the block's detail is blank, as without concealment.
/// Whole frames decode as before. It stays until it is set again.
///
/// # Safety
///
/// `decoder` is `NULL` or a live decoder that no other thread is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_set_concealment(
    decoder: *mut EmberwaveDecoder,
    on: u32,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        let decoder = unsafe { live_mut(decoder) }?;
        decoder.decoder.set_concealment(on != 0);
        Ok(())
    })
}

/// Discards what was received, and forgets the order of the frames: the next
/// packet starts a frame, whatever its sequence number.
///
/// # Safety
///
/// `decoder` is `NULL` or a live decoder that no other thread is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_clear(decoder: *mut EmberwaveDecoder) {
    // SAFETY: as the caller promises.
    if let Some(decoder) = unsafe { decoder.as_mut() } {
        let _ = catch_unwind(AssertUnwindSafe(|| decoder.decoder.clear()));
    }
}

/// Decodes the frame received so far and writes its Y, Cb and Cr planes, 8
/// bits per sample in the range the stream uses. Blocks that did not arrive
/// decode as zeros, or are concealed (`emberwave_decoder_set_concealment`),
/// so call it when `emberwave_decoder_is_ready` says so.
/// Waits for the GPU. The rows go from the GPU's memory straight to the
/// planes, so a call that fails may have written some of them.
///
/// On a context of `emberwave_context_create_metal`, do not call it inside a
/// completion handler of a command buffer of the context's queue: the wait
/// never ends there.
///
/// # Safety
///
/// `decoder` is a live decoder that no other thread is using. Each plane's
/// `data` points to `size` bytes that may be written, `size` being at least
/// `stride * (height - 1) + width` for the sizes of
/// `emberwave_decoder_info`, and the planes do not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_decode_yuv(
    decoder: *mut EmberwaveDecoder,
    y: EmberwavePlane,
    cb: EmberwavePlane,
    cr: EmberwavePlane,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            let decoder = unsafe { live_mut(decoder) }?;
            let targets = [
                (y, Component::Y, "y"),
                (cb, Component::Cb, "cb"),
                (cr, Component::Cr, "cr"),
            ];
            // Checked before decoding, so that a bad argument does not use up the
            // frame.
            let layout = decoder.decoder.layout();
            for (target, component, name) in &targets {
                let (width, height) = layout.plane_size(*component);
                check_target(target, name, width as usize, height as usize)?;
            }
            decoder
                .decoder
                .decode_assembled_rows(|component, row, samples| {
                    let target = &targets[component.index()].0;
                    // SAFETY: the row is one of the plane's, as wide as the
                    // plane, so it lies within the span check_target accepted
                    // above, which the caller promises may be written.
                    unsafe { copy_row(samples, row as usize, target) };
                })?;
            Ok(())
        },
        // SAFETY: as the caller promises; the body's borrow has ended.
        || unsafe { lost(decoder) },
    )
}

/// Decodes the frame received so far, converts it to RGB on the GPU and writes
/// it, three bytes per pixel with red first. `color` chooses the conversion;
/// with `NULL` it is the one the frame's start of frame header signals
/// (BT.709, video range and centred chroma while that header has not
/// arrived). Upstream's Metal encoder signals BT.709, full range and centred
/// chroma in every frame, whatever the pictures are, so a caller that knows
/// better, such as from the header of a PWV1 file, passes that. Waits for the
/// GPU. The rows go from the GPU's memory straight to `rgb`, so a call that
/// fails may have written some of them.
///
/// On a context of `emberwave_context_create_metal`, do not call it inside a
/// completion handler of a command buffer of the context's queue: the wait
/// never ends there.
///
/// # Safety
///
/// `decoder` is a live decoder that no other thread is using, `color` is
/// `NULL` or points to an `EmberwaveColor`, and `rgb.data` points to
/// `rgb.size` bytes that may be written, `rgb.size` being at least
/// `stride * (height - 1) + 3 * width`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_decode_rgb(
    decoder: *mut EmberwaveDecoder,
    color: *const EmberwaveColor,
    rgb: EmberwavePlane,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            let decoder = unsafe { live_mut(decoder) }?;
            // SAFETY: as the caller promises.
            let params = unsafe { conversion(decoder, color) }?;
            let layout = decoder.decoder.layout();
            let row_bytes = 3 * layout.width() as usize;
            check_target(&rgb, "rgb", row_bytes, layout.height() as usize)?;
            decoder
                .decoder
                .decode_assembled_rgb_rows(&params, |row, pixels| {
                    // SAFETY: the row is one of the picture's, of row_bytes
                    // bytes, so it lies within the span check_target accepted
                    // above, which the caller promises may be written.
                    unsafe { copy_row(pixels, row as usize, &rgb) };
                })?;
            Ok(())
        },
        // SAFETY: as the caller promises; the body's borrow has ended.
        || unsafe { lost(decoder) },
    )
}

/// Creates a texture that `emberwave_decoder_decode_texture` draws the
/// pictures of `decoder` into, on the decoder's GPU device: the pictures'
/// size, in `format`, `EMBERWAVE_TEXTURE_RGBA8` or `EMBERWAVE_TEXTURE_BGRA8`,
/// which the GPU can sample and copy from but the CPU cannot read (Metal's
/// private storage). `emberwave_texture_metal` gives its Metal texture.
/// Decoders of the same picture size on the same context may share textures.
///
/// # Safety
///
/// `decoder` is a live decoder that no other thread is using. `texture`
/// points to where the new texture is stored; it is set to `NULL` when the
/// call fails.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_texture_create(
    decoder: *const EmberwaveDecoder,
    format: u32,
    texture: *mut *mut EmberwaveTexture,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            unsafe { output(texture, "texture", std::ptr::null_mut()) }?;
            // SAFETY: as the caller promises.
            let decoder = unsafe { live(decoder) }?;
            let format = match format {
                EMBERWAVE_TEXTURE_RGBA8 => wgpu::TextureFormat::Rgba8Unorm,
                EMBERWAVE_TEXTURE_BGRA8 => wgpu::TextureFormat::Bgra8Unorm,
                other => {
                    return Err(Failure::argument(format!(
                        "format is {other}, not EMBERWAVE_TEXTURE_RGBA8 or EMBERWAVE_TEXTURE_BGRA8"
                    )));
                }
            };
            let created = decoder.decoder.create_texture(format)?;
            // SAFETY: checked by the first output() above.
            unsafe { texture.write(EmberwaveTexture::boxed(decoder, created, None)) };
            Ok(())
        },
        // SAFETY: as the caller promises.
        || unsafe { lost(decoder) },
    )
}

/// Creates a texture that `emberwave_decoder_decode_plane_textures` puts one
/// plane of the pictures of `decoder` into, on the decoder's GPU device:
/// `plane` is `EMBERWAVE_PLANE_Y`, `EMBERWAVE_PLANE_CB` or
/// `EMBERWAVE_PLANE_CR`, and the texture is for that plane only, of its size
/// as `emberwave_decoder_info` gives it, in one unsigned normalised 8-bit
/// channel (`MTLPixelFormatR8Unorm` in Metal), which the GPU can sample and
/// copy from but the CPU cannot read. On Metal the decodes store the planes
/// into it from their shaders rather than copy them (decision D52), so its
/// usage includes `MTLTextureUsageShaderWrite`. `emberwave_texture_metal`
/// gives its Metal texture. Decoders of the same picture size and chroma
/// format on the same context may share textures.
///
/// # Safety
///
/// `decoder` is a live decoder that no other thread is using. `texture`
/// points to where the new texture is stored; it is set to `NULL` when the
/// call fails.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_texture_create_plane(
    decoder: *const EmberwaveDecoder,
    plane: u32,
    texture: *mut *mut EmberwaveTexture,
) -> EmberwaveStatus {
    // SAFETY: as the caller promises.
    unsafe {
        emberwave_texture_create_plane_with_format(
            decoder,
            plane,
            EMBERWAVE_PLANE_FORMAT_R8,
            texture,
        )
    }
}

/// Creates a texture that `emberwave_decoder_decode_plane_textures` puts one
/// plane of the pictures of `decoder` into, on the decoder's GPU device, in
/// `format`: `EMBERWAVE_PLANE_FORMAT_R8` (as `emberwave_texture_create_plane`
/// makes) or `EMBERWAVE_PLANE_FORMAT_R16` (for 10-bit and higher-precision
/// decoded planes).
///
/// `plane` is `EMBERWAVE_PLANE_Y`, `EMBERWAVE_PLANE_CB` or
/// `EMBERWAVE_PLANE_CR`, and the texture is of its size as
/// `emberwave_decoder_info` gives it, which the GPU can sample and copy from
/// but the CPU cannot read. `EMBERWAVE_PLANE_FORMAT_R16` requires the context
/// to report `EMBERWAVE_CONTEXT_FEATURE_PLANE_R16`, and fails with
/// `EMBERWAVE_STATUS_UNSUPPORTED` otherwise. All three textures passed to a
/// plane-texture decode must share the same format.
///
/// # Safety
///
/// `decoder` is a live decoder that no other thread is using. `texture`
/// points to where the new texture is stored; it is set to `NULL` when the
/// call fails.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_texture_create_plane_with_format(
    decoder: *const EmberwaveDecoder,
    plane: u32,
    format: u32,
    texture: *mut *mut EmberwaveTexture,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            unsafe { output(texture, "texture", std::ptr::null_mut()) }?;
            // SAFETY: as the caller promises.
            let decoder = unsafe { live(decoder) }?;
            let component = plane_component(plane)?;
            let format = plane_format(format)?;
            let created = decoder
                .decoder
                .create_plane_texture_with_format(component, format)?;
            // SAFETY: checked by the first output() above.
            unsafe { texture.write(EmberwaveTexture::boxed(decoder, created, Some(component))) };
            Ok(())
        },
        // SAFETY: as the caller promises.
        || unsafe { lost(decoder) },
    )
}

/// The GPU texture format an `EMBERWAVE_PLANE_FORMAT_*` value names.
fn plane_format(format: u32) -> Result<wgpu::TextureFormat, Failure> {
    match format {
        EMBERWAVE_PLANE_FORMAT_R8 => Ok(PLANE_FORMAT),
        EMBERWAVE_PLANE_FORMAT_R16 => Ok(PLANE_FORMAT_R16),
        other => Err(Failure::argument(format!(
            "format is {other}, not EMBERWAVE_PLANE_FORMAT_R8 or EMBERWAVE_PLANE_FORMAT_R16"
        ))),
    }
}

/// Wraps the caller's own Metal texture, `metal`, an `id<MTLTexture>`, for
/// the decodes of `decoder` to put the picture into, as into one of
/// `emberwave_texture_create`'s: a texture of a `CVPixelBuffer` from a
/// `CVMetalTextureCache`, to hand to an `AVSampleBufferDisplayLayer`, one the
/// caller made, or a drawable (decision D44). Only on iPhones, iPads and
/// Macs; elsewhere `EMBERWAVE_STATUS_UNSUPPORTED` for arguments that are not
/// `NULL`.
///
/// The texture is on the device of the decoder's context
/// (`emberwave_context_metal_device`), 2D, of one level, layer and sample,
/// not a view of another texture nor memoryless, of the picture's size, and
/// `MTLPixelFormatBGRA8Unorm` or `MTLPixelFormatRGBA8Unorm`. A decode copies
/// the picture into it when its width is a multiple of 64 pixels and it is
/// not framebuffer-only, as a texture of a `CVPixelBuffer` is not; otherwise
/// it draws it, which needs `MTLTextureUsageRenderTarget`. A texture that
/// neither can fill gives `EMBERWAVE_STATUS_INVALID_ARGUMENT`, and so does one
/// that is not right; `texture` is then `NULL`. On a context that does not
/// run on Metal, a Vulkan context on a Mac included, no texture is on the
/// context's Metal device.
///
/// emberwave keeps a reference to `metal` until the texture is destroyed.
/// Keep what the texture comes from, such as the `CVMetalTextureRef`, until
/// the GPU has written the picture, and hand it to other readers, such as an
/// `AVSampleBufferDisplayLayer`, only then: after a decode that waits has
/// returned, or once a command buffer that uses the texture, committed to
/// the context's queue after a decode that does not wait, has completed. A texture whose hazards
/// Metal does not track, as a heap's usually is not, takes only the decodes
/// that wait, with textures in turn (see `EmberwaveTexture`).
///
/// # Safety
///
/// `decoder` is a live decoder that no other thread is using, and `metal` is
/// `NULL` or an `id<MTLTexture>`. `texture` points to where the new texture is
/// stored.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_texture_from_metal(
    decoder: *const EmberwaveDecoder,
    metal: *mut c_void,
    texture: *mut *mut EmberwaveTexture,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            unsafe { output(texture, "texture", std::ptr::null_mut()) }?;
            // SAFETY: as the caller promises.
            let decoder = unsafe { live(decoder) }?;
            // SAFETY: as the caller promises.
            let wrapped = unsafe { metal_import(&Wrapping::decoder(decoder, None), metal) }?;
            // SAFETY: checked by the first output() above.
            unsafe { texture.write(Box::into_raw(Box::new(wrapped))) };
            Ok(())
        },
        // SAFETY: as the caller promises.
        || unsafe { lost(decoder) },
    )
}

/// Wraps the caller's own Metal texture, `metal`, for the Y, Cb or Cr plane
/// of the pictures of `decoder`, as `emberwave_texture_create_plane` or
/// `emberwave_texture_create_plane_with_format` makes one: `plane` is
/// `EMBERWAVE_PLANE_Y`, `EMBERWAVE_PLANE_CB` or `EMBERWAVE_PLANE_CR`. As for
/// `emberwave_texture_from_metal`, of the plane's size, in
/// `MTLPixelFormatR8Unorm` (not framebuffer-only; when all three textures of
/// a decode have `MTLTextureUsageShaderWrite`, the decode stores the planes
/// into them from its shaders instead, decision D52) or
/// `MTLPixelFormatR16Unorm` with `MTLTextureUsageShaderWrite` (the decode
/// stores the 16-bit normalised plane into it; requires
/// `EMBERWAVE_CONTEXT_FEATURE_PLANE_R16`, else
/// `EMBERWAVE_STATUS_UNSUPPORTED`). A Metal texture can be wrapped for more
/// than one plane, but a decode refuses it in two of them.
///
/// # Safety
///
/// As for `emberwave_texture_from_metal`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_texture_from_metal_plane(
    decoder: *const EmberwaveDecoder,
    plane: u32,
    metal: *mut c_void,
    texture: *mut *mut EmberwaveTexture,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            unsafe { output(texture, "texture", std::ptr::null_mut()) }?;
            // SAFETY: as the caller promises.
            let decoder = unsafe { live(decoder) }?;
            let component = plane_component(plane)?;
            // SAFETY: as the caller promises.
            let wrapped =
                unsafe { metal_import(&Wrapping::decoder(decoder, Some(component)), metal) }?;
            // SAFETY: checked by the first output() above.
            unsafe { texture.write(Box::into_raw(Box::new(wrapped))) };
            Ok(())
        },
        // SAFETY: as the caller promises.
        || unsafe { lost(decoder) },
    )
}

/// Wraps the caller's own Metal texture, `metal`, an `id<MTLTexture>`, that
/// holds a plane of a picture for the encodes of `encoder` to read,
/// `emberwave_encoder_encode_textures` (decision D62): a texture of a
/// `CVPixelBuffer` from a `CVMetalTextureCache`, as a screen capture gives
/// them, or one the caller drew. `plane` is `EMBERWAVE_PLANE_Y`,
/// `EMBERWAVE_PLANE_CB` or `EMBERWAVE_PLANE_CR` for a texture in
/// `MTLPixelFormatR8Unorm`, `EMBERWAVE_PLANE_CBCR` for one in
/// `MTLPixelFormatRG8Unorm` with Cb and Cr interleaved, as the second plane
/// of an NV12 pixel buffer holds them, or `EMBERWAVE_PLANE_RGB` for the
/// whole picture in `MTLPixelFormatBGRA8Unorm` or `MTLPixelFormatRGBA8Unorm`,
/// as a BGRA pixel buffer holds it (decision D65). Only on iPhones, iPads and
/// Macs; elsewhere `EMBERWAVE_STATUS_UNSUPPORTED` for arguments that are not
/// `NULL`.
///
/// The texture is on the device of the encoder's context
/// (`emberwave_context_metal_device`), 2D, of one level, layer and sample,
/// not a view of another texture nor memoryless, of the plane's size as
/// `emberwave_encoder_info` gives it (that of Cb for
/// `EMBERWAVE_PLANE_CBCR`, the picture's for `EMBERWAVE_PLANE_RGB`), and has
/// `MTLTextureUsageShaderRead`. A texture that is not gives
/// `EMBERWAVE_STATUS_INVALID_ARGUMENT`, and `texture` is then `NULL`. On a
/// context that does not run on Metal, a Vulkan context on a Mac included, no
/// texture is on the context's Metal device.
///
/// emberwave keeps a reference to `metal` until the texture is destroyed.
/// A texture may be wrapped for one encode and destroyed after it, as the
/// pixel buffers of a capture come and go, or kept for the encodes of many
/// pictures.
///
/// # Safety
///
/// `encoder` is a live encoder that no other thread is using, and `metal` is
/// `NULL` or an `id<MTLTexture>`. `texture` points to where the new texture
/// is stored.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_texture_from_metal_source(
    encoder: *const EmberwaveEncoder,
    plane: u32,
    metal: *mut c_void,
    texture: *mut *mut EmberwaveTexture,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            unsafe { output(texture, "texture", std::ptr::null_mut()) }?;
            // SAFETY: as the caller promises.
            let encoder =
                unsafe { encoder.as_ref() }.ok_or_else(|| Failure::argument("encoder is NULL"))?;
            let holds = source_holds(plane)?;
            // SAFETY: as the caller promises.
            let wrapped = unsafe { metal_import(&Wrapping::encoder(encoder, holds), metal) }?;
            // SAFETY: checked by the first output() above.
            unsafe { texture.write(Box::into_raw(Box::new(wrapped))) };
            Ok(())
        },
        // SAFETY: as the caller promises.
        || unsafe { encoder_lost(encoder) },
    )
}

/// What a texture holds that an `EMBERWAVE_PLANE_*` value names for an
/// encoder, `EMBERWAVE_PLANE_CBCR` included.
fn source_holds(plane: u32) -> Result<Holds, Failure> {
    match plane {
        EMBERWAVE_PLANE_CBCR => Ok(Holds::Chroma),
        EMBERWAVE_PLANE_RGB => Ok(Holds::Picture),
        EMBERWAVE_PLANE_Y | EMBERWAVE_PLANE_CB | EMBERWAVE_PLANE_CR => {
            plane_component(plane).map(Holds::Plane)
        }
        other => Err(Failure::argument(format!(
            "plane is {other}, not EMBERWAVE_PLANE_Y, EMBERWAVE_PLANE_CB, EMBERWAVE_PLANE_CR, \
             EMBERWAVE_PLANE_CBCR or EMBERWAVE_PLANE_RGB"
        ))),
    }
}

/// The plane an `EMBERWAVE_PLANE_*` value names.
fn plane_component(plane: u32) -> Result<Component, Failure> {
    match plane {
        EMBERWAVE_PLANE_Y => Ok(Component::Y),
        EMBERWAVE_PLANE_CB => Ok(Component::Cb),
        EMBERWAVE_PLANE_CR => Ok(Component::Cr),
        other => Err(Failure::argument(format!(
            "plane is {other}, not EMBERWAVE_PLANE_Y, EMBERWAVE_PLANE_CB or EMBERWAVE_PLANE_CR"
        ))),
    }
}

/// The caller's `id<MTLTexture>` `metal` as a texture for `wrapping`, once
/// it has passed the checks of `emberwave_texture_from_metal` or, for an
/// encoder, of `emberwave_texture_from_metal_source`.
///
/// # Safety
///
/// `metal` is `NULL` or an `id<MTLTexture>`.
#[cfg(any(target_os = "macos", target_os = "ios"))]
unsafe fn metal_import(
    wrapping: &Wrapping<'_>,
    metal: *mut c_void,
) -> Result<EmberwaveTexture, Failure> {
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_metal::{
        MTLHazardTrackingMode, MTLPixelFormat, MTLResource, MTLStorageMode, MTLTexture,
        MTLTextureType, MTLTextureUsage,
    };

    // SAFETY: an id<MTLTexture>, as the caller promises, retained here for
    // wgpu's texture, which keeps it until it is dropped.
    let metal: Retained<ProtocolObject<dyn MTLTexture>> =
        unsafe { Retained::retain(metal.cast()) }.ok_or(Failure::argument("metal is NULL"))?;
    let device = wrapping.device;
    let owner = if wrapping.read { "encoder" } else { "decoder" };
    if !std::ptr::eq(
        Retained::as_ptr(&metal.device()).cast::<c_void>(),
        metal_device(device).cast_const(),
    ) {
        return Err(Failure::argument(format!(
            "the texture is not on the Metal device of the {owner}'s context"
        )));
    }

    let (width, height) = wrapping.size();
    let format = metal.pixelFormat();
    let format = match wrapping.holds {
        Holds::Plane(_) if format == MTLPixelFormat::R8Unorm => PLANE_FORMAT,
        Holds::Plane(_) if !wrapping.read && format == MTLPixelFormat::R16Unorm => {
            if !wrapping.r16_planes {
                return Err(Failure(
                    EmberwaveStatus::Unsupported,
                    "16-bit normalised plane textures require the TEXTURE_FORMAT_16BIT_NORM \
                     GPU feature, which this device does not support"
                        .into(),
                ));
            }
            PLANE_FORMAT_R16
        }
        Holds::Chroma if format == MTLPixelFormat::RG8Unorm => wgpu::TextureFormat::Rg8Unorm,
        Holds::Picture if format == MTLPixelFormat::RGBA8Unorm => wgpu::TextureFormat::Rgba8Unorm,
        Holds::Picture if format == MTLPixelFormat::BGRA8Unorm => wgpu::TextureFormat::Bgra8Unorm,
        Holds::Plane(_) => {
            return Err(Failure::argument(if wrapping.read {
                format!(
                    "the texture's pixel format is {}, not MTLPixelFormatR8Unorm",
                    format.0
                )
            } else {
                format!(
                    "the texture's pixel format is {}, not MTLPixelFormatR8Unorm or \
                     MTLPixelFormatR16Unorm",
                    format.0
                )
            }));
        }
        Holds::Chroma => {
            return Err(Failure::argument(format!(
                "the texture's pixel format is {}, not MTLPixelFormatRG8Unorm",
                format.0
            )));
        }
        Holds::Picture => {
            return Err(Failure::argument(format!(
                "the texture's pixel format is {}, not MTLPixelFormatBGRA8Unorm or \
                 MTLPixelFormatRGBA8Unorm",
                format.0
            )));
        }
    };
    let whose = wrapping.holds.whose();
    let problem = if metal.textureType() != MTLTextureType::Type2D {
        Some("is not 2D".to_owned())
    } else if (
        metal.mipmapLevelCount(),
        metal.arrayLength(),
        metal.sampleCount(),
    ) != (1, 1, 1)
    {
        Some("has more than one level, layer or sample".to_owned())
    } else if (metal.width(), metal.height()) != (width as usize, height as usize) {
        Some(format!(
            "is {}x{} rather than the {whose} {width}x{height}",
            metal.width(),
            metal.height()
        ))
    } else if metal.parentTexture().is_some() {
        Some("is a view of another texture".to_owned())
    } else if metal.storageMode() == MTLStorageMode::Memoryless {
        Some("is memoryless".to_owned())
    } else {
        None
    };
    if let Some(problem) = problem {
        return Err(Failure::argument(format!("the texture {problem}")));
    }

    // What wgpu may do with it: copies unless it is framebuffer-only, as a
    // drawable is by default, draws with RenderTarget, sampling with
    // ShaderRead, and for a plane, where the decoder stores planes, stores
    // with ShaderWrite (decision D52).
    let copies = !metal.isFramebufferOnly();
    let mut usage = wgpu::TextureUsages::empty();
    if copies {
        usage |= wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC;
    }
    if metal.usage().contains(MTLTextureUsage::RenderTarget) {
        usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
    }
    if metal.usage().contains(MTLTextureUsage::ShaderRead) {
        usage |= wgpu::TextureUsages::TEXTURE_BINDING;
    }
    if matches!(wrapping.holds, Holds::Plane(_))
        && ((format == PLANE_FORMAT && wrapping.stores_planes)
            || (format == PLANE_FORMAT_R16 && wrapping.r16_planes))
        && metal.usage().contains(MTLTextureUsage::ShaderWrite)
    {
        usage |= wgpu::TextureUsages::STORAGE_BINDING;
    }
    if wrapping.read {
        // An encode samples the texture (decision D62).
        if !usage.contains(wgpu::TextureUsages::TEXTURE_BINDING) {
            return Err(Failure::argument(
                "the texture lacks MTLTextureUsageShaderRead, which an encode reads it with",
            ));
        }
    } else if matches!(wrapping.holds, Holds::Plane(_)) && format == PLANE_FORMAT_R16 {
        if !usage.contains(wgpu::TextureUsages::STORAGE_BINDING) {
            return Err(Failure::argument(
                "a 16-bit normalised plane texture needs MTLTextureUsageShaderWrite, \
                 which the decoder stores into",
            ));
        }
    } else {
        let fillable = match wrapping.holds {
            Holds::Picture => {
                (copies && (width * 4).is_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT))
                    || usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
            }
            Holds::Plane(_) | Holds::Chroma => copies,
        };
        if !fillable {
            return Err(Failure::argument(
                "neither a copy nor a draw can fill the texture: a copy needs a texture that \
                 is not framebuffer-only (and for the picture a width of a multiple of 64 \
                 pixels), a draw of the picture MTLTextureUsageRenderTarget",
            ));
        }
    }
    let tracked = metal.hazardTrackingMode() == MTLHazardTrackingMode::Tracked;

    // SAFETY: the texture is on the device, 2D, of one level and layer, in
    // the format and of the size given, as checked above.
    let hal = unsafe {
        wgpu::hal::metal::Device::texture_from_raw(
            metal,
            format,
            MTLTextureType::Type2D,
            1,
            1,
            wgpu::hal::CopyExtent {
                width,
                height,
                depth: 1,
            },
            None,
        )
    };
    // SAFETY: as above, and the usage is what the texture allows. Whatever
    // it holds, a decode writes all of it, and an encode reads what the
    // caller put in: wgpu takes a texture of the caller's as initialised.
    let texture = unsafe {
        device.create_texture_from_hal::<wgpu::hal::api::Metal>(
            hal,
            &wgpu::TextureDescriptor {
                label: Some("caller's texture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            },
            wgpu::TextureUses::UNINITIALIZED,
        )
    };
    Ok(EmberwaveTexture::wrap(wrapping, texture, tracked))
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
unsafe fn metal_import(
    _wrapping: &Wrapping<'_>,
    _metal: *mut c_void,
) -> Result<EmberwaveTexture, Failure> {
    Err(Failure(
        EmberwaveStatus::Unsupported,
        "Metal textures exist on iPhones, iPads and Macs only".into(),
    ))
}

/// Destroys a texture.
///
/// # Safety
///
/// `texture` is `NULL`, or a texture from `emberwave_texture_create`,
/// `emberwave_texture_create_plane`,
/// `emberwave_texture_create_plane_with_format`, or one of the functions that
/// wrap a texture or an image of the caller's (`emberwave_texture_from_*`) that
/// has not been destroyed and that no other thread is using. A Metal texture of
/// one emberwave made goes with it unless the caller retained it; of one that
/// wraps a texture of the caller's, only emberwave's reference goes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_texture_destroy(texture: *mut EmberwaveTexture) {
    if !texture.is_null() {
        // SAFETY: it came from Box::into_raw, as the caller promises.
        let boxed = unsafe { Box::from_raw(texture) };
        let _ = catch_unwind(AssertUnwindSafe(move || drop(boxed)));
    }
}

/// Decodes the frame received so far, converts it to RGB and draws it into
/// `texture` on the GPU, then waits for the GPU: when this returns, the
/// texture holds the picture, for the caller's graphics API to read on any
/// queue of the device. The picture never goes through CPU memory. Blocks
/// that did not arrive decode as zeros, or are concealed
/// (`emberwave_decoder_set_concealment`).
///
/// `color` chooses the conversion as for `emberwave_decoder_decode_rgb`, and
/// with `NULL` follows the frame. Upstream's Metal encoder signals BT.709,
/// full range and centred chroma whatever the pictures are, so a caller that
/// knows better passes that, as the converted picture cannot be taken back.
///
/// The call does not wait for the caller's GPU work that still reads the
/// texture. Whether something orders the decode after that work, and so how
/// many textures the caller keeps in turn, depends on the context and the
/// texture: see `EmberwaveTexture`. In short, with the decodes that wait,
/// keep three on any context but one of `emberwave_context_create_metal`,
/// where one tracked texture does. With the decodes that do not wait, one
/// texture does: on Metal through the queue, on Vulkan and Direct3D through
/// semaphores and fences.
///
/// `texture` is a texture of the picture from `emberwave_texture_create`,
/// `emberwave_texture_from_metal` or `emberwave_texture_from_vulkan`, on a
/// decoder of the same context and picture size. `NULL`, a texture of a
/// plane, of another context's device or of another picture size gives
/// `EMBERWAVE_STATUS_INVALID_ARGUMENT` and leaves the frame to decode, as
/// does a texture shared from Direct3D, which takes
/// `emberwave_decoder_submit_texture_d3d12`.
///
/// On a context of `emberwave_context_create_metal`, do not call it inside a
/// completion handler of a command buffer of the context's queue: the wait
/// never ends there.
///
/// # Safety
///
/// `decoder` is a live decoder that no other thread is using, `texture` is a
/// live texture, and `color` is `NULL` or points to an `EmberwaveColor`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_decode_texture(
    decoder: *mut EmberwaveDecoder,
    color: *const EmberwaveColor,
    texture: *const EmberwaveTexture,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            let decoder = unsafe { live_mut(decoder) }?;
            // SAFETY: as the caller promises.
            let texture = unsafe { picture_texture(texture, decoder.decoder.context_id()) }?;
            refuse_d3d12(&[texture])?;
            // SAFETY: as the caller promises.
            let params = unsafe { conversion(decoder, color) }?;
            decoder
                .decoder
                .decode_assembled_to_texture(&params, &texture.view)?;
            Ok(())
        },
        // SAFETY: as the caller promises; the body's borrow has ended.
        || unsafe { lost(decoder) },
    )
}

/// `texture`, unless it is `NULL`, on the device of another context than
/// `context_id`'s, or for a plane.
///
/// # Safety
///
/// `texture` is `NULL` or a live texture, which outlives the borrow.
unsafe fn picture_texture<'a>(
    texture: *const EmberwaveTexture,
    context_id: u64,
) -> Result<&'a EmberwaveTexture, Failure> {
    // SAFETY: as the caller promises.
    let Some(texture) = (unsafe { texture.as_ref() }) else {
        return Err(Failure::argument("texture is NULL"));
    };
    // Not wgpu's device equality, which devices of two contexts can pass
    // (GpuContext::id).
    if texture.context_id != context_id {
        return Err(Failure::argument(
            "the texture is on the GPU device of another context",
        ));
    }
    match texture.holds {
        Holds::Picture => Ok(texture),
        Holds::Plane(plane) => Err(Failure::argument(format!(
            "the texture is for the {plane:?} plane, which \
             emberwave_decoder_decode_plane_textures fills"
        ))),
        Holds::Chroma => Err(Failure::argument(
            "the texture is for Cb and Cr interleaved, which only encoders read",
        )),
    }
}

/// An error unless Metal tracks the hazards of `texture`, the argument
/// `name`, which a decode that does not wait needs (decision D43).
fn require_tracked(texture: &EmberwaveTexture, name: &str) -> Result<(), Failure> {
    if texture.tracked {
        Ok(())
    } else {
        Err(Failure::argument(format!(
            "Metal does not track the hazards of {name}, as it does not for a heap's \
             textures, so the queue cannot order the decode: use the decode that waits, \
             with textures in turn, or a texture made with MTLHazardTrackingModeTracked"
        )))
    }
}

/// Decodes the frame received so far into `texture`, as
/// `emberwave_decoder_decode_texture` does, but returns once the work is on
/// the queue, without waiting for it. Only for a decoder whose context was
/// made by `emberwave_context_create_metal`, on the caller's own queue, and a
/// texture whose hazards Metal tracks: the queue orders the work then. The
/// caller's command buffers committed to it after this call returns see the
/// picture, and the decode waits for those committed before it that still
/// read the texture, so one texture takes every frame (see
/// `EmberwaveTexture`). A decoder of any other context, or a texture Metal
/// does not track, gives `EMBERWAVE_STATUS_INVALID_ARGUMENT`, as nothing
/// there would order the caller's reads after the decode. On a context of
/// `emberwave_context_create_vulkan` the decode that does not wait is
/// `emberwave_decoder_submit_texture_vulkan`, and on one of
/// `emberwave_context_create_d3d12` it is
/// `emberwave_decoder_submit_texture_d3d12`: they order the work with
/// semaphores and fences.
///
/// The queue orders only command buffers that use the texture. Hand the
/// picture to anything else that reads its memory, such as an
/// `AVSampleBufferDisplayLayer` given the pixel buffer of the texture, or the
/// CPU, only once a command buffer that uses the texture, committed to the
/// queue after this call, has completed.
///
/// The frame goes to the GPU through memory wgpu allocates for it, which a
/// waiting decode does without. A failure that the GPU reports later, such
/// as a lost device, is that of a later call.
///
/// # Safety
///
/// As for `emberwave_decoder_decode_texture`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_submit_texture_metal(
    decoder: *mut EmberwaveDecoder,
    color: *const EmberwaveColor,
    texture: *const EmberwaveTexture,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            let decoder = unsafe { live_mut(decoder) }?;
            require_shared_queue(decoder)?;
            // SAFETY: as the caller promises.
            let texture = unsafe { picture_texture(texture, decoder.decoder.context_id()) }?;
            require_tracked(texture, "texture")?;
            // SAFETY: as the caller promises.
            let params = unsafe { conversion(decoder, color) }?;
            decoder
                .decoder
                .submit_assembled_to_texture(&params, &texture.view)?;
            Ok(())
        },
        // SAFETY: as the caller promises; the body's borrow has ended.
        || unsafe { lost(decoder) },
    )
}

/// Decodes the frame received so far into the plane textures `y`, `cb` and
/// `cr`, as `emberwave_decoder_decode_plane_textures` does, but returns once
/// the work is on the queue, as `emberwave_decoder_submit_texture_metal` does: only
/// for a decoder whose context was made by `emberwave_context_create_metal`,
/// and textures whose hazards Metal tracks. Vulkan and Direct3D contexts have
/// `emberwave_decoder_submit_plane_textures_vulkan` and
/// `emberwave_decoder_submit_plane_textures_d3d12`.
///
/// # Safety
///
/// As for `emberwave_decoder_decode_plane_textures`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_submit_plane_textures_metal(
    decoder: *mut EmberwaveDecoder,
    y: *const EmberwaveTexture,
    cb: *const EmberwaveTexture,
    cr: *const EmberwaveTexture,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            let decoder = unsafe { live_mut(decoder) }?;
            require_shared_queue(decoder)?;
            let context_id = decoder.decoder.context_id();
            // SAFETY: as the caller promises.
            let textures = unsafe {
                [
                    plane_texture(y, Component::Y, "y", context_id)?,
                    plane_texture(cb, Component::Cb, "cb", context_id)?,
                    plane_texture(cr, Component::Cr, "cr", context_id)?,
                ]
            };
            distinct_metal(&textures)?;
            for (texture, name) in textures.iter().zip(["y", "cb", "cr"]) {
                require_tracked(texture, name)?;
            }
            let targets = textures.map(|texture| &texture.view);
            decoder
                .decoder
                .submit_assembled_to_plane_textures(targets)?;
            Ok(())
        },
        // SAFETY: as the caller promises; the body's borrow has ended.
        || unsafe { lost(decoder) },
    )
}

/// An error unless `decoder`'s context runs on the caller's own queue, which
/// the decodes that do not wait need.
fn require_shared_queue(decoder: &EmberwaveDecoder) -> Result<(), Failure> {
    if decoder.shared_queue {
        Ok(())
    } else {
        Err(Failure::argument(
            "the decoder's context is not on the caller's Metal queue \
             (emberwave_context_create_metal), where the queue orders the \
             caller's reads after the decode: use the decode that waits",
        ))
    }
}

/// Decodes the frame received so far into its Y, Cb and Cr planes in `y`,
/// `cb` and `cr` on the GPU, then waits for the GPU: when this returns,
/// the textures hold the planes, for the caller's graphics API to read on any
/// queue of the device. With `EMBERWAVE_PLANE_FORMAT_R8`, the textures hold
/// the 8-bit samples of the stream as `emberwave_decoder_decode_yuv` writes
/// them; with `EMBERWAVE_PLANE_FORMAT_R16`, the shader stores `[0, 1]` sample
/// values rounded ties-to-even over 65535 directly into the textures on all
/// supported backends. The caller converts the planes to colours itself, with
/// the matrix, range and chroma siting the stream signals
/// (`emberwave_probe_packet`) or that it knows better. In 4:2:0 a chroma sample
/// sits vertically halfway between two rows of luma, and horizontally halfway
/// between two luma samples with `EMBERWAVE_SITING_CENTER`, on the left one
/// with `EMBERWAVE_SITING_LEFT`. The planes never go through CPU memory: on
/// Metal and Vulkan adapters with `EMBERWAVE_CONTEXT_FEATURE_PLANE_STORES`,
/// 8-bit decodes store them into the textures from their shaders when all three
/// allow it, and copy them in otherwise (decision D52), while 16-bit decodes
/// always store directly from the shader. Blocks that did not arrive decode as
/// zeros, or are concealed (`emberwave_decoder_set_concealment`).
///
/// Each texture is one for that plane, from `emberwave_texture_create_plane`,
/// `emberwave_texture_create_plane_with_format`,
/// `emberwave_texture_from_metal_plane` or
/// `emberwave_texture_from_vulkan_plane`, on a decoder of the same context,
/// picture size and chroma format. All three textures must share one plane
/// format (`EMBERWAVE_PLANE_FORMAT_R8` or `EMBERWAVE_PLANE_FORMAT_R16`), and
/// no Vulkan image, Metal texture or Direct3D resource may serve two planes.
/// Another, a texture of the RGB picture included, gives
/// `EMBERWAVE_STATUS_INVALID_ARGUMENT` and leaves the frame to decode, as
/// does a texture shared from Direct3D, which takes
/// `emberwave_decoder_submit_plane_textures_d3d12`. As
/// with `emberwave_decoder_decode_texture`, the call does not wait for the
/// caller's GPU work that still reads the textures, and how many sets of
/// three to keep in turn depends on the context and the textures: see
/// `EmberwaveTexture`.
///
/// On a context of `emberwave_context_create_metal`, do not call it inside a
/// completion handler of a command buffer of the context's queue: the wait
/// never ends there.
///
/// # Safety
///
/// `decoder` is a live decoder that no other thread is using, and `y`, `cb`
/// and `cr` are live textures.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_decoder_decode_plane_textures(
    decoder: *mut EmberwaveDecoder,
    y: *const EmberwaveTexture,
    cb: *const EmberwaveTexture,
    cr: *const EmberwaveTexture,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            let decoder = unsafe { live_mut(decoder) }?;
            let context_id = decoder.decoder.context_id();
            // SAFETY: as the caller promises.
            let textures = unsafe {
                [
                    plane_texture(y, Component::Y, "y", context_id)?,
                    plane_texture(cb, Component::Cb, "cb", context_id)?,
                    plane_texture(cr, Component::Cr, "cr", context_id)?,
                ]
            };
            distinct_metal(&textures)?;
            distinct_images(&textures)?;
            refuse_d3d12(&textures)?;
            let targets = textures.map(|texture| &texture.view);
            decoder
                .decoder
                .decode_assembled_to_plane_textures(targets)?;
            Ok(())
        },
        // SAFETY: as the caller promises; the body's borrow has ended.
        || unsafe { lost(decoder) },
    )
}

/// An error if two of the plane textures `textures` wrap one Metal texture,
/// which `emberwave_texture_from_metal_plane` can make for different planes:
/// the decode would write all of them into it.
fn distinct_metal(textures: &[&EmberwaveTexture; 3]) -> Result<(), Failure> {
    let [y, cb, cr] = textures.map(|texture| metal_texture(&texture.texture));
    let same = |a: *mut c_void, b: *mut c_void| !a.is_null() && a == b;
    if same(y, cb) || same(y, cr) || same(cb, cr) {
        return Err(Failure::argument(
            "two of the planes are the same Metal texture",
        ));
    }
    Ok(())
}

/// `texture`, the argument `name`, unless it is `NULL`, on the device of
/// another context than `context_id`'s, or not for `plane`.
///
/// # Safety
///
/// `texture` is `NULL` or a live texture, which outlives the borrow.
unsafe fn plane_texture<'a>(
    texture: *const EmberwaveTexture,
    plane: Component,
    name: &str,
    context_id: u64,
) -> Result<&'a EmberwaveTexture, Failure> {
    // SAFETY: as the caller promises.
    let Some(texture) = (unsafe { texture.as_ref() }) else {
        return Err(Failure::argument(format!("{name} is NULL")));
    };
    // Not wgpu's device equality, which devices of two contexts can pass
    // (GpuContext::id).
    if texture.context_id != context_id {
        return Err(Failure::argument(format!(
            "{name} is on the GPU device of another context"
        )));
    }
    if texture.holds != Holds::Plane(plane) {
        return Err(Failure::argument(format!(
            "{name} is not a texture for the {plane:?} plane"
        )));
    }
    Ok(texture)
}

/// The Metal texture of `texture`, an `id<MTLTexture>` in the format the
/// texture was made with, or `NULL` when its context does not run on Metal,
/// a Vulkan context on a Mac included, or `texture` is `NULL`.
///
/// The pointer is borrowed: `texture` keeps it, and destroying `texture`
/// releases it. Take it with `(__bridge id<MTLTexture>)` in Objective-C, or
/// `Unmanaged<MTLTexture>.fromOpaque(pointer).takeUnretainedValue()` in Swift,
/// never with a transfer of ownership, which would release emberwave's
/// reference. A command buffer that has encoded it keeps it until it
/// completes. Read it only once a decode into it has returned, and after
/// one that does not wait only in command buffers committed afterwards to
/// the context's queue (see `EmberwaveTexture`), and only on the
/// device of `emberwave_context_metal_device`.
///
/// # Safety
///
/// `texture` is `NULL` or a live texture.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_texture_metal(texture: *const EmberwaveTexture) -> *mut c_void {
    // SAFETY: as the caller promises.
    match unsafe { texture.as_ref() } {
        Some(texture) => metal_texture(&texture.texture),
        None => std::ptr::null_mut(),
    }
}

/// The Metal device of `context`, an `id<MTLDevice>`, or `NULL` when the
/// context does not run on Metal or `context` is `NULL`. The textures of its
/// decoders are on this device, so the caller's Metal work that reads them
/// belongs on it too: make the caller's queue and resources on it, or check
/// that the caller's device is this one.
///
/// The pointer is borrowed, as that of `emberwave_texture_metal`, and stays
/// valid while the context or any decoder, encoder or texture made on it is
/// alive.
///
/// # Safety
///
/// `context` is `NULL` or a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_context_metal_device(
    context: *const EmberwaveContext,
) -> *mut c_void {
    // SAFETY: as the caller promises.
    match unsafe { context.as_ref() } {
        Some(context) => metal_device(context.context.device()),
        None => std::ptr::null_mut(),
    }
}

/// The `id<MTLTexture>` behind `texture`, or `NULL` off Metal.
#[cfg(any(target_os = "macos", target_os = "ios"))]
fn metal_texture(texture: &wgpu::Texture) -> *mut c_void {
    // SAFETY: only the handle is taken out, for the caller's graphics API,
    // which reads the texture while no work of emberwave's writes it, as
    // emberwave_decoder_decode_texture asks.
    let hal = unsafe { texture.as_hal::<wgpu::hal::api::Metal>() };
    hal.map_or(std::ptr::null_mut(), |hal| {
        std::ptr::from_ref(hal.raw_handle()).cast_mut().cast()
    })
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn metal_texture(_texture: &wgpu::Texture) -> *mut c_void {
    std::ptr::null_mut()
}

/// The `id<MTLDevice>` behind `device`, or `NULL` off Metal.
#[cfg(any(target_os = "macos", target_os = "ios"))]
fn metal_device(device: &wgpu::Device) -> *mut c_void {
    // SAFETY: only the handle is taken out, for the caller's graphics API to
    // make its own objects on.
    let hal = unsafe { device.as_hal::<wgpu::hal::api::Metal>() };
    hal.map_or(std::ptr::null_mut(), |hal| {
        std::ptr::from_ref(&**hal.raw_device()).cast_mut().cast()
    })
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn metal_device(_device: &wgpu::Device) -> *mut c_void {
    std::ptr::null_mut()
}

/// Creates an encoder on `context` for pictures of `width` x `height` pixels
/// in the chroma format `chroma`, an `EMBERWAVE_CHROMA_*` value. Width and
/// height are from 1 to 16384, and even for 4:2:0; other sizes give
/// `EMBERWAVE_STATUS_INVALID_ARGUMENT`. `signalling` is what the frames say
/// about their colours; with `NULL`, BT.709, video range, centred chroma and
/// the primaries and transfer function of sRGB. The GPU memory the encoder
/// needs is allocated here, but for the frame's, which grows to the largest
/// budget it is given.
///
/// # Safety
///
/// `context` is a live context, and `signalling` is `NULL` or points to an
/// `EmberwaveSignalling`. `encoder` points to where the new encoder is
/// stored; it is set to `NULL` when the call fails.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_encoder_create(
    context: *const EmberwaveContext,
    width: u32,
    height: u32,
    chroma: u32,
    signalling: *const EmberwaveSignalling,
    encoder: *mut *mut EmberwaveEncoder,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        unsafe { output(encoder, "encoder", std::ptr::null_mut()) }?;
        // SAFETY: as the caller promises.
        let Some(context) = (unsafe { context.as_ref() }) else {
            return Err(Failure::argument("context is NULL"));
        };
        let chroma = chroma_subsampling(chroma)?;
        // SAFETY: as the caller promises.
        let signalling = match unsafe { read_struct(signalling, "signalling") }? {
            Some(value) => self::signalling(&value)?,
            None => Signalling::default(),
        };
        let created = Encoder::new(&context.context, width, height, chroma, signalling)
            .map_err(creation_failure)?;
        let boxed = Box::new(EmberwaveEncoder {
            encoder: created,
            vulkan: context.vulkan,
            d3d12: context.d3d12,
            turns: context.context.queue_turns().cloned(),
        });
        // SAFETY: checked by the first output() above.
        unsafe { encoder.write(Box::into_raw(boxed)) };
        Ok(())
    })
}

/// Destroys an encoder and frees its GPU memory.
///
/// It may wait for the GPU, when it lets go of the last hold on the
/// context's queue. On a context of `emberwave_context_create_metal`, do not
/// call it inside a completion handler of a command buffer of that queue:
/// the wait never ends there.
///
/// # Safety
///
/// `encoder` is `NULL`, or an encoder from `emberwave_encoder_create` that
/// has not been destroyed and that no other thread is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_encoder_destroy(encoder: *mut EmberwaveEncoder) {
    if !encoder.is_null() {
        // SAFETY: it came from Box::into_raw, as the caller promises.
        let boxed = unsafe { Box::from_raw(encoder) };
        let turns = boxed.turns.clone();
        let_go(boxed, turns);
    }
}

/// The sizes of the planes the encoder takes.
///
/// # Safety
///
/// `encoder` is a live encoder that no other thread is using, and `info`
/// points to an `EmberwaveFrameInfo` to fill in.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_encoder_info(
    encoder: *mut EmberwaveEncoder,
    info: *mut EmberwaveFrameInfo,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        let layout = unsafe { live_encoder(encoder) }?.encoder.layout();
        let (chroma_width, chroma_height) = layout.plane_size(Component::Cb);
        let described = EmberwaveFrameInfo {
            struct_size: std::mem::size_of::<EmberwaveFrameInfo>() as u32,
            width: layout.width(),
            height: layout.height(),
            chroma: chroma_code(layout.chroma()),
            chroma_width,
            chroma_height,
        };
        // SAFETY: as the caller promises.
        unsafe { write_struct(info, "info", described) }
    })
}

/// Encodes one picture into a frame of at most `budget` bytes, writes it to
/// `frame` and stores its size in `*size`: a start of frame header and the
/// coded blocks, which `emberwave_frame_packets` splits into packets for a
/// decoder. The planes have the sizes of `emberwave_encoder_info`, each row
/// `stride` bytes from the next, and the bytes between the rows are not
/// read. A budget too small for even the smallest frame is
/// `EMBERWAVE_STATUS_BUFFER_TOO_SMALL` with the smallest frame's size in
/// `*size`; nothing is encoded then, and the next frame takes the sequence
/// number this one would have had. Waits for the GPU.
///
/// On a context of `emberwave_context_create_metal`, do not call it inside a
/// completion handler of a command buffer of the context's queue: the wait
/// never ends there.
///
/// # Safety
///
/// `encoder` is a live encoder that no other thread is using. Each plane's
/// `data` points to `size` readable bytes, `size` being at least
/// `stride * (height - 1) + width`. `frame`
/// points to `budget` bytes that may be written, and `size` to a `size_t`;
/// neither overlaps the planes or the other.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_encoder_encode(
    encoder: *mut EmberwaveEncoder,
    y: EmberwaveSourcePlane,
    cb: EmberwaveSourcePlane,
    cr: EmberwaveSourcePlane,
    frame: *mut u8,
    budget: usize,
    size: *mut usize,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            unsafe { frame_arguments(frame, budget, size) }?;
            // SAFETY: as the caller promises.
            let encoder = unsafe { live_encoder(encoder) }?;
            let layout = encoder.encoder.layout();
            let sources = [
                (y, Component::Y, "y"),
                (cb, Component::Cb, "cb"),
                (cr, Component::Cr, "cr"),
            ];
            let mut planes: [&[u8]; 3] = [&[]; 3];
            let mut strides = [0; 3];
            for (i, (source, component, name)) in sources.iter().enumerate() {
                let (width, height) = layout.plane_size(*component);
                // SAFETY: as the caller promises.
                planes[i] = unsafe { source_plane(source, name, width as usize, height as usize) }?;
                strides[i] = source.stride;
            }
            let encoded = encoder.encoder.encode_strided(planes, strides, budget);
            // SAFETY: as the caller promises.
            unsafe { deliver(encoded, frame, size) }
        },
        // SAFETY: as the caller promises; the body's borrow has ended.
        || unsafe { encoder_lost(encoder) },
    )
}

/// Encodes a picture of R', G' and B' in the caller's memory, as screen
/// captures and renderers hold them, as `emberwave_encoder_encode` encodes
/// one of Y', Cb and Cr: `rgb.data` points to its first row of four bytes a
/// pixel, red first for `EMBERWAVE_TEXTURE_RGBA8` in `format` and blue first
/// for `EMBERWAVE_TEXTURE_BGRA8`, the fourth byte not read, and the rows are
/// `rgb.stride` bytes apart. The picture goes to the GPU as it is and is
/// converted there by the matrix, range and chroma siting of the encoder's
/// signalling, into the frame of the same picture in a texture (decision
/// D65), which encodes faster: `emberwave_encoder_encode_textures` with a
/// texture of `EMBERWAVE_PLANE_RGB`. Waits for the GPU, and fails as
/// `emberwave_encoder_encode` does.
///
/// # Safety
///
/// `encoder` is a live encoder that no other thread is using. `rgb.data`
/// points to `rgb.size` readable bytes, `rgb.size` being at least
/// `rgb.stride * (height - 1) + 4 * width` at the size
/// `emberwave_encoder_info` gives. `frame` points to `budget` bytes that
/// may be written, and `size` to a `size_t`; neither overlaps the picture or
/// the other.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_encoder_encode_rgb(
    encoder: *mut EmberwaveEncoder,
    rgb: EmberwaveSourcePlane,
    format: u32,
    frame: *mut u8,
    budget: usize,
    size: *mut usize,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            unsafe { frame_arguments(frame, budget, size) }?;
            // SAFETY: as the caller promises.
            let encoder = unsafe { live_encoder(encoder) }?;
            let order = rgb_order(format)?;
            let layout = encoder.encoder.layout();
            let (width, height) = (layout.width() as usize, layout.height() as usize);
            // SAFETY: as the caller promises.
            let picture = unsafe { source_plane(&rgb, "rgb", 4 * width, height) }?;
            let encoded = encoder
                .encoder
                .encode_rgb(picture, rgb.stride, order, budget);
            // SAFETY: as the caller promises.
            unsafe { deliver(encoded, frame, size) }
        },
        // SAFETY: as the caller promises; the body's borrow has ended.
        || unsafe { encoder_lost(encoder) },
    )
}

/// The order of an RGB picture's bytes that an `EMBERWAVE_TEXTURE_*` value
/// names.
fn rgb_order(format: u32) -> Result<RgbOrder, Failure> {
    match format {
        EMBERWAVE_TEXTURE_RGBA8 => Ok(RgbOrder::Rgba),
        EMBERWAVE_TEXTURE_BGRA8 => Ok(RgbOrder::Bgra),
        other => Err(Failure::argument(format!(
            "format is {other}, not EMBERWAVE_TEXTURE_RGBA8 or EMBERWAVE_TEXTURE_BGRA8"
        ))),
    }
}

/// Encodes the picture whose planes are in textures on the GPU, as
/// `emberwave_encoder_encode` encodes one in CPU memory and into the same
/// bytes (decision D62): `y` holds the Y plane, and `cb` and `cr` the Cb and
/// Cr planes, or `cb` both of them interleaved (`EMBERWAVE_PLANE_CBCR`) with
/// `cr` `NULL`. Or `y` holds the whole picture in RGB
/// (`EMBERWAVE_PLANE_RGB`), with `cb` and `cr` `NULL`: the encoder converts
/// it to Y'CbCr as it reads it, as `emberwave_encoder_encode_rgb` does a
/// picture in CPU memory and into the same bytes (decision D65). The
/// textures are on the encoder's context, with the sizes of what they hold:
/// the caller's, from `emberwave_texture_from_metal_source` or
/// `emberwave_texture_from_vulkan_source`, textures of pictures from
/// `emberwave_decoder_decode_texture`, or 8-bit (`EMBERWAVE_PLANE_FORMAT_R8`
/// / `R8Unorm`) plane textures from decodes (16-bit
/// `EMBERWAVE_PLANE_FORMAT_R16` plane textures are not accepted). Others give
/// `EMBERWAVE_STATUS_INVALID_ARGUMENT` before any work on the GPU, textures
/// shared from Direct3D included, which take
/// `emberwave_encoder_encode_textures_d3d12`. A budget too small gives
/// `EMBERWAVE_STATUS_BUFFER_TOO_SMALL`, as for `emberwave_encoder_encode`,
/// once the GPU has encoded the picture: no frame then, and the sequence
/// number does not move.
///
/// Waits for the GPU: when it returns, the GPU has read the textures, and
/// the caller may write them again or hand them back to a capture's pool.
/// The GPU reads them after the caller's work on the context's queue that
/// Metal or Vulkan orders before the encode:
/// - On a context of `emberwave_context_create_metal`, the caller's command
///   buffers committed to the queue before the call, for textures whose
///   hazards Metal tracks.
/// - On a context of `emberwave_context_create_vulkan`, the caller's work
///   submitted to the queue before the call, with a barrier that makes its
///   writes visible to compute shaders and leaves the images in
///   `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`; semaphores order work on
///   other queues (`emberwave_encoder_encode_textures_vulkan`).
/// - Otherwise, on a context of `emberwave_context_create` or for a texture
///   whose hazards Metal does not track, only work that has completed: the
///   caller's GPU work that writes the textures completes before the call,
///   as it has for a capture's pixel buffer once it is delivered.
///
/// On a context of `emberwave_context_create_metal`, do not call it inside a
/// completion handler of a command buffer of the context's queue: the wait
/// never ends there.
///
/// # Safety
///
/// `encoder` is a live encoder that no other thread is using, `y` is a live
/// texture, and `cb` and `cr` are `NULL` or live textures. `frame` points to
/// `budget` bytes that may be written, and `size` to a `size_t`, which do not
/// overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_encoder_encode_textures(
    encoder: *mut EmberwaveEncoder,
    y: *const EmberwaveTexture,
    cb: *const EmberwaveTexture,
    cr: *const EmberwaveTexture,
    frame: *mut u8,
    budget: usize,
    size: *mut usize,
) -> EmberwaveStatus {
    run_or_lost(
        || {
            // SAFETY: as the caller promises.
            unsafe { frame_arguments(frame, budget, size) }?;
            // SAFETY: as the caller promises.
            let encoder = unsafe { live_encoder(encoder) }?;
            // SAFETY: as the caller promises.
            let used: Vec<&EmberwaveTexture> = unsafe { [y, cb, cr].map(|t| t.as_ref()) }
                .into_iter()
                .flatten()
                .collect();
            refuse_d3d12(&used)?;
            // SAFETY: as the caller promises.
            let picture = unsafe { source_picture(y, cb, cr, encoder.encoder.context_id()) }?;
            let encoded = encoder.encoder.encode_textures(picture, budget);
            // SAFETY: as the caller promises.
            unsafe { deliver(encoded, frame, size) }
        },
        // SAFETY: as the caller promises; the body's borrow has ended.
        || unsafe { encoder_lost(encoder) },
    )
}

/// Checks the arguments where an encode puts the frame, and sets `*size`
/// to 0 for a failure.
///
/// # Safety
///
/// `size` is `NULL` or points to a `size_t`.
unsafe fn frame_arguments(frame: *mut u8, budget: usize, size: *mut usize) -> Result<(), Failure> {
    // SAFETY: as the caller promises.
    unsafe { output(size, "size", 0) }?;
    if frame.is_null() && budget > 0 {
        return Err(Failure::argument("frame is NULL"));
    }
    if budget > isize::MAX as usize {
        return Err(Failure::argument("budget is too large"));
    }
    Ok(())
}

/// Writes the frame of an encode to `frame` and its size to `*size`, or for
/// a budget too small the smallest frame's size.
///
/// # Safety
///
/// As `frame_arguments` checked: `frame` points to `budget` bytes, at least
/// the frame's, that may be written, and `size` to a `size_t`.
unsafe fn deliver(
    encoded: Result<Vec<u8>, GpuError>,
    frame: *mut u8,
    size: *mut usize,
) -> Result<(), Failure> {
    match encoded {
        Ok(bytes) => {
            // SAFETY: a frame is at most `budget` bytes, which the caller
            // promises may be written.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), frame, bytes.len());
                size.write(bytes.len());
            }
            Ok(())
        }
        Err(GpuError::Encode(error @ EncodeError::BudgetTooSmall { minimum, .. })) => {
            // SAFETY: as the caller promises.
            unsafe { size.write(minimum) };
            Err(GpuError::Encode(error).into())
        }
        Err(error) => Err(error.into()),
    }
}

/// The picture of the textures `y`, `cb` and `cr` for an encoder on the
/// context `context_id`: three planes, or Y and Cb and Cr interleaved, with
/// `cr` `NULL`.
///
/// # Safety
///
/// `y`, `cb` and `cr` are `NULL` or live textures, which outlive the borrow.
unsafe fn source_picture<'a>(
    y: *const EmberwaveTexture,
    cb: *const EmberwaveTexture,
    cr: *const EmberwaveTexture,
    context_id: u64,
) -> Result<TexturePicture<'a>, Failure> {
    // SAFETY: as the caller promises.
    let rgb = unsafe { y.as_ref() }.filter(|texture| texture.holds == Holds::Picture);
    if let Some(rgb) = rgb {
        // Not wgpu's device equality, which devices of two contexts can pass
        // (GpuContext::id).
        if rgb.context_id != context_id {
            return Err(Failure::argument(
                "y is on the GPU device of another context",
            ));
        }
        if !cb.is_null() || !cr.is_null() {
            return Err(Failure::argument(
                "cb or cr is not NULL, though y holds the picture in RGB",
            ));
        }
        return Ok(TexturePicture::Rgb(&rgb.view));
    }
    // SAFETY: as the caller promises.
    let luma = unsafe { plane_texture(y, Component::Y, "y", context_id) }?;
    // SAFETY: as the caller promises.
    let Some(chroma) = (unsafe { cb.as_ref() }) else {
        return Err(Failure::argument("cb is NULL"));
    };
    if chroma.holds == Holds::Chroma {
        // Not wgpu's device equality, which devices of two contexts can pass
        // (GpuContext::id).
        if chroma.context_id != context_id {
            return Err(Failure::argument(
                "cb is on the GPU device of another context",
            ));
        }
        if !cr.is_null() {
            return Err(Failure::argument(
                "cr is not NULL, though cb holds Cb and Cr interleaved",
            ));
        }
        return Ok(TexturePicture::LumaChroma {
            luma: &luma.view,
            chroma: &chroma.view,
        });
    }
    // SAFETY: as the caller promises.
    let (cb, cr) = unsafe {
        (
            plane_texture(cb, Component::Cb, "cb", context_id)?,
            plane_texture(cr, Component::Cr, "cr", context_id)?,
        )
    };
    Ok(TexturePicture::Planes([&luma.view, &cb.view, &cr.view]))
}

/// Splits a frame into packets of at most `max_packet_bytes` bytes, at the
/// boundaries of its blocks, and stores how many in `*count`. With `packets`
/// not `NULL`, also where each starts in the frame and its size, in order;
/// with fewer than `*count` places there (`capacity`), nothing is written to
/// `packets` and the result is `EMBERWAVE_STATUS_BUFFER_TOO_SMALL`. The first
/// packet starts with the start of frame header. A block larger than
/// `max_packet_bytes` gets a packet of its own, as does the rest of a frame
/// from a malformed block on, so a packet can be larger. A decoder takes the
/// packets in any order.
///
/// # Safety
///
/// `frame` points to `size` readable bytes (or is `NULL` with `size` 0),
/// `packets` is `NULL` or points to `capacity` `EmberwavePacket`s that may be
/// written, and `count` points to a `size_t`; neither `packets` nor `count`
/// overlaps the frame.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn emberwave_frame_packets(
    frame: *const u8,
    size: usize,
    max_packet_bytes: usize,
    packets: *mut EmberwavePacket,
    capacity: usize,
    count: *mut usize,
) -> EmberwaveStatus {
    run(|| {
        // SAFETY: as the caller promises.
        unsafe { output(count, "count", 0) }?;
        if max_packet_bytes == 0 {
            return Err(Failure::argument("max_packet_bytes is 0"));
        }
        // Worked out before anything is written, so that no borrow of the
        // frame is alive while the results are.
        let described: Vec<EmberwavePacket> = {
            // SAFETY: as the caller promises.
            let bytes = unsafe { input(frame, size) }?;
            encode::packets(bytes, max_packet_bytes)
                .iter()
                .map(|packet| EmberwavePacket {
                    offset: packet.as_ptr() as usize - bytes.as_ptr() as usize,
                    size: packet.len(),
                })
                .collect()
        };
        // SAFETY: as the caller promises.
        unsafe { count.write(described.len()) };
        if packets.is_null() {
            return Ok(());
        }
        if capacity < described.len() {
            return Err(Failure(
                EmberwaveStatus::BufferTooSmall,
                format!(
                    "capacity is {capacity}, less than the {} packets of the frame",
                    described.len()
                ),
            ));
        }
        for (i, packet) in described.into_iter().enumerate() {
            // SAFETY: i is below capacity, which the caller promises.
            unsafe { packets.add(i).write(packet) };
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What programs built with the header of 0.17 pass as `struct_size`, on
    /// 64-bit systems: these sizes may never grow (decision D69).
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn the_first_sizes_of_the_structs_stay() {
        assert_eq!(EmberwaveContextOptions::FIRST_SIZE, 12);
        assert_eq!(EmberwaveStreamInfo::FIRST_SIZE, 36);
        assert_eq!(EmberwaveFrameInfo::FIRST_SIZE, 24);
        assert_eq!(EmberwaveColor::FIRST_SIZE, 16);
        assert_eq!(EmberwaveSignalling::FIRST_SIZE, 24);
        assert_eq!(EmberwaveVulkanInstance::FIRST_SIZE, 40);
        assert_eq!(EmberwaveVulkanDevice::FIRST_SIZE, 80);
        assert_eq!(EmberwaveVulkanImage::FIRST_SIZE, 48);
        assert_eq!(EmberwaveVulkanSync::FIRST_SIZE, 40);
        assert_eq!(EmberwaveD3D12Sync::FIRST_SIZE, 40);
        assert_eq!(EmberwaveContextInfo::FIRST_SIZE, 24);
        assert_eq!(EmberwaveReception::FIRST_SIZE, 16);
    }

    #[test]
    fn a_panic_on_a_lost_device_is_reported_as_the_loss() {
        let mut context = std::ptr::null_mut();
        // SAFETY: NULL options and a pointer to store the context.
        if unsafe { emberwave_context_create(std::ptr::null(), &mut context) }
            != EmberwaveStatus::Ok
        {
            assert!(
                std::env::var_os("EMBERWAVE_REQUIRE_GPU").is_none_or(|value| value.is_empty()),
                "no GPU"
            );
            return;
        }
        let mut decoder = std::ptr::null_mut();
        // SAFETY: a live context, and pointers to store results; the device
        // is destroyed as wgpu does when a GPU goes away.
        unsafe {
            let status =
                emberwave_decoder_create(context, 64, 64, EMBERWAVE_CHROMA_420, &mut decoder);
            assert_eq!(status, EmberwaveStatus::Ok);
            assert_eq!(lost(decoder), None);
            (*context).context.device().destroy();
        }

        // Decoding finds the device lost.
        let mut y = vec![0u8; 64 * 64];
        let mut cb = vec![0u8; 32 * 32];
        let mut cr = vec![0u8; 32 * 32];
        let plane = |bytes: &mut Vec<u8>, stride| EmberwavePlane {
            data: bytes.as_mut_ptr(),
            stride,
            size: bytes.len(),
        };
        // SAFETY: a live decoder, and planes as large as their strides say.
        let status = unsafe {
            emberwave_decoder_decode_yuv(
                decoder,
                plane(&mut y, 64),
                plane(&mut cb, 32),
                plane(&mut cr, 32),
            )
        };
        assert_eq!(status, EmberwaveStatus::DeviceLost);
        // SAFETY: a live decoder.
        assert!(unsafe { lost(decoder) }.is_some());

        // So does making another decoder on the context, which panicked
        // (issue #35).
        let mut other = std::ptr::null_mut();
        // SAFETY: a live context, and a pointer to store the decoder.
        let status =
            unsafe { emberwave_decoder_create(context, 64, 64, EMBERWAVE_CHROMA_420, &mut other) };
        assert_eq!(status, EmberwaveStatus::DeviceLost);
        assert!(other.is_null());

        // What wgpu does when the device fails while it is waited for.
        let status = run_or_lost(
            || panic!("the device failed while it was waited for"),
            // SAFETY: a live decoder.
            || unsafe { lost(decoder) },
        );
        assert_eq!(status, EmberwaveStatus::DeviceLost);
        // SAFETY: a static C string.
        let message = unsafe { std::ffi::CStr::from_ptr(emberwave_last_error()) };
        assert!(message.to_string_lossy().contains("lost"), "{message:?}");

        // A panic with a working device stays an internal error.
        assert_eq!(
            run_or_lost(|| panic!("a bug"), || None),
            EmberwaveStatus::Internal
        );

        // SAFETY: both live, destroyed once.
        unsafe {
            emberwave_decoder_destroy(decoder);
            emberwave_context_destroy(context);
        }
    }

    #[test]
    fn an_encoder_reports_a_lost_device_as_the_loss() {
        let mut context = std::ptr::null_mut();
        // SAFETY: NULL options and a pointer to store the context.
        if unsafe { emberwave_context_create(std::ptr::null(), &mut context) }
            != EmberwaveStatus::Ok
        {
            assert!(
                std::env::var_os("EMBERWAVE_REQUIRE_GPU").is_none_or(|value| value.is_empty()),
                "no GPU"
            );
            return;
        }
        let mut encoder = std::ptr::null_mut();
        let create = |encoder: &mut *mut EmberwaveEncoder| {
            // SAFETY: a live context, NULL signalling and a pointer to store
            // the encoder.
            unsafe {
                emberwave_encoder_create(
                    context,
                    64,
                    32,
                    EMBERWAVE_CHROMA_420,
                    std::ptr::null(),
                    encoder,
                )
            }
        };
        assert_eq!(create(&mut encoder), EmberwaveStatus::Ok);
        // SAFETY: a live context; the device is destroyed as wgpu does when
        // a GPU goes away.
        unsafe { (*context).context.device().destroy() };

        let planes = [vec![128u8; 64 * 32], vec![128; 32 * 16], vec![128; 32 * 16]];
        let source = |plane: &Vec<u8>, stride| EmberwaveSourcePlane {
            data: plane.as_ptr(),
            stride,
            size: plane.len(),
        };
        let mut frame = vec![0u8; 10_000];
        let mut size = 0;
        // SAFETY: a live encoder, planes of its sizes and a frame of 10_000
        // bytes.
        let status = unsafe {
            emberwave_encoder_encode(
                encoder,
                source(&planes[0], 64),
                source(&planes[1], 32),
                source(&planes[2], 32),
                frame.as_mut_ptr(),
                frame.len(),
                &mut size,
            )
        };
        assert_eq!(status, EmberwaveStatus::DeviceLost);
        // SAFETY: a live encoder.
        assert!(unsafe { encoder_lost(encoder) }.is_some());
        // What wgpu does when the device fails while it is waited for: the
        // panic of an encode is the loss.
        let status = run_or_lost(
            || panic!("the device failed while it was waited for"),
            // SAFETY: a live encoder.
            || unsafe { encoder_lost(encoder) },
        );
        assert_eq!(status, EmberwaveStatus::DeviceLost);
        // So does making another encoder on the context.
        let mut other = std::ptr::null_mut();
        assert_eq!(create(&mut other), EmberwaveStatus::DeviceLost);
        assert!(other.is_null());

        // SAFETY: both live, destroyed once.
        unsafe {
            emberwave_encoder_destroy(encoder);
            emberwave_context_destroy(context);
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_plane_texture_the_app_may_write_takes_stores() {
        // tests/metal.rs sees the same planes either way: this pins that the
        // app's plane textures with MTLTextureUsageShaderWrite take the stores
        // where the decoder stores (decision D52), and the others the copies.
        use objc2::runtime::ProtocolObject;
        use objc2_metal::{MTLDevice, MTLPixelFormat, MTLTextureDescriptor, MTLTextureUsage};

        let mut context = std::ptr::null_mut();
        // SAFETY: NULL options and a pointer to store the context in.
        if unsafe { emberwave_context_create(std::ptr::null(), &mut context) }
            != EmberwaveStatus::Ok
        {
            return;
        }
        // SAFETY: live objects, and pointers to store results in.
        unsafe {
            let device = emberwave_context_metal_device(context);
            if !device.is_null() {
                let device: &ProtocolObject<dyn MTLDevice> = &*device.cast();
                let mut decoder = std::ptr::null_mut();
                assert_eq!(
                    emberwave_decoder_create(context, 64, 32, EMBERWAVE_CHROMA_420, &mut decoder),
                    EmberwaveStatus::Ok
                );
                let stores = (*decoder).decoder.stores_planes();
                for (usage, storage) in [
                    (MTLTextureUsage::ShaderRead, false),
                    (
                        MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite,
                        stores,
                    ),
                ] {
                    let descriptor =
                        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                            MTLPixelFormat::R8Unorm,
                            64,
                            32,
                            false,
                        );
                    descriptor.setUsage(usage);
                    let metal = device
                        .newTextureWithDescriptor(&descriptor)
                        .expect("a texture");
                    let mut texture = std::ptr::null_mut();
                    assert_eq!(
                        emberwave_texture_from_metal_plane(
                            decoder,
                            EMBERWAVE_PLANE_Y,
                            objc2::rc::Retained::as_ptr(&metal).cast_mut().cast(),
                            &mut texture
                        ),
                        EmberwaveStatus::Ok
                    );
                    let wrapped = (*texture)
                        .texture
                        .usage()
                        .contains(wgpu::TextureUsages::STORAGE_BINDING);
                    assert_eq!(wrapped, storage, "{usage:?}");
                    emberwave_texture_destroy(texture);
                }
                emberwave_decoder_destroy(decoder);
            }
            emberwave_context_destroy(context);
        }
    }

    #[test]
    fn strict_webgpu_context_reports_r16_unsupported_while_r8_succeeds() {
        let mut options = GpuOptions::from_env().unwrap_or_default();
        options.strict_webgpu = true;
        let gpu_context = match GpuContext::new(&options) {
            Ok(context) => context,
            Err(_) => {
                assert!(
                    std::env::var_os("EMBERWAVE_REQUIRE_GPU").is_none_or(|value| value.is_empty()),
                    "no GPU"
                );
                return;
            }
        };
        let context = EmberwaveContext::boxed(gpu_context, false, false, false);

        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/noise_192x136_420.pwv1");
        let bytes = std::fs::read(&path).expect("testdata");
        let file = emberwave_core::bitstream::Pwv1File::parse(&bytes).expect("pwv1");
        let frame = file.frames().next().expect("frame").expect("valid frame");

        // SAFETY: `context` is a live boxed context and all pointers are valid.
        unsafe {
            let mut info = EmberwaveContextInfo::default();
            assert_eq!(
                emberwave_context_info(context, &mut info),
                EmberwaveStatus::Ok
            );
            assert_eq!(info.features & EMBERWAVE_CONTEXT_FEATURE_PLANE_R16, 0);

            let mut decoder = std::ptr::null_mut();
            assert_eq!(
                emberwave_decoder_create(context, 192, 136, EMBERWAVE_CHROMA_420, &mut decoder),
                EmberwaveStatus::Ok
            );

            let mut marker = 0u8;
            let mut r16_tex = std::ptr::from_mut(&mut marker).cast::<EmberwaveTexture>();
            assert_eq!(
                emberwave_texture_create_plane_with_format(
                    decoder,
                    EMBERWAVE_PLANE_Y,
                    EMBERWAVE_PLANE_FORMAT_R16,
                    &mut r16_tex
                ),
                EmberwaveStatus::Unsupported
            );
            assert!(r16_tex.is_null());

            let r8 = [EMBERWAVE_PLANE_Y, EMBERWAVE_PLANE_CB, EMBERWAVE_PLANE_CR].map(|plane| {
                let mut tex = std::ptr::null_mut();
                assert_eq!(
                    emberwave_texture_create_plane_with_format(
                        decoder,
                        plane,
                        EMBERWAVE_PLANE_FORMAT_R8,
                        &mut tex
                    ),
                    EmberwaveStatus::Ok
                );
                tex
            });

            assert_eq!(
                emberwave_decoder_push_packet(decoder, frame.as_ptr(), frame.len()),
                EmberwaveStatus::Ok
            );
            assert_eq!(
                emberwave_decoder_decode_plane_textures(decoder, r8[0], r8[1], r8[2]),
                EmberwaveStatus::Ok
            );

            for tex in r8 {
                emberwave_texture_destroy(tex);
            }
            emberwave_decoder_destroy(decoder);
            emberwave_context_destroy(context);
        }
    }

    #[test]
    fn the_version_ends_in_a_nul() {
        let version = emberwave_version();
        // SAFETY: a static string with a NUL at its end.
        let text = unsafe { std::ffi::CStr::from_ptr(version) };
        assert_eq!(text.to_str(), Ok(env!("CARGO_PKG_VERSION")));
    }

    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        all(windows, target_pointer_width = "64")
    ))]
    #[test]
    fn vulkan_instance_api_version_ignores_patch_field() {
        use ash::vk;

        let tegra_1_1 = vk::make_api_version(0, 1, 1, 178);
        assert!(super::vulkan::api_version_supports(
            vk::API_VERSION_1_1,
            tegra_1_1.min(vk::API_VERSION_1_3)
        ));
        assert!(super::vulkan::api_version_supports(
            vk::API_VERSION_1_3,
            tegra_1_1.min(vk::API_VERSION_1_3)
        ));
        assert!(!super::vulkan::api_version_supports(
            vk::API_VERSION_1_0,
            tegra_1_1.min(vk::API_VERSION_1_3)
        ));
        assert!(super::vulkan::api_version_supports(
            vk::API_VERSION_1_3,
            vk::make_api_version(0, 1, 3, 289).min(vk::API_VERSION_1_3)
        ));
        assert!(!super::vulkan::api_version_supports(
            vk::API_VERSION_1_1,
            vk::make_api_version(0, 1, 3, 289).min(vk::API_VERSION_1_3)
        ));
        assert!(!super::vulkan::api_version_supports(
            vk::make_api_version(1, 1, 3, 0),
            tegra_1_1.min(vk::API_VERSION_1_3)
        ));
    }

    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        all(windows, target_pointer_width = "64")
    ))]
    fn read_plane_texture_r8(context: &GpuContext, texture: &wgpu::Texture) -> Vec<u8> {
        let width = texture.width();
        let height = texture.height();
        let padded =
            width.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = context.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("test cached uma readback"),
            size: u64::from(padded) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = context
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            texture.size(),
        );
        context.queue().submit([encoder.finish()]);
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |res| res.expect("map"));
        context
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let mapped = slice.get_mapped_range().expect("mapped");
        mapped
            .chunks(padded as usize)
            .flat_map(|row| row[..width as usize].iter().copied())
            .collect()
    }

    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        all(windows, target_pointer_width = "64")
    ))]
    #[test]
    fn vulkan_cached_allocator_and_non_coherent_flush_work_end_to_end() {
        use emberwave_core::bitstream::{
            ChromaSubsampling, Component, FrameAssembler, FrameLayout,
        };
        use emberwave_core::gpu::{Decoder, GpuOptions};

        let mut options = GpuOptions::from_env().unwrap_or_default();
        options.backends = wgpu::Backends::VULKAN;
        let Ok(base) = GpuContext::new(&options) else {
            assert!(
                std::env::var_os("EMBERWAVE_REQUIRE_GPU").is_none_or(|v| v.is_empty()),
                "no GPU"
            );
            return;
        };
        let Some(alloc) = vulkan::VulkanCachedUmaAllocator::new_for_test(&base, true) else {
            return;
        };
        let alloc: std::sync::Arc<dyn emberwave_core::gpu::CachedUmaAllocator> =
            std::sync::Arc::new(alloc);

        // Direct buffer allocation, range merging/flush, and drop lifecycle works on any Vulkan GPU.
        let mut buf = alloc
            .allocate(
                "test cached uma",
                4096,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            )
            .expect("allocate cached buffer");
        buf.as_mut_bytes()[0..16].copy_from_slice(&[0x5Au8; 16]);
        buf.as_mut_bytes()[2048..2064].copy_from_slice(&[0xA5u8; 16]);
        buf.flush_ranges(&[(0, 16), (12, 8), (2048, 16), (0, 0)])
            .expect("flush non-coherent ranges");
        buf.buffer().destroy();
        drop(buf);

        // Full Decoder Stage 1 + Stage 2 pipeline runs whenever the adapter has `shares_uploads()`.
        if !base.shares_uploads() {
            return;
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/noise_192x136_420.pwv1");
        let bytes = std::fs::read(&path).expect("testdata");
        let file = emberwave_core::bitstream::Pwv1File::parse(&bytes).expect("pwv1");
        let frames: Vec<&[u8]> = file.frames().map(|r| r.expect("frame")).collect();

        // Build a > 64 KiB synthetic frame to exercise buffer growth & Stage 2 spill+grow.
        let mut enc = emberwave_core::encode::Encoder::new(
            512,
            288,
            ChromaSubsampling::Yuv420,
            emberwave_core::encode::Signalling::default(),
        )
        .expect("encoder");
        let mut s = 0xCAFE_BABEu32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as u8
        };
        let large_y: Vec<u8> = (0..512 * 288).map(|_| next()).collect();
        let large_c: Vec<u8> = (0..256 * 144).map(|_| next()).collect();
        let large_frame = enc
            .encode([&large_y, &large_c, &large_c], 4_000_000)
            .expect("encode large");
        assert!(large_frame.len() > 64 * 1024);

        for direct in [false, true] {
            let ctx = GpuContext::new(&options).expect("ctx");
            let test_alloc = std::sync::Arc::new(
                vulkan::VulkanCachedUmaAllocator::new_for_test(&ctx, true).unwrap(),
            );
            let ctx = ctx
                .with_cached_uma(test_alloc)
                .with_direct_uma_assembly(direct);
            let mut dec = Decoder::new(&ctx, 192, 136, ChromaSubsampling::Yuv420).expect("dec");
            let mut ref_dec =
                Decoder::new(&base, 192, 136, ChromaSubsampling::Yuv420).expect("ref_dec");

            // Ring wrapping (> 3 frames) with multi-span record pushing.
            let mut textures = Vec::new();
            let mut expected = Vec::new();
            for frame in frames.iter().cycle().take(7) {
                expected.push(ref_dec.decode(frame).expect("ref"));
                let ts =
                    Component::ALL.map(|c| dec.create_plane_texture(c).expect("plane texture"));
                let views = ts
                    .each_ref()
                    .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));
                dec.clear();
                let spans: Vec<&[u8]> = frame.chunks(1400).collect();
                dec.push_record_spans(&spans).expect("spans");
                dec.submit_assembled_to_plane_textures(views.each_ref())
                    .expect("submit");
                textures.push(ts);
            }
            ctx.device()
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            for (idx, (ts, want)) in textures.iter().zip(&expected).enumerate() {
                for (c, texture) in Component::ALL.into_iter().zip(ts) {
                    assert_eq!(
                        read_plane_texture_r8(&ctx, texture),
                        want.planes[c.index()].data,
                        "direct={direct} ring frame {idx} {c:?}"
                    );
                }
            }

            // Resize > 64 KiB and Stage 2 spill+grow.
            let mut large_dec =
                Decoder::new(&ctx, 512, 288, ChromaSubsampling::Yuv420).expect("large dec");
            let mut large_ref =
                Decoder::new(&base, 512, 288, ChromaSubsampling::Yuv420).expect("large ref");
            let want_large = large_ref.decode(&large_frame).expect("want large");
            assert_eq!(
                large_dec.decode(&large_frame).expect("got large 1"),
                want_large
            );
            assert_eq!(
                large_dec.decode(&large_frame).expect("got large 2"),
                want_large
            );

            // Concealment on partial frame.
            let layout = FrameLayout::new(192, 136, ChromaSubsampling::Yuv420).expect("layout");
            let mut conceal_dec =
                Decoder::new(&ctx, 192, 136, ChromaSubsampling::Yuv420).expect("conceal dec");
            conceal_dec.set_concealment(true);
            let _ = conceal_dec.decode(frames[0]).expect("full");
            let mut concealer = emberwave_core::cpu::Concealer::new();
            let mut asm = FrameAssembler::new(layout.clone());
            asm.push_packet(frames[0]).expect("cpu full");
            let _ = concealer.decode(&asm.frame(), false).expect("cpu conceal");
            let mut pos = 8usize;
            let mut last = 8usize;
            while pos + 8 <= frames[1].len() {
                let words = usize::from(
                    u16::from_le_bytes([frames[1][pos + 2], frames[1][pos + 3]]) & 0xfff,
                );
                last = pos;
                pos += words * 4;
            }
            let partial = &frames[1][..last];
            conceal_dec.clear();
            conceal_dec.push_packet(partial).expect("push partial");
            let got_conceal = conceal_dec.decode_assembled().expect("gpu conceal");
            let mut part_asm = FrameAssembler::new(layout);
            part_asm.push_packet(partial).expect("cpu partial");
            let want_conceal = concealer
                .decode(&part_asm.frame(), true)
                .expect("cpu partial conceal");
            for c in Component::ALL {
                assert_eq!(
                    got_conceal.planes[c.index()].data,
                    want_conceal.planes[c.index()].to_unorm8(),
                    "direct={direct} {c:?}"
                );
            }
        }
    }
}
