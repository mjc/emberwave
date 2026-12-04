// Stage: concealment of missing detail blocks on the fast quad/atlas path.
//
// Reads the coarsest level from `pyramid` and `last` just like `conceal.wgsl`,
// and clears moved missing blocks through `commit_4x2` (into `quads_*` or the
// `coded_f16`/`coded_f32` atlas) and `pyramid` when a band stays scalar.

struct BandInfo {
    first_block: u32,
    blocks_x: u32,
    width: u32,
    height: u32,
    dst_offset: u32,
    level: u32,
    component: u32,
    format: u32,
    pyramid_offset: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

struct DequantParams {
    band_count: u32,
    block_count: u32,
    grid_width: u32,
    conceal: u32,
    bands: array<BandInfo, 48>,
}

struct ConcealParams {
    pyramid_offset: vec4<u32>,
    last_offset: vec4<u32>,
    coarse_width: u32,
    coarse_height: u32,
    threshold: f32,
}

@group(0) @binding(0) var<storage, read> block_offsets: array<u32>;
@group(0) @binding(1) var<storage, read_write> pyramid: array<f32>;
@group(0) @binding(2) var<uniform> params: DequantParams;
@group(0) @binding(3) var<uniform> conceal: ConcealParams;
@group(0) @binding(4) var<storage, read> last: array<f32>;
@group(0) @binding(7) var<storage, read_write> quads_f16: array<u32>;
@group(0) @binding(8) var<storage, read_write> quads_f32: array<f32>;

const MISSING_BLOCK: u32 = 0xffffffffu;
const BLOCK_SIZE: u32 = 32u;
const COARSEST_LEVEL: u32 = 4u;

var<workgroup> shared_offset: u32;
var<workgroup> largest: atomic<u32>;
var<workgroup> moved: u32;

fn pyramid_store(band: BandInfo, x: u32, y: u32, value: f32) {
    if (x < band.width && y < band.height) {
        pyramid[band.pyramid_offset + y * band.width + x] = value;
    }
}

fn quad_store(band: BandInfo, x: u32, y: u32, value: f32) {
    if (x >= band.width || y >= band.height) {
        return;
    }
    let qx = x >> 1u;
    let qy = y >> 1u;
    let qstride = band.width >> 1u;
    if (band.format == 1u) {
        let word_index = band.dst_offset + (qy * qstride + qx) * 2u + (y & 1u);
        var pair = unpack2x16float(quads_f16[word_index]);
        if ((x & 1u) == 0u) {
            pair.x = value;
        } else {
            pair.y = value;
        }
        quads_f16[word_index] = pack2x16float(pair);
        return;
    }
    let base = band.dst_offset + (qy * qstride + qx) * 4u;
    let channel = ((y & 1u) << 1u) | (x & 1u);
    if (channel == 0u) { quads_f32[base] = value; }
    else if (channel == 1u) { quads_f32[base + 1u] = value; }
    else if (channel == 2u) { quads_f32[base + 2u] = value; }
    else { quads_f32[base + 3u] = value; }
}

fn write_quads_4x2(band: BandInfo, x0: u32, y0: u32, v0: f32, v1: f32, v2: f32, v3: f32, v4: f32, v5: f32, v6: f32, v7: f32) {
    let qy = y0 >> 1u;
    let qx = x0 >> 1u;
    let qstride = band.width >> 1u;
    if (band.format == 1u) {
        let word0 = band.dst_offset + (qy * qstride + qx) * 2u;
        let word1 = word0 + 2u;
        quads_f16[word0] = pack2x16float(vec2<f32>(v0, v2));
        quads_f16[word0 + 1u] = pack2x16float(vec2<f32>(v1, v3));
        quads_f16[word1] = pack2x16float(vec2<f32>(v4, v6));
        quads_f16[word1 + 1u] = pack2x16float(vec2<f32>(v5, v7));
        return;
    }
    let base0 = band.dst_offset + (qy * qstride + qx) * 4u;
    let base1 = base0 + 4u;
    quads_f32[base0] = v0;
    quads_f32[base0 + 1u] = v2;
    quads_f32[base0 + 2u] = v1;
    quads_f32[base0 + 3u] = v3;
    quads_f32[base1] = v4;
    quads_f32[base1 + 1u] = v6;
    quads_f32[base1 + 2u] = v5;
    quads_f32[base1 + 3u] = v7;
}
