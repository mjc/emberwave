// Dedicated interior-only LL-only level-0 luma inverse for YUV420 tiles
// whose detail bands are all absent and both 32x32 halves lie strictly inside
// the luma plane with a 4-sample apron.
//
// Packing compacted `shared_block` as `fp16` (`pack2x16float`, 3360 -> 1680
// bytes) and removing edge mirroring, boundary checks, and `coded` descriptor
// improves occupancy on mobile/Maxwell GPUs.

struct CompParams {
    band_offset: vec4<u32>,
    image_offset: u32,
    image_stride: u32,
    plane_width: u32,
    plane_height: u32,
    is_plane: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

struct LevelParams {
    band_width: u32,
    band_height: u32,
    image_width: u32,
    image_height: u32,
    comps: array<CompParams, 3>,
}

struct TexLevelParams {
    origin: array<vec4<u32>, 3>,
    ll_from_image: u32,
    ll_end: u32,
    pad1: u32,
    pad2: u32,
}

struct Quads4 {
    q0: vec4<f32>,
    q1: vec4<f32>,
    q2: vec4<f32>,
    q3: vec4<f32>,
}

@group(0) @binding(1) var<storage, read_write> packed: array<u32>;
@group(0) @binding(2) var<uniform> params: LevelParams;
@group(0) @binding(9) var<storage, read> tile_ids: array<u32>;
@group(0) @binding(11) var ll_in: texture_2d_array<f32>;
@group(0) @binding(13) var<uniform> tex: TexLevelParams;

const ALPHA: f32 = -1.586134342059924;
const BETA: f32 = -0.052980118572961;
const GAMMA: f32 = 0.882911075530934;
const K: f32 = 1.230174104914001;
const DC_SHIFT: f32 = 0.5;

// 20 rows x 21 compacted columns of fp16 pairs packed into u32 (1680 bytes).
const SHARED_STRIDE: u32 = 21u;
var<workgroup> shared_block: array<u32, 420>;

fn load_shared(row: u32, col: u32) -> vec2<f32> {
    return unpack2x16float(shared_block[row * SHARED_STRIDE + col]);
}

fn store_shared(row: u32, col: u32, v: vec2<f32>) {
    shared_block[row * SHARED_STRIDE + col] = pack2x16float(v);
}

fn unswizzle8x8(index: u32) -> vec2<u32> {
    let y = (index & 1u) | (((index >> 3u) & 3u) << 1u);
    let x = ((index >> 1u) & 3u) | (((index >> 5u) & 1u) << 2u);
    return vec2<u32>(x, y);
}

fn write_shared_4x4_ll(lqx: u32, lqy: u32, ll: vec4<f32>) {
    let xp0 = lqx * 2u;
    let xp1 = xp0 + 1u;
    let half_y0 = lqy * 2u;
    store_shared(xp0, half_y0 + 0u, vec2<f32>(ll.x, 0.0));
    store_shared(xp0, half_y0 + 1u, vec2<f32>(ll.z, 0.0));
    store_shared(xp1, half_y0 + 0u, vec2<f32>(ll.y, 0.0));
    store_shared(xp1, half_y0 + 1u, vec2<f32>(ll.w, 0.0));
}

fn inverse_transform8x2_ll(tid: u32) {
    let row = tid >> 2u;
    let c = tid & 3u;
    let x0 = c * 4u;

    let e0 = load_shared(row, x0 + 1u).x * K;
    var e1 = load_shared(row, x0 + 2u).x * K;
    var e2 = load_shared(row, x0 + 3u).x * K;
    var e3 = load_shared(row, x0 + 4u).x * K;
    var e4 = load_shared(row, x0 + 5u).x * K;
    var e5 = load_shared(row, x0 + 6u).x * K;
    let e6 = load_shared(row, x0 + 7u).x * K;

    let o0 = -GAMMA * (e0 + e1);
    var o1 = -GAMMA * (e1 + e2);
    var o2 = -GAMMA * (e2 + e3);
    var o3 = -GAMMA * (e3 + e4);
    var o4 = -GAMMA * (e4 + e5);
    let o5 = -GAMMA * (e5 + e6);

    e1 = e1 - BETA * (o0 + o1);
    e2 = e2 - BETA * (o1 + o2);
    e3 = e3 - BETA * (o2 + o3);
    e4 = e4 - BETA * (o3 + o4);
    e5 = e5 - BETA * (o4 + o5);

    o1 = o1 - ALPHA * (e1 + e2);
    o2 = o2 - ALPHA * (e2 + e3);
    o3 = o3 - ALPHA * (e3 + e4);
    o4 = o4 - ALPHA * (e4 + e5);

    workgroupBarrier();

    let dy0 = c * 4u;
    store_shared(dy0 + 0u, row, vec2<f32>(e1, o1));
    store_shared(dy0 + 1u, row, vec2<f32>(e2, o2));
    store_shared(dy0 + 2u, row, vec2<f32>(e3, o3));
    store_shared(dy0 + 3u, row, vec2<f32>(e4, o4));
}

fn inverse_transform4x2_ll(tid: u32) {
    if (tid >= 32u) {
        return;
    }
    let row = 16u + (tid >> 3u);
    let c = tid & 7u;
    let x0 = c * 2u;

    let e0 = load_shared(row, x0 + 1u).x * K;
    var e1 = load_shared(row, x0 + 2u).x * K;
    var e2 = load_shared(row, x0 + 3u).x * K;
    var e3 = load_shared(row, x0 + 4u).x * K;
    let e4 = load_shared(row, x0 + 5u).x * K;

    let o0 = -GAMMA * (e0 + e1);
    var o1 = -GAMMA * (e1 + e2);
    var o2 = -GAMMA * (e2 + e3);
    let o3 = -GAMMA * (e3 + e4);

    e1 = e1 - BETA * (o0 + o1);
    e2 = e2 - BETA * (o1 + o2);
    e3 = e3 - BETA * (o2 + o3);

    o1 = o1 - ALPHA * (e1 + e2);
    o2 = o2 - ALPHA * (e2 + e3);

    let dy0 = c * 2u;
    store_shared(dy0 + 0u, row, vec2<f32>(e1, o1));
    store_shared(dy0 + 1u, row, vec2<f32>(e2, o2));
}

fn inverse_transform8x2_cols_ll_raw(tid: u32) -> Quads4 {
    let row = tid >> 2u;
    let c = tid & 3u;
    let x0 = c * 4u;

    let e0 = load_shared(row, x0 + 1u) * K;
    var e1 = load_shared(row, x0 + 2u) * K;
    var e2 = load_shared(row, x0 + 3u) * K;
    var e3 = load_shared(row, x0 + 4u) * K;
    var e4 = load_shared(row, x0 + 5u) * K;
    var e5 = load_shared(row, x0 + 6u) * K;
    let e6 = load_shared(row, x0 + 7u) * K;

    let o0 = -GAMMA * (e0 + e1);
    var o1 = -GAMMA * (e1 + e2);
    var o2 = -GAMMA * (e2 + e3);
    var o3 = -GAMMA * (e3 + e4);
    var o4 = -GAMMA * (e4 + e5);
    let o5 = -GAMMA * (e5 + e6);

    e1 = e1 - BETA * (o0 + o1);
    e2 = e2 - BETA * (o1 + o2);
    e3 = e3 - BETA * (o2 + o3);
    e4 = e4 - BETA * (o3 + o4);
    e5 = e5 - BETA * (o4 + o5);

    o1 = o1 - ALPHA * (e1 + e2);
    o2 = o2 - ALPHA * (e2 + e3);
    o3 = o3 - ALPHA * (e3 + e4);
    o4 = o4 - ALPHA * (e4 + e5);

    let q0 = vec4<f32>(e1.x, o1.x, e1.y, o1.y);
    let q1 = vec4<f32>(e2.x, o2.x, e2.y, o2.y);
    let q2 = vec4<f32>(e3.x, o3.x, e3.y, o3.y);
    let q3 = vec4<f32>(e4.x, o4.x, e4.y, o4.y);
    return Quads4(q0, q1, q2, q3);
}

fn transpose_quads_4x4(c: u32, raw: Quads4) -> Quads4 {
    var q0 = raw.q0;
    var q1 = raw.q1;
    var q2 = raw.q2;
    var q3 = raw.q3;

    let b0 = (c & 1u) != 0u;
    let b1 = (c & 2u) != 0u;
    {
        let s0 = subgroupShuffleXor(select(q1, q0, b0), 1u);
        let s1 = subgroupShuffleXor(select(q3, q2, b0), 1u);
        if (b0) {
            q0 = s0;
            q2 = s1;
        } else {
            q1 = s0;
            q3 = s1;
        }
    }
    {
        let t0 = subgroupShuffleXor(select(q2, q0, b1), 2u);
        let t1 = subgroupShuffleXor(select(q3, q1, b1), 2u);
        if (b1) {
            q0 = t0;
            q1 = t1;
        } else {
            q2 = t0;
            q3 = t1;
        }
    }

    return Quads4(q0, q1, q2, q3);
}

fn pack_unorm8_4(v: vec4<f32>) -> u32 {
    let p = vec4<u32>(round(clamp(v + vec4<f32>(DC_SHIFT), vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
    return p.x | (p.y << 8u) | (p.z << 16u) | (p.w << 24u);
}

@compute @workgroup_size(64)
fn main_packed(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let packed_id = tile_ids[tex.ll_end - 1u - wg.y];
    let tile_ix = packed_id & 0xFFFu;
    let tile_iy = (packed_id >> 16u) & 0x1FFu;
    let tile_x = i32(tile_ix * 64u) + i32(wg.x) * 32;
    let tile_y = i32(tile_iy * 32u);

    let local_q = unswizzle8x8(tid);
    let has_apron = (tid < 20u) || (tid >= 32u && tid < 48u);
    var apron_x = 0u;
    var apron_y = 0u;
    if (tid < 20u) {
        apron_x = 8u + (tid & 1u);
        apron_y = tid >> 1u;
    } else if (tid >= 32u && tid < 48u) {
        let vi = tid - 32u;
        apron_x = vi >> 1u;
        apron_y = 8u + (vi & 1u);
    }

    let base_qx = (tile_x >> 2) - 1;
    let base_qy = (tile_y >> 2) - 1;
    let ll0 = textureLoad(ll_in, vec2<i32>(base_qx + i32(local_q.x), base_qy + i32(local_q.y)), 0, 0);
    var lla = vec4<f32>(0.0);
    if (has_apron) {
        lla = textureLoad(ll_in, vec2<i32>(base_qx + i32(apron_x), base_qy + i32(apron_y)), 0, 0);
    }
    write_shared_4x4_ll(local_q.x, local_q.y, ll0);
    if (has_apron) {
        write_shared_4x4_ll(apron_x, apron_y, lla);
    }
    workgroupBarrier();

    inverse_transform8x2_ll(tid);
    inverse_transform4x2_ll(tid);
    workgroupBarrier();

    let quads = inverse_transform8x2_cols_ll_raw(tid);
    let row = tid >> 2u;
    let c = tid & 3u;
    let word_x = (u32(tile_x) + 8u * c) >> 2u;
    let y0 = u32(tile_y) + 2u * row;
    let comp = params.comps[0];
    let off0 = comp.image_offset + y0 * comp.image_stride + word_x;
    let off1 = off0 + comp.image_stride;
    let q0 = quads.q0;
    let q1 = quads.q1;
    let q2 = quads.q2;
    let q3 = quads.q3;
    packed[off0] = pack_unorm8_4(vec4<f32>(q0.x, q0.y, q1.x, q1.y));
    packed[off0 + 1u] = pack_unorm8_4(vec4<f32>(q2.x, q2.y, q3.x, q3.y));
    packed[off1] = pack_unorm8_4(vec4<f32>(q0.z, q0.w, q1.z, q1.w));
    packed[off1 + 1u] = pack_unorm8_4(vec4<f32>(q2.z, q2.w, q3.z, q3.w));
}
