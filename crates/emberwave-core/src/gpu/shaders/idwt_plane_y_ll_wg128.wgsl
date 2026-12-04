// 32x32 interior-only LL-only level-0 luma inverse `@workgroup_size(128)`.
//
// Disjoint `smem_in` (800 B) + `smem_out` (1,280 B) = `2,080` bytes total
// (fits 7 workgroups in 16 KiB) with only 2 workgroup barriers and 32-bit
// aligned packed f16 pair loads/stores throughout.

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

@group(0) @binding(1) var<storage, read_write> packed: array<u32>;
@group(0) @binding(2) var<uniform> params: LevelParams;
@group(0) @binding(9) var<storage, read> tile_ids: array<u32>;
@group(0) @binding(11) var ll_in: texture_2d_array<f32>;
@group(0) @binding(12) var ll_out: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(13) var<uniform> tex: TexLevelParams;

const ALPHA: f32 = -1.586134342059924;
const BETA: f32 = -0.052980118572961;
const GAMMA: f32 = 0.882911075530934;
const K: f32 = 1.230174104914001;
const DC_SHIFT: f32 = 0.5;

// 20 even cols x 10 even y-pairs = 200 packed f16 pairs (800 bytes).
var<workgroup> smem_in: array<u32, 200>;
// 32 rows x 10 even x-pairs = 320 packed f16 pairs (1,280 bytes).
var<workgroup> smem_out: array<u32, 320>;

fn load_in(idx: u32) -> vec2<f32> {
    return unpack2x16float(smem_in[idx]);
}

fn store_in(idx: u32, v: vec2<f32>) {
    smem_in[idx] = pack2x16float(v);
}

fn load_out(idx: u32) -> vec2<f32> {
    return unpack2x16float(smem_out[idx]);
}

fn store_out(idx: u32, v: vec2<f32>) {
    smem_out[idx] = pack2x16float(v);
}

fn lift_ll_vertical(z: u32, tile_x: i32, tile_y: i32, tid: u32) {
    if (tid < 100u) {
        let lqy = tid / 10u;
        let lqx = tid - lqy * 10u;
        let q = vec2<i32>((tile_x >> 2) + i32(lqx) - 1, (tile_y >> 2) + i32(lqy) - 1);
        let ll = textureLoad(ll_in, q, i32(z), 0);
        let c0 = (lqx * 2u) * 10u + lqy;
        store_in(c0, vec2<f32>(ll.x, ll.z));
        store_in(c0 + 10u, vec2<f32>(ll.y, ll.w));
    }
    workgroupBarrier();

    // Pass 1: vertical LL lift (10 even col-pairs x 8 segments of 4 rows = 80 threads).
    if (tid < 80u) {
        let cp = tid >> 3u;
        let seg = tid & 7u;
        let base0 = (cp * 2u) * 10u + seg;
        let base1 = base0 + 10u;
        let p0 = load_in(base0 + 0u);
        let p1 = load_in(base0 + 1u);
        let p2 = load_in(base0 + 2u);
        let q0 = load_in(base1 + 0u);
        let q1 = load_in(base1 + 1u);
        let q2 = load_in(base1 + 2u);

        let e0 = vec2<f32>(p0.y, q0.y) * K;
        var e1 = vec2<f32>(p1.x, q1.x) * K;
        var e2 = vec2<f32>(p1.y, q1.y) * K;
        var e3 = vec2<f32>(p2.x, q2.x) * K;
        let e4 = vec2<f32>(p2.y, q2.y) * K;

        let o0 = -GAMMA * (e0 + e1);
        var o1 = -GAMMA * (e1 + e2);
        var o2 = -GAMMA * (e2 + e3);
        let o3 = -GAMMA * (e3 + e4);

        e1 = e1 - BETA * (o0 + o1);
        e2 = e2 - BETA * (o1 + o2);
        e3 = e3 - BETA * (o2 + o3);

        o1 = o1 - ALPHA * (e1 + e2);
        o2 = o2 - ALPHA * (e2 + e3);

        let y0 = seg * 4u;
        store_out((y0 + 0u) * 10u + cp, e1);
        store_out((y0 + 1u) * 10u + cp, o1);
        store_out((y0 + 2u) * 10u + cp, e2);
        store_out((y0 + 3u) * 10u + cp, o2);
    }
    workgroupBarrier();
}

fn lift_ll_horiz_row8(tid: u32) -> mat2x4<f32> {
    // Pass 2: horizontal LL lift (32 rows x 4 segments of 8 pixels = 128 threads).
    let row = tid >> 2u;
    let seg = tid & 3u;
    let base = row * 10u + seg * 2u;
    let p0 = load_out(base + 0u);
    let p1 = load_out(base + 1u);
    let p2 = load_out(base + 2u);
    let p3 = load_out(base + 3u);

    let e0 = p0.y * K;
    var e1 = p1.x * K;
    var e2 = p1.y * K;
    var e3 = p2.x * K;
    var e4 = p2.y * K;
    var e5 = p3.x * K;
    let e6 = p3.y * K;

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

    return mat2x4<f32>(
        vec4<f32>(e1, o1, e2, o2),
        vec4<f32>(e3, o3, e4, o4),
    );
}

fn lift_ll_tile_row8(tile_x: i32, tile_y: i32, tid: u32) -> mat2x4<f32> {
    lift_ll_vertical(0u, tile_x, tile_y, tid);
    return lift_ll_horiz_row8(tid);
}

fn finish_ll_out_ll(z: u32, tile_x: u32, tile_y: u32, tid: u32) {
    let qrow = tid >> 3u;
    let seg = tid & 7u;
    let base0 = (qrow * 2u) * 10u + seg;
    let base1 = base0 + 10u;
    let p0 = load_out(base0 + 0u);
    let p1 = load_out(base0 + 1u);
    let p2 = load_out(base0 + 2u);
    let q0 = load_out(base1 + 0u);
    let q1 = load_out(base1 + 1u);
    let q2 = load_out(base1 + 2u);

    let e0 = vec2<f32>(p0.y, q0.y) * K;
    var e1 = vec2<f32>(p1.x, q1.x) * K;
    var e2 = vec2<f32>(p1.y, q1.y) * K;
    var e3 = vec2<f32>(p2.x, q2.x) * K;
    let e4 = vec2<f32>(p2.y, q2.y) * K;

    let o0 = -GAMMA * (e0 + e1);
    var o1 = -GAMMA * (e1 + e2);
    var o2 = -GAMMA * (e2 + e3);
    let o3 = -GAMMA * (e3 + e4);

    e1 = e1 - BETA * (o0 + o1);
    e2 = e2 - BETA * (o1 + o2);
    e3 = e3 - BETA * (o2 + o3);

    o1 = o1 - ALPHA * (e1 + e2);
    o2 = o2 - ALPHA * (e2 + e3);

    let qx = (tile_x >> 1u) + seg * 2u;
    let qy = (tile_y >> 1u) + qrow;
    textureStore(ll_out, vec2<u32>(qx, qy), i32(z), vec4<f32>(e1.x, o1.x, e1.y, o1.y));
    textureStore(ll_out, vec2<u32>(qx + 1u, qy), i32(z), vec4<f32>(e2.x, o2.x, e2.y, o2.y));
}

fn pack_unorm8_4(v: vec4<f32>) -> u32 {
    let p = vec4<u32>(round(clamp(v + vec4<f32>(DC_SHIFT), vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
    return p.x | (p.y << 8u) | (p.z << 16u) | (p.w << 24u);
}

@compute @workgroup_size(128)
fn main_packed(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let packed_id = tile_ids[tex.ll_end - 1u - wg.y];
    let tile_ix = packed_id & 0xFFFu;
    let tile_iy = (packed_id >> 16u) & 0x1FFu;
    let half = ((packed_id >> 15u) & 1u) | wg.x;
    let tile_x = i32(tile_ix * 64u + half * 32u);
    let tile_y = i32(tile_iy * 32u);

    let px = lift_ll_tile_row8(tile_x, tile_y, tid);
    let row = tid >> 2u;
    let seg = tid & 3u;
    let comp = params.comps[0];
    let word_x = (u32(tile_x) + seg * 8u) >> 2u;
    let off = comp.image_offset + (u32(tile_y) + row) * comp.image_stride + word_x;
    packed[off] = pack_unorm8_4(px[0]);
    packed[off + 1u] = pack_unorm8_4(px[1]);
}

@compute @workgroup_size(128)
fn main_l1_mixed(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let packed_id = tile_ids[tex.ll_end - 1u - wg.y];
    let tile_ix = packed_id & 0xFFFu;
    let tile_iy = (packed_id >> 16u) & 0x1FFu;
    let half = ((packed_id >> 15u) & 1u) | wg.x;
    let z = (packed_id >> 28u) & 3u;
    let comp = params.comps[z];
    let tile_x = i32(tile_ix * 64u + half * 32u);
    let tile_y = i32(tile_iy * 32u);

    lift_ll_vertical(z, tile_x, tile_y, tid);
    if (comp.is_plane == 1u) {
        let px = lift_ll_horiz_row8(tid);
        let row = tid >> 2u;
        let seg = tid & 3u;
        let word_x = (u32(tile_x) + seg * 8u) >> 2u;
        let off = comp.image_offset + (u32(tile_y) + row) * comp.image_stride + word_x;
        packed[off] = pack_unorm8_4(px[0]);
        packed[off + 1u] = pack_unorm8_4(px[1]);
        return;
    }
    finish_ll_out_ll(z, u32(tile_x), u32(tile_y), tid);
}
