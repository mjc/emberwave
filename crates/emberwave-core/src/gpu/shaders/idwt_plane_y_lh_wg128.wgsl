// 32x32 interior-only LH-only (LL + LH, zero HL/HH) texture inverse `@workgroup_size(128)`.
//
// In-place `smem` (`400` packed f16 pairs = `1,600` bytes) with `200` texture
// loads per tile (`100` LL + `100` LH), `80`-thread zero-overlap 4-row vertical
// lifting, and `128`-thread 8-pixel / 2-quad horizontal lifting.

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
@group(0) @binding(10) var coded: texture_2d_array<f32>;
@group(0) @binding(11) var ll_in: texture_2d_array<f32>;
@group(0) @binding(12) var ll_out: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(13) var<uniform> tex: TexLevelParams;

const ALPHA: f32 = -1.586134342059924;
const BETA: f32 = -0.052980118572961;
const GAMMA: f32 = 0.882911075530934;
const DELTA: f32 = 0.443506852043971;
const K: f32 = 1.230174104914001;
const INV_K: f32 = 0.8128930661159609;
const DC_SHIFT: f32 = 0.5;

// 20 even cols x 20 y-pairs = 400 packed f16 pairs (1,600 bytes).
// Reused after vertical lift for 32 rows x 10 even x-pairs (320 pairs).
var<workgroup> smem: array<u32, 400>;

fn load_smem(idx: u32) -> vec2<f32> {
    return unpack2x16float(smem[idx]);
}

fn store_smem(idx: u32, v: vec2<f32>) {
    smem[idx] = pack2x16float(v);
}

fn lift_lh_vertical(z: u32, tile_x: i32, tile_y: i32, tid: u32) {
    if (tid < 100u) {
        let lqy = tid / 10u;
        let lqx = tid - lqy * 10u;
        let q = vec2<i32>((tile_x >> 2) + i32(lqx) - 1, (tile_y >> 2) + i32(lqy) - 1);
        let lh_p = tex.origin[z].z;
        let lh_o = vec2<i32>(i32(lh_p & 0xFFFFu), i32(lh_p >> 16u));
        let ll = textureLoad(ll_in, q, i32(z), 0);
        let lh = textureLoad(coded, lh_o + q, 0, 0);
        let c0 = (lqx * 2u) * 20u + lqy * 2u;
        let c1 = c0 + 20u;
        store_smem(c0 + 0u, vec2<f32>(ll.x, lh.x));
        store_smem(c0 + 1u, vec2<f32>(ll.z, lh.z));
        store_smem(c1 + 0u, vec2<f32>(ll.y, lh.y));
        store_smem(c1 + 1u, vec2<f32>(ll.w, lh.w));
    }
    workgroupBarrier();

    // Pass 1: full vertical lift on 10 even col-pairs x 8 strips of 4 rows = 80 threads.
    var r0 = 0u;
    var r1 = 0u;
    var r2 = 0u;
    var r3 = 0u;
    let cp = tid >> 3u;
    let seg = tid & 7u;
    if (tid < 80u) {
        let c0 = (cp * 2u) * 20u + seg * 2u;
        let c1 = c0 + 20u;
        let p0 = load_smem(c0 + 0u);
        let p1 = load_smem(c0 + 1u);
        let p2 = load_smem(c0 + 2u);
        let p3 = load_smem(c0 + 3u);
        let p4 = load_smem(c0 + 4u);
        let p5 = load_smem(c0 + 5u);
        let q0 = load_smem(c1 + 0u);
        let q1 = load_smem(c1 + 1u);
        let q2 = load_smem(c1 + 2u);
        let q3 = load_smem(c1 + 3u);
        let q4 = load_smem(c1 + 4u);
        let q5 = load_smem(c1 + 5u);

        let v1 = vec2<f32>(p0.y, q0.y) * INV_K;
        var v2 = vec2<f32>(p1.x, q1.x) * K;
        var v3 = vec2<f32>(p1.y, q1.y) * INV_K;
        var v4 = vec2<f32>(p2.x, q2.x) * K;
        var v5 = vec2<f32>(p2.y, q2.y) * INV_K;
        var v6 = vec2<f32>(p3.x, q3.x) * K;
        var v7 = vec2<f32>(p3.y, q3.y) * INV_K;
        var v8 = vec2<f32>(p4.x, q4.x) * K;
        var v9 = vec2<f32>(p4.y, q4.y) * INV_K;
        var v10 = vec2<f32>(p5.x, q5.x) * K;
        let v11 = vec2<f32>(p5.y, q5.y) * INV_K;

        v2 = v2 - DELTA * (v1 + v3);
        v4 = v4 - DELTA * (v3 + v5);
        v6 = v6 - DELTA * (v5 + v7);
        v8 = v8 - DELTA * (v7 + v9);
        v10 = v10 - DELTA * (v9 + v11);

        v3 = v3 - GAMMA * (v2 + v4);
        v5 = v5 - GAMMA * (v4 + v6);
        v7 = v7 - GAMMA * (v6 + v8);
        v9 = v9 - GAMMA * (v8 + v10);

        v4 = v4 - BETA * (v3 + v5);
        v6 = v6 - BETA * (v5 + v7);
        v8 = v8 - BETA * (v7 + v9);

        v5 = v5 - ALPHA * (v4 + v6);
        v7 = v7 - ALPHA * (v6 + v8);

        r0 = pack2x16float(v4);
        r1 = pack2x16float(v5);
        r2 = pack2x16float(v6);
        r3 = pack2x16float(v7);
    }
    workgroupBarrier();

    if (tid < 80u) {
        let y0 = seg * 4u;
        smem[(y0 + 0u) * 10u + cp] = r0;
        smem[(y0 + 1u) * 10u + cp] = r1;
        smem[(y0 + 2u) * 10u + cp] = r2;
        smem[(y0 + 3u) * 10u + cp] = r3;
    }
    workgroupBarrier();
}

fn lift_lh_horiz_row8(tid: u32) -> mat2x4<f32> {
    let row = tid >> 2u;
    let seg = tid & 3u;
    let base = row * 10u + seg * 2u;
    let p0 = load_smem(base + 0u);
    let p1 = load_smem(base + 1u);
    let p2 = load_smem(base + 2u);
    let p3 = load_smem(base + 3u);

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

fn finish_ll_out_lh(z: u32, tile_x: u32, tile_y: u32, tid: u32) {
    let qrow = tid >> 3u;
    let seg = tid & 7u;
    let base0 = (qrow * 2u) * 10u + seg;
    let base1 = base0 + 10u;
    let p0 = load_smem(base0 + 0u);
    let p1 = load_smem(base0 + 1u);
    let p2 = load_smem(base0 + 2u);
    let q0 = load_smem(base1 + 0u);
    let q1 = load_smem(base1 + 1u);
    let q2 = load_smem(base1 + 2u);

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

    lift_lh_vertical(0u, tile_x, tile_y, tid);
    let px = lift_lh_horiz_row8(tid);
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

    lift_lh_vertical(z, tile_x, tile_y, tid);
    if (comp.is_plane == 1u) {
        let px = lift_lh_horiz_row8(tid);
        let row = tid >> 2u;
        let seg = tid & 3u;
        let word_x = (u32(tile_x) + seg * 8u) >> 2u;
        let off = comp.image_offset + (u32(tile_y) + row) * comp.image_stride + word_x;
        packed[off] = pack_unorm8_4(px[0]);
        packed[off + 1u] = pack_unorm8_4(px[1]);
        return;
    }
    finish_ll_out_lh(z, u32(tile_x), u32(tile_y), tid);
}
