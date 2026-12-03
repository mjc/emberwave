// 32x32 interior-only full-detail level-0 luma inverse `@workgroup_size(128)`.
// Shared memory: `800` packed f16 pairs = `3,200` bytes (fits 5 workgroups in 16 KiB).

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

var<workgroup> smem: array<u32, 800>;

fn load_smem(idx: u32) -> vec2<f32> {
    return unpack2x16float(smem[idx]);
}

fn store_smem(idx: u32, v: vec2<f32>) {
    smem[idx] = pack2x16float(v);
}

struct Strip6x2 {
    r0: u32,
    r1: u32,
    r2: u32,
    r3: u32,
    r4: u32,
    r5: u32,
}

fn lift6x2_full(base0: u32, base1: u32) -> Strip6x2 {
    let p0 = load_smem(base0 + 0u);
    let p1 = load_smem(base0 + 1u);
    let p2 = load_smem(base0 + 2u);
    let p3 = load_smem(base0 + 3u);
    let p4 = load_smem(base0 + 4u);
    let p5 = load_smem(base0 + 5u);
    let p6 = load_smem(base0 + 6u);

    let q0 = load_smem(base1 + 0u);
    let q1 = load_smem(base1 + 1u);
    let q2 = load_smem(base1 + 2u);
    let q3 = load_smem(base1 + 3u);
    let q4 = load_smem(base1 + 4u);
    let q5 = load_smem(base1 + 5u);
    let q6 = load_smem(base1 + 6u);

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
    var v11 = vec2<f32>(p5.y, q5.y) * INV_K;
    var v12 = vec2<f32>(p6.x, q6.x) * K;
    let v13 = vec2<f32>(p6.y, q6.y) * INV_K;

    v2 = v2 - DELTA * (v1 + v3);
    v4 = v4 - DELTA * (v3 + v5);
    v6 = v6 - DELTA * (v5 + v7);
    v8 = v8 - DELTA * (v7 + v9);
    v10 = v10 - DELTA * (v9 + v11);
    v12 = v12 - DELTA * (v11 + v13);

    v3 = v3 - GAMMA * (v2 + v4);
    v5 = v5 - GAMMA * (v4 + v6);
    v7 = v7 - GAMMA * (v6 + v8);
    v9 = v9 - GAMMA * (v8 + v10);
    v11 = v11 - GAMMA * (v10 + v12);

    v4 = v4 - BETA * (v3 + v5);
    v6 = v6 - BETA * (v5 + v7);
    v8 = v8 - BETA * (v7 + v9);
    v10 = v10 - BETA * (v9 + v11);

    v5 = v5 - ALPHA * (v4 + v6);
    v7 = v7 - ALPHA * (v6 + v8);
    v9 = v9 - ALPHA * (v8 + v10);

    return Strip6x2(
        pack2x16float(v4),
        pack2x16float(v5),
        pack2x16float(v6),
        pack2x16float(v7),
        pack2x16float(v8),
        pack2x16float(v9),
    );
}

fn lift_full_vertical(z: u32, tile_x: i32, tile_y: i32, tid: u32) {
    if (tid < 100u) {
        let lqy = tid / 10u;
        let lqx = tid - lqy * 10u;
        let q = vec2<i32>((tile_x >> 2) + i32(lqx) - 1, (tile_y >> 2) + i32(lqy) - 1);
        let origins = tex.origin[z];
        let hl_o = vec2<i32>(i32(origins.y & 0xFFFFu), i32(origins.y >> 16u));
        let lh_o = vec2<i32>(i32(origins.z & 0xFFFFu), i32(origins.z >> 16u));
        let hh_o = vec2<i32>(i32(origins.w & 0xFFFFu), i32(origins.w >> 16u));
        let ll = textureLoad(ll_in, q, i32(z), 0);
        let hl = textureLoad(coded, hl_o + q, 0, 0);
        let lh = textureLoad(coded, lh_o + q, 0, 0);
        let hh = textureLoad(coded, hh_o + q, 0, 0);

        let x0 = lqx * 4u;
        let yp0 = lqy * 2u;
        let c0 = (x0 + 0u) * 20u + yp0;
        let c1 = (x0 + 1u) * 20u + yp0;
        let c2 = (x0 + 2u) * 20u + yp0;
        let c3 = (x0 + 3u) * 20u + yp0;
        store_smem(c0 + 0u, vec2<f32>(ll.x, lh.x));
        store_smem(c0 + 1u, vec2<f32>(ll.z, lh.z));
        store_smem(c1 + 0u, vec2<f32>(hl.x, hh.x));
        store_smem(c1 + 1u, vec2<f32>(hl.z, hh.z));
        store_smem(c2 + 0u, vec2<f32>(ll.y, lh.y));
        store_smem(c2 + 1u, vec2<f32>(ll.w, lh.w));
        store_smem(c3 + 0u, vec2<f32>(hl.y, hh.y));
        store_smem(c3 + 1u, vec2<f32>(hl.w, hh.w));
    }
    workgroupBarrier();

    var s0: Strip6x2;
    let active_v = tid < 120u;
    let cp0 = tid / 6u;
    let seg_v = tid - cp0 * 6u;
    if (active_v) {
        let yp = min(seg_v * 3u, 13u);
        s0 = lift6x2_full((cp0 * 2u) * 20u + yp, (cp0 * 2u + 1u) * 20u + yp);
    }
    workgroupBarrier();

    if (active_v) {
        if (seg_v < 5u) {
            let y0 = seg_v * 6u;
            smem[(y0 + 0u) * 20u + cp0] = s0.r0;
            smem[(y0 + 1u) * 20u + cp0] = s0.r1;
            smem[(y0 + 2u) * 20u + cp0] = s0.r2;
            smem[(y0 + 3u) * 20u + cp0] = s0.r3;
            smem[(y0 + 4u) * 20u + cp0] = s0.r4;
            smem[(y0 + 5u) * 20u + cp0] = s0.r5;
        } else {
            smem[30u * 20u + cp0] = s0.r4;
            smem[31u * 20u + cp0] = s0.r5;
        }
    }
    workgroupBarrier();
}

fn lift_full_horiz_row8(tid: u32) -> mat2x4<f32> {
    let row = tid >> 2u;
    let seg_h = tid & 3u;
    let base = row * 20u + seg_h * 4u;
    let p0 = load_smem(base + 0u);
    let p1 = load_smem(base + 1u);
    let p2 = load_smem(base + 2u);
    let p3 = load_smem(base + 3u);
    let p4 = load_smem(base + 4u);
    let p5 = load_smem(base + 5u);
    let p6 = load_smem(base + 6u);
    let p7 = load_smem(base + 7u);

    let v1 = p0.y * INV_K;
    var v2 = p1.x * K;
    var v3 = p1.y * INV_K;
    var v4 = p2.x * K;
    var v5 = p2.y * INV_K;
    var v6 = p3.x * K;
    var v7 = p3.y * INV_K;
    var v8 = p4.x * K;
    var v9 = p4.y * INV_K;
    var v10 = p5.x * K;
    var v11 = p5.y * INV_K;
    var v12 = p6.x * K;
    var v13 = p6.y * INV_K;
    var v14 = p7.x * K;
    let v15 = p7.y * INV_K;

    v2 = v2 - DELTA * (v1 + v3);
    v4 = v4 - DELTA * (v3 + v5);
    v6 = v6 - DELTA * (v5 + v7);
    v8 = v8 - DELTA * (v7 + v9);
    v10 = v10 - DELTA * (v9 + v11);
    v12 = v12 - DELTA * (v11 + v13);
    v14 = v14 - DELTA * (v13 + v15);

    v3 = v3 - GAMMA * (v2 + v4);
    v5 = v5 - GAMMA * (v4 + v6);
    v7 = v7 - GAMMA * (v6 + v8);
    v9 = v9 - GAMMA * (v8 + v10);
    v11 = v11 - GAMMA * (v10 + v12);
    v13 = v13 - GAMMA * (v12 + v14);

    v4 = v4 - BETA * (v3 + v5);
    v6 = v6 - BETA * (v5 + v7);
    v8 = v8 - BETA * (v7 + v9);
    v10 = v10 - BETA * (v9 + v11);
    v12 = v12 - BETA * (v11 + v13);

    v5 = v5 - ALPHA * (v4 + v6);
    v7 = v7 - ALPHA * (v6 + v8);
    v9 = v9 - ALPHA * (v8 + v10);
    v11 = v11 - ALPHA * (v10 + v12);

    return mat2x4<f32>(
        vec4<f32>(v4, v5, v6, v7),
        vec4<f32>(v8, v9, v10, v11),
    );
}

fn finish_ll_out_full(z: u32, tile_x: u32, tile_y: u32, tid: u32) {
    let qrow = tid >> 3u;
    let seg = tid & 7u;
    let base0 = (qrow * 2u) * 20u + seg * 2u;
    let base1 = base0 + 20u;
    let p0 = load_smem(base0 + 0u);
    let p1 = load_smem(base0 + 1u);
    let p2 = load_smem(base0 + 2u);
    let p3 = load_smem(base0 + 3u);
    let p4 = load_smem(base0 + 4u);
    let p5 = load_smem(base0 + 5u);

    let q0 = load_smem(base1 + 0u);
    let q1 = load_smem(base1 + 1u);
    let q2 = load_smem(base1 + 2u);
    let q3 = load_smem(base1 + 3u);
    let q4 = load_smem(base1 + 4u);
    let q5 = load_smem(base1 + 5u);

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

    let qx = (tile_x >> 1u) + seg * 2u;
    let qy = (tile_y >> 1u) + qrow;
    textureStore(ll_out, vec2<u32>(qx, qy), i32(z), vec4<f32>(v4.x, v5.x, v4.y, v5.y));
    textureStore(ll_out, vec2<u32>(qx + 1u, qy), i32(z), vec4<f32>(v6.x, v7.x, v6.y, v7.y));
}

fn lift_full_tile_row8(tile_x: i32, tile_y: i32, tid: u32) -> mat2x4<f32> {
    lift_full_vertical(0u, tile_x, tile_y, tid);
    return lift_full_horiz_row8(tid);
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
    let packed_id = tile_ids[wg.y];
    let tile_ix = packed_id & 0xFFFu;
    let tile_iy = (packed_id >> 16u) & 0x1FFu;
    let half = ((packed_id >> 15u) & 1u) | wg.x;
    let tile_x = i32(tile_ix * 64u + half * 32u);
    let tile_y = i32(tile_iy * 32u);

    let px = lift_full_tile_row8(tile_x, tile_y, tid);
    let row = tid >> 2u;
    let seg_h = tid & 3u;
    let comp = params.comps[0];
    let word_x = (u32(tile_x) + seg_h * 8u) >> 2u;
    let off = comp.image_offset + (u32(tile_y) + row) * comp.image_stride + word_x;
    packed[off] = pack_unorm8_4(px[0]);
    packed[off + 1u] = pack_unorm8_4(px[1]);
}

@compute @workgroup_size(128)
fn main_l1_mixed(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let packed_id = tile_ids[wg.y];
    let tile_ix = packed_id & 0xFFFu;
    let tile_iy = (packed_id >> 16u) & 0x1FFu;
    let half = ((packed_id >> 15u) & 1u) | wg.x;
    let z = (packed_id >> 28u) & 3u;
    let comp = params.comps[z];
    let tile_x = i32(tile_ix * 64u + half * 32u);
    let tile_y = i32(tile_iy * 32u);

    lift_full_vertical(z, tile_x, tile_y, tid);
    if (comp.is_plane == 1u) {
        let px = lift_full_horiz_row8(tid);
        let row = tid >> 2u;
        let seg_h = tid & 3u;
        let word_x = (u32(tile_x) + seg_h * 8u) >> 2u;
        let off = comp.image_offset + (u32(tile_y) + row) * comp.image_stride + word_x;
        packed[off] = pack_unorm8_4(px[0]);
        packed[off + 1u] = pack_unorm8_4(px[1]);
        return;
    }
    finish_ll_out_full(z, u32(tile_x), u32(tile_y), tid);
}
