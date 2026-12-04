// 32x32 tile `@workgroup_size(128)` texture inverse for 128-wide non-subgroup
// GPUs with tight workgroup memory (such as PowerVR BXM-8-256, 16 KiB).
//
// Shared memory: `800` packed f16 pairs = `3,200` bytes (fits 5 workgroups in
// 16 KiB). Every load/store is 32-bit aligned.
//
// Entry points:
// - `main_packed`: level-1 mixed YUV420 (Y -> `ll_out`, Cb/Cr -> `packed`).
// - `main_ll_out`: `ll_out` only (level-1 YUV444 and coarse levels >= 2).
// - `main_plane`: plane-only (`packed`, level-0 YUV444).
// - `main_plane_y`: luma plane-only (`packed`, level-0 YUV420 masked/edge).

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

// 40 x 20 packed f16 pairs = 3,200 bytes (input: [x][yp], output: [y][xp]).
var<workgroup> smem: array<u32, 800>;

fn load_smem(idx: u32) -> vec2<f32> {
    return unpack2x16float(smem[idx]);
}

fn store_smem(idx: u32, v: vec2<f32>) {
    smem[idx] = pack2x16float(v);
}

fn mirror(index: i32, n: i32) -> i32 {
    var m = index;
    if (m < 0) {
        m = -m;
    }
    if (m > n - 1) {
        m = 2 * (n - 1) - m;
    }
    return clamp(m, 0, n - 1);
}

fn band_needed(band: u32, tile_mode: u32, mask: u32) -> bool {
    if (band == 0u || tile_mode == 0u) {
        return true;
    }
    if (tile_mode == 1u) {
        return false;
    }
    return ((mask >> (band - 1u)) & 1u) != 0u;
}

fn channel_of(texel: vec4<f32>, mx: i32, my: i32) -> f32 {
    let ch = (my & 1) * 2 + (mx & 1);
    if (ch == 0) { return texel.x; }
    if (ch == 1) { return texel.y; }
    if (ch == 2) { return texel.z; }
    return texel.w;
}

fn band_origin(z: u32, band: u32) -> u32 {
    let origins = tex.origin[z];
    if (band == 0u) { return origins.x; }
    if (band == 1u) { return origins.y; }
    if (band == 2u) { return origins.z; }
    return origins.w;
}

fn load_ll_quad(z: u32, qx: i32, qy: i32) -> vec4<f32> {
    if (tex.ll_from_image != 0u) {
        return textureLoad(ll_in, vec2<i32>(qx, qy), i32(z), 0);
    }
    let p = band_origin(z, 0u);
    return textureLoad(coded, vec2<i32>(i32(p & 0xFFFFu) + qx, i32(p >> 16u) + qy), 0, 0);
}

fn load_band_texel(z: u32, band: u32, qx: i32, qy: i32) -> vec4<f32> {
    if (band == 0u && tex.ll_from_image != 0u) {
        return textureLoad(ll_in, vec2<i32>(qx, qy), i32(z), 0);
    }
    let p = band_origin(z, band);
    return textureLoad(coded, vec2<i32>(i32(p & 0xFFFFu) + qx, i32(p >> 16u) + qy), 0, 0);
}

fn band_quad(z: u32, band: u32, qx: i32, qy: i32, tile_mode: u32, mask: u32) -> vec4<f32> {
    if (!band_needed(band, tile_mode, mask)) {
        return vec4<f32>(0.0);
    }
    let p = band_origin(z, band);
    return textureLoad(coded, vec2<i32>(i32(p & 0xFFFFu) + qx, i32(p >> 16u) + qy), 0, 0);
}

fn load_band_2x2(
    z: u32,
    band: u32,
    bx0: i32,
    bx1: i32,
    by0: i32,
    by1: i32,
    tile_mode: u32,
    mask: u32,
) -> vec4<f32> {
    if (!band_needed(band, tile_mode, mask)) {
        return vec4<f32>(0.0);
    }
    let qx0 = bx0 >> 1;
    let qx1 = bx1 >> 1;
    let qy0 = by0 >> 1;
    let qy1 = by1 >> 1;
    let t00 = load_band_texel(z, band, qx0, qy0);
    var t10 = t00;
    if (qx0 != qx1) { t10 = load_band_texel(z, band, qx1, qy0); }
    var t01 = t00;
    var t11 = t10;
    if (qy0 != qy1) {
        t01 = load_band_texel(z, band, qx0, qy1);
        t11 = t01;
        if (qx0 != qx1) { t11 = load_band_texel(z, band, qx1, qy1); }
    }
    return vec4<f32>(
        channel_of(t00, bx0, by0),
        channel_of(t10, bx1, by0),
        channel_of(t01, bx0, by1),
        channel_of(t11, bx1, by1),
    );
}

fn image_coeff(z: u32, ix: i32, iy: i32, tile_mode: u32, mask: u32) -> f32 {
    let mx = mirror(ix, i32(params.image_width));
    let my = mirror(iy, i32(params.image_height));
    let band = (u32(my & 1) << 1u) | u32(mx & 1);
    if (!band_needed(band, tile_mode, mask)) {
        return 0.0;
    }
    let bx = mx >> 1;
    let by = my >> 1;
    return channel_of(load_band_texel(z, band, bx >> 1, by >> 1), bx, by);
}

fn write_4x4(lqx: u32, lqy: u32, ll: vec4<f32>, hl: vec4<f32>, lh: vec4<f32>, hh: vec4<f32>) {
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

fn write_4x4_ll(lqx: u32, lqy: u32, ll: vec4<f32>) {
    let x0 = lqx * 4u;
    let yp0 = lqy * 2u;
    let c0 = (x0 + 0u) * 20u + yp0;
    let c2 = (x0 + 2u) * 20u + yp0;
    store_smem(c0 + 0u, vec2<f32>(ll.x, 0.0));
    store_smem(c0 + 1u, vec2<f32>(ll.z, 0.0));
    store_smem(c2 + 0u, vec2<f32>(ll.y, 0.0));
    store_smem(c2 + 1u, vec2<f32>(ll.w, 0.0));
}

fn write_4x4_lh(lqx: u32, lqy: u32, ll: vec4<f32>, lh: vec4<f32>) {
    let x0 = lqx * 4u;
    let yp0 = lqy * 2u;
    let c0 = (x0 + 0u) * 20u + yp0;
    let c2 = (x0 + 2u) * 20u + yp0;
    store_smem(c0 + 0u, vec2<f32>(ll.x, lh.x));
    store_smem(c0 + 1u, vec2<f32>(ll.z, lh.z));
    store_smem(c2 + 0u, vec2<f32>(ll.y, lh.y));
    store_smem(c2 + 1u, vec2<f32>(ll.w, lh.w));
}

fn cover_edge(lqx: u32, lqy: u32, z: u32, tile_x: i32, tile_y: i32, bw: i32, bh: i32, tile_mode: u32, mask: u32, ll_only: bool) {
    let qx = (tile_x >> 2) + i32(lqx) - 1;
    let qy = (tile_y >> 2) + i32(lqy) - 1;
    if (qx >= 0 && qy >= 0 && qx * 2 + 1 < bw && qy * 2 + 1 < bh) {
        let ll = load_ll_quad(z, qx, qy);
        if (ll_only) {
            write_4x4_ll(lqx, lqy, ll);
            return;
        }
        let hl = band_quad(z, 1u, qx, qy, tile_mode, mask);
        let lh = band_quad(z, 2u, qx, qy, tile_mode, mask);
        let hh = band_quad(z, 3u, qx, qy, tile_mode, mask);
        write_4x4(lqx, lqy, ll, hl, lh, hh);
        return;
    }
    let x0 = tile_x - 4 + i32(lqx) * 4;
    let y0 = tile_y - 4 + i32(lqy) * 4;
    let iw = i32(params.image_width);
    let ih = i32(params.image_height);
    let mx0 = mirror(x0 + 0, iw);
    let mx2 = mirror(x0 + 2, iw);
    let my0 = mirror(y0 + 0, ih);
    let my2 = mirror(y0 + 2, ih);
    if (ll_only) {
        if (((mx0 | mx2 | my0 | my2) & 1) == 0) {
            let ll = load_band_2x2(z, 0u, mx0 >> 1, mx2 >> 1, my0 >> 1, my2 >> 1, tile_mode, mask);
            write_4x4_ll(lqx, lqy, ll);
            return;
        }
        let c00 = image_coeff(z, x0 + 0, y0 + 0, tile_mode, mask);
        let c20 = image_coeff(z, x0 + 2, y0 + 0, tile_mode, mask);
        let c02 = image_coeff(z, x0 + 0, y0 + 2, tile_mode, mask);
        let c22 = image_coeff(z, x0 + 2, y0 + 2, tile_mode, mask);
        write_4x4_ll(lqx, lqy, vec4<f32>(c00, c20, c02, c22));
        return;
    }
    let mx1 = mirror(x0 + 1, iw);
    let mx3 = mirror(x0 + 3, iw);
    let my1 = mirror(y0 + 1, ih);
    let my3 = mirror(y0 + 3, ih);
    if (((mx0 | mx2 | my0 | my2) & 1) == 0 && (mx1 & mx3 & my1 & my3 & 1) == 1) {
        let ll = load_band_2x2(z, 0u, mx0 >> 1, mx2 >> 1, my0 >> 1, my2 >> 1, tile_mode, mask);
        let hl = load_band_2x2(z, 1u, mx1 >> 1, mx3 >> 1, my0 >> 1, my2 >> 1, tile_mode, mask);
        let lh = load_band_2x2(z, 2u, mx0 >> 1, mx2 >> 1, my1 >> 1, my3 >> 1, tile_mode, mask);
        let hh = load_band_2x2(z, 3u, mx1 >> 1, mx3 >> 1, my1 >> 1, my3 >> 1, tile_mode, mask);
        write_4x4(lqx, lqy, ll, hl, lh, hh);
        return;
    }
    let sx0 = lqx * 4u;
    let yp0 = lqy * 2u;
    for (var dx = 0u; dx < 4u; dx = dx + 1u) {
        let col = (sx0 + dx) * 20u + yp0;
        let a0 = image_coeff(z, x0 + i32(dx), y0 + 0, tile_mode, mask);
        let a1 = image_coeff(z, x0 + i32(dx), y0 + 1, tile_mode, mask);
        let a2 = image_coeff(z, x0 + i32(dx), y0 + 2, tile_mode, mask);
        let a3 = image_coeff(z, x0 + i32(dx), y0 + 3, tile_mode, mask);
        store_smem(col + 0u, vec2<f32>(a0, a1));
        store_smem(col + 1u, vec2<f32>(a2, a3));
    }
}

struct Strip6x2 {
    r0: u32,
    r1: u32,
    r2: u32,
    r3: u32,
    r4: u32,
    r5: u32,
}

fn pack_strip6(
    v4: vec2<f32>,
    v5: vec2<f32>,
    v6: vec2<f32>,
    v7: vec2<f32>,
    v8: vec2<f32>,
    v9: vec2<f32>,
) -> Strip6x2 {
    return Strip6x2(
        pack2x16float(v4),
        pack2x16float(v5),
        pack2x16float(v6),
        pack2x16float(v7),
        pack2x16float(v8),
        pack2x16float(v9),
    );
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

    return pack_strip6(v4, v5, v6, v7, v8, v9);
}

fn lift6x1_full(base0: u32) -> Strip6x2 {
    let p0 = load_smem(base0 + 0u);
    let p1 = load_smem(base0 + 1u);
    let p2 = load_smem(base0 + 2u);
    let p3 = load_smem(base0 + 3u);
    let p4 = load_smem(base0 + 4u);
    let p5 = load_smem(base0 + 5u);
    let p6 = load_smem(base0 + 6u);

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
    let v13 = p6.y * INV_K;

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

    return pack_strip6(
        vec2<f32>(v4, 0.0),
        vec2<f32>(v5, 0.0),
        vec2<f32>(v6, 0.0),
        vec2<f32>(v7, 0.0),
        vec2<f32>(v8, 0.0),
        vec2<f32>(v9, 0.0),
    );
}

fn lift6x2_ll_vert(base0: u32, base1: u32) -> Strip6x2 {
    let e0 = vec2<f32>(load_smem(base0 + 1u).x, load_smem(base1 + 1u).x) * K;
    var e1 = vec2<f32>(load_smem(base0 + 2u).x, load_smem(base1 + 2u).x) * K;
    var e2 = vec2<f32>(load_smem(base0 + 3u).x, load_smem(base1 + 3u).x) * K;
    var e3 = vec2<f32>(load_smem(base0 + 4u).x, load_smem(base1 + 4u).x) * K;
    var e4 = vec2<f32>(load_smem(base0 + 5u).x, load_smem(base1 + 5u).x) * K;
    let e5 = vec2<f32>(load_smem(base0 + 6u).x, load_smem(base1 + 6u).x) * K;

    let o0 = -GAMMA * (e0 + e1);
    var o1 = -GAMMA * (e1 + e2);
    var o2 = -GAMMA * (e2 + e3);
    var o3 = -GAMMA * (e3 + e4);
    let o4 = -GAMMA * (e4 + e5);

    e1 = e1 - BETA * (o0 + o1);
    e2 = e2 - BETA * (o1 + o2);
    e3 = e3 - BETA * (o2 + o3);
    e4 = e4 - BETA * (o3 + o4);

    o1 = o1 - ALPHA * (e1 + e2);
    o2 = o2 - ALPHA * (e2 + e3);
    o3 = o3 - ALPHA * (e3 + e4);

    return pack_strip6(e1, o1, e2, o2, e3, o3);
}

fn lift4x2_full_f32(base0: u32, base1: u32) -> mat2x4<f32> {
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

    return mat2x4<f32>(
        vec4<f32>(v4.x, v5.x, v4.y, v5.y),
        vec4<f32>(v6.x, v7.x, v6.y, v7.y),
    );
}

fn lift4x2_ll_f32(base0: u32, base1: u32) -> mat2x4<f32> {
    let e0 = vec2<f32>(load_smem(base0 + 1u).x, load_smem(base1 + 1u).x) * K;
    var e1 = vec2<f32>(load_smem(base0 + 2u).x, load_smem(base1 + 2u).x) * K;
    var e2 = vec2<f32>(load_smem(base0 + 3u).x, load_smem(base1 + 3u).x) * K;
    var e3 = vec2<f32>(load_smem(base0 + 4u).x, load_smem(base1 + 4u).x) * K;
    let e4 = vec2<f32>(load_smem(base0 + 5u).x, load_smem(base1 + 5u).x) * K;

    let o0 = -GAMMA * (e0 + e1);
    var o1 = -GAMMA * (e1 + e2);
    var o2 = -GAMMA * (e2 + e3);
    let o3 = -GAMMA * (e3 + e4);

    e1 = e1 - BETA * (o0 + o1);
    e2 = e2 - BETA * (o1 + o2);
    e3 = e3 - BETA * (o2 + o3);

    o1 = o1 - ALPHA * (e1 + e2);
    o2 = o2 - ALPHA * (e2 + e3);

    return mat2x4<f32>(
        vec4<f32>(e1.x, o1.x, e1.y, o1.y),
        vec4<f32>(e2.x, o2.x, e2.y, o2.y),
    );
}

fn fill_and_vertical(
    z: u32,
    tile_x: i32,
    tile_y: i32,
    iw: i32,
    ih: i32,
    tid: u32,
    tile_mode: u32,
    mask: u32,
    interior: bool,
    ll_only: bool,
    lh_only: bool,
    hl_only: bool,
) {
    if (tid < 100u) {
        let lqy = tid / 10u;
        let lqx = tid - lqy * 10u;
        if (interior) {
            let base_qx = (tile_x >> 2) - 1;
            let base_qy = (tile_y >> 2) - 1;
            let q = vec2<i32>(base_qx + i32(lqx), base_qy + i32(lqy));
            let ll = load_ll_quad(z, q.x, q.y);
            if (ll_only) {
                write_4x4_ll(lqx, lqy, ll);
            } else if (lh_only) {
                let lh_p = tex.origin[z].z;
                let lh_o = vec2<i32>(i32(lh_p & 0xFFFFu), i32(lh_p >> 16u));
                let lh = textureLoad(coded, lh_o + q, 0, 0);
                write_4x4_lh(lqx, lqy, ll, lh);
            } else {
                let origins = tex.origin[z];
                let hl_o = vec2<i32>(i32(origins.y & 0xFFFFu), i32(origins.y >> 16u));
                let lh_o = vec2<i32>(i32(origins.z & 0xFFFFu), i32(origins.z >> 16u));
                let hh_o = vec2<i32>(i32(origins.w & 0xFFFFu), i32(origins.w >> 16u));
                let all_bands = tile_mode == 0u;
                var hl = vec4<f32>(0.0);
                var lh = vec4<f32>(0.0);
                var hh = vec4<f32>(0.0);
                if (all_bands || ((mask & 1u) != 0u)) { hl = textureLoad(coded, hl_o + q, 0, 0); }
                if (all_bands || ((mask & 2u) != 0u)) { lh = textureLoad(coded, lh_o + q, 0, 0); }
                if (all_bands || ((mask & 4u) != 0u)) { hh = textureLoad(coded, hh_o + q, 0, 0); }
                write_4x4(lqx, lqy, ll, hl, lh, hh);
            }
        } else {
            let bw = i32(params.band_width);
            let bh = i32(params.band_height);
            cover_edge(lqx, lqy, z, tile_x, tile_y, bw, bh, tile_mode, mask, ll_only);
        }
    }
    workgroupBarrier();

    if (ll_only) {
        var r0 = 0u;
        var r1 = 0u;
        var r2 = 0u;
        var r3 = 0u;
        if (tid < 80u) {
            let cp = tid >> 2u;
            let seg = tid & 3u;
            let base = (cp * 2u) * 20u + seg * 4u;
            let e0 = load_smem(base + 1u).x * K;
            var e1 = load_smem(base + 2u).x * K;
            var e2 = load_smem(base + 3u).x * K;
            var e3 = load_smem(base + 4u).x * K;
            var e4 = load_smem(base + 5u).x * K;
            var e5 = load_smem(base + 6u).x * K;
            let e6 = load_smem(base + 7u).x * K;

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

            r0 = pack2x16float(vec2<f32>(e1, o1));
            r1 = pack2x16float(vec2<f32>(e2, o2));
            r2 = pack2x16float(vec2<f32>(e3, o3));
            r3 = pack2x16float(vec2<f32>(e4, o4));
        }
        workgroupBarrier();
        if (tid < 80u) {
            let cp = tid >> 2u;
            let y0 = (tid & 3u) * 8u;
            let u0 = unpack2x16float(r0);
            let u1 = unpack2x16float(r1);
            let u2 = unpack2x16float(r2);
            let u3 = unpack2x16float(r3);
            store_smem((y0 + 0u) * 20u + cp, vec2<f32>(u0.x, 0.0));
            store_smem((y0 + 1u) * 20u + cp, vec2<f32>(u0.y, 0.0));
            store_smem((y0 + 2u) * 20u + cp, vec2<f32>(u1.x, 0.0));
            store_smem((y0 + 3u) * 20u + cp, vec2<f32>(u1.y, 0.0));
            store_smem((y0 + 4u) * 20u + cp, vec2<f32>(u2.x, 0.0));
            store_smem((y0 + 5u) * 20u + cp, vec2<f32>(u2.y, 0.0));
            store_smem((y0 + 6u) * 20u + cp, vec2<f32>(u3.x, 0.0));
            store_smem((y0 + 7u) * 20u + cp, vec2<f32>(u3.y, 0.0));
        }
    } else {
        var s0: Strip6x2;
        let active_v = tid < 120u;
        let cp0 = tid / 6u;
        let seg = tid - cp0 * 6u;
        if (active_v) {
            let yp = min(seg * 3u, 13u);
            let base0 = (cp0 * 2u) * 20u + yp;
            if (lh_only) {
                s0 = lift6x1_full(base0);
            } else if (hl_only) {
                s0 = lift6x2_ll_vert(base0, base0 + 20u);
            } else {
                s0 = lift6x2_full(base0, base0 + 20u);
            }
        }
        workgroupBarrier();
        if (active_v) {
            if (seg < 5u) {
                let y0 = seg * 6u;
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
    }
    workgroupBarrier();
}

fn lift_row8(row: u32, seg: u32, ll_only: bool) -> mat2x4<f32> {
    let base = row * 20u + seg * 4u;
    if (ll_only) {
        let e0 = load_smem(base + 1u).x * K;
        var e1 = load_smem(base + 2u).x * K;
        var e2 = load_smem(base + 3u).x * K;
        var e3 = load_smem(base + 4u).x * K;
        var e4 = load_smem(base + 5u).x * K;
        var e5 = load_smem(base + 6u).x * K;
        let e6 = load_smem(base + 7u).x * K;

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

fn pack_unorm8_4(v: vec4<f32>) -> u32 {
    let p = vec4<u32>(round(clamp(v + vec4<f32>(DC_SHIFT), vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
    return p.x | (p.y << 8u) | (p.z << 16u) | (p.w << 24u);
}

fn finish_packed(comp: CompParams, tile_x: u32, tile_y: u32, tid: u32, ll_only: bool) {
    let row = tid >> 2u;
    let seg = tid & 3u;
    let px = lift_row8(row, seg, ll_only);
    let w0 = pack_unorm8_4(px[0]);
    let w1 = pack_unorm8_4(px[1]);

    let x0 = tile_x + seg * 8u;
    let y = tile_y + row;
    let full_tile = (tile_x + 32u <= comp.plane_width) && (tile_y + 32u <= comp.plane_height);
    let word_x = x0 >> 2u;
    if (full_tile) {
        let off = comp.image_offset + y * comp.image_stride + word_x;
        packed[off] = w0;
        packed[off + 1u] = w1;
        return;
    }
    let pw = comp.plane_width;
    let ph = comp.plane_height;
    if (y >= ph || x0 >= pw) {
        return;
    }
    let off = comp.image_offset + y * comp.image_stride + word_x;
    let rem0 = min(pw - x0, 4u);
    let m0 = 0xffffffffu >> (8u * (4u - rem0));
    packed[off] = w0 & m0;
    if (x0 + 4u < pw) {
        let rem1 = min(pw - (x0 + 4u), 4u);
        let m1 = 0xffffffffu >> (8u * (4u - rem1));
        packed[off + 1u] = w1 & m1;
    }
}

fn finish_ll_out(z: u32, tile_x: u32, tile_y: u32, tid: u32, ll_only: bool) {
    let qrow = tid >> 3u;
    let seg = tid & 7u;
    let base0 = (qrow * 2u) * 20u + seg * 2u;
    let base1 = base0 + 20u;
    var quads: mat2x4<f32>;
    if (ll_only) {
        quads = lift4x2_ll_f32(base0, base1);
    } else {
        quads = lift4x2_full_f32(base0, base1);
    }
    let qx = (tile_x >> 1u) + seg * 2u;
    let qy = (tile_y >> 1u) + qrow;
    let qw = params.image_width >> 1u;
    let qh = params.image_height >> 1u;
    if (qy < qh) {
        if (qx < qw) {
            textureStore(ll_out, vec2<u32>(qx, qy), i32(z), quads[0]);
        }
        if (qx + 1u < qw) {
            textureStore(ll_out, vec2<u32>(qx + 1u, qy), i32(z), quads[1]);
        }
    }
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
    let mask = select((packed_id >> 25u) & 7u, (packed_id >> 12u) & 7u, half == 1u);
    let z = (packed_id >> 28u) & 3u;
    let tile_mode = packed_id >> 30u;
    let comp = params.comps[z];
    let tile_x = i32(tile_ix * 64u + half * 32u);
    let tile_y = i32(tile_iy * 32u);
    let iw = i32(params.image_width);
    let ih = i32(params.image_height);
    if (tile_x >= iw || tile_y >= ih) {
        return;
    }

    let ll_only = (tile_mode == 1u) || (tile_mode == 2u && mask == 0u);
    let interior = (tile_x >= 4) && (tile_x + 36 <= iw) && (tile_y >= 4) && (tile_y + 36 <= ih);
    let lh_only = interior && (tile_mode == 2u) && (mask == 2u);
    let hl_only = interior && (tile_mode == 2u) && (mask == 1u);
    let horiz_ll_only = ll_only || lh_only;
    fill_and_vertical(z, tile_x, tile_y, iw, ih, tid, tile_mode, mask, interior, ll_only, lh_only, hl_only);
    if (comp.is_plane == 1u) {
        finish_packed(comp, u32(tile_x), u32(tile_y), tid, horiz_ll_only);
        return;
    }
    finish_ll_out(z, u32(tile_x), u32(tile_y), tid, horiz_ll_only);
}

@compute @workgroup_size(128)
fn main_ll_out(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let packed_id = tile_ids[wg.y];
    let tile_ix = packed_id & 0xFFFu;
    let tile_iy = (packed_id >> 16u) & 0x1FFu;
    let half = ((packed_id >> 15u) & 1u) | wg.x;
    let mask = select((packed_id >> 25u) & 7u, (packed_id >> 12u) & 7u, half == 1u);
    let z = (packed_id >> 28u) & 3u;
    let tile_mode = packed_id >> 30u;
    let tile_x = i32(tile_ix * 64u + half * 32u);
    let tile_y = i32(tile_iy * 32u);
    let iw = i32(params.image_width);
    let ih = i32(params.image_height);
    if (tile_x >= iw || tile_y >= ih) {
        return;
    }

    let ll_only = (tile_mode == 1u) || (tile_mode == 2u && mask == 0u);
    let interior = (tile_x >= 4) && (tile_x + 36 <= iw) && (tile_y >= 4) && (tile_y + 36 <= ih);
    let lh_only = interior && (tile_mode == 2u) && (mask == 2u);
    let hl_only = interior && (tile_mode == 2u) && (mask == 1u);
    let horiz_ll_only = ll_only || lh_only;
    fill_and_vertical(z, tile_x, tile_y, iw, ih, tid, tile_mode, mask, interior, ll_only, lh_only, hl_only);
    finish_ll_out(z, u32(tile_x), u32(tile_y), tid, horiz_ll_only);
}

@compute @workgroup_size(128)
fn main_plane(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let packed_id = tile_ids[wg.y];
    let tile_ix = packed_id & 0xFFFu;
    let tile_iy = (packed_id >> 16u) & 0x1FFu;
    let half = ((packed_id >> 15u) & 1u) | wg.x;
    let mask = select((packed_id >> 25u) & 7u, (packed_id >> 12u) & 7u, half == 1u);
    let z = (packed_id >> 28u) & 3u;
    let tile_mode = packed_id >> 30u;
    let comp = params.comps[z];
    let tile_x = i32(tile_ix * 64u + half * 32u);
    let tile_y = i32(tile_iy * 32u);
    let iw = i32(params.image_width);
    let ih = i32(params.image_height);
    if (tile_x >= iw || tile_y >= ih) {
        return;
    }

    let ll_only = (tile_mode == 1u) || (tile_mode == 2u && mask == 0u);
    let interior = (tile_x >= 4) && (tile_x + 36 <= iw) && (tile_y >= 4) && (tile_y + 36 <= ih);
    let lh_only = interior && (tile_mode == 2u) && (mask == 2u);
    let hl_only = interior && (tile_mode == 2u) && (mask == 1u);
    let horiz_ll_only = ll_only || lh_only;
    fill_and_vertical(z, tile_x, tile_y, iw, ih, tid, tile_mode, mask, interior, ll_only, lh_only, hl_only);
    finish_packed(comp, u32(tile_x), u32(tile_y), tid, horiz_ll_only);
}

@compute @workgroup_size(128)
fn main_plane_y(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let packed_id = tile_ids[wg.y];
    let tile_ix = packed_id & 0xFFFu;
    let tile_iy = (packed_id >> 16u) & 0x1FFu;
    let half = ((packed_id >> 15u) & 1u) | wg.x;
    let mask = select((packed_id >> 25u) & 7u, (packed_id >> 12u) & 7u, half == 1u);
    let tile_mode = packed_id >> 30u;
    let comp = params.comps[0];
    let tile_x = i32(tile_ix * 64u + half * 32u);
    let tile_y = i32(tile_iy * 32u);
    let iw = i32(params.image_width);
    let ih = i32(params.image_height);
    if (tile_x >= iw || tile_y >= ih) {
        return;
    }

    let ll_only = (tile_mode == 1u) || (tile_mode == 2u && mask == 0u);
    let interior = (tile_x >= 4) && (tile_x + 36 <= iw) && (tile_y >= 4) && (tile_y + 36 <= ih);
    let lh_only = interior && (tile_mode == 2u) && (mask == 2u);
    let hl_only = interior && (tile_mode == 2u) && (mask == 1u);
    let horiz_ll_only = ll_only || lh_only;
    fill_and_vertical(0u, tile_x, tile_y, iw, ih, tid, tile_mode, mask, interior, ll_only, lh_only, hl_only);
    finish_packed(comp, u32(tile_x), u32(tile_y), tid, horiz_ll_only);
}
