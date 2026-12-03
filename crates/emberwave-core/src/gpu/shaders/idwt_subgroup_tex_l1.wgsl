// Level-1 subgroup texture inverse with fp16-packed workgroup memory.
//
// Packing level-1 workgroup memory as `fp16` (`pack2x16float`) halves shared
// memory (6560 -> 3280 bytes) to double SM occupancy on mobile/Maxwell GPUs.
// Other PyroWave decoders pack workgroup memory as fp16 across the 10-bit path;
// here L0 and coarse levels stay in `f32` while L1 uses `fp16` storage.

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
    // One vec4 per component. A uniform array of u32 strides each element to 16 bytes.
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

// 20 rows x 41 columns of fp16 pairs packed into u32 (3280 bytes). Odd stride
// avoids bank conflicts on both row reads and transposed writes.
const SHARED_STRIDE: u32 = 41u;
var<workgroup> shared_block: array<u32, 820>;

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
    if (ch == 0) {
        return texel.x;
    }
    if (ch == 1) {
        return texel.y;
    }
    if (ch == 2) {
        return texel.z;
    }
    return texel.w;
}

fn load_quad(tex_in: texture_2d_array<f32>, layer: i32, ox: i32, oy: i32, qx: i32, qy: i32) -> vec4<f32> {
    return textureLoad(tex_in, vec2<i32>(ox + qx, oy + qy), layer, 0);
}

fn band_origin(z: u32, band: u32) -> u32 {
    let row = tex.origin[z];
    if (band == 0u) {
        return row.x;
    }
    if (band == 1u) {
        return row.y;
    }
    if (band == 2u) {
        return row.z;
    }
    return row.w;
}

fn band_quad(z: u32, band: u32, qx: i32, qy: i32, tile_mode: u32, mask: u32) -> vec4<f32> {
    if (!band_needed(band, tile_mode, mask)) {
        return vec4<f32>(0.0);
    }
    let packed = band_origin(z, band);
    return load_quad(coded, 0, i32(packed & 0xFFFFu), i32(packed >> 16u), qx, qy);
}

fn load_ll_quad(z: u32, qx: i32, qy: i32) -> vec4<f32> {
    if (tex.ll_from_image != 0u) {
        return load_quad(ll_in, i32(z), 0, 0, qx, qy);
    }
    let packed = band_origin(z, 0u);
    return load_quad(coded, 0, i32(packed & 0xFFFFu), i32(packed >> 16u), qx, qy);
}

fn load_band_texel(z: u32, band: u32, qx: i32, qy: i32) -> vec4<f32> {
    if (band == 0u && tex.ll_from_image != 0u) {
        return textureLoad(ll_in, vec2<i32>(qx, qy), i32(z), 0);
    }
    let packed = band_origin(z, band);
    return textureLoad(
        coded,
        vec2<i32>(i32(packed & 0xFFFFu) + qx, i32(packed >> 16u) + qy),
        0,
        0,
    );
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
    if (qx0 != qx1) {
        t10 = load_band_texel(z, band, qx1, qy0);
    }
    var t01 = t00;
    var t11 = t10;
    if (qy0 != qy1) {
        t01 = load_band_texel(z, band, qx0, qy1);
        t11 = t01;
        if (qx0 != qx1) {
            t11 = load_band_texel(z, band, qx1, qy1);
        }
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

fn write_shared_4x4(lqx: u32, lqy: u32, ll: vec4<f32>, hl: vec4<f32>, lh: vec4<f32>, hh: vec4<f32>) {
    let xp0 = lqx * 2u;
    let xp1 = xp0 + 1u;
    let y0 = lqy * 4u;
    store_shared(xp0, y0 + 0u, vec2<f32>(ll.x, hl.x));
    store_shared(xp0, y0 + 1u, vec2<f32>(lh.x, hh.x));
    store_shared(xp0, y0 + 2u, vec2<f32>(ll.z, hl.z));
    store_shared(xp0, y0 + 3u, vec2<f32>(lh.z, hh.z));
    store_shared(xp1, y0 + 0u, vec2<f32>(ll.y, hl.y));
    store_shared(xp1, y0 + 1u, vec2<f32>(lh.y, hh.y));
    store_shared(xp1, y0 + 2u, vec2<f32>(ll.w, hl.w));
    store_shared(xp1, y0 + 3u, vec2<f32>(lh.w, hh.w));
}

fn write_shared_4x4_ll(lqx: u32, lqy: u32, ll: vec4<f32>) {
    let xp0 = lqx * 2u;
    let xp1 = xp0 + 1u;
    let y0 = lqy * 4u;
    store_shared(xp0, y0 + 0u, vec2<f32>(ll.x, 0.0));
    store_shared(xp0, y0 + 2u, vec2<f32>(ll.z, 0.0));
    store_shared(xp1, y0 + 0u, vec2<f32>(ll.y, 0.0));
    store_shared(xp1, y0 + 2u, vec2<f32>(ll.w, 0.0));
}

fn cover_interior_full(
    lqx: u32,
    lqy: u32,
    layer: i32,
    base_qx: i32,
    base_qy: i32,
    hl_o: vec2<i32>,
    lh_o: vec2<i32>,
    hh_o: vec2<i32>,
    has_hl: bool,
    has_lh: bool,
    has_hh: bool,
) {
    let q = vec2<i32>(base_qx + i32(lqx), base_qy + i32(lqy));
    let ll = textureLoad(ll_in, q, layer, 0);
    var hl = vec4<f32>(0.0);
    var lh = vec4<f32>(0.0);
    var hh = vec4<f32>(0.0);
    if (has_hl) {
        hl = textureLoad(coded, hl_o + q, 0, 0);
    }
    if (has_lh) {
        lh = textureLoad(coded, lh_o + q, 0, 0);
    }
    if (has_hh) {
        hh = textureLoad(coded, hh_o + q, 0, 0);
    }
    write_shared_4x4(lqx, lqy, ll, hl, lh, hh);
}

fn cover_edge(lqx: u32, lqy: u32, z: u32, tile_x: i32, tile_y: i32, bw: i32, bh: i32, tile_mode: u32, mask: u32, ll_only: bool) {
    let qx = (tile_x >> 2) + i32(lqx) - 1;
    let qy = (tile_y >> 2) + i32(lqy) - 1;
    if (qx >= 0 && qy >= 0 && qx * 2 + 1 < bw && qy * 2 + 1 < bh) {
        let ll = load_ll_quad(z, qx, qy);
        if (ll_only) {
            write_shared_4x4_ll(lqx, lqy, ll);
            return;
        }
        let hl = band_quad(z, 1u, qx, qy, tile_mode, mask);
        let lh = band_quad(z, 2u, qx, qy, tile_mode, mask);
        let hh = band_quad(z, 3u, qx, qy, tile_mode, mask);
        write_shared_4x4(lqx, lqy, ll, hl, lh, hh);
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
            write_shared_4x4_ll(lqx, lqy, ll);
            return;
        }
        let c00 = image_coeff(z, x0 + 0, y0 + 0, tile_mode, mask);
        let c20 = image_coeff(z, x0 + 2, y0 + 0, tile_mode, mask);
        let c02 = image_coeff(z, x0 + 0, y0 + 2, tile_mode, mask);
        let c22 = image_coeff(z, x0 + 2, y0 + 2, tile_mode, mask);
        write_shared_4x4_ll(lqx, lqy, vec4<f32>(c00, c20, c02, c22));
        return;
    }
    let mx1 = mirror(x0 + 1, iw);
    let mx3 = mirror(x0 + 3, iw);
    let my1 = mirror(y0 + 1, ih);
    let my3 = mirror(y0 + 3, ih);
    if (((mx0 | mx2 | my0 | my2) & 1) == 0 && (mx1 & mx3 & my1 & my3 & 1) == 1) {
        let bxe0 = mx0 >> 1;
        let bxe1 = mx2 >> 1;
        let bxo0 = mx1 >> 1;
        let bxo1 = mx3 >> 1;
        let bye0 = my0 >> 1;
        let bye1 = my2 >> 1;
        let byo0 = my1 >> 1;
        let byo1 = my3 >> 1;
        let ll = load_band_2x2(z, 0u, bxe0, bxe1, bye0, bye1, tile_mode, mask);
        let hl = load_band_2x2(z, 1u, bxo0, bxo1, bye0, bye1, tile_mode, mask);
        let lh = load_band_2x2(z, 2u, bxe0, bxe1, byo0, byo1, tile_mode, mask);
        let hh = load_band_2x2(z, 3u, bxo0, bxo1, byo0, byo1, tile_mode, mask);
        write_shared_4x4(lqx, lqy, ll, hl, lh, hh);
        return;
    }
    let xp0 = lqx * 2u;
    let sy0 = lqy * 4u;
    for (var dy = 0u; dy < 4u; dy = dy + 1u) {
        let a0 = image_coeff(z, x0 + 0, y0 + i32(dy), tile_mode, mask);
        let b0 = image_coeff(z, x0 + 1, y0 + i32(dy), tile_mode, mask);
        store_shared(xp0, sy0 + dy, vec2<f32>(a0, b0));
        let a1 = image_coeff(z, x0 + 2, y0 + i32(dy), tile_mode, mask);
        let b1 = image_coeff(z, x0 + 3, y0 + i32(dy), tile_mode, mask);
        store_shared(xp0 + 1u, sy0 + dy, vec2<f32>(a1, b1));
    }
}

fn lift_row_8x2(tid: u32) -> Quads4 {
    let row = tid >> 2u;
    let c = tid & 3u;
    let x0 = c * 8u;

    let v1 = load_shared(row, x0 + 1u) * INV_K;
    var v2 = load_shared(row, x0 + 2u) * K;
    var v3 = load_shared(row, x0 + 3u) * INV_K;
    var v4 = load_shared(row, x0 + 4u) * K;
    var v5 = load_shared(row, x0 + 5u) * INV_K;
    var v6 = load_shared(row, x0 + 6u) * K;
    var v7 = load_shared(row, x0 + 7u) * INV_K;
    var v8 = load_shared(row, x0 + 8u) * K;
    var v9 = load_shared(row, x0 + 9u) * INV_K;
    var v10 = load_shared(row, x0 + 10u) * K;
    var v11 = load_shared(row, x0 + 11u) * INV_K;
    var v12 = load_shared(row, x0 + 12u) * K;
    var v13 = load_shared(row, x0 + 13u) * INV_K;
    var v14 = load_shared(row, x0 + 14u) * K;
    let v15 = load_shared(row, x0 + 15u) * INV_K;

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

    return Quads4(
        vec4<f32>(v4.x, v5.x, v4.y, v5.y),
        vec4<f32>(v6.x, v7.x, v6.y, v7.y),
        vec4<f32>(v8.x, v9.x, v8.y, v9.y),
        vec4<f32>(v10.x, v11.x, v10.y, v11.y),
    );
}

fn inverse_transform4x2(tid: u32) {
    if (tid >= 32u) {
        return;
    }
    let row = 16u + (tid >> 3u);
    let c = tid & 7u;
    let x0 = c * 4u;

    let v1 = load_shared(row, x0 + 1u) * INV_K;
    var v2 = load_shared(row, x0 + 2u) * K;
    var v3 = load_shared(row, x0 + 3u) * INV_K;
    var v4 = load_shared(row, x0 + 4u) * K;
    var v5 = load_shared(row, x0 + 5u) * INV_K;
    var v6 = load_shared(row, x0 + 6u) * K;
    var v7 = load_shared(row, x0 + 7u) * INV_K;
    var v8 = load_shared(row, x0 + 8u) * K;
    var v9 = load_shared(row, x0 + 9u) * INV_K;
    var v10 = load_shared(row, x0 + 10u) * K;
    let v11 = load_shared(row, x0 + 11u) * INV_K;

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

    let dy0 = c * 2u;
    let dx0 = row * 2u;
    store_shared(dy0 + 0u, dx0 + 0u, vec2<f32>(v4.x, v5.x));
    store_shared(dy0 + 0u, dx0 + 1u, vec2<f32>(v4.y, v5.y));
    store_shared(dy0 + 1u, dx0 + 0u, vec2<f32>(v6.x, v7.x));
    store_shared(dy0 + 1u, dx0 + 1u, vec2<f32>(v6.y, v7.y));
}

fn lift_row_8x2_ll(tid: u32) -> Quads4 {
    let row = tid >> 2u;
    let c = tid & 3u;
    let x0 = c * 8u;

    let e0 = load_shared(row, x0 + 2u).x * K;
    var e1 = load_shared(row, x0 + 4u).x * K;
    var e2 = load_shared(row, x0 + 6u).x * K;
    var e3 = load_shared(row, x0 + 8u).x * K;
    var e4 = load_shared(row, x0 + 10u).x * K;
    var e5 = load_shared(row, x0 + 12u).x * K;
    let e6 = load_shared(row, x0 + 14u).x * K;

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

    return Quads4(
        vec4<f32>(e1, o1, 0.0, 0.0),
        vec4<f32>(e2, o2, 0.0, 0.0),
        vec4<f32>(e3, o3, 0.0, 0.0),
        vec4<f32>(e4, o4, 0.0, 0.0),
    );
}

fn inverse_transform4x2_ll(tid: u32) {
    if (tid >= 32u) {
        return;
    }
    let row = 16u + (tid >> 3u);
    let c = tid & 7u;
    let x0 = c * 4u;

    let e0 = load_shared(row, x0 + 2u).x * K;
    var e1 = load_shared(row, x0 + 4u).x * K;
    var e2 = load_shared(row, x0 + 6u).x * K;
    var e3 = load_shared(row, x0 + 8u).x * K;
    let e4 = load_shared(row, x0 + 10u).x * K;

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
    let dx0 = row * 2u;
    store_shared(dy0 + 0u, dx0, vec2<f32>(e1, o1));
    store_shared(dy0 + 1u, dx0, vec2<f32>(e2, o2));
}

fn inverse_transform8x2_cols_raw(
    tid: u32,
    ll_only: bool,
) -> Quads4 {
    let row = tid >> 2u;
    let c = tid & 3u;
    let x0 = c * 8u;

    var v4: vec2<f32>;
    var v5: vec2<f32>;
    var v6: vec2<f32>;
    var v7: vec2<f32>;
    var v8: vec2<f32>;
    var v9: vec2<f32>;
    var v10: vec2<f32>;
    var v11: vec2<f32>;

    if (ll_only) {
        let e0 = load_shared(row, x0 + 2u) * K;
        var e1 = load_shared(row, x0 + 4u) * K;
        var e2 = load_shared(row, x0 + 6u) * K;
        var e3 = load_shared(row, x0 + 8u) * K;
        var e4 = load_shared(row, x0 + 10u) * K;
        var e5 = load_shared(row, x0 + 12u) * K;
        let e6 = load_shared(row, x0 + 14u) * K;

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

        v4 = e1; v5 = o1;
        v6 = e2; v7 = o2;
        v8 = e3; v9 = o3;
        v10 = e4; v11 = o4;
    } else {
        let v1 = load_shared(row, x0 + 1u) * INV_K;
        var v2 = load_shared(row, x0 + 2u) * K;
        var v3 = load_shared(row, x0 + 3u) * INV_K;
        v4 = load_shared(row, x0 + 4u) * K;
        v5 = load_shared(row, x0 + 5u) * INV_K;
        v6 = load_shared(row, x0 + 6u) * K;
        v7 = load_shared(row, x0 + 7u) * INV_K;
        v8 = load_shared(row, x0 + 8u) * K;
        v9 = load_shared(row, x0 + 9u) * INV_K;
        v10 = load_shared(row, x0 + 10u) * K;
        v11 = load_shared(row, x0 + 11u) * INV_K;
        var v12 = load_shared(row, x0 + 12u) * K;
        var v13 = load_shared(row, x0 + 13u) * INV_K;
        var v14 = load_shared(row, x0 + 14u) * K;
        let v15 = load_shared(row, x0 + 15u) * INV_K;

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
    }

    let q0 = vec4<f32>(v4.x, v5.x, v4.y, v5.y);
    let q1 = vec4<f32>(v6.x, v7.x, v6.y, v7.y);
    let q2 = vec4<f32>(v8.x, v9.x, v8.y, v9.y);
    let q3 = vec4<f32>(v10.x, v11.x, v10.y, v11.y);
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

fn inverse_transform8x2_cols(tid: u32, ll_only: bool) -> Quads4 {
    let raw = inverse_transform8x2_cols_raw(tid, ll_only);
    return transpose_quads_4x4(tid & 3u, raw);
}

fn pack_unorm8_4(v: vec4<f32>) -> u32 {
    let p = vec4<u32>(round(clamp(v + vec4<f32>(DC_SHIFT), vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
    return p.x | (p.y << 8u) | (p.z << 16u) | (p.w << 24u);
}

fn store_packed_8x2(
    comp: CompParams,
    x0: u32,
    y0: u32,
    full_tile: bool,
    q0: vec4<f32>,
    q1: vec4<f32>,
    q2: vec4<f32>,
    q3: vec4<f32>,
) {
    let word_x = x0 >> 2u;
    let stride = comp.image_stride;
    let w0_r0 = pack_unorm8_4(vec4<f32>(q0.x, q0.y, q1.x, q1.y));
    let w1_r0 = pack_unorm8_4(vec4<f32>(q2.x, q2.y, q3.x, q3.y));
    let w0_r1 = pack_unorm8_4(vec4<f32>(q0.z, q0.w, q1.z, q1.w));
    let w1_r1 = pack_unorm8_4(vec4<f32>(q2.z, q2.w, q3.z, q3.w));
    if (full_tile) {
        let off0 = comp.image_offset + y0 * stride + word_x;
        let off1 = off0 + stride;
        packed[off0] = w0_r0;
        packed[off0 + 1u] = w1_r0;
        packed[off1] = w0_r1;
        packed[off1 + 1u] = w1_r1;
    } else {
        let pw = comp.plane_width;
        let ph = comp.plane_height;
        if (x0 < pw) {
            let rem0 = min(pw - x0, 4u);
            let m0 = 0xffffffffu >> (8u * (4u - rem0));
            let has_w1 = x0 + 4u < pw;
            var m1 = 0u;
            if (has_w1) {
                let rem1 = min(pw - (x0 + 4u), 4u);
                m1 = 0xffffffffu >> (8u * (4u - rem1));
            }
            if (y0 < ph) {
                let off0 = comp.image_offset + y0 * stride + word_x;
                packed[off0] = w0_r0 & m0;
                if (has_w1) {
                    packed[off0 + 1u] = w1_r0 & m1;
                }
            }
            if (y0 + 1u < ph) {
                let off1 = comp.image_offset + (y0 + 1u) * stride + word_x;
                packed[off1] = w0_r1 & m0;
                if (has_w1) {
                    packed[off1 + 1u] = w1_r1 & m1;
                }
            }
        }
    }
}

fn store_ll_out(z: u32, tile_x: i32, tile_y: i32, row: u32, c: u32, quads: Quads4) {
    let qx = (u32(tile_x) >> 1u) + c;
    let qy = (u32(tile_y) >> 1u) + row;
    let qw = params.image_width >> 1u;
    let qh = params.image_height >> 1u;
    if (qy < qh) {
        if (qx + 0u < qw) {
            textureStore(ll_out, vec2<u32>(qx + 0u, qy), i32(z), quads.q0);
        }
        if (qx + 4u < qw) {
            textureStore(ll_out, vec2<u32>(qx + 4u, qy), i32(z), quads.q1);
        }
        if (qx + 8u < qw) {
            textureStore(ll_out, vec2<u32>(qx + 8u, qy), i32(z), quads.q2);
        }
        if (qx + 12u < qw) {
            textureStore(ll_out, vec2<u32>(qx + 12u, qy), i32(z), quads.q3);
        }
    }
}

fn fill_shared_tile(
    z: u32,
    tile_x: i32,
    tile_y: i32,
    iw: i32,
    ih: i32,
    tid: u32,
    tile_mode: u32,
    mask: u32,
    ll_only: bool,
) {
    let interior = (tile_x >= 4) && (tile_x + 36 <= iw) && (tile_y >= 4) && (tile_y + 36 <= ih);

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

    if (interior) {
        let base_qx = (tile_x >> 2) - 1;
        let base_qy = (tile_y >> 2) - 1;
        let layer = i32(z);
        if (ll_only) {
            let ll0 = textureLoad(ll_in, vec2<i32>(base_qx + i32(local_q.x), base_qy + i32(local_q.y)), layer, 0);
            var lla = vec4<f32>(0.0);
            if (has_apron) {
                lla = textureLoad(ll_in, vec2<i32>(base_qx + i32(apron_x), base_qy + i32(apron_y)), layer, 0);
            }
            write_shared_4x4_ll(local_q.x, local_q.y, ll0);
            if (has_apron) {
                write_shared_4x4_ll(apron_x, apron_y, lla);
            }
        } else {
            let origins = tex.origin[z];
            let hl_o = vec2<i32>(i32(origins.y & 0xFFFFu), i32(origins.y >> 16u));
            let lh_o = vec2<i32>(i32(origins.z & 0xFFFFu), i32(origins.z >> 16u));
            let hh_o = vec2<i32>(i32(origins.w & 0xFFFFu), i32(origins.w >> 16u));
            let all_bands = tile_mode == 0u;
            let has_hl = all_bands || ((mask & 1u) != 0u);
            let has_lh = all_bands || ((mask & 2u) != 0u);
            let has_hh = all_bands || ((mask & 4u) != 0u);
            cover_interior_full(local_q.x, local_q.y, layer, base_qx, base_qy, hl_o, lh_o, hh_o, has_hl, has_lh, has_hh);
            if (has_apron) {
                cover_interior_full(apron_x, apron_y, layer, base_qx, base_qy, hl_o, lh_o, hh_o, has_hl, has_lh, has_hh);
            }
        }
    } else {
        let bw = i32(params.band_width);
        let bh = i32(params.band_height);
        cover_edge(local_q.x, local_q.y, z, tile_x, tile_y, bw, bh, tile_mode, mask, ll_only);
        if (has_apron) {
            cover_edge(apron_x, apron_y, z, tile_x, tile_y, bw, bh, tile_mode, mask, ll_only);
        }
    }
    workgroupBarrier();

    var row_quads: Quads4;
    if (ll_only) {
        row_quads = lift_row_8x2_ll(tid);
    } else {
        row_quads = lift_row_8x2(tid);
    }
    workgroupBarrier();

    let dy0 = (tid & 3u) * 4u;
    let dx0 = (tid >> 2u) * 2u;
    if (ll_only) {
        store_shared(dy0 + 0u, dx0, row_quads.q0.xy);
        store_shared(dy0 + 1u, dx0, row_quads.q1.xy);
        store_shared(dy0 + 2u, dx0, row_quads.q2.xy);
        store_shared(dy0 + 3u, dx0, row_quads.q3.xy);
        inverse_transform4x2_ll(tid);
    } else {
        store_shared(dy0 + 0u, dx0 + 0u, row_quads.q0.xy);
        store_shared(dy0 + 0u, dx0 + 1u, row_quads.q0.zw);
        store_shared(dy0 + 1u, dx0 + 0u, row_quads.q1.xy);
        store_shared(dy0 + 1u, dx0 + 1u, row_quads.q1.zw);
        store_shared(dy0 + 2u, dx0 + 0u, row_quads.q2.xy);
        store_shared(dy0 + 2u, dx0 + 1u, row_quads.q2.zw);
        store_shared(dy0 + 3u, dx0 + 0u, row_quads.q3.xy);
        store_shared(dy0 + 3u, dx0 + 1u, row_quads.q3.zw);
        inverse_transform4x2(tid);
    }
    workgroupBarrier();
}

@compute @workgroup_size(64)
fn main_packed(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let packed_id = tile_ids[wg.y];
    let tile_ix = packed_id & 0xFFFu;
    let tile_iy = (packed_id >> 16u) & 0x1FFu;
    let mask = select((packed_id >> 25u) & 7u, (packed_id >> 12u) & 7u, wg.x == 1u);
    let z = (packed_id >> 28u) & 3u;
    let tile_mode = packed_id >> 30u;
    let tile_x = i32(tile_ix * 64u) + i32(wg.x) * 32;
    let tile_y = i32(tile_iy * 32u);
    let iw = i32(params.image_width);
    let ih = i32(params.image_height);
    if (tile_x >= iw || tile_y >= ih) {
        return;
    }

    let ll_only = (tile_mode == 1u) || (tile_mode == 2u && mask == 0u);
    fill_shared_tile(z, tile_x, tile_y, iw, ih, tid, tile_mode, mask, ll_only);
    let raw = inverse_transform8x2_cols_raw(tid, ll_only);
    let row = tid >> 2u;
    let c = tid & 3u;
    let comp = params.comps[z];
    if (comp.is_plane == 1u) {
        let x0 = u32(tile_x) + 8u * c;
        let y0 = u32(tile_y) + 2u * row;
        let full_tile = (u32(tile_x) + 32u <= comp.plane_width) && (u32(tile_y) + 32u <= comp.plane_height);
        store_packed_8x2(comp, x0, y0, full_tile, raw.q0, raw.q1, raw.q2, raw.q3);
    } else {
        store_ll_out(z, tile_x, tile_y, row, c, transpose_quads_4x4(c, raw));
    }
}

@compute @workgroup_size(64)
fn main_ll_out(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let packed_id = tile_ids[wg.y];
    let tile_ix = packed_id & 0xFFFu;
    let tile_iy = (packed_id >> 16u) & 0x1FFu;
    let mask = select((packed_id >> 25u) & 7u, (packed_id >> 12u) & 7u, wg.x == 1u);
    let z = (packed_id >> 28u) & 3u;
    let tile_mode = packed_id >> 30u;
    let tile_x = i32(tile_ix * 64u) + i32(wg.x) * 32;
    let tile_y = i32(tile_iy * 32u);
    let iw = i32(params.image_width);
    let ih = i32(params.image_height);
    if (tile_x >= iw || tile_y >= ih) {
        return;
    }

    let ll_only = (tile_mode == 1u) || (tile_mode == 2u && mask == 0u);
    fill_shared_tile(z, tile_x, tile_y, iw, ih, tid, tile_mode, mask, ll_only);
    let quads = inverse_transform8x2_cols(tid, ll_only);
    store_ll_out(z, tile_x, tile_y, tid >> 2u, tid & 3u, quads);
}
