// Stage: YCbCr to RGB.
//
// Upstream counterpart: shaders/yuv2rgb.frag, the conversion of upstream's
// viewer (it is not part of the codec). Like it, this undoes the video range,
// applies the matrix of the stream and upsamples 4:2:0 chroma bilinearly at the
// position the siting says. Unlike it, the weights are exact integers (4:2:0
// chroma sits a quarter chroma sample away from a pixel), and the matrix is
// passed in so that BT.601, BT.709 and BT.2020 share one shader. The CPU twin
// is `yuv_to_rgb8` in color.rs; both evaluate the same expressions in the same
// order.
//
// Each invocation converts up to 4x2 pixels (two vertically adjacent 4-pixel
// luma words on rows 2*gy - 1 and 2*gy) on a 2D (16x8) workgroup grid. In
// 4:2:0 those two rows share the exact same pair of chroma rows (gy - 1, gy),
// halving chroma memory reads and workgroups.

struct YuvParams {
    width: u32,
    height: u32,
    chroma_420: u32,
    siting_left: u32,

    // Word offset and words per row of each packed plane.
    y_offset: u32,
    y_stride: u32,
    cb_offset: u32,
    cb_stride: u32,

    cr_offset: u32,
    cr_stride: u32,
    chroma_width: u32,
    chroma_height: u32,

    limited: u32,
    grid_width: u32,
    // 1: blue in the low byte; 0: red.
    bgra: u32,
    pad: u32,

    // R from Cr, G from Cb, G from Cr, B from Cb.
    coefficients: vec4<f32>,
    // Video black level, luma scale, chroma scale and the zero of chroma,
    // all computed on the CPU so that both sides use the same f32 values.
    levels: vec4<f32>,
    // 1 / 255 in x.
    scale: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> planes: array<u32>;
@group(0) @binding(1) var<storage, read_write> rgba: array<u32>;
@group(0) @binding(2) var<uniform> params: YuvParams;

fn byte_from(w0: u32, w1: u32, w0_idx: u32, cx: u32) -> u32 {
    let w = select(w1, w0, (cx >> 2u) == w0_idx);
    return (w >> ((cx & 3u) * 8u)) & 0xffu;
}

// Loads the 4 clamped chroma samples at [base_cx - 1, base_cx, base_cx + 1, base_cx + 2]
// from one chroma row using at most two u32 buffer loads.
fn load_chroma4(row_base: u32, gx: u32, max_x: i32) -> vec4<u32> {
    let base_cx = i32(gx * 2u);
    if (gx > 0u && base_cx + 2 <= max_x) {
        let odd = (gx & 1u) != 0u;
        let w0_idx = (gx >> 1u) - select(1u, 0u, odd);
        let w0 = planes[row_base + w0_idx];
        let w1 = planes[row_base + w0_idx + 1u];
        let sh = select(24u, 8u, odd);
        let p = (w0 >> sh) | (w1 << (32u - sh));
        return vec4<u32>(
            p & 0xffu,
            (p >> 8u) & 0xffu,
            (p >> 16u) & 0xffu,
            p >> 24u,
        );
    }
    let cx0 = u32(clamp(base_cx - 1, 0, max_x));
    let cx1 = u32(clamp(base_cx + 0, 0, max_x));
    let cx2 = u32(clamp(base_cx + 1, 0, max_x));
    let cx3 = u32(clamp(base_cx + 2, 0, max_x));
    let w0_idx = cx0 >> 2u;
    let w3_idx = cx3 >> 2u;
    let w0 = planes[row_base + w0_idx];
    let w1 = select(planes[row_base + w3_idx], w0, w0_idx == w3_idx);
    return vec4<u32>(
        byte_from(w0, w1, w0_idx, cx0),
        byte_from(w0, w1, w0_idx, cx1),
        byte_from(w0, w1, w0_idx, cx2),
        byte_from(w0, w1, w0_idx, cx3),
    );
}

// Applies the horizontal 4:2:0 chroma filter to four vertically interpolated samples.
fn chroma4_horiz(v: vec4<u32>) -> vec4<f32> {
    if (params.siting_left == 0u) {
        return vec4<f32>(
            f32(1u * v.x + 3u * v.y) * 0.0625,
            f32(3u * v.y + 1u * v.z) * 0.0625,
            f32(1u * v.y + 3u * v.z) * 0.0625,
            f32(3u * v.z + 1u * v.w) * 0.0625,
        );
    }
    return vec4<f32>(
        f32(4u * v.y) * 0.0625,
        f32(2u * v.y + 2u * v.z) * 0.0625,
        f32(4u * v.z) * 0.0625,
        f32(2u * v.z + 2u * v.w) * 0.0625,
    );
}

fn pack_rgba_pix(r: u32, g: u32, b: u32, bgra: bool) -> u32 {
    let lo = select(r, b, bgra);
    let hi = select(b, r, bgra);
    return lo | (g << 8u) | (hi << 16u) | (0xffu << 24u);
}

fn store_row4(y: u32, gx: u32, x0: u32, cb4: vec4<f32>, cr4: vec4<f32>) {
    let y_word = planes[params.y_offset + y * params.y_stride + gx];
    let inv_255 = params.scale.x;
    var luma = vec4<f32>(
        f32(y_word & 0xffu),
        f32((y_word >> 8u) & 0xffu),
        f32((y_word >> 16u) & 0xffu),
        f32(y_word >> 24u),
    ) * inv_255;
    var cb = cb4 * inv_255 - vec4<f32>(params.levels.w);
    var cr = cr4 * inv_255 - vec4<f32>(params.levels.w);
    if (params.limited != 0u) {
        luma = clamp((luma - vec4<f32>(params.levels.x)) * params.levels.y, vec4<f32>(0.0), vec4<f32>(1.0));
        cb = clamp(cb * params.levels.z, vec4<f32>(-0.5), vec4<f32>(0.5));
        cr = clamp(cr * params.levels.z, vec4<f32>(-0.5), vec4<f32>(0.5));
    }

    let r = vec4<u32>(round(clamp(luma + params.coefficients.x * cr, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
    let g = vec4<u32>(round(clamp(luma - params.coefficients.y * cb - params.coefficients.z * cr, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
    let b = vec4<u32>(round(clamp(luma + params.coefficients.w * cb, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));

    let bgra = params.bgra != 0u;
    let out_base = y * params.width + x0;
    if (x0 + 3u < params.width) {
        rgba[out_base] = pack_rgba_pix(r.x, g.x, b.x, bgra);
        rgba[out_base + 1u] = pack_rgba_pix(r.y, g.y, b.y, bgra);
        rgba[out_base + 2u] = pack_rgba_pix(r.z, g.z, b.z, bgra);
        rgba[out_base + 3u] = pack_rgba_pix(r.w, g.w, b.w, bgra);
        return;
    }
    rgba[out_base] = pack_rgba_pix(r.x, g.x, b.x, bgra);
    if (x0 + 1u < params.width) {
        rgba[out_base + 1u] = pack_rgba_pix(r.y, g.y, b.y, bgra);
    }
    if (x0 + 2u < params.width) {
        rgba[out_base + 2u] = pack_rgba_pix(r.z, g.z, b.z, bgra);
    }
}

fn unpack4_f32(w: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(w & 0xffu),
        f32((w >> 8u) & 0xffu),
        f32((w >> 16u) & 0xffu),
        f32(w >> 24u),
    );
}

@compute @workgroup_size(16, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gx = gid.x;
    let gy = gid.y;
    let x0 = gx * 4u;
    let y_a = i32(gy * 2u) - 1;
    let y_b = i32(gy * 2u);
    let h = i32(params.height);
    if (x0 >= params.width || y_a >= h) {
        return;
    }

    if (params.chroma_420 != 0u) {
        let max_x = i32(params.chroma_width) - 1;
        let max_y = i32(params.chroma_height) - 1;
        let ty_x = i32(gy) - 1;
        let y0 = u32(clamp(ty_x, 0, max_y));
        let y1 = u32(clamp(ty_x + 1, 0, max_y));
        let cb_r0 = load_chroma4(params.cb_offset + y0 * params.cb_stride, gx, max_x);
        let cr_r0 = load_chroma4(params.cr_offset + y0 * params.cr_stride, gx, max_x);
        var cb_r1 = cb_r0;
        var cr_r1 = cr_r0;
        if (y1 != y0) {
            cb_r1 = load_chroma4(params.cb_offset + y1 * params.cb_stride, gx, max_x);
            cr_r1 = load_chroma4(params.cr_offset + y1 * params.cr_stride, gx, max_x);
        }
        if (y_a >= 0) {
            store_row4(u32(y_a), gx, x0, chroma4_horiz(3u * cb_r0 + cb_r1), chroma4_horiz(3u * cr_r0 + cr_r1));
        }
        if (y_b < h) {
            store_row4(u32(y_b), gx, x0, chroma4_horiz(cb_r0 + 3u * cb_r1), chroma4_horiz(cr_r0 + 3u * cr_r1));
        }
        return;
    }

    if (y_a >= 0) {
        let ya = u32(y_a);
        let cb_w = planes[params.cb_offset + ya * params.cb_stride + gx];
        let cr_w = planes[params.cr_offset + ya * params.cr_stride + gx];
        store_row4(ya, gx, x0, unpack4_f32(cb_w), unpack4_f32(cr_w));
    }
    if (y_b < h) {
        let yb = u32(y_b);
        let cb_w = planes[params.cb_offset + yb * params.cb_stride + gx];
        let cr_w = planes[params.cr_offset + yb * params.cr_stride + gx];
        store_row4(yb, gx, x0, unpack4_f32(cb_w), unpack4_f32(cr_w));
    }
}
