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
// Each invocation converts up to 4 horizontally contiguous pixels (one packed
// luma word) on a 2D (16x8) workgroup grid, avoiding per-pixel integer
// division and sharing packed chroma words across the 4 pixels.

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
fn load_chroma4(row_base: u32, base_cx: i32, max_x: i32) -> vec4<u32> {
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

// Computes the 4 bilinear chroma samples for pixels [4*gx .. 4*gx + 3] on row y.
fn chroma4_420(offset: u32, stride: u32, base_cx: i32, y0: u32, y1: u32, fy: u32) -> vec4<f32> {
    let max_x = i32(params.chroma_width) - 1;
    let r0 = load_chroma4(offset + y0 * stride, base_cx, max_x);
    let r1 = load_chroma4(offset + y1 * stride, base_cx, max_x);
    let wy0 = 4u - fy;
    let wy1 = fy;
    let v0 = wy0 * r0.x + wy1 * r1.x;
    let v1 = wy0 * r0.y + wy1 * r1.y;
    let v2 = wy0 * r0.z + wy1 * r1.z;
    let v3 = wy0 * r0.w + wy1 * r1.w;
    if (params.siting_left == 0u) {
        return vec4<f32>(
            f32(1u * v0 + 3u * v1) * 0.0625,
            f32(3u * v1 + 1u * v2) * 0.0625,
            f32(1u * v1 + 3u * v2) * 0.0625,
            f32(3u * v2 + 1u * v3) * 0.0625,
        );
    }
    return vec4<f32>(
        f32(4u * v1) * 0.0625,
        f32(2u * v1 + 2u * v2) * 0.0625,
        f32(4u * v2) * 0.0625,
        f32(2u * v2 + 2u * v3) * 0.0625,
    );
}

fn convert_pixel(y8: u32, cb8: f32, cr8: f32) -> u32 {
    let inv_255 = params.scale.x;
    var luma = f32(y8) * inv_255;
    var cb = cb8 * inv_255 - params.levels.w;
    var cr = cr8 * inv_255 - params.levels.w;
    if (params.limited != 0u) {
        luma = (luma - params.levels.x) * params.levels.y;
        cb = cb * params.levels.z;
        cr = cr * params.levels.z;
        luma = clamp(luma, 0.0, 1.0);
        cb = clamp(cb, -0.5, 0.5);
        cr = clamp(cr, -0.5, 0.5);
    }

    let r = luma + params.coefficients.x * cr;
    let g = luma - params.coefficients.y * cb - params.coefficients.z * cr;
    let b = luma + params.coefficients.w * cb;

    // Round to nearest, ties to even, like a UNORM store.
    let rgb = vec3<u32>(round(clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0));
    let low_first = select(rgb, rgb.zyx, params.bgra != 0u);
    return low_first.x | (low_first.y << 8u) | (low_first.z << 16u) | (0xffu << 24u);
}

@compute @workgroup_size(16, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gx = gid.x;
    let y = gid.y;
    let x0 = gx * 4u;
    if (y >= params.height || x0 >= params.width) {
        return;
    }

    let y_word = planes[params.y_offset + y * params.y_stride + gx];
    var cb4: vec4<f32>;
    var cr4: vec4<f32>;
    if (params.chroma_420 != 0u) {
        let half_y = i32(y >> 1u);
        let ty_x = select(half_y, half_y - 1, (y & 1u) == 0u);
        let fy = select(1u, 3u, (y & 1u) == 0u);
        let max_y = i32(params.chroma_height) - 1;
        let y0 = u32(clamp(ty_x, 0, max_y));
        let y1 = u32(clamp(ty_x + 1, 0, max_y));
        let base_cx = i32(gx * 2u);
        cb4 = chroma4_420(params.cb_offset, params.cb_stride, base_cx, y0, y1, fy);
        cr4 = chroma4_420(params.cr_offset, params.cr_stride, base_cx, y0, y1, fy);
    } else {
        let cb_w = planes[params.cb_offset + y * params.cb_stride + gx];
        let cr_w = planes[params.cr_offset + y * params.cr_stride + gx];
        cb4 = vec4<f32>(
            f32(cb_w & 0xffu),
            f32((cb_w >> 8u) & 0xffu),
            f32((cb_w >> 16u) & 0xffu),
            f32(cb_w >> 24u),
        );
        cr4 = vec4<f32>(
            f32(cr_w & 0xffu),
            f32((cr_w >> 8u) & 0xffu),
            f32((cr_w >> 16u) & 0xffu),
            f32(cr_w >> 24u),
        );
    }

    let out_base = y * params.width + x0;
    rgba[out_base] = convert_pixel(y_word & 0xffu, cb4.x, cr4.x);
    if (x0 + 1u < params.width) {
        rgba[out_base + 1u] = convert_pixel((y_word >> 8u) & 0xffu, cb4.y, cr4.y);
    }
    if (x0 + 2u < params.width) {
        rgba[out_base + 2u] = convert_pixel((y_word >> 16u) & 0xffu, cb4.z, cr4.z);
    }
    if (x0 + 3u < params.width) {
        rgba[out_base + 3u] = convert_pixel(y_word >> 24u, cb4.w, cr4.w);
    }
}
