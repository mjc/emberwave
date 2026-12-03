// Direct plane-texture store suffix for `idwt_tex_l1_wg128.wgsl`.
// Appended only when the adapter supports storage writes to the plane format.

@group(0) @binding(3) var plane_y: texture_storage_2d<r8unorm, write>;
@group(0) @binding(4) var plane_cb: texture_storage_2d<r8unorm, write>;
@group(0) @binding(5) var plane_cr: texture_storage_2d<r8unorm, write>;

// Pre-round to k / 255.0 so hardware r8unorm textureStore matches pack_unorm8_4
// byte-for-byte on half-integer ties across Metal and Vulkan (decision D52).
fn plane_norm(v: vec4<f32>) -> vec4<f32> {
    return round(clamp(v + vec4<f32>(DC_SHIFT), vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0) * (1.0 / 255.0);
}

fn store_plane_row4(z: u32, x0: u32, y: u32, full_tile: bool, pw: u32, ph: u32, v: vec4<f32>) {
    let r = plane_norm(v);
    if (full_tile || (x0 + 3u < pw && y < ph)) {
        if (z == 1u) {
            textureStore(plane_cb, vec2<u32>(x0 + 0u, y), vec4<f32>(r.x, 0.0, 0.0, 1.0));
            textureStore(plane_cb, vec2<u32>(x0 + 1u, y), vec4<f32>(r.y, 0.0, 0.0, 1.0));
            textureStore(plane_cb, vec2<u32>(x0 + 2u, y), vec4<f32>(r.z, 0.0, 0.0, 1.0));
            textureStore(plane_cb, vec2<u32>(x0 + 3u, y), vec4<f32>(r.w, 0.0, 0.0, 1.0));
        } else if (z == 2u) {
            textureStore(plane_cr, vec2<u32>(x0 + 0u, y), vec4<f32>(r.x, 0.0, 0.0, 1.0));
            textureStore(plane_cr, vec2<u32>(x0 + 1u, y), vec4<f32>(r.y, 0.0, 0.0, 1.0));
            textureStore(plane_cr, vec2<u32>(x0 + 2u, y), vec4<f32>(r.z, 0.0, 0.0, 1.0));
            textureStore(plane_cr, vec2<u32>(x0 + 3u, y), vec4<f32>(r.w, 0.0, 0.0, 1.0));
        } else {
            textureStore(plane_y, vec2<u32>(x0 + 0u, y), vec4<f32>(r.x, 0.0, 0.0, 1.0));
            textureStore(plane_y, vec2<u32>(x0 + 1u, y), vec4<f32>(r.y, 0.0, 0.0, 1.0));
            textureStore(plane_y, vec2<u32>(x0 + 2u, y), vec4<f32>(r.z, 0.0, 0.0, 1.0));
            textureStore(plane_y, vec2<u32>(x0 + 3u, y), vec4<f32>(r.w, 0.0, 0.0, 1.0));
        }
        return;
    }
    if (y >= ph) {
        return;
    }
    if (z == 1u) {
        if (x0 + 0u < pw) { textureStore(plane_cb, vec2<u32>(x0 + 0u, y), vec4<f32>(r.x, 0.0, 0.0, 1.0)); }
        if (x0 + 1u < pw) { textureStore(plane_cb, vec2<u32>(x0 + 1u, y), vec4<f32>(r.y, 0.0, 0.0, 1.0)); }
        if (x0 + 2u < pw) { textureStore(plane_cb, vec2<u32>(x0 + 2u, y), vec4<f32>(r.z, 0.0, 0.0, 1.0)); }
        if (x0 + 3u < pw) { textureStore(plane_cb, vec2<u32>(x0 + 3u, y), vec4<f32>(r.w, 0.0, 0.0, 1.0)); }
    } else if (z == 2u) {
        if (x0 + 0u < pw) { textureStore(plane_cr, vec2<u32>(x0 + 0u, y), vec4<f32>(r.x, 0.0, 0.0, 1.0)); }
        if (x0 + 1u < pw) { textureStore(plane_cr, vec2<u32>(x0 + 1u, y), vec4<f32>(r.y, 0.0, 0.0, 1.0)); }
        if (x0 + 2u < pw) { textureStore(plane_cr, vec2<u32>(x0 + 2u, y), vec4<f32>(r.z, 0.0, 0.0, 1.0)); }
        if (x0 + 3u < pw) { textureStore(plane_cr, vec2<u32>(x0 + 3u, y), vec4<f32>(r.w, 0.0, 0.0, 1.0)); }
    } else {
        if (x0 + 0u < pw) { textureStore(plane_y, vec2<u32>(x0 + 0u, y), vec4<f32>(r.x, 0.0, 0.0, 1.0)); }
        if (x0 + 1u < pw) { textureStore(plane_y, vec2<u32>(x0 + 1u, y), vec4<f32>(r.y, 0.0, 0.0, 1.0)); }
        if (x0 + 2u < pw) { textureStore(plane_y, vec2<u32>(x0 + 2u, y), vec4<f32>(r.z, 0.0, 0.0, 1.0)); }
        if (x0 + 3u < pw) { textureStore(plane_y, vec2<u32>(x0 + 3u, y), vec4<f32>(r.w, 0.0, 0.0, 1.0)); }
    }
}

fn finish_store(z: u32, comp: CompParams, tile_x: u32, tile_y: u32, tid: u32, ll_only: bool) {
    let row = tid >> 2u;
    let seg = tid & 3u;
    let px = lift_row8(row, seg, ll_only);
    let x0 = tile_x + seg * 8u;
    let y = tile_y + row;
    let pw = comp.plane_width;
    let ph = comp.plane_height;
    let full_tile = (tile_x + 32u <= pw) && (tile_y + 32u <= ph);
    store_plane_row4(z, x0, y, full_tile, pw, ph, px[0]);
    store_plane_row4(z, x0 + 4u, y, full_tile, pw, ph, px[1]);
}

@compute @workgroup_size(128)
fn main(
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
        finish_store(z, comp, u32(tile_x), u32(tile_y), tid, horiz_ll_only);
        return;
    }
    finish_ll_out(z, u32(tile_x), u32(tile_y), tid, horiz_ll_only);
}

@compute @workgroup_size(128)
fn main_plane_store(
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
    finish_store(z, comp, u32(tile_x), u32(tile_y), tid, horiz_ll_only);
}

fn store_plane_y_row4(x0: u32, y: u32, full_tile: bool, pw: u32, ph: u32, v: vec4<f32>) {
    let r = plane_norm(v);
    if (full_tile || (x0 + 3u < pw && y < ph)) {
        textureStore(plane_y, vec2<u32>(x0 + 0u, y), vec4<f32>(r.x, 0.0, 0.0, 1.0));
        textureStore(plane_y, vec2<u32>(x0 + 1u, y), vec4<f32>(r.y, 0.0, 0.0, 1.0));
        textureStore(plane_y, vec2<u32>(x0 + 2u, y), vec4<f32>(r.z, 0.0, 0.0, 1.0));
        textureStore(plane_y, vec2<u32>(x0 + 3u, y), vec4<f32>(r.w, 0.0, 0.0, 1.0));
        return;
    }
    if (y >= ph) {
        return;
    }
    if (x0 + 0u < pw) { textureStore(plane_y, vec2<u32>(x0 + 0u, y), vec4<f32>(r.x, 0.0, 0.0, 1.0)); }
    if (x0 + 1u < pw) { textureStore(plane_y, vec2<u32>(x0 + 1u, y), vec4<f32>(r.y, 0.0, 0.0, 1.0)); }
    if (x0 + 2u < pw) { textureStore(plane_y, vec2<u32>(x0 + 2u, y), vec4<f32>(r.z, 0.0, 0.0, 1.0)); }
    if (x0 + 3u < pw) { textureStore(plane_y, vec2<u32>(x0 + 3u, y), vec4<f32>(r.w, 0.0, 0.0, 1.0)); }
}

@compute @workgroup_size(128)
fn main_plane_y_store(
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
    let row = tid >> 2u;
    let seg = tid & 3u;
    let px = lift_row8(row, seg, horiz_ll_only);
    let x0 = u32(tile_x) + seg * 8u;
    let y = u32(tile_y) + row;
    let pw = comp.plane_width;
    let ph = comp.plane_height;
    let full_tile = (u32(tile_x) + 32u <= pw) && (u32(tile_y) + 32u <= ph);
    store_plane_y_row4(x0, y, full_tile, pw, ph, px[0]);
    store_plane_y_row4(x0 + 4u, y, full_tile, pw, ph, px[1]);
}
