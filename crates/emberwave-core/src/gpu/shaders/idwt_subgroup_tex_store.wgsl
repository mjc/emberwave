// Direct plane-texture store suffix for `idwt_subgroup_tex.wgsl`.
// Appended only when the adapter supports storage writes to the plane format.

@group(0) @binding(3) var plane_y: texture_storage_2d<r8unorm, write>;
@group(0) @binding(4) var plane_cb: texture_storage_2d<r8unorm, write>;
@group(0) @binding(5) var plane_cr: texture_storage_2d<r8unorm, write>;

// Pre-round to k / 255.0 so hardware r8unorm textureStore matches pack_unorm8_4
// byte-for-byte on half-integer ties across Metal and Vulkan (decision D52).
fn plane_norm(v: vec4<f32>) -> vec4<f32> {
    return round(clamp(v + vec4<f32>(DC_SHIFT), vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0) * (1.0 / 255.0);
}

fn store_plane_quad_y_full(x: u32, y: u32, r: vec4<f32>) {
    textureStore(plane_y, vec2<u32>(x + 0u, y + 0u), vec4<f32>(r.x, 0.0, 0.0, 1.0));
    textureStore(plane_y, vec2<u32>(x + 1u, y + 0u), vec4<f32>(r.y, 0.0, 0.0, 1.0));
    textureStore(plane_y, vec2<u32>(x + 0u, y + 1u), vec4<f32>(r.z, 0.0, 0.0, 1.0));
    textureStore(plane_y, vec2<u32>(x + 1u, y + 1u), vec4<f32>(r.w, 0.0, 0.0, 1.0));
}

fn store_plane_quad_y_edge(x: u32, y: u32, pw: u32, ph: u32, r: vec4<f32>) {
    if (x + 1u < pw && y + 1u < ph) {
        store_plane_quad_y_full(x, y, r);
    } else {
        if (x < pw && y < ph) { textureStore(plane_y, vec2<u32>(x, y), vec4<f32>(r.x, 0.0, 0.0, 1.0)); }
        if (x + 1u < pw && y < ph) { textureStore(plane_y, vec2<u32>(x + 1u, y), vec4<f32>(r.y, 0.0, 0.0, 1.0)); }
        if (x < pw && y + 1u < ph) { textureStore(plane_y, vec2<u32>(x, y + 1u), vec4<f32>(r.z, 0.0, 0.0, 1.0)); }
    }
}

fn store_plane_quad(z: u32, x: u32, y: u32, full_tile: bool, pw: u32, ph: u32, r: vec4<f32>) {
    if (full_tile || (x + 1u < pw && y + 1u < ph)) {
        if (z == 0u) {
            store_plane_quad_y_full(x, y, r);
        } else if (z == 1u) {
            textureStore(plane_cb, vec2<u32>(x + 0u, y + 0u), vec4<f32>(r.x, 0.0, 0.0, 1.0));
            textureStore(plane_cb, vec2<u32>(x + 1u, y + 0u), vec4<f32>(r.y, 0.0, 0.0, 1.0));
            textureStore(plane_cb, vec2<u32>(x + 0u, y + 1u), vec4<f32>(r.z, 0.0, 0.0, 1.0));
            textureStore(plane_cb, vec2<u32>(x + 1u, y + 1u), vec4<f32>(r.w, 0.0, 0.0, 1.0));
        } else {
            textureStore(plane_cr, vec2<u32>(x + 0u, y + 0u), vec4<f32>(r.x, 0.0, 0.0, 1.0));
            textureStore(plane_cr, vec2<u32>(x + 1u, y + 0u), vec4<f32>(r.y, 0.0, 0.0, 1.0));
            textureStore(plane_cr, vec2<u32>(x + 0u, y + 1u), vec4<f32>(r.z, 0.0, 0.0, 1.0));
            textureStore(plane_cr, vec2<u32>(x + 1u, y + 1u), vec4<f32>(r.w, 0.0, 0.0, 1.0));
        }
    } else if (z == 0u) {
        if (x < pw && y < ph) { textureStore(plane_y, vec2<u32>(x, y), vec4<f32>(r.x, 0.0, 0.0, 1.0)); }
        if (x + 1u < pw && y < ph) { textureStore(plane_y, vec2<u32>(x + 1u, y), vec4<f32>(r.y, 0.0, 0.0, 1.0)); }
        if (x < pw && y + 1u < ph) { textureStore(plane_y, vec2<u32>(x, y + 1u), vec4<f32>(r.z, 0.0, 0.0, 1.0)); }
    } else if (z == 1u) {
        if (x < pw && y < ph) { textureStore(plane_cb, vec2<u32>(x, y), vec4<f32>(r.x, 0.0, 0.0, 1.0)); }
        if (x + 1u < pw && y < ph) { textureStore(plane_cb, vec2<u32>(x + 1u, y), vec4<f32>(r.y, 0.0, 0.0, 1.0)); }
        if (x < pw && y + 1u < ph) { textureStore(plane_cb, vec2<u32>(x, y + 1u), vec4<f32>(r.z, 0.0, 0.0, 1.0)); }
    } else {
        if (x < pw && y < ph) { textureStore(plane_cr, vec2<u32>(x, y), vec4<f32>(r.x, 0.0, 0.0, 1.0)); }
        if (x + 1u < pw && y < ph) { textureStore(plane_cr, vec2<u32>(x + 1u, y), vec4<f32>(r.y, 0.0, 0.0, 1.0)); }
        if (x < pw && y + 1u < ph) { textureStore(plane_cr, vec2<u32>(x, y + 1u), vec4<f32>(r.z, 0.0, 0.0, 1.0)); }
    }
}

@compute @workgroup_size(64)
fn main_plane(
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
    let normed = Quads4(
        plane_norm(raw.q0),
        plane_norm(raw.q1),
        plane_norm(raw.q2),
        plane_norm(raw.q3),
    );
    let quads = transpose_quads_4x4(tid & 3u, normed);

    let pw = params.comps[z].plane_width;
    let ph = params.comps[z].plane_height;
    let row = tid >> 2u;
    let c = tid & 3u;
    let base_x = u32(tile_x) + 2u * c;
    let base_y = u32(tile_y) + 2u * row;
    let full_tile = (u32(tile_x) + 32u <= pw) && (u32(tile_y) + 32u <= ph);
    let n_quads = 4u + min(pw, 0u);
    for (var s = 0u; s < n_quads; s = s + 1u) {
        let q = select(
            select(quads.q0, quads.q1, s == 1u),
            select(quads.q2, quads.q3, s == 3u),
            s >= 2u,
        );
        store_plane_quad(z, base_x + 8u * s, base_y, full_tile, pw, ph, q);
    }
}

// YUV420 level 0: luma-only plane writes (drops plane_cb/plane_cr bindings and
// per-quad z/edge branches).
@compute @workgroup_size(64)
fn main_plane_y(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let packed_id = tile_ids[wg.y];
    let tile_ix = packed_id & 0xFFFu;
    let tile_iy = (packed_id >> 16u) & 0x1FFu;
    let mask = select((packed_id >> 25u) & 7u, (packed_id >> 12u) & 7u, wg.x == 1u);
    let tile_mode = packed_id >> 30u;
    let tile_x = i32(tile_ix * 64u) + i32(wg.x) * 32;
    let tile_y = i32(tile_iy * 32u);
    let iw = i32(params.image_width);
    let ih = i32(params.image_height);
    if (tile_x >= iw || tile_y >= ih) {
        return;
    }

    let ll_only = (tile_mode == 1u) || (tile_mode == 2u && mask == 0u);
    fill_shared_tile(0u, tile_x, tile_y, iw, ih, tid, tile_mode, mask, ll_only);
    let raw = inverse_transform8x2_cols_raw(tid, ll_only);
    let normed = Quads4(
        plane_norm(raw.q0),
        plane_norm(raw.q1),
        plane_norm(raw.q2),
        plane_norm(raw.q3),
    );
    let quads = transpose_quads_4x4(tid & 3u, normed);

    let pw = params.comps[0].plane_width;
    let ph = params.comps[0].plane_height;
    let row = tid >> 2u;
    let c = tid & 3u;
    let base_x = u32(tile_x) + 2u * c;
    let base_y = u32(tile_y) + 2u * row;
    if ((u32(tile_x) + 32u <= pw) && (u32(tile_y) + 32u <= ph)) {
        store_plane_quad_y_full(base_x + 0u, base_y, quads.q0);
        store_plane_quad_y_full(base_x + 8u, base_y, quads.q1);
        store_plane_quad_y_full(base_x + 16u, base_y, quads.q2);
        store_plane_quad_y_full(base_x + 24u, base_y, quads.q3);
    } else {
        store_plane_quad_y_edge(base_x + 0u, base_y, pw, ph, quads.q0);
        store_plane_quad_y_edge(base_x + 8u, base_y, pw, ph, quads.q1);
        store_plane_quad_y_edge(base_x + 16u, base_y, pw, ph, quads.q2);
        store_plane_quad_y_edge(base_x + 24u, base_y, pw, ph, quads.q3);
    }
}
