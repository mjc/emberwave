// Direct plane-texture store suffix for `idwt_plane_y_full.wgsl`.
// Appended only when the adapter supports storage writes to the plane format.

@group(0) @binding(3) var plane_y: texture_storage_2d<r8unorm, write>;

// Pre-round to k / 255.0 so hardware r8unorm textureStore matches pack_unorm8_4
// byte-for-byte on half-integer ties across Metal and Vulkan (decision D52).
fn plane_norm(v: vec4<f32>) -> vec4<f32> {
    return round(clamp(v + vec4<f32>(DC_SHIFT), vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0) * (1.0 / 255.0);
}

fn inverse_transform8x2_cols(tid: u32) -> array<vec4<f32>, 4> {
    let raw = inverse_transform8x2_cols_raw(tid);
    let normed = array<vec4<f32>, 4>(
        plane_norm(raw[0]),
        plane_norm(raw[1]),
        plane_norm(raw[2]),
        plane_norm(raw[3]),
    );
    return transpose_quads_4x4(tid & 3u, normed);
}

fn store_plane_quad_y_full(x: u32, y: u32, r: vec4<f32>) {
    textureStore(plane_y, vec2<u32>(x + 0u, y + 0u), vec4<f32>(r.x, 0.0, 0.0, 1.0));
    textureStore(plane_y, vec2<u32>(x + 1u, y + 0u), vec4<f32>(r.y, 0.0, 0.0, 1.0));
    textureStore(plane_y, vec2<u32>(x + 0u, y + 1u), vec4<f32>(r.z, 0.0, 0.0, 1.0));
    textureStore(plane_y, vec2<u32>(x + 1u, y + 1u), vec4<f32>(r.w, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(64)
fn main(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let packed_id = tile_ids[wg.y];
    let tile_ix = packed_id & 0xFFFu;
    let tile_iy = (packed_id >> 16u) & 0x1FFu;
    let tile_x = i32(tile_ix * 64u) + i32(wg.x) * 32;
    let tile_y = i32(tile_iy * 32u);

    let origins = tex.origin[0];
    let hl_o = vec2<i32>(i32(origins.y & 0xFFFFu), i32(origins.y >> 16u));
    let lh_o = vec2<i32>(i32(origins.z & 0xFFFFu), i32(origins.z >> 16u));
    let hh_o = vec2<i32>(i32(origins.w & 0xFFFFu), i32(origins.w >> 16u));

    let local_q = unswizzle8x8(tid);
    cover_interior_y(local_q.x, local_q.y, tile_x, tile_y, hl_o, lh_o, hh_o);
    if (tid < 20u) {
        cover_interior_y(8u + (tid & 1u), tid >> 1u, tile_x, tile_y, hl_o, lh_o, hh_o);
    } else if (tid >= 32u && tid < 48u) {
        let vi = tid - 32u;
        cover_interior_y(vi >> 1u, 8u + (vi & 1u), tile_x, tile_y, hl_o, lh_o, hh_o);
    }
    workgroupBarrier();

    inverse_transform8x2(tid);
    inverse_transform4x2(tid);
    workgroupBarrier();

    let quads = inverse_transform8x2_cols(tid);

    let row = tid >> 2u;
    let c = tid & 3u;
    let base_x = u32(tile_x) + 2u * c;
    let base_y = u32(tile_y) + 2u * row;
    store_plane_quad_y_full(base_x + 0u, base_y, quads[0]);
    store_plane_quad_y_full(base_x + 8u, base_y, quads[1]);
    store_plane_quad_y_full(base_x + 16u, base_y, quads[2]);
    store_plane_quad_y_full(base_x + 24u, base_y, quads[3]);
}
