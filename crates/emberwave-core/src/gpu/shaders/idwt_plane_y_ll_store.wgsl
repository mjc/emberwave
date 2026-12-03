// Direct plane-texture store suffix for `idwt_plane_y_ll.wgsl`.
// Appended only when the adapter supports storage writes to the plane format.

@group(0) @binding(3) var plane_y: texture_storage_2d<r8unorm, write>;

// Pre-round to k / 255.0 so hardware r8unorm textureStore matches pack_unorm8_4
// byte-for-byte on half-integer ties across Metal and Vulkan (decision D52).
fn plane_norm(v: vec4<f32>) -> vec4<f32> {
    return round(clamp(v + vec4<f32>(DC_SHIFT), vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0) * (1.0 / 255.0);
}

fn inverse_transform8x2_cols_ll(tid: u32) -> array<vec4<f32>, 4> {
    let raw = inverse_transform8x2_cols_ll_raw(tid);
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
    let packed_id = tile_ids[tex.ll_end - 1u - wg.y];
    let tile_ix = packed_id & 0xFFFu;
    let tile_iy = (packed_id >> 16u) & 0x1FFu;
    let tile_x = i32(tile_ix * 64u) + i32(wg.x) * 32;
    let tile_y = i32(tile_iy * 32u);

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

    let base_qx = (tile_x >> 2) - 1;
    let base_qy = (tile_y >> 2) - 1;
    let ll0 = textureLoad(ll_in, vec2<i32>(base_qx + i32(local_q.x), base_qy + i32(local_q.y)), 0, 0);
    var lla = vec4<f32>(0.0);
    if (has_apron) {
        lla = textureLoad(ll_in, vec2<i32>(base_qx + i32(apron_x), base_qy + i32(apron_y)), 0, 0);
    }
    write_shared_4x4_ll(local_q.x, local_q.y, ll0);
    if (has_apron) {
        write_shared_4x4_ll(apron_x, apron_y, lla);
    }
    workgroupBarrier();

    inverse_transform8x2_ll(tid);
    inverse_transform4x2_ll(tid);
    workgroupBarrier();

    let quads = inverse_transform8x2_cols_ll(tid);

    let row = tid >> 2u;
    let c = tid & 3u;
    let base_x = u32(tile_x) + 2u * c;
    let base_y = u32(tile_y) + 2u * row;
    store_plane_quad_y_full(base_x + 0u, base_y, quads[0]);
    store_plane_quad_y_full(base_x + 8u, base_y, quads[1]);
    store_plane_quad_y_full(base_x + 16u, base_y, quads[2]);
    store_plane_quad_y_full(base_x + 24u, base_y, quads[3]);
}
