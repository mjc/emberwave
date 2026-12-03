// Direct plane-texture store suffix for `idwt_plane_y_lh_wg128.wgsl`.
// Appended only when the adapter supports storage writes to the plane format.

@group(0) @binding(3) var plane_y: texture_storage_2d<r8unorm, write>;
@group(0) @binding(4) var plane_cb: texture_storage_2d<r8unorm, write>;
@group(0) @binding(5) var plane_cr: texture_storage_2d<r8unorm, write>;

fn plane_norm(v: vec4<f32>) -> vec4<f32> {
    return round(clamp(v + vec4<f32>(DC_SHIFT), vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0) * (1.0 / 255.0);
}

@compute @workgroup_size(128)
fn main(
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
    let x0 = u32(tile_x) + seg * 8u;
    let y = u32(tile_y) + row;
    let r0 = plane_norm(px[0]);
    let r1 = plane_norm(px[1]);
    textureStore(plane_y, vec2<u32>(x0 + 0u, y), vec4<f32>(r0.x, 0.0, 0.0, 1.0));
    textureStore(plane_y, vec2<u32>(x0 + 1u, y), vec4<f32>(r0.y, 0.0, 0.0, 1.0));
    textureStore(plane_y, vec2<u32>(x0 + 2u, y), vec4<f32>(r0.z, 0.0, 0.0, 1.0));
    textureStore(plane_y, vec2<u32>(x0 + 3u, y), vec4<f32>(r0.w, 0.0, 0.0, 1.0));
    textureStore(plane_y, vec2<u32>(x0 + 4u, y), vec4<f32>(r1.x, 0.0, 0.0, 1.0));
    textureStore(plane_y, vec2<u32>(x0 + 5u, y), vec4<f32>(r1.y, 0.0, 0.0, 1.0));
    textureStore(plane_y, vec2<u32>(x0 + 6u, y), vec4<f32>(r1.z, 0.0, 0.0, 1.0));
    textureStore(plane_y, vec2<u32>(x0 + 7u, y), vec4<f32>(r1.w, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(128)
fn main_l1_mixed_store(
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
        let x0 = u32(tile_x) + seg * 8u;
        let y = u32(tile_y) + row;
        let r0 = plane_norm(px[0]);
        let r1 = plane_norm(px[1]);
        if (z == 1u) {
            textureStore(plane_cb, vec2<u32>(x0 + 0u, y), vec4<f32>(r0.x, 0.0, 0.0, 1.0));
            textureStore(plane_cb, vec2<u32>(x0 + 1u, y), vec4<f32>(r0.y, 0.0, 0.0, 1.0));
            textureStore(plane_cb, vec2<u32>(x0 + 2u, y), vec4<f32>(r0.z, 0.0, 0.0, 1.0));
            textureStore(plane_cb, vec2<u32>(x0 + 3u, y), vec4<f32>(r0.w, 0.0, 0.0, 1.0));
            textureStore(plane_cb, vec2<u32>(x0 + 4u, y), vec4<f32>(r1.x, 0.0, 0.0, 1.0));
            textureStore(plane_cb, vec2<u32>(x0 + 5u, y), vec4<f32>(r1.y, 0.0, 0.0, 1.0));
            textureStore(plane_cb, vec2<u32>(x0 + 6u, y), vec4<f32>(r1.z, 0.0, 0.0, 1.0));
            textureStore(plane_cb, vec2<u32>(x0 + 7u, y), vec4<f32>(r1.w, 0.0, 0.0, 1.0));
        } else {
            textureStore(plane_cr, vec2<u32>(x0 + 0u, y), vec4<f32>(r0.x, 0.0, 0.0, 1.0));
            textureStore(plane_cr, vec2<u32>(x0 + 1u, y), vec4<f32>(r0.y, 0.0, 0.0, 1.0));
            textureStore(plane_cr, vec2<u32>(x0 + 2u, y), vec4<f32>(r0.z, 0.0, 0.0, 1.0));
            textureStore(plane_cr, vec2<u32>(x0 + 3u, y), vec4<f32>(r0.w, 0.0, 0.0, 1.0));
            textureStore(plane_cr, vec2<u32>(x0 + 4u, y), vec4<f32>(r1.x, 0.0, 0.0, 1.0));
            textureStore(plane_cr, vec2<u32>(x0 + 5u, y), vec4<f32>(r1.y, 0.0, 0.0, 1.0));
            textureStore(plane_cr, vec2<u32>(x0 + 6u, y), vec4<f32>(r1.z, 0.0, 0.0, 1.0));
            textureStore(plane_cr, vec2<u32>(x0 + 7u, y), vec4<f32>(r1.w, 0.0, 0.0, 1.0));
        }
        return;
    }
    finish_ll_out_lh(z, u32(tile_x), u32(tile_y), tid);
}
