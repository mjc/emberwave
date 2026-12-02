// Quad-buffer publish for dequant_quads.wgsl. Format 0 stays in the pyramid,
// which `store_subblock` already wrote. A partial 4x2 uses the per-sample store.

fn commit_4x2(band: BandInfo, x0: u32, y0: u32, v0: f32, v1: f32, v2: f32, v3: f32, v4: f32, v5: f32, v6: f32, v7: f32) {
    if (band.format == 0u) {
        return;
    }
    if (x0 + 3u < band.width && y0 + 1u < band.height) {
        write_quads_4x2(band, x0, y0, v0, v1, v2, v3, v4, v5, v6, v7);
    } else {
        quad_store(band, x0 + 0u, y0 + 0u, v0);
        quad_store(band, x0 + 0u, y0 + 1u, v1);
        quad_store(band, x0 + 1u, y0 + 0u, v2);
        quad_store(band, x0 + 1u, y0 + 1u, v3);
        quad_store(band, x0 + 2u, y0 + 0u, v4);
        quad_store(band, x0 + 2u, y0 + 1u, v5);
        quad_store(band, x0 + 3u, y0 + 0u, v6);
        quad_store(band, x0 + 3u, y0 + 1u, v7);
    }
}
