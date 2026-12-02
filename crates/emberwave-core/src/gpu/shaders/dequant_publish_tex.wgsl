// Atlas publish for dequant_quads.wgsl. Each thread owns a whole 4x2, so both
// quads are written here. Levels below 4 store into the rgba16float atlas
// (binding 10); coarser levels store into the rgba32float atlas (binding 11)
// to preserve full precision across multi-level lifting. Matches
// CODED_FP16_LEVELS in layout.rs.
// pad0 and pad1 are the band's origin in its atlas, in quad coordinates.

@group(0) @binding(10) var coded_f16: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(11) var coded_f32: texture_storage_2d_array<rgba32float, write>;

fn store_atlas_quad(qx: u32, qy: u32, x: u32, y: u32, band: BandInfo, ee: f32, oe: f32, eo: f32, oo: f32) {
    let x_even = x < band.width;
    let x_odd = x + 1u < band.width;
    if (!x_even && !x_odd) {
        return;
    }
    let y_even = y < band.height;
    let y_odd = y + 1u < band.height;
    var q = vec4<f32>(0.0);
    if (x_even && y_even) { q.x = ee; }
    if (x_odd && y_even) { q.y = oe; }
    if (x_even && y_odd) { q.z = eo; }
    if (x_odd && y_odd) { q.w = oo; }
    if (band.level >= 4u) {
        textureStore(coded_f32, vec2<u32>(qx, qy), 0, q);
    } else {
        textureStore(coded_f16, vec2<u32>(qx, qy), 0, q);
    }
}

fn commit_4x2(band: BandInfo, x0: u32, y0: u32, v0: f32, v1: f32, v2: f32, v3: f32, v4: f32, v5: f32, v6: f32, v7: f32) {
    if (x0 >= band.width || y0 >= band.height) {
        return;
    }
    let qx = band.pad0 + (x0 >> 1u);
    let qy = band.pad1 + (y0 >> 1u);
    // (x0, y0), (x0+1, y0), (x0, y0+1), (x0+1, y0+1).
    if (x0 + 3u < band.width && y0 + 1u < band.height) {
        let q0 = vec4<f32>(v0, v2, v1, v3);
        let q1 = vec4<f32>(v4, v6, v5, v7);
        if (band.level >= 4u) {
            textureStore(coded_f32, vec2<u32>(qx, qy), 0, q0);
            textureStore(coded_f32, vec2<u32>(qx + 1u, qy), 0, q1);
        } else {
            textureStore(coded_f16, vec2<u32>(qx, qy), 0, q0);
            textureStore(coded_f16, vec2<u32>(qx + 1u, qy), 0, q1);
        }
        return;
    }
    store_atlas_quad(qx, qy, x0, y0, band, v0, v2, v1, v3);
    store_atlas_quad(qx + 1u, qy, x0 + 2u, y0, band, v4, v6, v5, v7);
}
