fn clear_subblock(band: BandInfo, x0: u32, y0: u32) {
    if (band.format == 0u) {
        for (var dx = 0u; dx < 4u; dx++) {
            pyramid_store(band, x0 + dx, y0, 0.0);
            pyramid_store(band, x0 + dx, y0 + 1u, 0.0);
        }
    }
    commit_4x2(band, x0, y0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
}

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let block_index = wg.y * params.grid_width + wg.x;
    if (block_index >= params.block_count || params.conceal != 1u) {
        return;
    }

    var band_slot = 0u;
    var step = 32u;
    loop {
        let probe = band_slot + step;
        if (probe < params.band_count && block_index >= params.bands[probe].first_block) {
            band_slot = probe;
        }
        if (step == 1u) {
            break;
        }
        step = step >> 1u;
    }
    let band = params.bands[band_slot];
    if (band.level >= COARSEST_LEVEL) {
        return;
    }
    if (tid == 0u) {
        shared_offset = block_offsets[block_index];
        atomicStore(&largest, 0u);
    }
    workgroupBarrier();
    if (workgroupUniformLoad(&shared_offset) != MISSING_BLOCK) {
        return;
    }
    let relative = block_index - band.first_block;
    let block_x = relative % band.blocks_x;
    let block_y = relative / band.blocks_x;

    let shift = COARSEST_LEVEL - band.level;
    let x0 = max((block_x * BLOCK_SIZE) >> shift, 1u) - 1u;
    let y0 = max((block_y * BLOCK_SIZE) >> shift, 1u) - 1u;
    let x1 = min((((block_x + 1u) * BLOCK_SIZE) >> shift) + 1u, conceal.coarse_width);
    let y1 = min((((block_y + 1u) * BLOCK_SIZE) >> shift) + 1u, conceal.coarse_height);
    let width = select(0u, x1 - x0, x1 > x0);
    let per_band = width * select(0u, y1 - y0, y1 > y0);
    let band_floats = conceal.coarse_width * conceal.coarse_height;
    let current_base = conceal.pyramid_offset[band.component];
    let last_base = conceal.last_offset[band.component];
    var most = 0.0;
    for (var i = tid; i < 4u * per_band; i += 128u) {
        let at = (i / per_band) * band_floats
            + (y0 + (i % per_band) / width) * conceal.coarse_width
            + x0 + (i % per_band) % width;
        most = max(most, abs(pyramid[current_base + at] - last[last_base + at]));
    }
    atomicMax(&largest, bitcast<u32>(most));
    workgroupBarrier();
    if (tid == 0u) {
        moved = u32(bitcast<f32>(atomicLoad(&largest)) > conceal.threshold);
    }
    if (workgroupUniformLoad(&moved) == 0u) {
        return;
    }

    let block8 = tid >> 3u;
    let subblock = tid & 7u;
    let x = block_x * BLOCK_SIZE + 8u * (block8 & 3u) + 4u * (subblock >> 2u);
    let y = block_y * BLOCK_SIZE + 8u * (block8 >> 2u) + 2u * (subblock & 3u);
    clear_subblock(band, x, y);
}
