// Subgroup-accelerated sign-count and bit-plane prefix scans for dequant_quads.wgsl.

// Prefix offsets of each 8x8 block's bit-planes ([0..15]) and total plane bytes ([16]).
var<workgroup> block8_plane_offset: array<u32, 17>;
// Per-subgroup total non-zero coefficient counts across the 128-thread workgroup.
var<workgroup> wg_sg_totals: array<u32, 32>;

fn init_workgroup_counts(tid: u32) {
}

fn prepare_plane_offsets(
    tid: u32,
    sg_lane: u32,
    sg_id: u32,
    sg_size: u32,
    tables_end: u32,
    my_cost: u32,
) {
    if (sg_size >= 16u) {
        if (sg_id == 0u) {
            let lane_cost = select(0u, my_cost, sg_lane < 16u);
            let excl = subgroupExclusiveAdd(lane_cost);
            let tot = subgroupAdd(lane_cost);
            if (sg_lane < 16u) {
                block8_plane_offset[sg_lane] = tables_end + excl;
            }
            if (sg_lane == 0u) {
                block8_plane_offset[16] = tot;
            }
        }
    } else {
        // When subgroups are narrower than 16 lanes (e.g. SIMD8 on lavapipe),
        // `tid 8..15` belong to subgroup 1; sync before `tid == 0` reads `block8_meta`.
        workgroupBarrier();
        if (tid == 0u) {
            var acc = 0u;
            for (var i = 0u; i < 16u; i = i + 1u) {
                let c = block8_meta[i] >> 24u;
                block8_plane_offset[i] = tables_end + acc;
                acc = acc + c;
            }
            block8_plane_offset[16] = acc;
        }
    }
}

fn read_plane_offsets(block8: u32, ballot: u32, tables_end: u32) -> vec2<u32> {
    return vec2<u32>(block8_plane_offset[block8], block8_plane_offset[16]);
}

fn scan_subblock_counts(
    sg_lane: u32,
    sg_id: u32,
    block8: u32,
    subblock: u32,
    ballot: u32,
    count: u32,
) -> u32 {
    let sg_excl = subgroupExclusiveAdd(count);
    let sg_total = subgroupAdd(count);
    if (sg_lane == 0u) {
        wg_sg_totals[sg_id] = sg_total;
    }
    workgroupBarrier();

    if (count == 0u) {
        return 0u;
    }
    var sg_base = 0u;
    for (var s = 0u; s < sg_id; s = s + 1u) {
        sg_base = sg_base + wg_sg_totals[s];
    }
    return sg_base + sg_excl;
}

@compute @workgroup_size(128)
fn main(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    dequant_main(tid, wg, sg_lane, sg_id, sg_size);
}
