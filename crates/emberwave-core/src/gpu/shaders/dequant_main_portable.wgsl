// Portable sign-count and bit-plane prefix scans for dequant_quads.wgsl.

// Eight 4-bit subblock sign counts (0..=8) packed into one u32 per 8x8 block.
var<workgroup> block8_packed_counts: array<atomic<u32>, 16>;

fn init_workgroup_counts(tid: u32) {
    if (tid < 16u) {
        atomicStore(&block8_packed_counts[tid], 0u);
    }
}

fn prepare_plane_offsets(
    tid: u32,
    sg_lane: u32,
    sg_id: u32,
    sg_size: u32,
    tables_end: u32,
    my_cost: u32,
) {
}

fn read_plane_offsets(block8: u32, ballot: u32, tables_end: u32) -> vec2<u32> {
    var plane_start = tables_end;
    var planes_total = 0u;
    var active_bits = ballot;
    while (active_bits != 0u) {
        let r = firstTrailingBit(active_bits);
        active_bits = active_bits & (active_bits - 1u);
        let cost = block8_meta[r] >> 24u;
        plane_start = plane_start + select(0u, cost, r < block8);
        planes_total = planes_total + cost;
    }
    return vec2<u32>(plane_start, planes_total);
}

fn scan_subblock_counts(
    sg_lane: u32,
    sg_id: u32,
    block8: u32,
    subblock: u32,
    ballot: u32,
    count: u32,
) -> u32 {
    if (count != 0u) {
        atomicOr(&block8_packed_counts[block8], count << (subblock * 4u));
    }
    workgroupBarrier();

    if (count == 0u) {
        return 0u;
    }
    var exclusive = 0u;
    var rem = ballot & ((1u << block8) - 1u);
    while (rem != 0u) {
        let r = firstTrailingBit(rem);
        rem = rem & (rem - 1u);
        let p = atomicLoad(&block8_packed_counts[r]);
        let s1 = (p & 0x0f0f0f0fu) + ((p >> 4u) & 0x0f0f0f0fu);
        exclusive = exclusive + ((s1 * 0x01010101u) >> 24u);
    }
    let mask = (1u << (subblock * 4u)) - 1u;
    let below_counts = atomicLoad(&block8_packed_counts[block8]) & mask;
    let sb1 = (below_counts & 0x0f0f0f0fu) + ((below_counts >> 4u) & 0x0f0f0f0fu);
    return exclusive + ((sb1 * 0x01010101u) >> 24u);
}

@compute @workgroup_size(128)
fn main(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    dequant_main(tid, wg, 0u, 0u, 0u);
}
