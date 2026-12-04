// Portable lock-free sign-count and bit-plane prefix scans for dequant_quads.wgsl.
//
// Avoids workgroup atomic contention and per-thread O(16) bitmask loops on
// non-subgroup GPUs (such as PowerVR BXM-8-256).

var<workgroup> block8_plane_start: array<u32, 16>;
var<workgroup> shared_planes_total: u32;
var<workgroup> sb_counts: array<u32, 128>;
var<workgroup> block8_sign_prefix: array<u32, 16>;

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
    workgroupBarrier();
    if (tid == 0u) {
        var acc = 0u;
        for (var i = 0u; i < 16u; i = i + 1u) {
            block8_plane_start[i] = tables_end + acc;
            acc = acc + (block8_meta[i] >> 24u);
        }
        shared_planes_total = acc;
    }
}

fn read_plane_offsets(block8: u32, ballot: u32, tables_end: u32) -> vec2<u32> {
    return vec2<u32>(block8_plane_start[block8], shared_planes_total);
}

fn scan_subblock_counts(
    sg_lane: u32,
    sg_id: u32,
    block8: u32,
    subblock: u32,
    ballot: u32,
    count: u32,
) -> u32 {
    let tid = (block8 << 3u) | subblock;
    sb_counts[tid] = count;
    workgroupBarrier();

    if (tid < 16u) {
        if (((ballot >> tid) & 1u) == 0u) {
            block8_sign_prefix[tid] = 0u;
        } else {
            let base = tid << 3u;
            let c0 = sb_counts[base + 0u];
            let c1 = sb_counts[base + 1u];
            let c2 = sb_counts[base + 2u];
            let c3 = sb_counts[base + 3u];
            let c4 = sb_counts[base + 4u];
            let c5 = sb_counts[base + 5u];
            let c6 = sb_counts[base + 6u];
            let c7 = sb_counts[base + 7u];
            sb_counts[base + 0u] = 0u;
            let s1 = c0;
            sb_counts[base + 1u] = s1;
            let s2 = s1 + c1;
            sb_counts[base + 2u] = s2;
            let s3 = s2 + c2;
            sb_counts[base + 3u] = s3;
            let s4 = s3 + c3;
            sb_counts[base + 4u] = s4;
            let s5 = s4 + c4;
            sb_counts[base + 5u] = s5;
            let s6 = s5 + c5;
            sb_counts[base + 6u] = s6;
            let s7 = s6 + c6;
            sb_counts[base + 7u] = s7;
            block8_sign_prefix[tid] = s7 + c7;
        }
    }
    workgroupBarrier();

    if (count == 0u) {
        return 0u;
    }
    var b8_off = 0u;
    for (var i = 0u; i < block8; i = i + 1u) {
        b8_off = b8_off + block8_sign_prefix[i];
    }
    return b8_off + sb_counts[tid];
}

@compute @workgroup_size(128)
fn main(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    dequant_main(tid, wg, 0u, 0u, 0u);
}
