//! The generated FlashAttention-2 encoder self-attention kernel.
//!
//! One workgroup owns `BQ` query rows of **one** head of **one** chunk, reading
//! the encoder's packed `qkv` (`[rows, 3 * hidden]`, `q` at column `0`, `k` at
//! `hidden`, `v` at `2 * hidden`) and writing `out` (`[rows, hidden]`). Chunks of
//! a packed encoder batch are selected with `wid.z` through a tiny `spans`
//! buffer, so one dispatch covers every chunk of a wave.
//!
//! # Geometry
//!
//! 128 threads, `tx = lid % 8`, `ty = lid / 8`: sixteen row groups of eight lanes.
//! Each lane owns `RP = BQ / 16` query rows, `KP = BK / 8` keys of every key tile
//! and `OC = head_dim / 32` whole `vec4<f32>` output columns, so the register tile
//! is `RP * KP` scores and `RP * OC` accumulators — no shared `P` tile and no
//! `head_dim`-specific code path. `head_dim` must be a multiple of 32 so the
//! `head_dim / 8` columns of a lane divide into `vec4`s exactly (96 -> 3, 160 -> 5,
//! 64 -> 2).
//!
//! # Why it is fast
//!
//! * Every global load and every shared read is a `vec4<f32>` (`LDS.128`), and
//!   the three shared tiles are XOR-swizzled so the eight lanes of a row group
//!   never collide.
//! * The online-softmax row maximum, the row sum **and** the `P @ V` weight
//!   exchange are three `subgroupShuffleXor`s (deltas `4, 2, 1`) over the eight
//!   lanes of a row group: no barrier, no shared round trip. That path runs
//!   whenever the resolved capabilities allow an eight-lane subgroup
//!   reduction (adapter `subgroup_min_size >= 8`, captured once by
//!   `GpuContext`; not every vendor reports the width its silicon runs).
//!   Without it the same kernel reads `P` back from shared memory instead,
//!   with the same tile.
//! * **Never emit `enable subgroups;`** — `wgpu 30`'s Naga rejects the directive,
//!   and the builtins are available from `Features::SUBGROUP` alone.
//!
//! The shared swizzle is `slot ^ (row & SWZ)` with `SWZ = 7`, i.e. it permutes
//! within each group of eight slots, so it always stays inside the plane however
//! narrow `HDR` is (`head_dim = 96` gives a 24-slot plane). A `& 15` mask — fine
//! for `head_dim = 64` — would run past the end of a 24-slot plane and read a
//! neighbouring row.
//!
//! The `BQ` tier is chosen from the adapter's `max_compute_workgroup_storage_size`
//! and the head width: `RP = 4` while `head_dim <= 96`, `RP = 2` above it (a
//! `head_dim = 160` tile with `RP = 4` would hold 80 accumulators and spill the
//! register file).

/// The `BQ` tier this kernel is generated for: `16 * RP` query rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlashTile {
    /// Query rows per workgroup.
    pub bq: usize,
    /// Keys per tile.
    pub bk: usize,
    /// Use the eight-lane subgroup reductions instead of shared memory.
    pub subgroup: bool,
}

impl FlashTile {
    /// Rows per row group.
    pub fn rows_per_group(self) -> usize {
        self.bq / 16
    }

    /// Keys per lane.
    pub fn keys_per_lane(self) -> usize {
        self.bk / 8
    }

    /// Workgroup storage this tile needs for one head width.
    pub fn storage_bytes(self, head_dim: usize) -> usize {
        let hdr = head_dim / 4;
        let planes = if self.subgroup {
            // `P` lives in registers under the subgroup path.
            2 * self.bk * hdr
        } else {
            // `P` (f32) and one `vec4` per thread of reduction scratch. The
            // reduction must not borrow `sv`, which already holds `V` by then.
            2 * self.bk * hdr + self.bq * self.bk
        };
        (self.bq * hdr + planes) * 16 + if self.subgroup { 0 } else { 128 * 16 }
    }

    pub fn label(self) -> String {
        format!(
            "{}x{}_{}",
            self.bq,
            self.bk,
            if self.subgroup { "sub" } else { "smem" }
        )
    }
}

/// Immutable adapter capabilities the FlashAttention tier is resolved
/// against. `GpuContext` captures one of these when the device opens
/// (limits, probed subgroup support, and the `CT_FLASH_SUB` /
/// `CT_FLASH_TILE` overrides, each read exactly once), so every consumer —
/// scratch allocation, dispatch, benchmarks — derives the plan from the same
/// snapshot and the decision cannot diverge between allocation and dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlashCaps {
    /// `max_compute_workgroup_storage_size` of the opened device (already
    /// clamped to the portable range by `GpuContext`).
    pub max_workgroup_storage: usize,
    /// Whether the eight-lane `subgroupShuffleXor` reduction may be emitted.
    pub subgroup_xor8: bool,
    /// Optional `CT_FLASH_TILE` query-rows override; applied only when the
    /// resulting tile's geometry is representable and fits this adapter.
    pub bq_override: Option<usize>,
}

impl FlashCaps {
    /// Capabilities with no query-rows override.
    pub fn new(max_workgroup_storage: usize, subgroup_xor8: bool) -> Self {
        Self {
            max_workgroup_storage,
            subgroup_xor8,
            bq_override: None,
        }
    }
}

/// The tier ladder for one head width under one capability snapshot.
/// `None` when the adapter cannot hold even the smallest tile; callers treat
/// that as "streaming attention", never as an error. This pure function is
/// the single place the FlashAttention plan is decided.
pub fn tile(head_dim: usize, caps: FlashCaps) -> Option<FlashTile> {
    if !head_dim.is_multiple_of(32) || head_dim < 32 {
        return None;
    }
    let subgroup = caps.subgroup_xor8;
    // `RP = 4` only while the accumulators still fit: `RP * OC` `vec4`s.
    let deep = head_dim <= 96;
    let mut tiers = Vec::new();
    if deep {
        tiers.push(FlashTile {
            bq: 64,
            bk: 16,
            subgroup,
        });
    }
    tiers.push(FlashTile {
        bq: 32,
        bk: 16,
        subgroup,
    });
    tiers.push(FlashTile {
        bq: 16,
        bk: 16,
        subgroup,
    });
    let ladder = tiers
        .into_iter()
        .find(|tile| tile.storage_bytes(head_dim) <= caps.max_workgroup_storage)?;
    // The query-rows override may only widen/narrow within the kernel's
    // representable geometry and this adapter's storage limit; an override
    // that does not fit is ignored rather than dispatched into a failed
    // pipeline creation.
    if let Some(bq) = caps.bq_override {
        let candidate = FlashTile { bq, ..ladder };
        if bq.is_multiple_of(16)
            && (1..=4).contains(&candidate.rows_per_group())
            && candidate.storage_bytes(head_dim) <= caps.max_workgroup_storage
        {
            return Some(candidate);
        }
    }
    Some(ladder)
}

/// Emits the WGSL for one tile and head width.
pub fn source(tile: FlashTile, head_dim: usize) -> String {
    let FlashTile { bq, bk, subgroup } = tile;
    let rp = tile.rows_per_group();
    let kp = tile.keys_per_lane();
    let hdr = head_dim / 4;
    let oc = hdr / 8;
    let qload = bq * hdr / 128;
    let kvload = bk * hdr / 128;
    assert!(
        head_dim.is_multiple_of(32),
        "head_dim must be a 32-multiple"
    );
    assert!((1..=4).contains(&rp), "RP must fit the P shuffle");
    assert_eq!(bq * hdr % 128, 0);
    assert_eq!(bk * hdr % 128, 0);

    let mut s = String::new();
    s.push_str(
        "// Generated by `src/flash_attn_wgsl.rs`: FlashAttention-2 encoder\n\
         // self-attention, one workgroup per (query block, head, chunk).\n\
         //\n\
         // Never `enable subgroups;`: `wgpu 30`'s Naga rejects the directive while the\n\
         // subgroup builtins are available from `Features::SUBGROUP` alone.\n\
         struct FlashParams {\n\
         \x20   hidden: u32,\n\
         \x20   heads: u32,\n\
         \x20   scale: f32,\n\
         \x20   _p0: u32,\n\
         };\n\
         \n\
         @group(0) @binding(0) var<uniform> p: FlashParams;\n\
         /// Packed `[rows, 3 * hidden]`: `q` at 0, `k` at `hidden`, `v` at `2 * hidden`.\n\
         @group(0) @binding(1) var<storage, read> qkv: array<vec4<f32>>;\n\
         /// `[chunks, 2]`: `(base row, frames)` of each chunk of the packed batch.\n\
         @group(0) @binding(2) var<storage, read> spans: array<u32>;\n\
         @group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;\n",
    );
    s.push_str(&format!(
        "\nconst BQ: u32 = {bq}u;\nconst BK: u32 = {bk}u;\nconst RP: u32 = {rp}u;\n\
         const KP: u32 = {kp}u;\n/// `vec4<f32>` per head row.\nconst HDR: u32 = {hdr}u;\n\
         /// `vec4<f32>` output columns per lane.\nconst OC: u32 = {oc}u;\n\
         /// Swizzle mask of the shared planes (`HDR` is a multiple of 8).\nconst SWZ: u32 = 7u;\n"
    ));
    s.push_str(&format!(
        "var<workgroup> sq: array<vec4<f32>, {}>;\n",
        bq * hdr
    ));
    s.push_str(&format!(
        "var<workgroup> sk: array<vec4<f32>, {}>;\n",
        bk * hdr
    ));
    s.push_str(&format!(
        "var<workgroup> sv: array<vec4<f32>, {}>;\n",
        bk * hdr
    ));
    if !subgroup {
        // `P` read back per query row (`[BQ, BK]`), plus one `vec4` per thread of
        // reduction scratch: `sv` already holds `V`, so the row maximum and row
        // sum cannot borrow it.
        s.push_str(&format!(
            "var<workgroup> sp: array<f32, {}>;\nvar<workgroup> sr: array<vec4<f32>, 128>;\n",
            bq * bk
        ));
    }

    s.push_str(
        "\n@compute @workgroup_size(128)\n\
         fn main(\n\
         \x20   @builtin(workgroup_id) wid: vec3<u32>,\n\
         \x20   @builtin(local_invocation_id) lid: vec3<u32>,\n\
         ) {\n\
         \x20   let t = lid.x;\n\
         \x20   let tx = t % 8u;\n\
         \x20   let ty = t / 8u;\n\
         \x20   let base = spans[wid.z * 2u];\n\
         \x20   let frames = spans[wid.z * 2u + 1u];\n\
         \x20   let q0 = wid.x * BQ;\n\
         \x20   let rs4 = (p.hidden * 3u) / 4u;\n\
         \x20   let hd4 = p.hidden / 4u;\n\
         \x20   let qb = wid.y * HDR;\n\
         \x20   let kb = hd4 + qb;\n\
         \x20   let vb = hd4 * 2u + qb;\n",
    );
    // Per-lane geometry.
    for i in 0..rp {
        s.push_str(&format!(
            "    let r{i} = ty * RP + {i}u;\n    let qs{i} = r{i} & SWZ;\n"
        ));
    }
    for j in 0..kp {
        s.push_str(&format!(
            "    let c{j} = tx * KP + {j}u;\n    let kc{j} = c{j} * HDR;\n    let ks{j} = (c{j} / KP) & SWZ;\n"
        ));
    }
    for o in 0..oc {
        s.push_str(&format!("    let vc{o} = tx + {o}u * 8u;\n"));
    }
    for i in 0..rp {
        for o in 0..oc {
            s.push_str(&format!("    var o{i}{o} = vec4<f32>(0.0);\n"));
        }
        s.push_str(&format!("    var m{i} = -1.0e30;\n    var l{i} = 0.0;\n"));
    }
    // Stage `Q` once.
    for i in 0..qload {
        s.push_str(&format!(
            "    {{\n        let n = t + {}u;\n        let rq = n / HDR;\n        let cq = n % HDR;\n\
             \x20       let gq = q0 + rq;\n        var v = vec4<f32>(0.0);\n\
             \x20       if (gq < frames) {{ v = qkv[(base + gq) * rs4 + qb + cq]; }}\n\
             \x20       sq[rq * HDR + (cq ^ (rq & SWZ))] = v;\n    }}\n",
            128 * i
        ));
    }
    s.push_str("    var k0 = 0u;\n    loop {\n        if (k0 >= frames) { break; }\n");

    // Stage K and V for this tile.
    for i in 0..kvload {
        s.push_str(&format!(
            "        {{\n            let n = t + {}u;\n            let rk = n / HDR;\n\
             \x20           let ck = n % HDR;\n            let gk = k0 + rk;\n\
             \x20           var vk = vec4<f32>(0.0);\n            var vv = vec4<f32>(0.0);\n\
             \x20           if (gk < frames) {{\n\
             \x20               vk = qkv[(base + gk) * rs4 + kb + ck];\n\
             \x20               vv = qkv[(base + gk) * rs4 + vb + ck];\n            }}\n\
             \x20           sk[rk * HDR + (ck ^ ((rk / KP) & SWZ))] = vk;\n\
             \x20           sv[rk * HDR + (ck ^ (rk & SWZ))] = vv;\n        }}\n",
            128 * i,
        ));
    }
    s.push_str("        workgroupBarrier();\n");

    // S = Q @ K^T, one `vec4` step per `HDR` chunk.
    for i in 0..rp {
        for j in 0..kp {
            s.push_str(&format!("        var s{i}{j} = 0.0;\n"));
        }
    }
    for h in 0..hdr {
        s.push_str("        {\n");
        for i in 0..rp {
            s.push_str(&format!(
                "            let qv{i} = sq[r{i} * HDR + ({h}u ^ qs{i})];\n"
            ));
        }
        for j in 0..kp {
            s.push_str(&format!(
                "            let kv{j} = sk[kc{j} + ({h}u ^ ks{j})];\n"
            ));
        }
        for e in 0..4 {
            for i in 0..rp {
                for j in 0..kp {
                    s.push_str(&format!(
                        "            s{i}{j} = fma(qv{i}[{e}u], kv{j}[{e}u], s{i}{j});\n"
                    ));
                }
            }
        }
        s.push_str("        }\n");
    }
    // Scale, mask, online softmax.
    for i in 0..rp {
        for j in 0..kp {
            s.push_str(&format!(
                "        s{i}{j} = select(s{i}{j} * p.scale, -1.0e30, k0 + c{j} >= frames);\n"
            ));
        }
        let mut mx = format!("s{i}0");
        for j in 1..kp {
            mx = format!("max({mx}, s{i}{j})");
        }
        s.push_str(&format!("        var mt{i} = {mx};\n"));
    }
    if subgroup {
        for i in 0..rp {
            for sh in [4u32, 2, 1] {
                s.push_str(&format!(
                    "        mt{i} = max(mt{i}, subgroupShuffleXor(mt{i}, {sh}u));\n"
                ));
            }
        }
    } else {
        // All `RP` rows at once: one `vec4` per thread, three XOR rounds of the
        // eight-lane group (lanes `ty*8 .. ty*8+7`, so `^4`, `^2`, `^1` never
        // leave it).
        let mut pad = Vec::new();
        for i in 0..4 {
            pad.push(if i < rp {
                format!("mt{i}")
            } else {
                "-1.0e30".to_string()
            });
        }
        s.push_str(&format!(
            "        sr[t] = vec4<f32>({});\n        workgroupBarrier();\n",
            pad.join(", ")
        ));
        s.push_str("        let mr1 = max(sr[t], sr[t ^ 4u]);\n        sr[t] = mr1;\n        workgroupBarrier();\n");
        s.push_str("        let mr2 = max(mr1, sr[t ^ 2u]);\n        sr[t] = mr2;\n        workgroupBarrier();\n");
        s.push_str("        let mr3 = max(mr2, sr[t ^ 1u]);\n        workgroupBarrier();\n");
        for i in 0..rp {
            s.push_str(&format!("        mt{i} = mr3[{i}u];\n"));
        }
    }
    for i in 0..rp {
        s.push_str(&format!(
            "        let mn{i} = max(m{i}, mt{i});\n\
             \x20       let cor{i} = exp(m{i} - mn{i});\n\
             \x20       m{i} = mn{i};\n\
             \x20       l{i} = l{i} * cor{i};\n"
        ));
        for o in 0..oc {
            s.push_str(&format!("        o{i}{o} = o{i}{o} * cor{i};\n"));
        }
        for j in 0..kp {
            s.push_str(&format!("        let p{i}{j} = exp(s{i}{j} - mn{i});\n"));
        }
        let mut sum = format!("p{i}0");
        for j in 1..kp {
            sum = format!("{sum} + p{i}{j}");
        }
        s.push_str(&format!("        var lt{i} = {sum};\n"));
    }
    if subgroup {
        for i in 0..rp {
            for sh in [4u32, 2, 1] {
                s.push_str(&format!(
                    "        lt{i} = lt{i} + subgroupShuffleXor(lt{i}, {sh}u);\n"
                ));
            }
            s.push_str(&format!("        l{i} = l{i} + lt{i};\n"));
        }
    } else {
        let mut pad = Vec::new();
        for i in 0..4 {
            pad.push(if i < rp {
                format!("lt{i}")
            } else {
                "0.0".to_string()
            });
        }
        s.push_str(&format!(
            "        sr[t] = vec4<f32>({});\n        workgroupBarrier();\n",
            pad.join(", ")
        ));
        s.push_str("        let sr1 = sr[t] + sr[t ^ 4u];\n        sr[t] = sr1;\n        workgroupBarrier();\n");
        s.push_str("        let sr2 = sr1 + sr[t ^ 2u];\n        sr[t] = sr2;\n        workgroupBarrier();\n");
        s.push_str("        let sr3 = sr2 + sr[t ^ 1u];\n        workgroupBarrier();\n");
        for i in 0..rp {
            s.push_str(&format!("        l{i} = l{i} + sr3[{i}u];\n"));
        }
    }

    // O += P @ V.
    if subgroup {
        if oc > 0 {
            s.push_str("        workgroupBarrier();\n");
        }
        // One `vec4` shuffle per key slot instead of `RP` scalar ones: the rows of
        // a lane ride in the vector's components.
        for m in 0..8u32 {
            s.push_str("        {\n");
            for j in 0..kp {
                let mut comps: Vec<String> = (0..rp).map(|i| format!("p{i}{j}")).collect();
                while comps.len() < 4 {
                    comps.push("0.0".to_string());
                }
                s.push_str(&format!(
                    "            let pj{j} = subgroupShuffleXor(vec4<f32>({}), {m}u);\n",
                    comps.join(", ")
                ));
            }
            for j in 0..kp {
                s.push_str(&format!(
                    "            let vm{j} = (tx ^ {m}u) * KP + {j}u;\n"
                ));
                for o in 0..oc {
                    s.push_str(&format!(
                        "            let vy{j}{o} = sv[vm{j} * HDR + (vc{o} ^ (vm{j} & SWZ))];\n"
                    ));
                }
            }
            for j in 0..kp {
                for i in 0..rp {
                    for o in 0..oc {
                        s.push_str(&format!(
                            "            o{i}{o} = fma(vec4<f32>(pj{j}[{i}]), vy{j}{o}, o{i}{o});\n"
                        ));
                    }
                }
            }
            s.push_str("        }\n");
        }
    } else {
        // Write `P` back to shared, then every lane reads the rows it owns and
        // multiplies them against the broadcast `V` column.
        for i in 0..rp {
            for j in 0..kp {
                s.push_str(&format!(
                    "        sp[(ty * RP + {i}u) * BK + c{j}] = p{i}{j};\n"
                ));
            }
        }
        s.push_str("        workgroupBarrier();\n");
        s.push_str("        for (var c = 0u; c < BK; c = c + 1u) {\n");
        for o in 0..oc {
            s.push_str(&format!(
                "            let vy{o} = sv[c * HDR + (vc{o} ^ (c & SWZ))];\n"
            ));
        }
        for i in 0..rp {
            s.push_str(&format!(
                "            let pr{i} = sp[(ty * RP + {i}u) * BK + c];\n"
            ));
            for o in 0..oc {
                s.push_str(&format!(
                    "            o{i}{o} = fma(vec4<f32>(pr{i}), vy{o}, o{i}{o});\n"
                ));
            }
        }
        s.push_str("        }\n");
    }
    s.push_str("        workgroupBarrier();\n        k0 = k0 + BK;\n    }\n");

    // Epilogue: `l == 0` (a fully masked row) writes exact zeros, never `0/0`.
    for i in 0..rp {
        s.push_str(&format!(
            "    if (q0 + r{i} < frames) {{\n\
             \x20       let inv{i} = select(0.0, 1.0 / l{i}, l{i} > 0.0);\n"
        ));
        for o in 0..oc {
            s.push_str(&format!(
                "        out[(base + q0 + r{i}) * hd4 + qb + vc{o}] = o{i}{o} * inv{i};\n"
            ));
        }
        s.push_str("    }\n");
    }
    s.push_str("}\n");
    if !subgroup {
        assert!(s.contains("sp["), "the fallback reads P from shared");
    }
    s
}

/// The dispatch grid of one FlashAttention pass:
/// `(query blocks, heads, chunks)`.
pub fn grid(tile: FlashTile, frames: usize, heads: usize) -> (u32, u32, u32) {
    (
        frames.div_ceil(tile.bq).max(1) as u32,
        heads.max(1) as u32,
        1,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str) {
        let module = wgpu::naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("parse: {error}"));
        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::SUBGROUP,
        );
        validator
            .validate(&module)
            .unwrap_or_else(|error| panic!("validate: {error:?}"));
    }

    #[test]
    fn every_head_width_is_valid_wgsl() {
        for head_dim in [32usize, 64, 96, 128, 160] {
            for bq in [16usize, 32, 64] {
                for subgroup in [true, false] {
                    let tile = FlashTile {
                        bq,
                        bk: 16,
                        subgroup,
                    };
                    validate(&source(tile, head_dim));
                }
            }
        }
    }

    fn caps(limit: usize, subgroup: bool) -> FlashCaps {
        FlashCaps::new(limit, subgroup)
    }

    #[test]
    fn the_ladder_respects_the_limit() {
        // A 48 KiB adapter gets the deep tier while the head is narrow.
        let wide = tile(96, caps(49_152, true)).unwrap();
        assert_eq!(wide.bq, 64);
        assert_eq!(wide.storage_bytes(96), 36_864);
        assert_eq!(tile(160, caps(49_152, true)).unwrap().bq, 32);
        assert_eq!(tile(160, caps(49_152, true)).unwrap().storage_bytes(160), 40_960);
        // A 32 KiB adapter falls back to the 32-row tier, and 24 KiB is where the
        // 96-wide head stops fitting: the `K`/`V` tiles alone are `2 * BK * HDR`
        // planes (12 KiB), so an 18 KiB adapter is the floor. Below that the
        // resolver returns `None` and the encoder keeps the streaming
        // attention, which is exactly the 16 KiB-baseline case.
        assert_eq!(tile(96, caps(32_768, true)).unwrap().bq, 32);
        assert_eq!(tile(96, caps(32_768, true)).unwrap().storage_bytes(96), 24_576);
        assert!(tile(96, caps(18_431, true)).is_none());
        assert_eq!(tile(96, caps(18_432, true)).unwrap().bq, 16);
        // Whatever the ladder does return fits the limit it was asked about.
        for limit in [18_432usize, 24_576, 32_768, 49_152] {
            for head_dim in [32usize, 64, 96, 128, 160] {
                for subgroup in [true, false] {
                    if let Some(tile) = tile(head_dim, caps(limit, subgroup)) {
                        assert!(
                            tile.storage_bytes(head_dim) <= limit,
                            "{} for head {head_dim} does not fit {limit}",
                            tile.label()
                        );
                    }
                }
            }
        }
        // A head width that is not a 32-multiple stays on the streaming kernel.
        assert!(tile(48, caps(49_152, true)).is_none());
    }

    #[test]
    fn a_32kib_adapter_without_subgroup_xor8_has_no_160_tile_but_keeps_96() {
        // The Apple-silicon case from OneAsr#26: 32 KiB of workgroup storage
        // and a reported subgroup minimum below eight lanes. The 160-wide
        // shared-memory tile needs 36,864 B, so the resolver must say so
        // (`None` -> streaming attention) — under either mode the returned
        // plan is the same one scratch allocation and dispatch consume.
        let smem = caps(32_768, false);
        assert!(tile(160, smem).is_none());
        assert_eq!(tile(160, caps(32_768, true)).unwrap().bq, 16);
        let nano = tile(96, smem).unwrap();
        assert_eq!(nano.bq, 16);
        assert_eq!(nano.storage_bytes(96), 24_576);
    }

    #[test]
    fn the_bq_override_only_applies_when_it_fits() {
        let mut caps = caps(32_768, true);
        caps.bq_override = Some(32);
        // 32 rows at head_dim 160 needs 40,960 B: ignored, ladder tier kept.
        assert_eq!(tile(160, caps).unwrap().bq, 16);
        caps.max_workgroup_storage = 49_152;
        assert_eq!(tile(160, caps).unwrap().bq, 32);
        // Unrepresentable widths are ignored too, never emitted.
        caps.bq_override = Some(20);
        assert_eq!(tile(160, caps).unwrap().bq, 32);
        caps.bq_override = Some(8);
        assert_eq!(tile(160, caps).unwrap().bq, 32);
    }

    #[test]
    fn the_subgroup_path_uses_three_shuffles() {
        let tile = FlashTile {
            bq: 32,
            bk: 16,
            subgroup: true,
        };
        let source = source(tile, 96);
        assert!(source.contains("subgroupShuffleXor(mt0, 4u)"));
        assert!(source.contains("subgroupShuffleXor(lt0, 1u)"));
        assert!(source.contains("subgroupShuffleXor(vec4<f32>("));
        // The directive itself is what breaks `wgpu 30`'s Naga; the header comment
        // is allowed to name it.
        assert!(
            source
                .lines()
                .all(|line| !line.trim_start().starts_with("enable")),
            "no WGSL extension directive"
        );
        assert_eq!(grid(tile, 375, 8), (12, 8, 1));
    }
}
