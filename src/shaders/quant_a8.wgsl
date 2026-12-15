// Each 16-lane team turns one group of up to 64 activation values into
// one FP32 scale followed by 16 signed A8 quads. No host roundtrip.
// 4 teams / 64 invocations, 64 vec4's of shared memory.
struct Params {
    m: u32, n: u32, k: u32, flags: u32,
    alpha: f32, beta: f32, a_off: u32, c_off: u32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> a: array<u32>;
var<workgroup> shared_x: array<vec4<f32>, 64>;
var<workgroup> maxima: array<atomic<u32>, 4>;

fn value(row: u32, col: u32) -> f32 {
    if (col < p.k) { return x[p.a_off + row * p.k + col]; }
    return 0.0;
}

@compute @workgroup_size(16, 4)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) id: vec3<u32>) {
    let groups = (p.k + 63u) / 64u;
    let g = wg.x * 4u + id.y;
    let row = wg.y;
    let col = g * 64u + id.x * 4u;
    let lane = id.y * 16u + id.x;
    // Padded teams also take every barrier.
    var v = vec4(value(row, col), value(row, col + 1u), value(row, col + 2u), value(row, col + 3u));
    if (id.x == 0u) { atomicStore(&maxima[id.y], 0u); }
    if ((p.flags & 8u) != 0u) {
        // The same orthonormal Walsh-Hadamard basis as the W4 packer.
        let u = vec4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
        v = vec4(u.xy + u.zw, u.xy - u.zw);
        for (var mask = 1u; mask < 16u; mask = mask << 1u) {
            shared_x[lane] = v;
            workgroupBarrier();
            let peer = shared_x[lane ^ mask];
            workgroupBarrier();
            v = select(v + peer, peer - v, (id.x & mask) != 0u);
        }
        v *= 0.125;
    }
    let av = abs(v);
    let mx = max(max(av.x, av.y), max(av.z, av.w));
    workgroupBarrier();
    atomicMax(&maxima[id.y], bitcast<u32>(mx));
    workgroupBarrier();
    if (g >= groups) { return; }
    let step = max(bitcast<f32>(atomicLoad(&maxima[id.y])) / 127.0, 1.17549435e-38);
    let base = (row * groups + g) * 17u;
    if (id.x == 0u) { a[base] = bitcast<u32>(step); }
    let scaled = v / step;
    // CPU f32::round is ties-away-from-zero; unspecified WGSL ties
    // would otherwise inject a backend-dependent quantization bias.
    let q = vec4<i32>(sign(scaled) * min(floor(abs(scaled) + vec4(0.5)), vec4(127.0)));
    let bits = bitcast<vec4<u32>>(q) & vec4(255u);
    a[base + 1u + id.x] = bits.x | (bits.y << 8u) | (bits.z << 16u) | (bits.w << 24u);
}
