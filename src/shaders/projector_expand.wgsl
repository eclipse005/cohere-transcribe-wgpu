// The alignment head's projector, part one: `enc_proj(hidden)` stretched by the
// `subsampling_factor` and offset by the per-subframe embedding.
//
//   out[t] = projected[t / subframes] + subframe_embeddings[t % subframes]
//
// for `t < encoder_frames * subframes`; later rows (up to the spectrogram's
// frame count) stay zero, which is the reference's `pad` step. The
// `mel_projection` term is added afterwards by `residual_add`.

struct ProjectorParams {
    t_enc: u32,
    subframes: u32,
    width: u32,
    t_mel: u32,
};

@group(0) @binding(0) var<uniform> p: ProjectorParams;
@group(0) @binding(1) var<storage, read> projected: array<f32>;
@group(0) @binding(2) var<storage, read> subframe: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Two-dimensional so a 900 s audio's tens of millions of elements
    // stay under the 65535-workgroup limit of one dispatch dimension.
    let index = gid.x + gid.y * 65535u * 256u;
    if (index >= p.t_mel * p.width) {
        return;
    }
    let frame = index / p.width;
    let column = index % p.width;
    let produced = p.t_enc * p.subframes;
    if (frame >= produced) {
        out[index] = 0.0;
        return;
    }
    let source = frame / p.subframes;
    let sub = frame % p.subframes;
    out[index] = projected[source * p.width + column] + subframe[sub * p.width + column];
}
