// Kernels of blur.rs. Pictures are linear light. Positions are pixel indices of
// the full working size; half-size pictures use the same positions.
struct Params {
    size: vec2f,     // full working size
    nodes: vec2f,    // size of the path grid
    e: f32,          // exposure, share of the frame time
    e2: f32,         // exposure of the neighbour
    gain: f32,       // momentum; weight of the smoothness
    top: f32,        // brightest value
    n: i32,          // light samples
    r: i32,          // radius
    off: u32,        // place in the results
    layer: f32,      // place of the exposure in `shift`
    coarse: vec2f,   // size of the coarse map
    cell: f32,       // px between its nodes
    sigma: f32,      // of a Gaussian; 0 for a third of the radius
}

@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var s: sampler;
@group(0) @binding(2) var a: texture_2d<f32>;
@group(0) @binding(3) var b: texture_2d<f32>;
@group(0) @binding(4) var c: texture_2d<f32>;
@group(0) @binding(5) var d: texture_2d<f32>;
@group(0) @binding(6) var path: texture_3d<f32>;
@group(0) @binding(7) var path2: texture_3d<f32>;
@group(0) @binding(8) var o: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var o2: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var<storage, read_write> out: array<f32>;
@group(0) @binding(11) var shift: texture_3d<f32>;

const CELL = 32.0;
const NODES = 9.0;

fn along(p: texture_3d<f32>, at: vec2f, t: f32) -> vec2f {
    let z = ((t + 0.5) * (NODES - 1.0) + 0.5) / NODES;
    return textureSampleLevel(p, s, vec3f((at / CELL + 0.5) / u.nodes, z), 0.0).xy;
}

// Own movement of things (xy, px per frame), trust in the blur model (z), share
// of the repair to apply (w).
fn things(at: vec2f) -> vec4f {
    return textureSampleLevel(c, s, (at / u.cell + 0.5) / u.coarse, 0.0);
}

fn look(p: texture_2d<f32>, at: vec2f) -> vec4f {
    return textureSampleLevel(p, s, (at + 0.5) / u.size, 0.0);
}

// Catmull-Rom from nine bilinear samples.
fn sharp(p: texture_2d<f32>, at: vec2f) -> vec3f {
    let f = fract(at);
    let i = floor(at);
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w = w1 + w2;
    let m = i + w2 / w;
    let l = i - 1.0;
    let h = i + 2.0;
    return (look(p, vec2f(l.x, l.y)).rgb * w0.x + look(p, vec2f(m.x, l.y)).rgb * w.x + look(p, vec2f(h.x, l.y)).rgb * w3.x) * w0.y
        + (look(p, vec2f(l.x, m.y)).rgb * w0.x + look(p, vec2f(m.x, m.y)).rgb * w.x + look(p, vec2f(h.x, m.y)).rgb * w3.x) * w.y
        + (look(p, vec2f(l.x, h.y)).rgb * w0.x + look(p, vec2f(m.x, h.y)).rgb * w.x + look(p, vec2f(h.x, h.y)).rgb * w3.x) * w3.y;
}

fn time(k: i32, e: f32) -> f32 {
    return ((f32(k) + 0.5) / f32(u.n) - 0.5) * e;
}

fn dims() -> vec2i {
    return vec2i(textureDimensions(o));
}

fn load(p: texture_2d<f32>, at: vec2i) -> vec4f {
    return textureLoad(p, clamp(at, vec2i(0), vec2i(textureDimensions(p)) - 1), 0);
}

// Two pictures for measuring: this frame with the camera blur of its neighbour,
// and the neighbour laid on it by the camera path with the blur of this frame.
@compute @workgroup_size(8, 8)
fn pair(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    let p = vec2f(q) * 2.0 + 0.5;
    let f = textureSampleLevel(shift, s, vec3f((p / u.cell + 0.5) / u.coarse, u.layer), 0.0).xy;
    var x = 0.0;
    var y = 0.0;
    for (var k = 0; k < u.n; k++) {
        x += look(a, p + along(path2, p, time(k, u.e2))).x;
        let m = p + f + along(path, p + f, time(k, u.e));
        let nb = textureSampleLevel(d, s, (m / CELL + 0.5) / u.nodes, 0.0).xy;
        y += look(b, m + nb).x;
    }
    let v = pow(max(vec2f(x, y) / f32(u.n), vec2f(0.0)), vec2f(1.0 / 2.2)) * 255.0;
    textureStore(o, q, vec4f(v, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn dump(@builtin(global_invocation_id) id: vec3u) {
    let n = textureDimensions(a);
    if (any(id.xy >= n)) { return; }
    let v = textureLoad(a, vec2i(id.xy), 0);
    let k = u.off + 2u * (id.y * n.x + id.x);
    out[k] = v.x;
    out[k + 1u] = v.y;
}

fn gauss(p: texture_2d<f32>, at: vec2i, step: vec2i) -> vec4f {
    let sigma = select(f32(u.r) / 3.0, u.sigma, u.sigma > 0.0);
    var v = vec4f(0.0);
    var w = 0.0;
    for (var k = -u.r; k <= u.r; k++) {
        let g = exp(-0.5 * f32(k * k) / (sigma * sigma));
        v += g * load(p, at + k * step);
        w += g;
    }
    return v / w;
}

@compute @workgroup_size(8, 8)
fn blur_x(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    textureStore(o, q, gauss(a, q, vec2i(1, 0)));
}

@compute @workgroup_size(8, 8)
fn blur_y(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    textureStore(o, q, gauss(a, q, vec2i(0, 1)));
}

fn slope(q: vec2i) -> f32 {
    var g = vec2f(0.0);
    for (var k = -1; k <= 1; k++) {
        let w = f32(2 - abs(k));
        g.x += w * (load(a, q + vec2i(1, k)).x - load(a, q + vec2i(-1, k)).x);
        g.y += w * (load(a, q + vec2i(k, 1)).x - load(a, q + vec2i(k, -1)).x);
    }
    return min(length(g) / 20.0, 1.0);
}

// Places to follow, `u.cell` px apart, with the strength of the edges around;
// weak ones are not followed, and of the others every second one.
@compute @workgroup_size(8, 8)
fn places(@builtin(global_invocation_id) id: vec3u) {
    let nodes = vec2u(u.coarse);
    if (any(id.xy >= nodes)) { return; }
    let n = vec2i(textureDimensions(a));
    let ratio = vec2f(n) / (u.coarse - 1.0);
    let at = vec2f(min(id.xy, nodes - 2u));
    let m = (at + 0.5) * ratio - 0.5;
    var v = vec2f(0.0);
    for (var y = i32(ceil(m.y - ratio.y)); y <= i32(floor(m.y + ratio.y)); y++) {
        for (var x = i32(ceil(m.x - ratio.x)); x <= i32(floor(m.x + ratio.x)); x++) {
            let w = max(1.0 - abs(vec2f(f32(x), f32(y)) - m) / ratio, vec2f(0.0));
            v += w.x * w.y * vec2f(slope(clamp(vec2i(x, y), vec2i(0), n - 1)), 1.0);
        }
    }
    let edge = v.x / v.y;
    let p = min(vec2f(id.xy) * u.cell, vec2f(n) - 1.0);
    let k = 4u * (id.y * nodes.x + id.x);
    out[k] = p.x;
    out[k + 1u] = p.y;
    out[k + 2u] = select(0.0, edge, edge > 0.02 && (id.x + id.y) % 2u == 0u);
    out[k + 3u] = 0.0;
}

// How much detail `b` has: its distance from its blurred copy.
@compute @workgroup_size(8, 8)
fn busy(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    let d = abs(load(b, q).x - gauss(a, q, vec2i(0, 1)).x);
    textureStore(o, q, vec4f(d, 0.0, 0.0, 0.0));
}

// What the movement found leaves unexplained between the two pictures in `b`.
@compute @workgroup_size(8, 8)
fn miss(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    let p = vec2f(q);
    let there = p + u.gain * things(p).xy / 2.0;
    let v = textureSampleLevel(b, s, (there + 0.5) / vec2f(dims()), 0.0).y;
    textureStore(o, q, vec4f(abs(v - load(b, q).x), 0.0, 0.0, 0.0));
}

// How well it explains them, from `b` (missing) and `d` (detail) or, if better,
// as before in `a`.
@compute @workgroup_size(8, 8)
fn fit(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    let at = q * i32(u.cell);
    let v = load(b, at).x / (4.0 + 0.45 * load(d, at).x);
    textureStore(o, q, vec4f(max(exp(-v * v * v * v), load(a, q).x), 0.0, 0.0, 0.0));
}

fn sure(q: vec2i) -> f32 {
    return load(b, q).z * load(a, q).x;
}

// The coarse map for `things`: movement and usable places `b`, fits `a`. The
// repair fades out towards places without a blur model.
@compute @workgroup_size(8, 8)
fn chart(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    let n = dims();
    if (any(q >= n)) { return; }
    var apply = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let m = q + vec2i(x, y);
            if (any(m < vec2i(0)) || any(m >= n)) { continue; }
            var least = 1.0;
            for (var k = 0; k < 9; k++) {
                least = min(least, sure(m + vec2i(k % 3, k / 3) - 1));
            }
            apply += least / 9.0;
        }
    }
    textureStore(o, q, vec4f(load(b, q).xy, sure(q), apply * u.gain));
}

// Share of the finest detail to keep. Where the steady camera blurs more than
// the real one did (`a`), it has to go.
@compute @workgroup_size(8, 8)
fn finest(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    let trust = things(vec2f(q) * CELL).z;
    textureStore(o, q, vec4f(1.0 - u.gain * trust * (1.0 - load(a, q).x), 0.0, 0.0, 0.0));
}

// The picture `b` without its blurred copy.
@compute @workgroup_size(8, 8)
fn detail(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    textureStore(o, q, load(b, q) - gauss(a, q, vec2i(0, 1)));
}

// Sums over blocks of 16 x 16 px: difference and energy of the two details.
@compute @workgroup_size(1)
fn sums(@builtin(global_invocation_id) id: vec3u) {
    let n = vec2i(textureDimensions(a));
    var v = vec2f(0.0);
    for (var y = 0; y < 16; y++) {
        for (var x = 0; x < 16; x++) {
            let q = vec2i(id.xy) * 16 + vec2i(x, y);
            if (all(q >= vec2i(20)) && all(q < n - 20)) {
                let p = textureLoad(a, q, 0).xy;
                v += vec2f((p.x - p.y) * (p.x - p.y), dot(p, p));
            }
        }
    }
    let k = u.off + 2u * (id.y * u32((n.x + 15) / 16) + id.x);
    out[k] = v.x;
    out[k + 1u] = v.y;
}

// Weight of the smoothness: equal steps for the eye at every brightness.
@compute @workgroup_size(8, 8)
fn weigh(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    let m = max(dot(gauss(a, q, vec2i(0, 1)).rgb, vec3f(1.0 / 3.0)), 1e-3);
    textureStore(o, q, vec4f(load(b, q).rgb, u.gain * 2.2 * pow(m, 1.0 - 1.0 / 2.2)));
}

fn exposed(p: texture_2d<f32>, at: vec2f, own: vec2f) -> vec3f {
    var v = vec3f(0.0);
    for (var k = 0; k < u.n; k++) {
        let t = time(k, u.e);
        v += look(p, at + along(path, at, t) - own * t).rgb;
    }
    return v / f32(u.n);
}

// What the exposure of the estimate `a` leaves unexplained in the frame `b`.
@compute @workgroup_size(8, 8)
fn residual(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    let p = vec2f(q);
    let g = things(p);
    var v = vec3f(0.0);
    if (g.z > 0.0) {
        v = g.z * (textureLoad(b, q, 0).rgb - exposed(a, p, g.xy));
    }
    textureStore(o, q, vec4f(v, 0.0));
}

// `b` plus the residual `a` spread back along the paths.
@compute @workgroup_size(8, 8)
fn back(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    let p = vec2f(q);
    let own = things(p).xy;
    var v = vec3f(0.0);
    for (var k = 0; k < u.n; k++) {
        let t = time(k, u.e);
        v += look(a, p - along(path, p, t) + own * t).rgb;
    }
    textureStore(o, q, vec4f(textureLoad(b, q, 0).rgb + v / f32(u.n), 0.0));
}

// Total variation: `a` minus the divergence part of the dual fields `b`, `c`.
fn primal(q: vec2i) -> vec3f {
    var v = textureLoad(a, q, 0).rgb + textureLoad(b, q, 0).rgb + textureLoad(c, q, 0).rgb;
    if (q.x > 0) { v -= textureLoad(b, q - vec2i(1, 0), 0).rgb; }
    if (q.y > 0) { v -= textureLoad(c, q - vec2i(0, 1), 0).rgb; }
    return v;
}

@compute @workgroup_size(8, 8)
fn dual(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    let n = dims();
    if (any(q >= n)) { return; }
    let v = primal(q);
    var x = textureLoad(b, q, 0).rgb;
    var y = textureLoad(c, q, 0).rgb;
    if (q.x + 1 < n.x) { x += (primal(q + vec2i(1, 0)) - v) / 8.0; }
    if (q.y + 1 < n.y) { y += (primal(q + vec2i(0, 1)) - v) / 8.0; }
    let l = max(sqrt(dot(x, x) + dot(y, y)) / textureLoad(d, q, 0).w, 1.0);
    textureStore(o, q, vec4f(x / l, 0.0));
    textureStore(o2, q, vec4f(y / l, 0.0));
}

@compute @workgroup_size(8, 8)
fn advance(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    let x = clamp(primal(q), vec3f(0.0), vec3f(u.top));
    textureStore(o, q, vec4f(x, 0.0));
    textureStore(o2, q, vec4f(x + u.gain * (x - textureLoad(d, q, 0).rgb), 0.0));
}

@compute @workgroup_size(8, 8)
fn copy(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    let v = textureLoad(a, q, 0);
    textureStore(o, q, v);
    textureStore(o2, q, v);
}

// Darkest and brightest values around, first along rows, then along columns.
@compute @workgroup_size(8, 8)
fn range_x(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    var l = load(a, q);
    var h = l;
    for (var k = -u.r; k <= u.r; k++) {
        let v = load(a, q + vec2i(k, 0));
        l = min(l, v);
        h = max(h, v);
    }
    textureStore(o, q, l);
    textureStore(o2, q, h);
}

@compute @workgroup_size(8, 8)
fn range_y(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    var l = load(a, q);
    var h = load(b, q);
    for (var k = -u.r; k <= u.r; k++) {
        l = min(l, load(a, q + vec2i(0, k)));
        h = max(h, load(b, q + vec2i(0, k)));
    }
    textureStore(o, q, l);
    textureStore(o2, q, h);
}

@group(0) @binding(12) var low: texture_2d<f32>;
@group(0) @binding(13) var high: texture_2d<f32>;

// Change of the frame `b`: the estimate `a` exposed by the camera of the output
// instead of the real one.
@compute @workgroup_size(8, 8)
fn change(@builtin(global_invocation_id) id: vec3u) {
    let n = vec2i(textureDimensions(b));
    let q = vec2i(id.xy);
    if (any(q >= n)) { return; }
    let p = vec2f(q);
    let g = things(p);
    var v = vec3f(0.0);
    if (g.w > 0.0) {
        for (var k = 0; k < u.n; k++) {
            let t = time(k, u.e);
            let e = along(path2, p, t);
            let own = things(p + e - along(path, p, t)).xy;
            v += sharp(a, p + e - own * t);
        }
        v = g.w * (v / f32(u.n) - exposed(a, p, g.xy));
        let f = textureLoad(b, q, 0).rgb;
        v = clamp(f + v, textureLoad(low, q, 0).rgb, textureLoad(high, q, 0).rgb) - f;
    }
    textureStore(o, q, vec4f(v, 0.0));
}

// The differences `b` with softer colour where `c` keeps it; `a` is the picture
// blurred along the rows. The eye does not see fine colour, only its errors.
// Where blur is added, the fine colour of the frame has to go, though.
@compute @workgroup_size(8, 8)
fn soften(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    let v = load(b, q).xyz;
    let soft = gauss(a, q, vec2i(0, 1)).yz;
    textureStore(o, q, vec4f(v.x, mix(v.yz, soft, things(vec2f(q)).x), 0.0));
}
