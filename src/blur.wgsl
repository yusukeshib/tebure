// Kernels of blur.rs. Pictures are linear light. Positions are pixel indices of
// the full working size; half-size pictures use the same positions.
struct Params {
    size: vec2f,     // full working size
    nodes: vec2f,    // size of the path grid
    e: f32,          // exposure, share of the frame time
    e2: f32,         // exposure of the neighbour
    gain: f32,       // a factor
    top: f32,        // brightest value
    n: i32,          // light samples
    r: i32,          // radius
    off: u32,        // place in the results
    sigma: f32,      // of a Gaussian; 0 for a third of the radius
    coarse: vec2f,   // size of the coarse map
    cell: f32,       // px between its nodes
    tone: array<vec4f, 49>,  // see tone.wgsl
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

// The ways of the light to a pixel, camera and things together, on the nodes of
// the map of things: one map below the other for every light sample. In xy from
// the pixel to where its light comes from, in zw the reverse: from where the
// light comes to the pixel.
@group(0) @binding(21) var ways: texture_2d<f32>;

fn way(at: vec2f, k: i32) -> vec4f {
    let node = clamp(at / u.cell, vec2f(0.0), u.coarse - 1.0);
    let place = node + vec2f(0.5, 0.5 + f32(k) * u.coarse.y);
    return textureSampleLevel(ways, s, place / (u.coarse * vec2f(1.0, f32(u.n))), 0.0);
}

@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    let h = i32(u.coarse.y);
    let t = time(q.y / h, u.e);
    let p = vec2f(vec2i(q.x, q.y % h)) * u.cell;
    var m = along(path, p, t) - things(p).xy * t;
    let v = m;
    for (var i = 0; i < 4; i++) { m = along(path, p - m, t) - things(p - m).xy * t; }
    textureStore(o, q, vec4f(v, m));
}

// Two pictures for measuring: this frame with the camera blur of its neighbour,
// and the neighbour laid on it by the camera path with the blur of this frame.
@compute @workgroup_size(8, 8)
fn pair(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    let p = vec2f(q) * 2.0 + 0.5;
    var x = 0.0;
    var y = 0.0;
    for (var k = 0; k < u.n; k++) {
        x += look(a, p + along(path2, p, time(k, u.e2))).x;
        let m = p + along(path, p, time(k, u.e));
        let nb = textureSampleLevel(d, s, (m / CELL + 0.5) / u.nodes, 0.0).xy;
        y += look(b, m + nb).x;
    }
    let v = 255.0 * vec2f(stored_of(x / f32(u.n)), stored_of(y / f32(u.n)));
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
// weak ones are not followed.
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
    out[k + 2u] = select(0.0, edge, edge > 0.02);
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

// The frame `b` and the light that makes one step for the eye at the brightness
// around, from `a`.
@compute @workgroup_size(8, 8)
fn weigh(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    let m = max(dot(gauss(a, q, vec2i(0, 1)).rgb, vec3f(1.0 / 3.0)), 1e-3);
    textureStore(o, q, vec4f(load(b, q).rgb, steep(m)));
}

// The light of the picture on the way to a pixel; w is 1 if the whole way is
// inside the picture. A way may leave it and come back.
fn exposed(p: texture_2d<f32>, at: vec2f) -> vec4f {
    var v = vec3f(0.0);
    var low = at;
    var high = at;
    for (var k = 0; k < u.n; k++) {
        let q = at + way(at, k).xy;
        low = min(low, q);
        high = max(high, q);
        v += look(p, q).rgb;
    }
    let inside = all(low >= vec2f(0.0)) && all(high <= u.size - 1.0);
    return vec4f(v / f32(u.n), select(0.0, 1.0, inside));
}

// Which channels of a frame reached the brightest value it can store: the
// scene was at least that bright. The error of the frame came after the
// clipping, so it may be stored a little darker.
fn clipped(v: vec3f) -> vec3<bool> {
    return v > vec3f(u.top * light_of(1.0 - (CLIP + 0.5) / 255.0));
}

// The scene is the mean of all pictures that explain the frame. Its light is
// described along three axes of colour, `TURN`. The differences between
// neighbouring pixels, as the eye sees them, follow a mixture of Gaussians of
// one shape, `SHAPE`, and several sizes, `SIZES` (squared 8-bit levels) with
// `SHARES`, learned from sharp pictures. The error of the frame has one size for
// each axis, found from the frame itself.
const TURN = mat3x3f(
    0.0157277, -0.7136472, 0.7003287,
    -0.8202528, 0.3913276, 0.4171906,
    -0.5717849, -0.5810081, -0.5792165,
);
const SHAPE = vec3f(0.000795073, 0.005434545, 1.0);
const SIZES = array(0.26324555, 3.7945275, 85.091049, 716.06879, 5036.8262);
const SHARES = array(0.13142058, 0.15898688, 0.27616060, 0.34067309, 0.09275884);
const LEVELS = 65025.0;
// Three times the error of a frame, `ERROR` in blur.rs, in levels: so far below
// the top may a clipped pixel be stored.
const CLIP = 6.0;

struct State {
    error: vec3f,   // squared, for each axis
    scale: f32,     // all weights are multiplied by it
    left: f32,      // of the search for the mean
    stride: f32,
    bend: f32,
}

// Along the axes of colour, one value for each pixel.
@group(0) @binding(14) var<storage, read_write> scene: array<vec4f>;
@group(0) @binding(15) var<storage, read_write> rest: array<vec4f>;
@group(0) @binding(16) var<storage, read_write> heavy: array<vec4f>;  // diagonal of the equations; w: channels that may change
@group(0) @binding(17) var<storage, read_write> pressed: array<vec4f>;  // exposure of the direction
@group(0) @binding(18) var<storage, read_write> parts: array<vec4f>;
@group(0) @binding(19) var<storage, read_write> state: State;
@group(0) @binding(20) var<storage, read_write> firm: array<f32>;     // weight of the differences
@group(0) @binding(22) var<storage, read_write> light: array<vec4f>;  // exposure of the scene, in channels; w: how far the frame counts

fn pixel(q: vec2i) -> u32 {
    return u32(q.y) * u32(u.size.x) + u32(q.x);
}

var<workgroup> shares: array<vec4f, 64>;
var<workgroup> sums: array<vec4f, 256>;

// Sums over all pixels: `gather` adds up a workgroup into `parts`, `total` adds
// those.
fn gather(i: u32, wid: vec3u, v: vec4f) {
    shares[i] = v;
    workgroupBarrier();
    if (i == 0u) {
        var t = vec4f(0.0);
        for (var k = 0; k < 64; k++) { t += shares[k]; }
        parts[wid.y * ((u32(u.size.x) + 7u) / 8u) + wid.x] = t;
    }
}

fn total(i: u32) -> vec4f {
    var t = vec4f(0.0);
    for (var k = i; k < arrayLength(&parts); k += 256u) { t += parts[k]; }
    sums[i] = t;
    workgroupBarrier();
    t = vec4f(0.0);
    if (i == 0u) {
        for (var k = 0; k < 256; k++) { t += sums[k]; }
    }
    return t;
}

fn ratio(x: f32, y: f32) -> f32 {
    return select(0.0, x / y, y > 0.0);
}

// Weight of the differences at a pixel: the mean of the inverse sizes they may
// have. `v` is the sum of their squares, in light; `unsure` is added to it once
// it is in squared levels and divided by `SHAPE`. `k` is the light that makes one
// step for the eye there.
fn firmness(v: vec3f, unsure: f32, k: f32) -> f32 {
    let s = LEVELS / (k * k) * dot(v / SHAPE, vec3f(1.0)) + unsure;
    var l: array<f32, 5>;
    var most = -1e30;
    for (var i = 0; i < 5; i++) {
        l[i] = log(SHARES[i]) - 3.0 * log(SIZES[i]) - 0.5 * s / SIZES[i];
        most = max(most, l[i]);
    }
    var all = 0.0;
    var w = 0.0;
    for (var i = 0; i < 5; i++) {
        let z = exp(l[i] - most);
        all += z;
        w += z / SIZES[i];
    }
    return state.scale * LEVELS * w / (all * k * k);
}

// Starts at the frame `b`, with the weights to expect from it: `firmness` for
// the mean squares of the differences that the scene may have, given the frame.
@compute @workgroup_size(8, 8)
fn open(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    let n = vec2i(u.size);
    if (any(q >= n)) { return; }
    let f = textureLoad(b, q, 0);
    let x = f.rgb * TURN;
    var v = vec3f(0.0);
    if (q.x + 1 < n.x) { let g = textureLoad(b, q + vec2i(1, 0), 0).rgb * TURN - x; v += g * g; }
    if (q.y + 1 < n.y) { let g = textureLoad(b, q + vec2i(0, 1), 0).rgb * TURN - x; v += g * g; }
    scene[pixel(q)] = vec4f(x, 0.0);
    // The blur leaves the mean of the differences along the way, one for each px;
    // the light samples are 1 / 0.6 px apart (`solve` in blur.rs). So those of the
    // frame have the size of the scene's over `many`, plus twice the error of the
    // frame.
    let many = f32(u.n) / 0.6;
    let s = LEVELS / (f.w * f.w) * v;
    var l: array<f32, 5>;
    var most = -1e30;
    for (var i = 0; i < 5; i++) {
        let size = SHAPE * SIZES[i] / many + 2.0 * LEVELS * state.error;
        l[i] = log(SHARES[i]) - dot(log(size) + 0.5 * s / size, vec3f(1.0));
        most = max(most, l[i]);
    }
    var all = 0.0;
    var mean = 0.0;
    for (var i = 0; i < 5; i++) {
        let z = exp(l[i] - most);
        let size = SHAPE * SIZES[i];
        let part = size / many;
        let known = part / (part + 2.0 * LEVELS * state.error);
        all += z;
        mean += z * dot((2.0 * size * (1.0 - known / many) + known * known * s) / SHAPE, vec3f(1.0));
    }
    firm[pixel(q)] = firmness(vec3f(0.0), mean / all, f.w);
}

fn weight(q: vec2i, trust: f32) -> vec3f {
    let k = textureLoad(b, q, 0).w;
    return trust * state.scale / (state.error * k * k);
}

// The channels of the frame `b` that say something about a scene of the exposure
// `e`. A clipped one says only "at least this bright", so nothing once the
// scene is brighter.
fn saying(q: vec2i, e: vec3f) -> f32 {
    let f = textureLoad(b, q, 0).rgb;
    let says = !(clipped(f) & (f <= e));
    return dot(select(vec3f(0.0), vec3f(1.0), says), vec3f(1.0, 2.0, 4.0));
}

// `v` weighed by what the channels in `counts` say on their own: the inverse of
// their part of the covariance. The error is not correlated along the axes of
// colour, but it is between the channels.
fn told(v: vec3f, w: vec3f, counts: f32) -> vec3f {
    if (min(w.x, min(w.y, w.z)) <= 0.0) { return vec3f(0.0); }
    return solved(v, 1.0 / w, counts);
}

// What is unexplained in the frame, weighed, along the axes of colour; w is the
// weight before the division by the error of an axis.
fn missing(q: vec2i, l: vec4f) -> vec4f {
    let w = weight(q, l.w);
    let counts = saying(q, l.xyz);
    // The shares of the axes in the weight left add up to the channels left.
    let share = f32(countOneBits(u32(counts))) / 3.0;
    let v = (textureLoad(b, q, 0).rgb - l.xyz) * TURN;
    return vec4f(told(v, w, counts), share * w.z * state.error.z);
}

// The exposure of the scene `a` and what it leaves unexplained.
@compute @workgroup_size(8, 8)
fn residual(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    let e = exposed(a, vec2f(q));
    let l = vec4f(e.rgb, e.w * things(vec2f(q)).z);
    light[pixel(q)] = l;
    textureStore(o, q, missing(q, l));
}

// `a` spread back along the ways: the exact reverse of `exposed`, or the search
// for the mean does not end. Every pixel has its own way, so the four that
// read this place are looked for. Their ways are nearly a plane, so three give
// the fourth. Each row of two is read at once, at the place between them that
// gives both their weights.
fn back(p: vec2f) -> vec4f {
    let last = u.size - 1.0;
    let e = vec2f(1.0, 0.0);
    var v = vec4f(0.0);
    for (var k = 0; k < u.n; k++) {
        let q = p - way(p, k).zw;
        let j = floor(p - way(q, k).xy);
        // From here to where each of them reads.
        let m = j - p + way(j, k).xy;
        let x = j + e.xy - p + way(j + e.xy, k).xy;
        let y = j + e.yx - p + way(j + e.yx, k).xy;
        let upper = max(1.0 - abs(vec4f(m, x)), vec4f(0.0));
        let lower = max(1.0 - abs(vec4f(y, x + y - m)), vec4f(0.0));
        // Those outside the picture do not exist.
        let low = (j >= vec2f(0.0)) & (j <= last);
        let high = (j + 1.0 >= vec2f(0.0)) & (j + 1.0 <= last);
        let across = vec2<bool>(low.x, high.x);
        let f = select(vec2f(0.0), upper.xz * upper.yw, across & vec2<bool>(low.y));
        let g = select(vec2f(0.0), lower.xz * lower.yw, across & vec2<bool>(high.y));
        let sums = vec2f(f.x + f.y, g.x + g.y);
        let between = vec2f(f.y, g.y) / max(sums, vec2f(1e-9));
        v += sums.x * look(a, j + vec2f(between.x, 0.0));
        v += sums.y * look(a, j + vec2f(between.y, 1.0));
    }
    return v / f32(u.n);
}

fn allowed(v: vec3f, free: f32) -> vec3f {
    let f = u32(free);
    return (vec3f(vec3u(f, f >> 1u, f >> 2u) & vec3u(1u)) * (TURN * v)) * TURN;
}

// The step `x` with `d * x = r` for each axis, among those that leave the
// channels which must not change.
fn solved(r: vec3f, d: vec3f, free: f32) -> vec3f {
    let f = u32(free);
    let count = countOneBits(f);
    if (count == 0u) { return vec3f(0.0); }
    if (count == 3u) { return r / d; }
    let turn = transpose(TURN);
    if (count == 1u) {
        let t = turn[firstTrailingBit(f)];
        return t * dot(t, r) / dot(t, d * t);
    }
    let t = turn[firstTrailingBit(~f)];
    return (r - t * dot(t, r / d) / dot(t, t / d)) / d;
}

// Weights of the differences to the pixels before and after.
fn ties(q: vec2i) -> vec4f {
    let n = vec2i(u.size);
    let i = pixel(q);
    var w = vec4f(0.0);
    if (q.x > 0) { w.x = firm[i - 1u]; }
    if (q.x + 1 < n.x) { w.y = firm[i]; }
    if (q.y > 0) { w.z = firm[i - u32(n.x)]; }
    if (q.y + 1 < n.y) { w.w = firm[i]; }
    return w;
}

// The equations for the mean at the present scene, `a` its weighed residual,
// `u.gain` the diagonal of the blur and its reverse. Light is never negative:
// channels at zero that would go lower stay there.
@compute @workgroup_size(8, 8)
fn begin(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) i: u32,
         @builtin(workgroup_id) wid: vec3u) {
    let q = vec2i(id.xy);
    var sum = vec4f(0.0);
    if (all(q < vec2i(u.size))) {
        let p = vec2f(q);
        let j = pixel(q);
        let n = u32(u.size.x);
        let w = ties(q);
        let x = scene[j].xyz;
        var g = vec3f(0.0);
        if (w.x > 0.0) { g += w.x * (scene[j - 1u].xyz - x); }
        if (w.y > 0.0) { g += w.y * (scene[j + 1u].xyz - x); }
        if (w.z > 0.0) { g += w.z * (scene[j - n].xyz - x); }
        if (w.w > 0.0) { g += w.w * (scene[j + n].xyz - x); }
        // Not the weight of this pixel but of those that read it.
        let e = back(p);
        g = e.xyz + g / SHAPE;
        let low = (TURN * x <= vec3f(1e-7)) & (TURN * g < vec3f(0.0));
        let free = dot(select(vec3f(1.0), vec3f(0.0), low), vec3f(1.0, 2.0, 4.0));
        let d = max(e.w, 0.0) / state.error * u.gain + (w.x + w.y + w.z + w.w) / SHAPE;
        let r = allowed(g, free);
        let z = solved(r, d, free);
        heavy[j] = vec4f(d, free);
        sum = vec4f(dot(r, z), dot(rest[j].xyz, z), 0.0, 0.0);
        rest[j] = vec4f(r, 0.0);
    }
    gather(i, wid, sum);
}

@compute @workgroup_size(256)
fn first(@builtin(local_invocation_index) i: u32) {
    let t = total(i).x;
    if (i == 0u) {
        state.left = t;
        state.bend = 0.0;
    }
}

// The exposure of the direction `a`, and how much the misfit bends along it.
@compute @workgroup_size(8, 8)
fn seen(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) i: u32,
        @builtin(workgroup_id) wid: vec3u) {
    let q = vec2i(id.xy);
    var sum = vec4f(0.0);
    if (all(q < vec2i(u.size))) {
        let j = pixel(q);
        let l = light[j];
        let v = exposed(a, vec2f(q));
        pressed[j] = v;
        let x = load(a, q).rgb;
        let g = x - load(a, q + vec2i(1, 0)).rgb;
        let h = x - load(a, q + vec2i(0, 1)).rgb;
        let bent = dot(v.rgb, told(v.rgb, weight(q, l.w), saying(q, l.xyz)))
            + firm[j] * dot(g * g + h * h, 1.0 / SHAPE);
        sum = vec4f(bent, dot(rest[j].xyz, x), 0.0, 0.0);
    }
    gather(i, wid, sum);
}

@compute @workgroup_size(256)
fn far(@builtin(local_invocation_index) i: u32) {
    let t = total(i);
    if (i == 0u) { state.stride = ratio(t.y, t.x); }
}

// One step along the direction `a`, and what is unexplained after it.
@compute @workgroup_size(8, 8)
fn stride(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= vec2i(u.size))) { return; }
    let j = pixel(q);
    scene[j] = vec4f(scene[j].xyz + state.stride * load(a, q).rgb, 0.0);
    let l = light[j] + vec4f(state.stride * (TURN * pressed[j].xyz), 0.0);
    light[j] = l;
    textureStore(o, q, missing(q, l));
}

@compute @workgroup_size(256)
fn bend(@builtin(local_invocation_index) i: u32) {
    let t = total(i);
    if (i == 0u) {
        state.bend = max(ratio(t.x - t.y, state.left), 0.0);
        state.left = t.x;
    }
}

// The next direction after `a`.
@compute @workgroup_size(8, 8)
fn direct(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    if (any(q >= dims())) { return; }
    let j = pixel(q);
    let z = solved(rest[j].xyz, heavy[j].xyz, heavy[j].w);
    let v = z + allowed(state.bend * load(a, q).rgb, heavy[j].w);
    textureStore(o, q, vec4f(v, 0.0));
}

// The scene as light in `o`; in `o2` how uncertain its differences are, in
// squared levels. `b` is the frame.
@compute @workgroup_size(8, 8)
fn close(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    let n = dims();
    if (any(q >= n)) { return; }
    let j = pixel(q);
    let x = max(TURN * scene[j].xyz, vec3f(0.0));
    scene[j] = vec4f(x * TURN, 0.0);
    textureStore(o, q, vec4f(x, 0.0));
    let k = textureLoad(b, q, 0).w;
    var v = 2.0 / heavy[j].xyz;
    if (q.x + 1 < n.x) { v += 1.0 / heavy[j + 1u].xyz; }
    if (q.y + 1 < n.y) { v += 1.0 / heavy[j + u32(n.x)].xyz; }
    let s = LEVELS * state.scale / (k * k) * dot(v / SHAPE, vec3f(1.0));
    textureStore(o2, q, vec4f(min(s, 6e4), 0.0, 0.0, 0.0));
}

// The error of the frame `b`: what the scene `a` leaves unexplained and what is
// uncertain in its exposure, where the whole way is inside the picture.
@compute @workgroup_size(8, 8)
fn error(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) i: u32,
         @builtin(workgroup_id) wid: vec3u) {
    let q = vec2i(id.xy);
    var sum = vec4f(0.0);
    if (all(q < vec2i(u.size))) {
        let f = textureLoad(b, q, 0);
        let e = exposed(a, vec2f(q));
        let sure = e.w * things(vec2f(q)).z;
        if (sure > 0.0 && !any(clipped(f.rgb))) {
            let y = (f.rgb - e.rgb) * TURN;
            let unsure = u.gain * state.scale / heavy[pixel(q)].xyz;
            sum = sure * vec4f((y * y + unsure) / (f.w * f.w), 1.0);
        }
    }
    gather(i, wid, sum);
}

@compute @workgroup_size(256)
fn noise(@builtin(local_invocation_index) i: u32) {
    let t = total(i);
    if (i == 0u && t.w > 0.0) {
        state.error = max(t.xyz / t.w, vec3f(1e-9));
        state.scale = min(state.error.x, min(state.error.y, state.error.z));
    }
}

// Weights of the differences for the next round, given the scene and its
// uncertainty `a`. `b` is the frame.
@compute @workgroup_size(8, 8)
fn doubt(@builtin(global_invocation_id) id: vec3u) {
    let q = vec2i(id.xy);
    let n = vec2i(u.size);
    if (any(q >= n)) { return; }
    let j = pixel(q);
    let k = textureLoad(b, q, 0).w;
    let x = scene[j].xyz;
    var v = vec3f(0.0);
    if (q.x + 1 < n.x) { let g = scene[j + 1u].xyz - x; v += g * g; }
    if (q.y + 1 < n.y) { let g = scene[j + u32(n.x)].xyz - x; v += g * g; }
    firm[j] = firmness(v, gauss(a, q, vec2i(0, 1)).x, k);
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
        let f = textureLoad(b, q, 0).rgb;
        let seen = exposed(a, p).rgb;
        // The error of the frame is one of stored values and moves along as such.
        let stored = stores(v / f32(u.n)) + stores(f) - stores(select(seen, min(seen, f), clipped(f)));
        v = g.w * (lights(stored) - f);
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
