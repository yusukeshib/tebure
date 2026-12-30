// Stored samples to light and back. Frames are packed into words, as they lie in
// memory, one plane after the other.
struct Params {
    size: vec2i,     // luma plane
    small: vec2i,    // chroma planes
    kr: f32,         // shares of red and blue in the luma
    kb: f32,
    low: f32,        // black
    luma: f32,       // ranges of luma and colour difference
    chroma: f32,
    zero: f32,       // no colour
    most: f32,       // largest value
    top: f32,        // brightest light
    curve: u32,
    bits: u32,       // of a stored sample, 8 or 16
    row: u32,        // words in a row of workgroups
    cell: f32,       // px between the nodes of `fine`
    tone: array<vec4f, 49>,  // see tone.wgsl
}

@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var s: sampler;
@group(0) @binding(2) var a: texture_2d<f32>;
@group(0) @binding(3) var b: texture_2d<f32>;
@group(0) @binding(4) var fine: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> src: array<u32>;
@group(0) @binding(7) var<storage, read_write> out: array<u32>;
@group(0) @binding(8) var o: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var o2: texture_storage_2d<rgba16float, write>;

const PQ = 1u;
const HLG = 2u;

fn light(stored: vec3f) -> vec3f {
    let x = clamp(stored, vec3f(0.0), vec3f(1.0));
    if (u.curve == PQ) {
        let p = pow(x, vec3f(1.0 / 78.84375));
        let q = max(p - 0.8359375, vec3f(0.0)) / (18.8515625 - 18.6875 * p);
        return 10.0 * pow(q, vec3f(1.0 / 0.15930176));
    }
    if (u.curve == HLG) {
        let high = (exp((x - 0.5599107) / 0.17883277) + 0.28466892) / 12.0;
        return select(high, x * x / 3.0, x <= vec3f(0.5));
    }
    return lights(x);
}

fn stored(light: vec3f) -> vec3f {
    let x = clamp(light, vec3f(0.0), vec3f(u.top));
    if (u.curve == PQ) {
        let p = pow(x / 10.0, vec3f(0.15930176));
        return pow((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p), vec3f(78.84375));
    }
    if (u.curve == HLG) {
        let high = 0.17883277 * log(max(12.0 * x - 0.28466892, vec3f(1e-6))) + 0.5599107;
        return select(high, sqrt(3.0 * x), x <= vec3f(1.0 / 12.0));
    }
    return stores(x);
}

fn extent(k: u32) -> vec2i {
    return select(u.small, u.size, k == 0u);
}

fn first(k: u32) -> u32 {
    if (k == 0u) { return 0u; }
    return u32(u.size.x * u.size.y) + (k - 1u) * u32(u.small.x * u.small.y);
}

fn texel(k: u32, at: vec2i) -> f32 {
    let n = extent(k);
    let q = clamp(at, vec2i(0), n - 1);
    let i = first(k) + u32(q.y * n.x + q.x);
    let per = 32u / u.bits;
    return f32(extractBits(src[i / per], (i % per) * u.bits, u.bits));
}

// Resampling with a triangle as wide as the coarser of the two grids.
struct Tent {
    c: vec2f,
    reach: vec2f,
    lo: vec2i,
    hi: vec2i,
}

fn tent(at: vec2i, n: vec2i, to: vec2i) -> Tent {
    let ratio = vec2f(n) / vec2f(to);
    let reach = max(ratio, vec2f(1.0));
    let c = (vec2f(at) + 0.5) * ratio - 0.5;
    return Tent(c, reach, vec2i(ceil(c - reach)), vec2i(floor(c + reach)));
}

fn weight(t: Tent, q: vec2i) -> f32 {
    let w = max(1.0 - abs(vec2f(q) - t.c) / t.reach, vec2f(0.0));
    return w.x * w.y;
}

// Plane `k` at a place of a picture of size `to`.
fn plane(k: u32, at: vec2i, to: vec2i) -> f32 {
    let n = extent(k);
    if (all(n == to)) { return texel(k, at); }
    let t = tent(at, n, to);
    var v = vec2f(0.0);
    for (var y = t.lo.y; y <= t.hi.y; y++) {
        for (var x = t.lo.x; x <= t.hi.x; x++) {
            let w = weight(t, vec2i(x, y));
            v += w * vec2f(texel(k, vec2i(x, y)), 1.0);
        }
    }
    return v.x / v.y;
}

// The picture `a`, or `b`, at a place of a picture of size `to`.
fn sized(second: bool, at: vec2i, to: vec2i) -> vec3f {
    let n = vec2i(textureDimensions(a));
    let t = tent(at, n, to);
    var v = vec4f(0.0);
    for (var y = t.lo.y; y <= t.hi.y; y++) {
        for (var x = t.lo.x; x <= t.hi.x; x++) {
            let q = clamp(vec2i(x, y), vec2i(0), n - 1);
            let w = weight(t, vec2i(x, y));
            if (second) {
                v += w * vec4f(textureLoad(b, q, 0).rgb, 1.0);
            } else {
                v += w * vec4f(textureLoad(a, q, 0).rgb, 1.0);
            }
        }
    }
    return v.rgb / v.w;
}

// Light of the luma, brightest 1.
@compute @workgroup_size(8, 8)
fn grey(@builtin(global_invocation_id) id: vec3u) {
    let n = textureDimensions(o);
    if (any(id.xy >= n)) { return; }
    let l = (plane(0u, vec2i(id.xy), vec2i(n)) - u.low) / u.luma;
    textureStore(o, vec2i(id.xy), vec4f(light(vec3f(l)) / u.top, 0.0));
}

// Light of red, green and blue, and the stored values as shares of the largest.
@compute @workgroup_size(8, 8)
fn lit(@builtin(global_invocation_id) id: vec3u) {
    let n = textureDimensions(o);
    if (any(id.xy >= n)) { return; }
    let q = vec2i(id.xy);
    let v = vec3f(plane(0u, q, vec2i(n)), plane(1u, q, vec2i(n)), plane(2u, q, vec2i(n)));
    let l = (v.x - u.low) / u.luma;
    let c = (v.yz - u.zero) / u.chroma;
    let red = l + 2.0 * (1.0 - u.kr) * c.y;
    let blue = l + 2.0 * (1.0 - u.kb) * c.x;
    let green = (l - u.kr * red - u.kb * blue) / (1.0 - u.kr - u.kb);
    textureStore(o, q, vec4f(light(vec3f(red, green, blue)), 0.0));
    textureStore(o2, q, vec4f(v / u.most, 0.0));
}

// What the change `b` of the light `a` does to luma and colour differences.
@compute @workgroup_size(8, 8)
fn differ(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= textureDimensions(o))) { return; }
    let q = vec2i(id.xy);
    let old = textureLoad(a, q, 0).rgb;
    let change = textureLoad(b, q, 0).rgb;
    var v = vec3f(0.0);
    if (any(change != vec3f(0.0))) {
        let d = stored(old + change) - stored(old);
        let l = u.kr * d.r + (1.0 - u.kr - u.kb) * d.g + u.kb * d.b;
        v = vec3f(l, (d.b - l) / (2.0 * (1.0 - u.kb)), (d.r - l) / (2.0 * (1.0 - u.kr)));
    }
    textureStore(o, q, vec4f(v, 0.0));
}

fn made(i: u32) -> f32 {
    var k = 0u;
    if (i >= first(2u)) {
        k = 2u;
    } else if (i >= first(1u)) {
        k = 1u;
    }
    let n = extent(k);
    let j = i32(i - first(k));
    let at = vec2i(j % n.x, j / n.x);
    let old = texel(k, at);
    var d = sized(false, at, n)[k] * select(u.chroma, u.luma, k == 0u);
    let size = vec2i(textureDimensions(a));
    if (n.x > size.x) {
        // Detail too fine for the working size keeps the share `fine`.
        let p = (vec2f(at) + 0.5) * vec2f(size) / vec2f(n) - 0.5;
        let uv = (p / u.cell + 0.5) / vec2f(textureDimensions(fine));
        let keep = textureSampleLevel(fine, s, uv, 0.0).x;
        if (keep < 1.0) {
            d -= (1.0 - keep) * (old - sized(true, at, n)[k] * u.most);
        }
    }
    return clamp(old + d, 0.0, u.most);
}

// The frame with the differences `a`; `b` is the frame at the working size.
@compute @workgroup_size(64)
fn add(@builtin(global_invocation_id) id: vec3u) {
    let word = id.y * u.row + id.x;
    let per = 32u / u.bits;
    let n = first(2u) + u32(u.small.x * u.small.y);
    if (word * per >= n) { return; }
    var v = 0u;
    for (var j = 0u; j < per; j++) {
        let i = word * per + j;
        if (i < n) { v |= u32(made(i) + 0.5) << (j * u.bits); }
    }
    out[word] = v;
}
