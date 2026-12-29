// Lucas-Kanade between two pictures; the same steps as `follow` in track.rs.
struct Params {
    size: vec2f,     // of the pictures
    room: vec2f,     // of the textures, whose rest repeats the border
    levels: i32,
    count: u32,      // points
    off: u32,        // place in the results
    pad: u32,
}

@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var s: sampler;
@group(0) @binding(2) var a: texture_2d<f32>;
@group(0) @binding(3) var b: texture_2d<f32>;
@group(0) @binding(4) var o: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var o2: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var<storage, read> points: array<vec2f>;
@group(0) @binding(7) var<storage, read_write> found: array<vec4f>;

const COARSE = 2;
const R = 10;
const MAX_FB = 1.5;

fn load(q: vec2i) -> vec4f {
    return textureLoad(a, clamp(q, vec2i(0), vec2i(textureDimensions(a)) - 1), 0);
}

@compute @workgroup_size(8, 8)
fn base(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= textureDimensions(o))) { return; }
    textureStore(o, vec2i(id.xy), load(vec2i(id.xy)));
}

// Blur and take every other pixel.
@compute @workgroup_size(8, 8)
fn halve(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= textureDimensions(o))) { return; }
    var w = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);
    var v = vec4f(0.0);
    for (var y = 0; y < 5; y++) {
        for (var x = 0; x < 5; x++) {
            v += w[y] * w[x] * load(vec2i(id.xy) * 2 + vec2i(x, y) - 2);
        }
    }
    textureStore(o, vec2i(id.xy), v);
}

// Each of the two pictures with its Scharr derivatives.
@compute @workgroup_size(8, 8)
fn slope(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= textureDimensions(o))) { return; }
    let q = vec2i(id.xy);
    var gx = vec2f(0.0);
    var gy = vec2f(0.0);
    for (var k = -1; k <= 1; k++) {
        let w = select(3.0, 10.0, k == 0) / 32.0;
        gx += w * (load(q + vec2i(1, k)) - load(q + vec2i(-1, k))).xy;
        gy += w * (load(q + vec2i(k, 1)) - load(q + vec2i(k, -1))).xy;
    }
    let v = load(q).xy;
    textureStore(o, q, vec4f(v.x, gx.x, gy.x, 0.0));
    textureStore(o2, q, vec4f(v.y, gx.y, gy.y, 0.0));
}

fn tap(second: bool, at: vec2f, l: i32) -> vec3f {
    let uv = (at + 0.5) * f32(1 << u32(l)) / u.room;
    if (second) {
        return textureSampleLevel(b, s, uv, f32(l)).xyz;
    }
    return textureSampleLevel(a, s, uv, f32(l)).xyz;
}

// Follows `p` over levels `hi..=lo`; z is 0 for a lost point.
fn lk(back: bool, p: vec2f, guess: vec2f, hi: i32, lo: i32) -> vec3f {
    var q = guess;
    for (var l = hi; l >= lo; l--) {
        let k = 1.0 / f32(1 << u32(l));
        let pl = p * k;
        var ql = q * k;
        var m = vec3f(0.0);
        for (var y = -R; y <= R; y++) {
            for (var x = -R; x <= R; x++) {
                let g = tap(back, pl + vec2f(f32(x), f32(y)), l).yz;
                m += vec3f(g.x * g.x, g.x * g.y, g.y * g.y);
            }
        }
        let least = 0.5 * (m.x + m.z - sqrt((m.x - m.z) * (m.x - m.z) + 4.0 * m.y * m.y));
        if (least / 441.0 < 0.02) {
            if (l == lo) { return vec3f(0.0); }
            continue;
        }
        let det = m.x * m.z - m.y * m.y;
        let size = ceil(u.size * k);
        var last = vec2f(0.0);
        for (var n = 0; n < 30; n++) {
            if (!(all(ql >= vec2f(0.0)) && all(ql < size))) { return vec3f(0.0); }
            var e = vec2f(0.0);
            for (var y = -R; y <= R; y++) {
                for (var x = -R; x <= R; x++) {
                    let r = vec2f(f32(x), f32(y));
                    let t = tap(back, pl + r, l);
                    e += (t.x - tap(!back, ql + r, l).x) * t.yz;
                }
            }
            let d = vec2f(m.z * e.x - m.y * e.y, m.x * e.y - m.y * e.x) / det;
            ql += d;
            if (length(d) < 0.01) { break; }
            if (length(d + last) < 0.01) {
                ql -= d * 0.5;
                break;
            }
            last = d;
        }
        q = ql / k;
    }
    return vec3f(q, 1.0);
}

// New place and forward-backward error; z is 0 for a lost point.
fn both(p: vec2f, guess: vec2f, hi: i32, lo: i32) -> vec4f {
    let q = lk(false, p, guess, hi, lo);
    if (q.z == 0.0) { return vec4f(0.0); }
    let r = lk(true, q.xy, q.xy + p - guess, hi, lo);
    let e = length(r.xy - p);
    if (r.z == 0.0 || !(e < MAX_FB)) { return vec4f(0.0); }
    return vec4f(q.xy, 1.0, e);
}

@compute @workgroup_size(64)
fn follow(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= u.count) { return; }
    let p = points[id.x];
    var r = both(p, p, u.levels - 1, COARSE);
    if (r.z > 0.0) {
        for (var lo = COARSE - 1; lo >= 0; lo--) {
            let n = both(p, r.xy, lo + 1, lo);
            if (n.z > 0.0 && length(n.xy - r.xy) < 3.0 && n.w < r.w + 0.2) { r = n; }
        }
    }
    found[u.off + id.x] = r;
}
