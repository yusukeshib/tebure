// Resampling of one plane of a frame; the same arithmetic as `resample` in
// warp.rs. Samples are packed into words, as they lie in memory.
struct Plane {
    step: vec2f,     // luma px per sample
    corner: vec2f,   // of the output in the source, luma px
    scale: vec2f,    // analysis px per luma px
    dy: f32,         // place of chroma rows
    black: f32,
    top: f32,        // largest value
    w: i32,          // source plane
    h: i32,
    cw: u32,         // output plane
    ch: u32,
    first: u32,      // first sample of the source plane
    to: u32,         // first word of the output plane
    bits: u32,       // of a stored sample, 8 or 16
    row: u32,        // words in a row of workgroups
    gw: i32,         // map grid
    gh: i32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> u: Plane;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read> grid: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;

const CELL = 32.0;

fn texel(x: i32, y: i32) -> f32 {
    let i = u.first + u32(clamp(y, 0, u.h - 1) * u.w + clamp(x, 0, u.w - 1));
    let per = 32u / u.bits;
    return f32(extractBits(src[i / per], (i % per) * u.bits, u.bits));
}

fn weights(t: f32) -> vec4f {
    let t2 = t * t;
    let t3 = t2 * t;
    return 0.5 * vec4f(
        -t3 + 2.0 * t2 - t,
        3.0 * t3 - 5.0 * t2 + 2.0,
        -3.0 * t3 + 4.0 * t2 + t,
        t3 - t2,
    );
}

fn value(x: u32, y: u32) -> f32 {
    let at = (vec2f(f32(x), f32(y)) * u.step + vec2f(0.0, u.dy) + u.corner + 0.5) * u.scale - 0.5;
    let c = at / CELL;
    let g = clamp(vec2i(floor(c)), vec2i(0), vec2i(u.gw, u.gh) - 2);
    let f = c - vec2f(g);
    let k = g.y * u.gw + g.x;
    let q = mix(
        mix(grid[k], grid[k + 1], f.x),
        mix(grid[k + u.gw], grid[k + u.gw + 1], f.x),
        f.y,
    );
    let p = ((q + 0.5) / u.scale - 0.5 - vec2f(0.0, u.dy)) / u.step;
    if !(p.x > -0.75 && p.y > -0.75 && p.x < f32(u.w) - 0.25 && p.y < f32(u.h) - 0.25) {
        return u.black;
    }
    let i = floor(p);
    let wx = weights(p.x - i.x);
    let wy = weights(p.y - i.y);
    let a = vec2i(i) - 1;
    var s = 0.0;
    for (var j = 0; j < 4; j++) {
        let line = vec4f(
            texel(a.x, a.y + j),
            texel(a.x + 1, a.y + j),
            texel(a.x + 2, a.y + j),
            texel(a.x + 3, a.y + j),
        );
        s += wy[j] * dot(wx, line);
    }
    return clamp(s, 0.0, u.top);
}

@compute @workgroup_size(64)
fn warp(@builtin(global_invocation_id) id: vec3u) {
    let word = id.y * u.row + id.x;
    let per = 32u / u.bits;
    let n = u.cw * u.ch;
    if word * per >= n {
        return;
    }
    var v = 0u;
    for (var j = 0u; j < per; j++) {
        let k = word * per + j;
        if k < n {
            v |= u32(value(k % u.cw, k / u.cw) + 0.5) << (j * u.bits);
        }
    }
    out[u.to + word] = v;
}
