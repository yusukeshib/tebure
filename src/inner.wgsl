// Likelihood of the blur of two blocks; see inner.rs. One workgroup works on one
// pair of blocks, and its invocations share the frequencies.
struct Params {
    waves: u32,
}

@group(0) @binding(0) var<uniform> u: Params;
// Frequency, cycles per px, and power of the scene there.
@group(0) @binding(1) var<storage, read> waves: array<vec4f>;
// Spectra of both blocks of every pair.
@group(0) @binding(2) var<storage, read> spectra: array<vec4f>;
// Of every job: the paths of both frames, the shift, the signal and the pair.
@group(0) @binding(3) var<storage, read> jobs: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> found: array<vec2f>;

const TAU = 6.28318530718;
const TIMES = 20u;
const JOB = 2u * TIMES + 2u;
// Values of a job: the slopes by the paths of `settle`, and then the shift, the
// signal, and the two parts of the cost.
const TOLD = 2u * TIMES + 3u;
const SIDE = 64u;
const EACH = 50u;
// Shifts tried reach this far, and one px more for the place between px.
const SHIFT = 8;
const ROW = 2 * SHIFT + 3;
const TRIED = u32(ROW * ROW);
// Tried at once.
const EVERY = 8u;

// Of the frequencies of this invocation.
var<private> count: u32;
var<private> wave: array<vec4f, EACH>;
var<private> light: array<vec4f, EACH>;
var<private> ka: array<vec2f, EACH>;
var<private> kb: array<vec2f, EACH>;
var<private> x: array<vec2f, EACH>;
var<private> y: array<vec2f, EACH>;
var<private> d: array<f32, EACH>;
var<private> h: array<f32, EACH>;
var<private> both: array<vec2f, EACH>;

struct Two {
    a: vec4f,
    b: vec4f,
}

var<workgroup> parts: array<Two, SIDE>;
var<workgroup> sum: Two;
var<workgroup> tried: array<f32, TRIED>;
var<workgroup> power: f32;
var<workgroup> shift: vec2f;
var<workgroup> signal: f32;
var<workgroup> step: vec2f;
var<workgroup> best: f32;
var<workgroup> ready: u32;
var<workgroup> low: f32;
var<workgroup> high: f32;
var<workgroup> logs: f32;
var<workgroup> left: f32;

fn times(a: vec2f, b: vec2f) -> vec2f {
    return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn conj(a: vec2f) -> vec2f {
    return vec2f(a.x, -a.y);
}

// The cosine and sine of some processors are too coarse for sums of thousands
// of waves, so these are series, each good to the last digits within an eighth
// of a turn.
fn turn(cycles: f32) -> vec2f {
    let quarters = 4.0 * (cycles - round(cycles));
    let k = round(quarters);
    let t = (quarters - k) * (TAU / 4.0);
    let q = t * t;
    let c = 1.0 + q * (-1.0 / 2.0 + q * (1.0 / 24.0 + q * (-1.0 / 720.0 + q / 40320.0)));
    let s = t * (1.0 + q * (-1.0 / 6.0 + q * (1.0 / 120.0 + q * (-1.0 / 5040.0 + q / 362880.0))));
    switch (i32(k) & 3) {
        case 0: { return vec2f(c, s); }
        case 1: { return vec2f(-s, c); }
        case 2: { return vec2f(-c, -s); }
        default: { return vec2f(s, -c); }
    }
}

// Adds up the values of all invocations into `sum`.
fn total(me: u32, a: vec4f, b: vec4f) {
    parts[me] = Two(a, b);
    workgroupBarrier();
    if (me == 0u) {
        var s = Two(vec4f(0.0), vec4f(0.0));
        for (var k = 0u; k < SIDE; k++) {
            s.a += parts[k].a;
            s.b += parts[k].b;
        }
        sum = s;
    }
    workgroupBarrier();
}

fn start(me: u32, job: u32) {
    let first = u32(jobs[job * JOB + JOB - 1u].y) * u.waves;
    count = min(EACH, u.waves - min(u.waves, me * EACH));
    var all = 0.0;
    for (var i = 0u; i < count; i++) {
        wave[i] = waves[me * EACH + i];
        light[i] = spectra[first + me * EACH + i];
        all += dot(light[i], light[i]);
        ka[i] = vec2f(0.0);
        kb[i] = vec2f(0.0);
    }
    // Mean turns along the paths.
    for (var t = 0u; t < TIMES; t++) {
        let a = jobs[job * JOB + t];
        let b = jobs[job * JOB + TIMES + t];
        for (var i = 0u; i < count; i++) {
            let z = vec4f(turn(dot(wave[i].xy, a)), turn(dot(wave[i].xy, b)));
            ka[i] += z.xy / f32(TIMES);
            kb[i] += z.zw / f32(TIMES);
        }
    }
    for (var i = 0u; i < count; i++) {
        x[i] = times(conj(ka[i]), light[i].xy);
        y[i] = times(conj(kb[i]), light[i].zw);
        d[i] = dot(ka[i], ka[i]) + dot(kb[i], kb[i]);
    }
    total(me, vec4f(all, 0.0, 0.0, 0.0), vec4f(0.0));
    if (me == 0u) {
        power = sum.a.x;
        shift = jobs[job * JOB + JOB - 2u];
        signal = jobs[job * JOB + JOB - 1u].x;
    }
    workgroupBarrier();
}

// Correlation of both blocks at a frequency.
fn together(i: u32, s: f32) -> vec2f {
    let k = s * wave[i].z;
    return times(x[i], conj(y[i])) * (k / (1.0 + k * d[i]));
}

// Highest correlation.
fn search(me: u32) {
    let s = exp(signal);
    for (var i = 0u; i < count; i++) { both[i] = together(i, s); }
    for (var base = 0u; base < TRIED; base += EVERY) {
        var v: array<vec4f, 2>;
        for (var c = 0u; c < 2u; c++) {
            // Four neighbouring places.
            let n = vec4i(i32(base + 4u * c)) + vec4i(0, 1, 2, 3);
            let p = vec4f(n % ROW - SHIFT - 1);
            let q = vec4f(n / ROW - SHIFT - 1);
            var one = vec4f(0.0);
            for (var i = 0u; i < count; i++) {
                let t = TAU * fract(wave[i].x * p + wave[i].y * q);
                one += both[i].x * cos(t) - both[i].y * sin(t);
            }
            v[c] = one;
        }
        total(me, v[0], v[1]);
        if (me == 0u) {
            for (var k = 0u; k < EVERY && base + k < TRIED; k++) {
                tried[base + k] = select(sum.b, sum.a, k < 4u)[k % 4u];
            }
        }
        workgroupBarrier();
    }
    if (me == 0u) {
        var at = vec2i(1);
        for (var q = 1; q < ROW - 1; q++) {
            for (var p = 1; p < ROW - 1; p++) {
                if (tried[q * ROW + p] >= tried[at.y * ROW + at.x]) { at = vec2i(p, q); }
            }
        }
        let k = at.y * ROW + at.x;
        shift = vec2f(at - SHIFT - 1)
            + vec2f(between(tried[k - 1], tried[k], tried[k + 1]),
                    between(tried[k - ROW], tried[k], tried[k + ROW]));
    }
    workgroupBarrier();
}

fn between(l: f32, top: f32, r: f32) -> f32 {
    let bend = 2.0 * top - l - r;
    if (bend > 0.0 && l <= top && r <= top) { return (r - l) / (2.0 * bend); }
    return 0.0;
}

// Up to the top of the correlation nearby.
fn climb(me: u32) {
    let s = exp(signal);
    if (me == 0u) {
        step = vec2f(0.0);
        best = -1e38;
        ready = 0u;
    }
    workgroupBarrier();
    for (var round = 0; round < 6; round++) {
        let to = shift + step;
        var a = vec4f(0.0);
        var b = vec4f(0.0);
        for (var i = 0u; i < count; i++) {
            let f = wave[i].xy;
            let z = times(together(i, s), turn(dot(f, to)));
            a += vec4f(z.x, -f * (TAU * z.y), 0.0);
            b += vec4f(f.x * f.x, f.x * f.y, f.y * f.y, 0.0) * (TAU * TAU * z.x);
        }
        total(me, a, b);
        if (me == 0u && ready == 0u) {
            if (sum.a.x < best) {
                // Never down again.
                step /= 4.0;
            } else {
                shift = to;
                best = sum.a.x;
                let g = sum.a.yz;
                let c = sum.b;
                let area = c.x * c.z - c.y * c.y;
                step = vec2f(c.z * g.x - c.y * g.y, c.x * g.y - c.y * g.x) / area;
                if (!(area != 0.0 && c.x + c.z > 0.0 && dot(step, g) > 0.0 && length(step) < 0.5)) {
                    step = g * (0.2 / max(length(g), 1e-9));
                }
                if (length(step) < 0.01) { ready = 1u; }
            }
        }
        workgroupBarrier();
    }
}

// Best signal for the shift, and the cost there.
fn level(me: u32) {
    for (var i = 0u; i < count; i++) {
        let t = turn(dot(wave[i].xy, shift));
        let v = x[i] + times(y[i], conj(t));
        h[i] = dot(v, v);
    }
    // The cost has one valley in the signal.
    if (me == 0u) {
        low = -4.0;
        high = 16.0;
    }
    workgroupBarrier();
    let n = f32(u.waves);
    for (var round = 0; round < 12; round++) {
        let s = exp((low + high) / 2.0);
        var a = vec4f(0.0);
        for (var i = 0u; i < count; i++) {
            let k = s * wave[i].z;
            let part = 1.0 / (1.0 + k * d[i]);
            a += vec4f(h[i] * k * part, k * d[i] * part, h[i] * k * part * part, 0.0);
        }
        total(me, a, vec4f(0.0));
        if (me == 0u) {
            let rest = max(power - sum.a.x, 1e-6 * power);
            if (sum.a.y - 2.0 * n * sum.a.z / rest < 0.0) {
                low = (low + high) / 2.0;
            } else {
                high = (low + high) / 2.0;
            }
        }
        workgroupBarrier();
    }
    let better = (low + high) / 2.0;
    let s = exp(vec2f(better, signal));
    var a = vec4f(0.0);
    for (var i = 0u; i < count; i++) {
        let k = s * wave[i].z;
        a += vec4f(log(1.0 + k * d[i]), h[i] * k / (1.0 + k * d[i]));
    }
    total(me, a, vec4f(0.0));
    if (me == 0u) {
        let rest = max(power - sum.a.zw, vec2f(1e-6 * power));
        let cost = sum.a.xy + 2.0 * n * log(rest / n);
        let k = select(1u, 0u, cost.x < cost.y);
        if (k == 0u) { signal = better; }
        logs = sum.a[k];
        left = rest[k];
    }
    workgroupBarrier();
}

fn tell(me: u32, job: u32) {
    if (me == 0u) {
        let to = job * TOLD + 2u * TIMES;
        found[to] = shift;
        found[to + 1u] = vec2f(signal, 0.0);
        found[to + 2u] = vec2f(logs, log(left / f32(u.waves)));
    }
}

// From nothing.
@compute @workgroup_size(64)
fn least(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) me: u32) {
    start(me, id.x);
    if (me == 0u) { signal = 6.0; }
    workgroupBarrier();
    for (var round = 0; round < 3; round++) {
        let before = signal;
        search(me);
        climb(me);
        level(me);
        if (me == 0u) { ready = u32(abs(signal - before) < 0.2); }
        if (workgroupUniformLoad(&ready) == 1u) { break; }
    }
    tell(me, id.x);
}

// From a known shift and signal nearby, with the slopes by the paths.
@compute @workgroup_size(64)
fn settle(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) me: u32) {
    start(me, id.x);
    climb(me);
    level(me);
    tell(me, id.x);
    let s = exp(signal);
    let scale = 2.0 * f32(u.waves) / left;
    for (var i = 0u; i < count; i++) {
        let t = turn(dot(wave[i].xy, shift));
        let b = times(kb[i], t);
        let v = times(conj(ka[i]), light[i].xy) + times(conj(b), light[i].zw);
        let g = s * wave[i].z / (1.0 + s * wave[i].z * d[i]);
        let by_d = 2.0 * (g + scale * dot(v, v) * g * g);
        let by_v = conj(v) * (-2.0 * scale * g);
        ka[i] = ka[i] * by_d + times(light[i].xy, by_v);
        kb[i] = times(b * by_d + times(light[i].zw, by_v), conj(t));
    }
    // Both frames together, two times at once.
    for (var t = 0u; t < TIMES; t += 2u) {
        let v = back(id.x, t);
        let w = back(id.x, t + 1u);
        total(me, v, w);
        if (me == 0u) {
            let scale = TAU / f32(TIMES);
            let to = id.x * TOLD + t;
            found[to] = sum.a.xy * scale;
            found[to + 1u] = sum.b.xy * scale;
            found[to + TIMES] = sum.a.zw * scale;
            found[to + TIMES + 1u] = sum.b.zw * scale;
        }
        workgroupBarrier();
    }
}

// Slopes by the places at the time `t`, from those by the mean turns in `ka` and
// `kb`.
fn back(job: u32, t: u32) -> vec4f {
    let a = jobs[job * JOB + t];
    let b = jobs[job * JOB + TIMES + t];
    var v = vec4f(0.0);
    for (var i = 0u; i < count; i++) {
        let p = turn(dot(wave[i].xy, a));
        let q = turn(dot(wave[i].xy, b));
        v -= wave[i].xyxy * vec2f(ka[i].x * p.y - ka[i].y * p.x, kb[i].x * q.y - kb[i].y * q.x).xxyy;
    }
    return v;
}
