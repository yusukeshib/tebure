
// The tone curve of the camera (tone.rs), as ratios to gamma 2.2; part of
// blur.wgsl and colour.wgsl.
const GAMMA = 2.2;
const STEPS = 64u;

fn curve_at(j: u32) -> f32 {
    return u.tone[j / 4u][j % 4u];
}

fn against_gamma(table: u32, x: f32) -> f32 {
    let p = clamp(x, 0.0, 1.0) * f32(STEPS);
    let i = min(u32(p), STEPS - 1u);
    let first = curve_at(table * (STEPS + 1u) + i);
    let next = curve_at(table * (STEPS + 1u) + i + 1u);
    return first + (next - first) * (p - f32(i));
}

fn light_of(v: f32) -> f32 {
    let x = max(v, 0.0);
    return pow(x, GAMMA) * against_gamma(0u, x);
}

fn stored_of(l: f32) -> f32 {
    let x = pow(max(l, 0.0), 1.0 / GAMMA);
    return x * against_gamma(1u, x);
}

// Change of the light with the stored value, at a light.
fn steep(l: f32) -> f32 {
    let v = stored_of(l);
    return GAMMA * pow(v, GAMMA - 1.0) * against_gamma(2u, v);
}

fn lights(v: vec3f) -> vec3f {
    return vec3f(light_of(v.x), light_of(v.y), light_of(v.z));
}

fn stores(l: vec3f) -> vec3f {
    return vec3f(stored_of(l.x), stored_of(l.y), stored_of(l.z));
}
