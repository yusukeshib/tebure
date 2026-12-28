//! Development driver: `preview <in> <out.mp4> <start> <duration> [smoothness] [max zoom] [height]`.
use std::path::Path;
use tebure::{solve, track::Tracker, video::*, warp::*};

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let num = |i: usize, d: f64| a.get(i).map_or(d, |x| x.parse().unwrap());
    let (input, output) = (Path::new(&a[1]), Path::new(&a[2]));
    let span = Span {
        start: Some(num(3, 0.0)),
        duration: Some(num(4, 5.0)),
    };
    let info = probe(input)?;
    let w = info.width.min(1920);
    let h = (info.height * w / info.width) & !1;
    let t0 = std::time::Instant::now();
    let mut t = Tracker::new(w, h);
    let mut r = Reader::open(input, span, w, h, "gray")?;
    while let Some(f) = r.frame()? {
        t.push(&f);
    }
    let n = t.frames;
    let low = *t.followed[1..].iter().min().unwrap();
    let tracks = solve::split(t.finish());
    eprintln!(
        "tracked {n} frames, {} tracks, at least {low} followed, {:.1}s",
        tracks.len(),
        t0.elapsed().as_secs_f64()
    );
    let s = solve::solve(&tracks, n, w as f64, h as f64).ok_or("no solution")?;
    eprintln!(
        "f {:.0} halves {:.0?} k {:.3} {:.3} readout {:.3} median {:.2}px kept {}/{} translation {} gain {:.2} converged {} {:.1}s",
        s.lens.f,
        s.halves,
        s.lens.k1,
        s.lens.k2,
        s.readout,
        s.median_px,
        s.kept,
        s.tracks,
        s.translation,
        s.gain,
        s.converged,
        t0.elapsed().as_secs_f64()
    );
    let mut m = Motion {
        width: w,
        height: h,
        fps: info.fps,
        lens: s.lens,
        readout: s.readout,
        rotation: s
            .r
            .iter()
            .map(|r| std::array::from_fn(|i| std::array::from_fn(|j| r[(i, j)])))
            .collect(),
        position: s.c.iter().map(|&c| c.into()).collect(),
        points: s.points,
        support: Vec::new(),
    };
    m.check(&tracks);
    eprintln!(
        "zoom supported {:.2} weak frames {:?}",
        m.supported(),
        (0..n).filter(|&i| m.support[i] < 0.5).collect::<Vec<_>>()
    );
    let o = Options {
        stabilize: Stabilize::Smooth(num(5, 0.5)),
        rectilinear: false,
        max_zoom: num(6, 1.25),
        black: false,
    };
    let warp = Warp::new(m, &o);
    let min = warp.strength.iter().fold(1.0, |a: f64, &b| a.min(b));
    eprintln!(
        "zoom {:.3} strength min {min:.2} mean {:.2} {:.1}s",
        warp.zoom,
        warp.strength.iter().sum::<f64>() / n as f64,
        t0.elapsed().as_secs_f64()
    );
    eprintln!(
        "zoom travel min {:.2} mean {:.2}",
        warp.travel.iter().fold(1.0, |a: f64, &b| a.min(b)),
        warp.travel.iter().sum::<f64>() / n as f64
    );
    let mut bow: Vec<f64> = (0..n)
        .map(|i| {
            let b = warp.boundary(i);
            let k = b.len() / 4;
            (0..4)
                .flat_map(|e| {
                    let (p, q) = (b[e * k], b[(e * k + k) % b.len()]);
                    let d = (q - p).normalize();
                    b[e * k..e * k + k]
                        .iter()
                        .map(move |x| ((x - p).x * d.y - (x - p).y * d.x).abs())
                })
                .fold(0.0, f64::max)
        })
        .collect();
    bow.sort_by(f64::total_cmp);
    eprintln!(
        "boundary bow px at {w}: median {:.1} p95 {:.1} max {:.1}",
        bow[n / 2],
        bow[n * 95 / 100],
        bow[n - 1]
    );
    if a.len() > 8 {
        return Ok(());
    }
    let ph = num(7, 720.0) as usize;
    let pw = (info.width * ph / info.height) & !1;
    let mut r = Reader::open(input, span, pw, ph, "yuv420p")?;
    let mut out = Writer::create(output, input, span, &info, 2 * pw, ph, 16)?;
    let mut i = 0;
    while let Some(mut f) = r.frame()? {
        let left = warp.render(i, &f, pw, ph);
        draw(&mut f, pw, ph, &warp.boundary(i), pw as f64 / w as f64);
        out.write(&beside(&left, &f, pw, ph))?;
        i += 1;
    }
    out.finish()?;
    eprintln!("done {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}

fn draw(f: &mut [u8], w: usize, h: usize, line: &[nalgebra::Vector2<f64>], s: f64) {
    let cw = w / 2;
    for (k, a) in line.iter().enumerate() {
        let (a, b) = (a * s, line[(k + 1) % line.len()] * s);
        let n = ((b - a).norm() * 2.0).ceil().max(1.0) as usize;
        for q in 0..n {
            let p = a + (b - a) * (q as f64 / n as f64);
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (x, y) = (p.x as i64 + dx, p.y as i64 + dy);
                if p.x >= 0.0 && p.y >= 0.0 && (x as usize) < w && (y as usize) < h {
                    let (x, y) = (x as usize, y as usize);
                    let c = y / 2 * cw + x / 2;
                    f[y * w + x] = 210;
                    f[w * h + c] = 16;
                    f[w * h + cw * (h / 2) + c] = 146;
                }
            }
        }
    }
}

fn beside(l: &[u8], r: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut o = Vec::with_capacity(2 * l.len());
    let mut at = 0;
    for (w, h) in [(w, h), (w / 2, h / 2), (w / 2, h / 2)] {
        for y in 0..h {
            o.extend_from_slice(&l[at + y * w..at + y * w + w]);
            o.extend_from_slice(&r[at + y * w..at + y * w + w]);
        }
        at += w * h;
    }
    o
}
