//! Solve exported tracks: `solve <tracks.txt>...` (header "w h frames tracks", then "frame track x y").
use tebure::solve::{Obs, solve, split};

fn main() {
    for path in std::env::args().skip(1) {
        let text = std::fs::read_to_string(&path).unwrap();
        let mut it = text
            .split_ascii_whitespace()
            .map(|x| x.parse::<f64>().unwrap());
        let mut next = || it.next();
        let (w, h, n, m) = (
            next().unwrap(),
            next().unwrap(),
            next().unwrap() as usize,
            next().unwrap() as usize,
        );
        let mut t: Vec<Vec<Obs>> = (0..m).map(|_| Vec::new()).collect();
        while let Some(f) = next() {
            let j = next().unwrap() as usize;
            t[j].push(Obs {
                frame: f as usize,
                p: [next().unwrap(), next().unwrap()].into(),
            });
        }
        let t0 = std::time::Instant::now();
        let name = path
            .rsplit('/')
            .next()
            .unwrap()
            .trim_end_matches(".txt")
            .to_string();
        let Some(s) = solve(&split(t), n, w, h, Default::default()) else {
            println!("{name}: no solution");
            continue;
        };
        let truth = if name.starts_with("phone70") {
            1371.02
        } else if name.starts_with("action120") {
            947.94
        } else {
            f64::NAN
        };
        println!(
            "{name:18} f {:7.1} ({:+.2}% sd {:.2}%) k {:+.3} {:+.3} readout {:+.3} sd {:.3} med {:.3}px kept {}/{} it {} conv {} trans {} gain {:.2} halves {:.0?} {:.1}s starts {:?}",
            s.lens.f,
            (s.lens.f / truth - 1.0) * 100.0,
            s.sigma[0] * 100.0,
            s.lens.k1,
            s.lens.k2,
            s.readout,
            s.sigma[3],
            s.median_px,
            s.kept,
            s.tracks,
            s.iterations,
            s.converged,
            s.translation,
            s.gain,
            s.halves,
            t0.elapsed().as_secs_f64(),
            s.starts
                .iter()
                .map(|x| (x.0.round(), x.1.round()))
                .collect::<Vec<_>>()
        );
    }
}
