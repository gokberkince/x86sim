//! Coarse checks of a device's newest frame, for boot waits and smoke tests (`x86sim wait home`, `x86sim ctl
//! framecheck`, the launcher's sim status), on a 118x256 grid of samples:
//! - home: not the boot logo (~98% dark) and either colourful wallpaper (mean saturation > 25), enough bright pixels
//!   (icons / dock, > 5%) for a black wallpaper, or enough mid-luma pixels (> 2%) for a black wallpaper in dark mode,
//!   whose icon tiles and dock are dark grey (measured on iOS 27.2 and 26.4: about 1% bright, 7-9% mid; the boot logo
//!   and the black frames before home: under 0.1% mid); tvOS: the dim grey shelf, under 90% dark;
//! - app: a light-mode app page (> 60% bright) and, with a reference `stats`, different from it (mean abs diff > 20);
//! `wait home` also waits for the device's input (crate::health).
use crate::ring::{self, Frame};
use serde::Serialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const GW: usize = 118;
const GH: usize = 256;

/// The frame `stats` reads: the given ring's newest, else (no ring given) the default ring's or a fresh
/// framebuffer.bgra dump of the device
pub fn frame(ring_path: Option<&Path>, device: &Path) -> Option<Frame> {
    match ring_path {
        Some(r) => ring::Ring::new(r).latest(),
        None => ring::latest_frame(&ring::default_path(), &device.join("data/framebuffer.bgra")),
    }
}

/// The dark / bright / mid fractions (luma < 30 / > 200 / in between), mean saturation (max - min) and every 7th
/// sample's luma. `mid` is not serialised: a reference written by `stats` keeps the fields it always had.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Stats {
    pub seq: u64,
    pub dark: f64,
    pub bright: f64,
    pub sat: f64,
    pub grid: Vec<i64>,
    #[serde(skip)]
    pub mid: f64,
}

/// The sampled grid's statistics; None for a frame too small for its stride / rows
pub fn stats(f: &Frame) -> Option<Stats> {
    let (w, h, stride) = (f.w as usize, f.h as usize, f.stride as usize);
    let (mut dark, mut bright, mut mid, mut sat, mut grid) = (0usize, 0usize, 0usize, 0u64, Vec::new());
    let mut k = 0usize;
    for j in 0..GH {
        let row = ((2 * j + 1) * h / (2 * GH)) * stride;
        for i in 0..GW {
            let o = row + ((2 * i + 1) * w / (2 * GW)) * 4;
            let p = f.bgra.get(o..o + 3)?;
            let (b, g, r) = (p[0] as u32, p[1] as u32, p[2] as u32);
            let sum = r + g + b;
            // (r + g + b) / 3 < 30 and > 200, in integers: sum < 90, sum > 600
            dark += (sum < 90) as usize;
            bright += (sum > 600) as usize;
            mid += (90..=600).contains(&sum) as usize;
            sat += (r.max(g).max(b) - r.min(g).min(b)) as u64;
            if k % 7 == 0 {
                // round((r+g+b)/3): a third is never a tie
                grid.push(((sum as f64) / 3.0).round() as i64);
            }
            k += 1;
        }
    }
    let n = (GW * GH) as f64;
    Some(Stats { seq: f.seq, dark: dark as f64 / n, bright: bright as f64 / n, sat: sat as f64 / n, grid, mid: mid as f64 / n })
}

/// Is the device on a tvOS runtime (its `runtime` file)?
pub fn is_tvos(device: &Path) -> bool {
    std::fs::read_to_string(device.join("runtime")).is_ok_and(|r| r.starts_with("tvos"))
}

/// A check's verdict and the line it prints: the stats without the grid, floats rounded to 3 places (`diff` added
/// for an app check against a reference)
pub fn check(st: Option<Stats>, kind: &str, reference: Option<&Value>, tvos: bool) -> (bool, String) {
    let Some(st) = st else { return (false, "no frame".into()) };
    let mut diff = None;
    let ok = if kind == "home" {
        if tvos {
            st.dark < 0.9
        } else {
            st.dark < 0.95 && (st.sat > 25.0 || st.bright > 0.05 || st.mid > 0.02)
        }
    } else {
        let mut ok = st.bright > 0.6;
        if ok {
            if let Some(r) = reference {
                let g2: Vec<f64> = r["grid"].as_array().into_iter().flatten().map(|v| v.as_f64().unwrap_or(0.0)).collect();
                // (zip: as far as the shorter grid goes)
                let sum: f64 = st.grid.iter().zip(&g2).map(|(a, b)| (*a as f64 - b).abs()).sum();
                let d = sum / st.grid.len().max(1) as f64;
                diff = Some(d);
                ok = d > 20.0;
            }
        }
        ok
    };
    let r3 = |v: f64| (v * 1000.0).round() / 1000.0;
    let mut d = json!({"seq": st.seq, "dark": r3(st.dark), "bright": r3(st.bright), "sat": r3(st.sat)});
    if let Some(x) = diff {
        d["diff"] = json!(r3(x));
    }
    (ok, d.to_string())
}

/// What the checks read: an explicit ring, else the default ring / the device's dump; the device (tvOS, its input)
#[derive(Debug, Clone)]
pub struct Source {
    pub ring: Option<PathBuf>,
    pub device: PathBuf,
}

impl Source {
    /// A ring's checks on the device that draws into it (its platform picks the home check); no ring, or a ring of no
    /// device: the configured device. With the configured device for every ring, an Apple TV's home screen was
    /// judged as an iPhone's and never passed.
    pub fn new(ring: Option<PathBuf>) -> Source {
        let device = ring.as_deref().and_then(device_of_ring).unwrap_or_else(crate::devlife::configured_device);
        Source { ring, device }
    }

    pub fn stats(&self) -> Option<Stats> {
        frame(self.ring.as_deref(), &self.device).as_ref().and_then(stats)
    }

    pub fn check(&self, kind: &str, reference: Option<&Value>) -> (bool, String) {
        check(self.stats(), kind, reference, is_tvos(&self.device))
    }

    /// `wait home|app <secs>`: polls every 2 s until the check passes, the device's input too for `home` (for the rest
    /// of the time, at least 30 s: it comes up with backboardd, before home). The verdict and the line to print.
    pub fn wait(&self, kind: &str, secs: f64, reference: Option<&Value>) -> (bool, String) {
        let end = Instant::now() + Duration::from_secs_f64(secs.max(0.0));
        loop {
            let (ok, info) = self.check(kind, reference);
            if ok && kind == "home" {
                let left = end.saturating_duration_since(Instant::now()).max(Duration::from_secs(30));
                let inp = crate::health::wait_input(&crate::instance::load(&self.device), left);
                if !inp.ready() && !matches!(inp, crate::health::InputState::None(_)) {
                    return (false, format!("{info}; input {}", inp.describe()));
                }
            }
            if ok || Instant::now() > end {
                return (ok, info);
            }
            std::thread::sleep(Duration::from_secs(2));
        }
    }
}

/// The device whose frame ring `ring` is (its sim.env's, or the one a start from here gives it), links resolved
pub fn device_of_ring(ring: &Path) -> Option<PathBuf> {
    let real = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let want = real(ring);
    crate::instance::list().into_iter().find(|i| real(&i.ring) == want || real(&crate::instance::ring_for(&i.id)) == want).map(|i| i.dir)
}

/// The home check on a ring (the launcher's sim status), on the platform of the ring's device
pub fn home(ring_path: &Path) -> bool {
    Source::new(Some(ring_path.to_path_buf())).check("home", None).0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> Frame {
        let stride = w * 4 + 8;
        let mut bgra = vec![0u8; (stride * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let [r, g, b] = f(x, y);
                let o = (y * stride + x * 4) as usize;
                bgra[o..o + 4].copy_from_slice(&[b, g, r, 255]);
            }
        }
        Frame { w, h, stride, seq: 9, t_ns: 0, bgra }
    }

    #[test]
    fn checks() {
        let black = stats(&solid(300, 600, |_, _| [0, 0, 0])).unwrap();
        assert_eq!((black.dark, black.bright, black.sat), (1.0, 0.0, 0.0));
        assert_eq!(check(Some(black.clone()), "home", None, false), (false, r#"{"bright":0.0,"dark":1.0,"sat":0.0,"seq":9}"#.into()));
        // a white top tenth on black: home on iOS (bright > 5%) and on tvOS (< 90% dark)
        let mixed = stats(&solid(300, 600, |_, y| if y < 60 { [250, 250, 250] } else { [5, 5, 5] })).unwrap();
        assert!(check(Some(mixed.clone()), "home", None, false).0);
        assert!(check(Some(mixed), "home", None, true).0);
        let white = stats(&solid(300, 600, |_, _| [240, 240, 240])).unwrap();
        assert!(check(Some(white.clone()), "app", None, false).0);
        let r = serde_json::to_value(&black).unwrap();
        let (ok, line) = check(Some(white.clone()), "app", Some(&r), false);
        assert!(ok);
        assert_eq!(line, r#"{"bright":1.0,"dark":0.0,"diff":240.0,"sat":0.0,"seq":9}"#);
        // the same page: no change
        let same = serde_json::to_value(&white).unwrap();
        assert!(!check(Some(white), "app", Some(&same), false).0);
        assert_eq!(check(None, "home", None, false), (false, "no frame".into()));
    }

    /// Bands of rows (a fraction of the height each, top down) in one colour, the rest black: frames with the
    /// proportions measured on iOS 27.2 / 26.4 phones (750x1334), without their pixels
    fn bands(parts: &[(f64, [u8; 3])]) -> Stats {
        let h = 1024u32;
        stats(&solid(300, h, |_, y| {
            let mut top = 0.0;
            for (frac, c) in parts {
                top += frac;
                if (y as f64 + 0.5) / h as f64 <= top {
                    return *c;
                }
            }
            [0, 0, 0]
        }))
        .unwrap()
    }

    #[test]
    fn dark_mode_home() {
        let (white, grey, logo_edge) = ([250, 250, 250], [70, 70, 75], [120, 120, 120]);
        // boot logo: 98.7% dark, 1.3% bright, 0.03% mid
        let logo = bands(&[(0.4, [0, 0, 0]), (0.0127, white), (0.0004, logo_edge)]);
        assert!(logo.dark > 0.98 && logo.mid < 0.001);
        assert!(!check(Some(logo), "home", None, false).0);
        // an app's launch: black with the status bar (99.7% dark, 0.1% mid)
        let launch = bands(&[(0.0017, white), (0.0009, grey)]);
        assert!(!check(Some(launch), "home", None, false).0);
        // light mode home on a black wallpaper: 86% dark, 7.5% bright, 6.4% mid (passes on bright, as before)
        let light = bands(&[(0.075, white), (0.064, grey)]);
        assert!(light.bright > 0.05 && check(Some(light), "home", None, false).0);
        // dark mode home on a black wallpaper: 91% dark, 1% bright, 7.7% mid, little colour. The rule before this
        // one rejected it (bright < 5%, saturation < 25): `wait home` never returned on such a phone
        let dark = bands(&[(0.01, white), (0.077, grey)]);
        assert!(dark.bright < 0.05 && dark.sat < 25.0 && (0.07..0.09).contains(&dark.mid));
        let (ok, line) = check(Some(dark.clone()), "home", None, false);
        assert!(ok);
        // the printed line and a reference keep their fields
        assert!(!line.contains("mid"));
        assert!(serde_json::to_value(&dark).unwrap().get("mid").is_none());
        // an app in dark mode (Settings: 94% dark, 4% mid) passes too, as a light app page passes the bright test
        let dark_app = bands(&[(0.019, white), (0.04, grey)]);
        assert!(dark_app.dark < 0.95 && check(Some(dark_app), "home", None, false).0);
    }
}
