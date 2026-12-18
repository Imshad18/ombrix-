// CPU trainer for the Ombrix network: (768 x king buckets -> H) x 2 -> 8 output buckets, SCReLU, Adam.
// usage: train <out.nnue> <epochs> <wdl> <lr> <data files...>
use std::io::{Read, Write};
use ombrix::nnue::{kkey, HIDDEN as H, INPUTS, OLD_INPUTS, OUT_BUCKETS, QA, QB, SCALE};

const BATCH: usize = 16384;

struct Sample { fs: [u16; 32], fn_: [u16; 32], n: u8, bucket: u8, target: f32 }

fn decode(rec: &[u8], wdl: f32) -> Sample {
    let occ = u64::from_le_bytes(rec[..8].try_into().unwrap());
    let score_w = i16::from_le_bytes([rec[24], rec[25]]) as f32;
    let result_w = rec[26] as f32 / 2.0;
    let stm = rec[27] as usize;
    let mut s = Sample { fs: [0; 32], fn_: [0; 32], n: 0, bucket: 0, target: 0.0 };
    let mut sqs = [0usize; 32]; let mut pcs = [0u8; 32]; let mut ks = [0usize; 2];
    let mut o = occ; let mut i = 0usize;
    while o != 0 && i < 32 {
        let sq = o.trailing_zeros() as usize; o &= o - 1;
        let p = (rec[8 + i / 2] >> ((i & 1) * 4)) & 15;
        if p % 6 == 5 { ks[(p / 6) as usize] = sq; }
        sqs[i] = sq; pcs[i] = p;
        i += 1;
    }
    let keys = [kkey(0, ks[0]), kkey(1, ks[1])];
    for j in 0..i {
        let (sq, p) = (sqs[j], pcs[j]);
        let c = (p / 6) as usize; let pt = (p % 6) as usize;
        let f = |persp: usize| -> u16 {
            let k = keys[persp];
            (k.0 + ((c != persp) as usize) * 384 + pt * 64 + ((if persp == 1 { sq ^ 56 } else { sq }) ^ k.1)) as u16
        };
        s.fs[j] = f(stm); s.fn_[j] = f(stm ^ 1);
    }
    s.n = i as u8;
    s.bucket = (((i - 2) / 4).min(OUT_BUCKETS - 1)) as u8;
    let (score, result) = if stm == 0 { (score_w, result_w) } else { (-score_w, 1.0 - result_w) };
    let ps = 1.0 / (1.0 + (-score / SCALE as f32).exp());
    // result byte 3 means the game result is unknown (position-only data): use the score alone
    s.target = if rec[26] == 3 { ps } else { (1.0 - wdl) * ps + wdl * result };
    s
}

struct Params { fw: Vec<f32>, fb: Vec<f32>, ow: Vec<f32>, ob: Vec<f32> }
impl Params {
    fn zeros() -> Params { Params { fw: vec![0.0; INPUTS * H], fb: vec![0.0; H], ow: vec![0.0; OUT_BUCKETS * 2 * H], ob: vec![0.0; OUT_BUCKETS] } }
    fn all(&mut self) -> [&mut Vec<f32>; 4] { [&mut self.fw, &mut self.fb, &mut self.ow, &mut self.ob] }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn f(&mut self) -> f32 { (self.next() >> 40) as f32 / (1u64 << 24) as f32 }
}

fn grad_chunk(p: &Params, data: &[[u8; 32]], wdl: f32, g: &mut Params) -> f64 {
    let mut loss = 0.0f64;
    let mut acc_s = vec![0f32; H]; let mut acc_n = vec![0f32; H];
    let mut d_s = vec![0f32; H]; let mut d_n = vec![0f32; H];
    for rec in data {
        let s = &decode(rec, wdl);
        acc_s.copy_from_slice(&p.fb); acc_n.copy_from_slice(&p.fb);
        for k in 0..s.n as usize {
            let a = s.fs[k] as usize * H; let b = s.fn_[k] as usize * H;
            let wa = &p.fw[a..a + H]; let wb = &p.fw[b..b + H];
            for i in 0..H { acc_s[i] += wa[i]; acc_n[i] += wb[i]; }
        }
        let b = s.bucket as usize;
        let ow = &p.ow[b * 2 * H..(b + 1) * 2 * H];
        let mut out = p.ob[b];
        for i in 0..H {
            let x = acc_s[i].clamp(0.0, 1.0); let y = acc_n[i].clamp(0.0, 1.0);
            out += x * x * ow[i] + y * y * ow[H + i];
        }
        let pr = 1.0 / (1.0 + (-out).exp());
        let err = pr - s.target;
        loss += (err * err) as f64;
        let gout = 2.0 * err * pr * (1.0 - pr);
        g.ob[b] += gout;
        let gow = &mut g.ow[b * 2 * H..(b + 1) * 2 * H];
        for i in 0..H {
            let xs = acc_s[i].clamp(0.0, 1.0); let xn = acc_n[i].clamp(0.0, 1.0);
            gow[i] += gout * xs * xs; gow[H + i] += gout * xn * xn;
            d_s[i] = if acc_s[i] > 0.0 && acc_s[i] < 1.0 { gout * ow[i] * 2.0 * acc_s[i] } else { 0.0 };
            d_n[i] = if acc_n[i] > 0.0 && acc_n[i] < 1.0 { gout * ow[H + i] * 2.0 * acc_n[i] } else { 0.0 };
            g.fb[i] += d_s[i] + d_n[i];
        }
        for k in 0..s.n as usize {
            let a = s.fs[k] as usize * H; let bb = s.fn_[k] as usize * H;
            { let ga = &mut g.fw[a..a + H]; for i in 0..H { ga[i] += d_s[i]; } }
            { let gb = &mut g.fw[bb..bb + H]; for i in 0..H { gb[i] += d_n[i]; } }
        }
    }
    loss
}

fn adam(w: &mut [f32], a: &mut [f32], v: &mut [f32], mut gs: Vec<&mut [f32]>, cfg: (f32, f32, f32, f32), lim: f32) {
    let (lr, bc1, bc2, scale) = cfg;
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    for i in 0..w.len() {
        let mut g = 0.0f32;
        for s in gs.iter_mut() { g += s[i]; s[i] = 0.0; }
        let gi = g * scale;
        a[i] = b1 * a[i] + (1.0 - b1) * gi;
        v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
        w[i] -= lr * (a[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
        w[i] = w[i].clamp(-lim, lim);
    }
}

fn quantize(p: &Params, path: &str) {
    let mut out: Vec<u8> = Vec::new();
    let q = |x: f32, s: i32| -> i16 { (x * s as f32).round().clamp(-32767.0, 32767.0) as i16 };
    for x in &p.fw { out.extend_from_slice(&q(*x, QA).to_le_bytes()); }
    for x in &p.fb { out.extend_from_slice(&q(*x, QA).to_le_bytes()); }
    for x in &p.ow { out.extend_from_slice(&q(*x, QB).to_le_bytes()); }
    for x in &p.ob { out.extend_from_slice(&q(*x, QA * QB).to_le_bytes()); }
    std::fs::File::create(path).unwrap().write_all(&out).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = &args[1];
    let epochs: usize = args[2].parse().unwrap();
    let wdl: f32 = args[3].parse().unwrap();
    let lr0: f32 = args[4].parse().unwrap();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let mut data: Vec<[u8; 32]> = Vec::new();
    for f in &args[5..] {
        let mut file = std::fs::File::open(f).unwrap();
        let n = file.metadata().unwrap().len() as usize / 32;
        let start = data.len();
        data.resize(start + n, [0u8; 32]);
        let bytes = unsafe { std::slice::from_raw_parts_mut(data[start..].as_mut_ptr() as *mut u8, n * 32) };
        file.read_exact(bytes).unwrap();
    }
    eprintln!("{} samples, {} threads, H={}", data.len(), threads, H);
    let mut rng = Rng(0xDEADBEEF12345);
    // shuffle
    for i in (1..data.len()).rev() { let j = (rng.next() % (i as u64 + 1)) as usize; data.swap(i, j); }
    let nval = (data.len() / 100).min(200_000);
    let (val, train) = data.split_at(nval);

    let mut p = Params::zeros();
    let fs = (2.0 / (32.0f32)).sqrt();
    for x in p.fw.iter_mut() { *x = (rng.f() * 2.0 - 1.0) * fs * 0.5; }
    for x in p.ow.iter_mut() { *x = (rng.f() * 2.0 - 1.0) * (1.0 / (2.0 * H as f32).sqrt()); }
    // OMBRIX_INIT=<net.nnue>: start from an existing quantized net (fine-tuning / resuming)
    if let Ok(path) = std::env::var("OMBRIX_INIT") {
        let b = std::fs::read(&path).expect("init net");
        let mut it = b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32);
        let rows = if b.len() / 2 >= INPUTS * H + H { INPUTS } else { OLD_INPUTS };
        for x in p.fw[..rows * H].iter_mut() { *x = it.next().unwrap() / QA as f32; }
        for i in rows * H..INPUTS * H { p.fw[i] = p.fw[i % (rows * H)]; }
        for x in p.fb.iter_mut() { *x = it.next().unwrap() / QA as f32; }
        for x in p.ow.iter_mut() { *x = it.next().unwrap() / QB as f32; }
        for x in p.ob.iter_mut() { *x = it.next().unwrap() / (QA * QB) as f32; }
        eprintln!("init from {}", path);
    }
    let mut m1 = Params::zeros(); let mut m2 = Params::zeros();
    let (b1, b2) = (0.9f32, 0.999f32);
    let mut step = 0i32;
    let mut gbufs: Vec<Params> = (0..threads).map(|_| Params::zeros()).collect();
    let batches = train.len() / BATCH;
    let total_steps = (batches * epochs) as f32;
    for ep in 0..epochs {
        let t0 = std::time::Instant::now();
        let mut eloss = 0.0;
        for bi in 0..batches {
            let batch = &train[bi * BATCH..(bi + 1) * BATCH];
            let chunk = BATCH / threads;
            let losses: Vec<f64> = std::thread::scope(|sc| {
                let hs: Vec<_> = gbufs.iter_mut().enumerate().map(|(t, g)| {
                    let pr = &p;
                    let part = &batch[t * chunk..if t + 1 == threads { BATCH } else { (t + 1) * chunk }];
                    sc.spawn(move || grad_chunk(pr, part, wdl, g))
                }).collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            eloss += losses.iter().sum::<f64>();
            step += 1;
            let progress = step as f32 / total_steps;
            let lr = lr0 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()));
            let bc1 = 1.0 - b1.powi(step); let bc2 = 1.0 - b2.powi(step);
            let scale = 1.0 / BATCH as f32;
            let limits = [1.98f32, 1.98, 1.98, 1000.0];
            let cfg = (lr, bc1, bc2, scale);
            // Sum the threads' gradients, clear them and take the Adam step, all in parallel over slices.
            let mut gsl: Vec<[&mut Vec<f32>; 4]> = gbufs.iter_mut().map(|g| g.all()).collect();
            let (pp, mm1, mm2) = (p.all(), m1.all(), m2.all());
            for (k, ((w, a), v)) in pp.into_iter().zip(mm1).zip(mm2).enumerate() {
                let lim = limits[k];
                let n = w.len();
                let cs = (n + threads - 1) / threads;
                let mut gch: Vec<std::slice::ChunksMut<f32>> = gsl.iter_mut().map(|g| g[k].chunks_mut(cs)).collect();
                std::thread::scope(|sc| {
                    for ((wc, ac), vc) in w.chunks_mut(cs).zip(a.chunks_mut(cs)).zip(v.chunks_mut(cs)) {
                        let gs: Vec<&mut [f32]> = gch.iter_mut().map(|it| it.next().unwrap()).collect();
                        sc.spawn(move || adam(wc, ac, vc, gs, cfg, lim));
                    }
                });
            }
        }
        let mut vg = Params::zeros();
        let vl = grad_chunk(&p, val, wdl, &mut vg) / val.len().max(1) as f64;
        eprintln!("epoch {} train {:.6} val {:.6} time {:.1}s", ep + 1, eloss / (batches * BATCH) as f64, vl, t0.elapsed().as_secs_f64());
        quantize(&p, out);
    }
}
