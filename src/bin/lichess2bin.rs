// Convert the Lichess evaluation database (jsonl on stdin) to Ombrix training records on stdout.
// Keeps quiet positions (not in check, best move not a capture or promotion) with centipawn scores.
use std::io::{BufRead, BufWriter, Write};
use ombrix::{bitboard, datagen, position::Position};

fn field<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let i = s.find(key)? + key.len();
    Some(&s[i..])
}

fn convert(line: &str, out: &mut Vec<u8>) -> bool {
    let Some(f) = field(line, "\"fen\":\"") else { return false };
    let Some(end) = f.find('"') else { return false };
    let fen = &f[..end];
    let mut best: Option<(i32, &str)> = None;
    let mut rest = line;
    while let Some(i) = rest.find("{\"pvs\":[") {
        let blk = &rest[i..];
        let close = blk.find("}],").or_else(|| blk.find("}]}")).unwrap_or(blk.len());
        let tail = &blk[close..];
        let depth = field(tail, "\"depth\":").and_then(|d| d.split(|c: char| !c.is_ascii_digit()).next()?.parse::<i32>().ok()).unwrap_or(0);
        if best.map_or(true, |(d, _)| depth > d) { best = Some((depth, blk)); }
        rest = &blk[8..];
    }
    let Some((depth, blk)) = best else { return false };
    if depth < 16 { return false; }
    let first = &blk[8..];
    if !first.starts_with("{\"cp\":") { return false; }
    let num = &first[6..];
    let Some(cp) = num.split(|c: char| c != '-' && !c.is_ascii_digit()).next().and_then(|x| x.parse::<i32>().ok()) else { return false };
    if cp.abs() > 3000 { return false; }
    let Some(l) = field(first, "\"line\":\"") else { return false };
    let mv = l.split(|c: char| c == ' ' || c == '"').next().unwrap_or("");
    let Some(pos) = Position::from_fen(fen) else { return false };
    if pos.in_check() { return false; }
    use ombrix::bitboard::{popcnt, RANK_1, RANK_8};
    if popcnt(pos.occ()) > 32 || popcnt(pos.colors[0]) > 16 || popcnt(pos.colors[1]) > 16 { return false; }
    if pos.pieces[0] & (RANK_1 | RANK_8) != 0 || popcnt(pos.bb(0, 0)) > 8 || popcnt(pos.bb(1, 0)) > 8 { return false; }
    // side not to move must not be in check
    if pos.is_attacked(pos.king_sq(pos.stm ^ 1), pos.stm, pos.occ()) { return false; }
    let Some(m) = pos.parse_move(mv) else { return false };
    if m.is_tactical() { return false; }
    out.extend_from_slice(&datagen::pack(&pos, cp as i16, 3));
    true
}

fn main() {
    bitboard::init();
    let workers = 3;
    let (tx_out, rx_out) = std::sync::mpsc::sync_channel::<(Vec<u8>, u64, u64)>(16);
    let mut txs = vec![];
    let mut hs = vec![];
    for _ in 0..workers {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<String>>(4);
        txs.push(tx);
        let tx_out = tx_out.clone();
        hs.push(std::thread::spawn(move || {
            for batch in rx {
                let mut buf = Vec::with_capacity(batch.len() * 32);
                let mut k = 0;
                for l in &batch { if convert(l, &mut buf) { k += 1; } }
                tx_out.send((buf, batch.len() as u64, k)).unwrap();
            }
        }));
    }
    drop(tx_out);
    let writer = std::thread::spawn(move || {
        let mut out = BufWriter::with_capacity(1 << 22, std::io::stdout());
        let (mut seen, mut kept, mut next) = (0u64, 0u64, 5_000_000u64);
        for (buf, s, k) in rx_out {
            out.write_all(&buf).unwrap();
            seen += s; kept += k;
            if seen >= next { eprintln!("seen {} kept {}", seen, kept); next += 5_000_000; }
        }
        out.flush().unwrap();
        eprintln!("done seen {} kept {}", seen, kept);
    });
    let stdin = std::io::stdin();
    let mut batch = Vec::with_capacity(20000);
    let mut w = 0;
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        batch.push(line);
        if batch.len() == 20000 { txs[w].send(std::mem::take(&mut batch)).unwrap(); w = (w + 1) % workers; }
    }
    if !batch.is_empty() { txs[w].send(batch).unwrap(); }
    drop(txs);
    for h in hs { h.join().unwrap(); }
    writer.join().unwrap();
}
