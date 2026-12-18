use ombrix::*;
fn main() {
    bitboard::init();
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 2 && args[1] == "--net" { ombrix::nnue::set_external(&args[2]); }
    let args: Vec<String> = if args.len() > 2 && args[1] == "--net" { [args[0].clone()].into_iter().chain(args[3..].iter().cloned()).collect() } else { args };
    if args.len() > 1 && args[1] == "bench" {
        let d = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(13);
        uci::bench(d);
        return;
    }
    if args.len() > 1 && args[1] == "evalbench" {
        let pos = position::Position::from_fen(uci::BENCH_FENS[3]).unwrap();
        let net = nnue::net().expect("no net");
        let mut acc = nnue::Acc { v: [[0; nnue::HIDDEN]; 2] };
        nnue::refresh(net, &pos, &mut acc);
        let ml = movegen::legal_moves(&pos);
        let d = nnue::Delta::from_move(&pos, ml.moves[0]);
        let mut acc2 = acc;
        let mut after = pos; after.make_move(ml.moves[0]);
        let t = std::time::Instant::now();
        let mut s = 0i64;
        for _ in 0..2_000_000 { s += nnue::evaluate(net, std::hint::black_box(&acc), &pos) as i64; }
        let e = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        for _ in 0..2_000_000 { nnue::apply(net, std::hint::black_box(&acc), &mut acc2, &d, &after); std::hint::black_box(&acc2); }
        let u = t.elapsed().as_secs_f64();
        println!("eval {:.1} ns, update {:.1} ns ({})", e * 500.0, u * 500.0, s);
        return;
    }
    if args.len() > 1 && args[1] == "genfens" {
        datagen::genfens(args[2].parse().unwrap(), args[3].parse().unwrap(), &args[4]);
        return;
    }
    if args.len() > 1 && args[1] == "datagen" {
        // datagen <threads> <soft_nodes> <out_prefix> <positions_per_thread> <seed>
        datagen::datagen(args[2].parse().unwrap(), args[3].parse().unwrap(), &args[4], args[5].parse().unwrap(), args[6].parse().unwrap());
        return;
    }
    if args.len() <= 1 { uci::Engine::new().run(); return; }
    if args.len() > 1 && args[1] == "perfttest" {
        let tests = [
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 6, 119060324u64),
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 5, 193690690),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 7, 178633661),
            ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 6, 706045033),
            ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 5, 89941194),
            ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 5, 164075551),
        ];
        let mut total = 0; let t = std::time::Instant::now();
        for (fen, d, exp) in tests {
            let pos = position::Position::from_fen(fen).unwrap();
            let n = movegen::perft(&pos, d);
            total += n;
            println!("{} {} d{} got {} expected {}", if n == exp { "OK  " } else { "FAIL" }, fen, d, n, exp);
        }
        let s = t.elapsed().as_secs_f64();
        println!("{} nodes {:.1}s {:.1} Mnps", total, s, total as f64 / s / 1e6);
    }
}
