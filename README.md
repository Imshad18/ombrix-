# Ombrix

Ombrix is a UCI chess engine written from scratch in Rust. It plugs into any chess GUI that speaks UCI (Cute Chess, Arena, En Croissant, BanksiaGUI, Lichess bots).

## Play it in your browser

`docs/index.html` is a full board page with the engine built in (compiled to WebAssembly). Open the file in any modern browser, or turn on GitHub Pages for the `docs` folder to play it online. Drag or click to move, unlimited premoves (right-click or Esc clears them), 10 strength levels, 15 preset time controls plus a custom one, board color themes, a hints mode with best-move arrow and evaluation bar (press H), takebacks, move list and PGN copy. The board resizes itself to fit any screen.

Rebuild the page after changing the engine:

```
rustup target add wasm32-unknown-unknown
cargo build --release --target wasm32-unknown-unknown --lib
python3 web/build.py target/wasm32-unknown-unknown/release/ombrix.wasm docs/index.html
```

## What's inside

- Bitboards with magic bitboard sliding attacks; move generation checked with perft on the standard test positions
- Principal variation search with iterative deepening and aspiration windows
- Transposition table shared between threads (Lazy SMP)
- Null move pruning, late move reductions, reverse futility pruning, razoring, ProbCut, late move pruning, SEE pruning, singular extensions, internal iterative reductions
- Move ordering with killer moves, counter moves, history, capture history and continuation history
- Correction history on the static evaluation
- NNUE evaluation (768 inputs to 512 hidden per side, 8 output buckets, SCReLU), trained with the built-in trainer on Ombrix's own self-play data
- Built-in self-play data generator and network trainer

## Build

```
cargo build --release
```

The binary is `target/release/ombrix`. The default build uses your CPU's native instructions (see `.cargo/config.toml`).

## Commands

```
ombrix                 # start in UCI mode
ombrix bench 13        # fixed-depth benchmark
ombrix perfttest       # move generator correctness test
ombrix datagen <threads> <nodes> <out_prefix> <positions_per_thread> <seed>
train <out.nnue> <epochs> <wdl> <lr> <data files...>   # cargo run --release --bin train
```

## UCI options

- Hash (MB), default 64
- Threads, default 1
- Move Overhead (ms), default 30
