# Ombrix

Ombrix is a UCI chess engine written from scratch in Rust. It plugs into any chess GUI that speaks UCI (Cute Chess, Arena, En Croissant, BanksiaGUI, Lichess bots).

## Play it in your browser

`docs/index.html` is a full board page with the engine built in (compiled to WebAssembly). Open the file in any modern browser, or turn on GitHub Pages for the `docs` folder to play it online. Drag or click to move, unlimited premoves (right-click or Esc clears them), 10 strength levels, 15 preset time controls plus a custom one, board color themes, a hints mode with best-move arrow and evaluation bar (press H), takebacks, move list and PGN copy. After a game, the Review tab labels every move (brilliant, great, best, excellent, good, book, inaccuracy, mistake, miss, blunder), shows each side's accuracy and an evaluation graph, and says what the better move was. The board resizes itself to fit any screen.

Press **For Ombrix** at any point in a game to make Ombrix's next move yourself (try a bad one and see how it recovers); after that move Ombrix carries on by itself. Every move Ombrix plays, every hint and every move you play for it has a **Why?** link: it opens a panel that says what the move does (captures, threats it makes or stops, checks, development, castling, pieces it leaves open), the line Ombrix expects next, the other moves it weighed with their scores, and how deep it looked. Arrows on the board show the move, Ombrix's best move and the rivals.

To play from your own position, open New game and press **Set up the board**. Pick a piece and tap squares to place it, drag pieces to move them or off the board to remove them, choose who moves first, which color you play and the castling rights, then press **Play from here**. The page refuses positions that can't happen (a missing or extra king, a pawn on the first or last row, the side not to move in check) and says why.

Rebuild the page after changing the engine:

```
rustup target add wasm32-unknown-unknown
cargo build --release --target wasm32-unknown-unknown --lib
python3 web/build.py target/wasm32-unknown-unknown/release/ombrix.wasm docs/index.html
```

## Watch Ombrix vs Stockfish

The board page has a Watch mode. Open the New game tab, find "Watch Ombrix vs Stockfish", pick a game and press Watch this game, then Play. Every move gets a label, and "My game" takes you back to your own game. The games come from real test matches and are saved as PGN in `docs/games/`, so you can also load them into any chess program.

To regenerate the list after a new match:

```
python3 web/pgn2json.py web/match_games.json "Stockfish 17.1 at full strength=docs/games/stockfish-full.pgn"
python3 web/build.py target/wasm32-unknown-unknown/release/ombrix.wasm docs/index.html
```

## Results against Stockfish

Test matches at 10 seconds plus 0.1 seconds a move, one thread and 32 MB hash for each engine, Stockfish 17.1:

| Opponent | Ombrix wins | Losses | Draws |
|---|---|---|---|
| Stockfish set to 2600 Elo | 60 | 0 | 0 |
| Stockfish set to 2900 Elo | 52 | 2 | 6 |
| Stockfish set to 3190 Elo | 49 | 9 | 34 |
| Stockfish 17.1 at full strength | 2 | 124 | 58 |

The 3190 and full strength rows use 92 real opening lines, each played once with each color. Stockfish's Elo setting is tuned for slower games, so at this fast time control the limited Stockfish plays below its label. Full strength Stockfish is still clearly stronger than Ombrix, by about 280 Elo at this time control (latest run, December 20, with the current net).

## Run it on Windows

`bin/ombrix-windows-x64.exe` is a ready Windows build (needs a 64-bit CPU with AVX2, roughly 2015 or newer). To watch a live match against Stockfish on your PC:

1. Download `ombrix-windows-x64.exe` from this repo.
2. Download Stockfish for Windows from stockfishchess.org.
3. Install Cute Chess (free, from the cutechess GitHub releases page).
4. In Cute Chess open Tools, then Settings, then Engines, press +, and pick the Ombrix exe. Do the same for Stockfish.
5. Open Game, then New. Set both players to CPU, pick Ombrix for one side and Stockfish for the other, choose a time control and press OK.

Arena works the same way: Engines, then Install New Engine.

To build the Windows file yourself from Linux:

```
rustup target add x86_64-pc-windows-gnu
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --target x86_64-pc-windows-gnu --bin ombrix
```

## What's inside

- Bitboards with magic bitboard sliding attacks; move generation checked with perft on the standard test positions
- Principal variation search with iterative deepening and aspiration windows
- Transposition table shared between threads (Lazy SMP)
- Null move pruning, late move reductions, reverse futility pruning, razoring, ProbCut, late move pruning, SEE pruning, singular extensions, internal iterative reductions
- Move ordering with killer moves, counter moves, history, capture history and continuation history
- Correction history on the static evaluation, keyed by the pawns, by the other pieces of each side, and by the last two moves played (the last two tables added about +14 and +13 Elo in self-play)
- NNUE evaluation (768 inputs times 4 king position buckets, to 512 hidden per side, 8 output buckets, SCReLU), trained with the built-in trainer on 247.8 million positions from the Lichess evaluation database (CC0), scored by Stockfish at depth 16 or more. The king buckets added about 18 Elo in a 600 game self-play test (154 wins, 122 losses, 324 draws)
- The shipped net was then fine-tuned on 16.9 million positions from Ombrix's own games (scored with the game results) mixed with 17 million Lichess positions; this added about +46 Elo in an 802 game self-play test (274 wins, 168 losses, 360 draws)
- Search settings (pruning margins, reductions, history bonuses and so on) tuned with 13688 short self-play games; the tuned values added about +16 Elo in a 960 game test (95% range +4 to +28)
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
