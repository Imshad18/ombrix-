// Board state, make move, FEN, attacks, zobrist hashing.
use crate::bitboard::*;
use crate::types::*;
use std::sync::OnceLock;

pub struct Zobrist { pub piece: [[u64; 64]; 12], pub castle: [u64; 16], pub ep: [u64; 8], pub side: u64 }
static ZOB: OnceLock<Zobrist> = OnceLock::new();
#[inline(always)]
pub fn zob() -> &'static Zobrist {
    ZOB.get_or_init(|| {
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        let mut r = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s.wrapping_mul(0x2545F4914F6CDD1D) };
        let mut z = Zobrist { piece: [[0; 64]; 12], castle: [0; 16], ep: [0; 8], side: 0 };
        for p in 0..12 { for sq in 0..64 { z.piece[p][sq] = r(); } }
        for i in 0..16 { z.castle[i] = r(); }
        for i in 0..8 { z.ep[i] = r(); }
        z.side = r();
        z
    })
}

pub const WK: u8 = 1; pub const WQ: u8 = 2; pub const BK: u8 = 4; pub const BQ: u8 = 8;

// Castling rights mask per square: rights kept when a piece moves from/to that square.
const fn castle_mask() -> [u8; 64] {
    let mut m = [15u8; 64];
    m[0] = 15 & !WQ; m[7] = 15 & !WK; m[4] = 15 & !(WK | WQ);
    m[56] = 15 & !BQ; m[63] = 15 & !BK; m[60] = 15 & !(BK | BQ);
    m
}
const CASTLE_MASK: [u8; 64] = castle_mask();

#[derive(Clone, Copy)]
pub struct Position {
    pub pieces: [u64; 6],
    pub colors: [u64; 2],
    pub board: [u8; 64],
    pub stm: usize,
    pub castling: u8,
    pub ep: u8, // 64 = none
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
    pub pawn_hash: u64,
    pub np_hash: [u64; 2],
    pub checkers: u64,
}

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

impl Position {
    pub fn empty() -> Self {
        Position { pieces: [0; 6], colors: [0; 2], board: [NO_PIECE; 64], stm: WHITE, castling: 0, ep: 64,
                   halfmove: 0, fullmove: 1, hash: 0, pawn_hash: 0, np_hash: [0; 2], checkers: 0 }
    }
    pub fn startpos() -> Self { Self::from_fen(START_FEN).unwrap() }

    #[inline(always)] pub fn occ(&self) -> u64 { self.colors[0] | self.colors[1] }
    #[inline(always)] pub fn bb(&self, c: usize, pt: usize) -> u64 { self.colors[c] & self.pieces[pt] }
    #[inline(always)] pub fn king_sq(&self, c: usize) -> usize { lsb(self.bb(c, KING)) }
    #[inline(always)] pub fn in_check(&self) -> bool { self.checkers != 0 }

    #[inline(always)]
    fn put(&mut self, p: u8, sq: usize) {
        let b = bit(sq);
        self.pieces[piece_type(p)] |= b; self.colors[piece_color(p)] |= b; self.board[sq] = p;
        self.hash ^= zob().piece[p as usize][sq];
        if piece_type(p) == PAWN || piece_type(p) == KING { self.pawn_hash ^= zob().piece[p as usize][sq]; }
        if piece_type(p) != PAWN { self.np_hash[piece_color(p)] ^= zob().piece[p as usize][sq]; }
    }
    #[inline(always)]
    fn remove(&mut self, sq: usize) {
        let p = self.board[sq]; let b = bit(sq);
        self.pieces[piece_type(p)] ^= b; self.colors[piece_color(p)] ^= b; self.board[sq] = NO_PIECE;
        self.hash ^= zob().piece[p as usize][sq];
        if piece_type(p) == PAWN || piece_type(p) == KING { self.pawn_hash ^= zob().piece[p as usize][sq]; }
        if piece_type(p) != PAWN { self.np_hash[piece_color(p)] ^= zob().piece[p as usize][sq]; }
    }

    pub fn from_fen(fen: &str) -> Option<Self> {
        let mut p = Position::empty();
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 2 { return None; }
        let (mut r, mut f) = (7i32, 0i32);
        for ch in parts[0].chars() {
            match ch {
                '/' => { r -= 1; f = 0; }
                '1'..='8' => f += ch as i32 - '0' as i32,
                _ => {
                    let c = if ch.is_uppercase() { WHITE } else { BLACK };
                    let pt = match ch.to_ascii_lowercase() { 'p' => PAWN, 'n' => KNIGHT, 'b' => BISHOP, 'r' => ROOK, 'q' => QUEEN, 'k' => KING, _ => return None };
                    if !(0..8).contains(&r) || !(0..8).contains(&f) { return None; }
                    p.put(make_piece(c, pt), (r * 8 + f) as usize);
                    f += 1;
                }
            }
        }
        p.stm = if parts[1] == "b" { BLACK } else { WHITE };
        if parts.len() > 2 {
            for ch in parts[2].chars() {
                match ch { 'K' => p.castling |= WK, 'Q' => p.castling |= WQ, 'k' => p.castling |= BK, 'q' => p.castling |= BQ, _ => {} }
            }
        }
        // Drop rights that don't match the board.
        if p.board[4] != make_piece(WHITE, KING) { p.castling &= !(WK | WQ); }
        if p.board[7] != make_piece(WHITE, ROOK) { p.castling &= !WK; }
        if p.board[0] != make_piece(WHITE, ROOK) { p.castling &= !WQ; }
        if p.board[60] != make_piece(BLACK, KING) { p.castling &= !(BK | BQ); }
        if p.board[63] != make_piece(BLACK, ROOK) { p.castling &= !BK; }
        if p.board[56] != make_piece(BLACK, ROOK) { p.castling &= !BQ; }
        if parts.len() > 3 && parts[3] != "-" {
            let b = parts[3].as_bytes();
            if b.len() >= 2 {
                let sq = ((b[1] - b'1') * 8 + (b[0] - b'a')) as usize;
                // Only keep ep square if a capture is actually possible (keeps hashes consistent).
                let them = p.stm ^ 1;
                let _ = them;
                if pawn_attacks(p.stm ^ 1, sq) & p.bb(p.stm, PAWN) != 0 { p.ep = sq as u8; }
            }
        }
        if parts.len() > 4 { p.halfmove = parts[4].parse().unwrap_or(0); }
        if parts.len() > 5 { p.fullmove = parts[5].parse().unwrap_or(1); }
        if popcnt(p.bb(WHITE, KING)) != 1 || popcnt(p.bb(BLACK, KING)) != 1 { return None; }
        p.hash ^= zob().castle[p.castling as usize];
        if p.ep != 64 { p.hash ^= zob().ep[(p.ep % 8) as usize]; }
        if p.stm == BLACK { p.hash ^= zob().side; }
        p.checkers = p.attackers_to(p.king_sq(p.stm), p.occ()) & p.colors[p.stm ^ 1];
        Some(p)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::new();
        for r in (0..8).rev() {
            let mut empty = 0;
            for f in 0..8 {
                let p = self.board[r * 8 + f];
                if p == NO_PIECE { empty += 1; continue; }
                if empty > 0 { s.push_str(&empty.to_string()); empty = 0; }
                let ch = ['p', 'n', 'b', 'r', 'q', 'k'][piece_type(p)];
                s.push(if piece_color(p) == WHITE { ch.to_ascii_uppercase() } else { ch });
            }
            if empty > 0 { s.push_str(&empty.to_string()); }
            if r > 0 { s.push('/'); }
        }
        s.push_str(if self.stm == WHITE { " w " } else { " b " });
        let mut c = String::new();
        if self.castling & WK != 0 { c.push('K'); } if self.castling & WQ != 0 { c.push('Q'); }
        if self.castling & BK != 0 { c.push('k'); } if self.castling & BQ != 0 { c.push('q'); }
        if c.is_empty() { c.push('-'); }
        s.push_str(&c);
        s.push(' ');
        if self.ep == 64 { s.push('-'); } else { s.push_str(&sq_name(self.ep as usize)); }
        s.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        s
    }

    #[inline(always)]
    pub fn attackers_to(&self, sq: usize, occ: u64) -> u64 {
        (pawn_attacks(WHITE, sq) & self.bb(BLACK, PAWN))
            | (pawn_attacks(BLACK, sq) & self.bb(WHITE, PAWN))
            | (knight_attacks(sq) & self.pieces[KNIGHT])
            | (king_attacks(sq) & self.pieces[KING])
            | (bishop_attacks(sq, occ) & (self.pieces[BISHOP] | self.pieces[QUEEN]))
            | (rook_attacks(sq, occ) & (self.pieces[ROOK] | self.pieces[QUEEN]))
    }

    #[inline(always)]
    pub fn is_attacked(&self, sq: usize, by: usize, occ: u64) -> bool {
        let them = self.colors[by];
        (pawn_attacks(by ^ 1, sq) & self.pieces[PAWN] & them) != 0
            || (knight_attacks(sq) & self.pieces[KNIGHT] & them) != 0
            || (king_attacks(sq) & self.pieces[KING] & them) != 0
            || (bishop_attacks(sq, occ) & (self.pieces[BISHOP] | self.pieces[QUEEN]) & them) != 0
            || (rook_attacks(sq, occ) & (self.pieces[ROOK] | self.pieces[QUEEN]) & them) != 0
    }

    /// Pieces of color `c` pinned to their own king.
    pub fn pinned(&self, c: usize) -> u64 {
        let k = self.king_sq(c);
        let them = c ^ 1;
        let snipers = (rook_attacks(k, 0) & (self.bb(them, ROOK) | self.bb(them, QUEEN)))
            | (bishop_attacks(k, 0) & (self.bb(them, BISHOP) | self.bb(them, QUEEN)));
        let occ = self.occ();
        let mut pinned = 0;
        for s in BitIter(snipers) {
            let b = between(k, s) & occ;
            if b != 0 && b & (b - 1) == 0 { pinned |= b & self.colors[c]; }
        }
        pinned
    }

    /// Full legality test for a pseudo-legal move.
    #[inline]
    pub fn is_legal(&self, m: Move, pinned: u64) -> bool {
        let us = self.stm; let from = m.from(); let to = m.to();
        let k = self.king_sq(us);
        if m.is_ep() {
            let mut p = *self;
            p.make_move(m);
            return !p.is_attacked(k, us ^ 1, p.occ());
        }
        if from == k {
            if m.is_castle() { return true; } // checked during generation
            return !self.is_attacked(to, us ^ 1, self.occ() ^ bit(from));
        }
        if self.checkers != 0 {
            // Non-king move while in check: must capture or block a single checker.
            if self.checkers & (self.checkers - 1) != 0 { return false; }
            let c = lsb(self.checkers);
            if (between(k, c) | self.checkers) & bit(to) == 0 { return false; }
        }
        pinned & bit(from) == 0 || line(k, from) & bit(to) != 0
    }

    /// Make a move (assumed legal). Returns captured piece.
    #[inline]
    pub fn make_move(&mut self, m: Move) -> u8 {
        let z = zob();
        let us = self.stm; let them = us ^ 1;
        let from = m.from(); let to = m.to();
        let p = self.board[from];
        let mut captured = NO_PIECE;
        self.hash ^= z.castle[self.castling as usize];
        if self.ep != 64 { self.hash ^= z.ep[(self.ep % 8) as usize]; self.ep = 64; }
        self.halfmove += 1;
        if piece_type(p) == PAWN { self.halfmove = 0; }
        if m.is_ep() {
            let cap = if us == WHITE { to - 8 } else { to + 8 };
            captured = self.board[cap];
            self.remove(cap);
        } else if m.is_capture() {
            captured = self.board[to];
            self.remove(to);
            self.halfmove = 0;
        }
        self.remove(from);
        if m.is_promo() { self.put(make_piece(us, m.promo_type()), to); } else { self.put(p, to); }
        if m.is_castle() {
            let (rf, rt) = if m.flags() == KING_CASTLE { (from + 3, from + 1) } else { (from - 4, from - 1) };
            let r = self.board[rf];
            self.remove(rf); self.put(r, rt);
        }
        if m.flags() == DOUBLE_PUSH {
            let ep = (from + to) / 2;
            if pawn_attacks(us, ep) & self.bb(them, PAWN) != 0 {
                self.ep = ep as u8; self.hash ^= z.ep[ep % 8];
            }
        }
        self.castling &= CASTLE_MASK[from] & CASTLE_MASK[to];
        self.hash ^= z.castle[self.castling as usize];
        self.stm = them;
        self.hash ^= z.side;
        if us == BLACK { self.fullmove += 1; }
        self.checkers = self.attackers_to(self.king_sq(them), self.occ()) & self.colors[us];
        captured
    }

    pub fn make_null(&mut self) {
        let z = zob();
        if self.ep != 64 { self.hash ^= z.ep[(self.ep % 8) as usize]; self.ep = 64; }
        self.stm ^= 1; self.hash ^= z.side; self.halfmove += 1;
        self.checkers = 0;
    }

    /// Hash after a move, approximate (ignores ep/castling) for TT prefetch.
    pub fn non_pawn_material(&self, c: usize) -> bool {
        self.colors[c] & !(self.pieces[PAWN] | self.pieces[KING]) != 0
    }

    pub fn parse_move(&self, s: &str) -> Option<Move> {
        let ml = crate::movegen::legal_moves(self);
        ml.as_slice().iter().copied().find(|m| m.to_uci(false) == s)
    }

    /// Insufficient material (simple cases).
    pub fn insufficient_material(&self) -> bool {
        if self.pieces[PAWN] | self.pieces[ROOK] | self.pieces[QUEEN] != 0 { return false; }
        let minors = popcnt(self.pieces[KNIGHT] | self.pieces[BISHOP]);
        minors <= 1
    }

    /// Static exchange evaluation: is the exchange on m's target >= threshold?
    pub fn see_ge(&self, m: Move, threshold: i32) -> bool {
        use crate::eval::SEE_VAL;
        if m.is_castle() { return 0 >= threshold; }
        let from = m.from(); let to = m.to();
        let mut next = if m.is_promo() { m.promo_type() } else { piece_type(self.board[from]) };
        let mut balance = if m.is_ep() { SEE_VAL[PAWN] } else if self.board[to] != NO_PIECE { SEE_VAL[piece_type(self.board[to])] } else { 0 };
        if m.is_promo() { balance += SEE_VAL[m.promo_type()] - SEE_VAL[PAWN]; }
        balance -= threshold;
        if balance < 0 { return false; }
        balance -= SEE_VAL[next];
        if balance >= 0 { return true; }
        let mut occ = (self.occ() ^ bit(from)) | bit(to);
        if m.is_ep() { occ ^= bit(if self.stm == WHITE { to - 8 } else { to + 8 }); }
        let bq = self.pieces[BISHOP] | self.pieces[QUEEN];
        let rq = self.pieces[ROOK] | self.pieces[QUEEN];
        let mut attackers = self.attackers_to(to, occ) & occ;
        let mut color = self.stm ^ 1;
        loop {
            let my = attackers & self.colors[color];
            if my == 0 { break; }
            next = PAWN;
            while next < KING && my & self.pieces[next] == 0 { next += 1; }
            occ ^= bit(lsb(my & self.pieces[next]));
            if next == PAWN || next == BISHOP || next == QUEEN { attackers |= bishop_attacks(to, occ) & bq; }
            if next == ROOK || next == QUEEN { attackers |= rook_attacks(to, occ) & rq; }
            attackers &= occ;
            color ^= 1;
            balance = -balance - 1 - SEE_VAL[next];
            if balance >= 0 {
                if next == KING && attackers & self.colors[color] != 0 { color ^= 1; }
                break;
            }
        }
        self.stm != color
    }
}
