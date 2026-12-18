// Core types: colors, pieces, moves.
pub const WHITE: usize = 0;
pub const BLACK: usize = 1;
pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;
pub const NO_PIECE: u8 = 12;

#[inline(always)]
pub fn make_piece(c: usize, pt: usize) -> u8 { (c * 6 + pt) as u8 }
#[inline(always)]
pub fn piece_type(p: u8) -> usize { (p % 6) as usize }
#[inline(always)]
pub fn piece_color(p: u8) -> usize { (p / 6) as usize }

// Move: bits 0-5 from, 6-11 to, 12-15 flags.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug, Hash)]
pub struct Move(pub u16);

pub const QUIET: u16 = 0;
pub const DOUBLE_PUSH: u16 = 1;
pub const KING_CASTLE: u16 = 2;
pub const QUEEN_CASTLE: u16 = 3;
pub const CAPTURE: u16 = 4;
pub const EP_CAPTURE: u16 = 5;
pub const PROMO: u16 = 8; // + 0 knight, 1 bishop, 2 rook, 3 queen; +4 with capture

impl Move {
    pub const NULL: Move = Move(0);
    #[inline(always)]
    pub fn new(from: usize, to: usize, flags: u16) -> Move { Move(from as u16 | ((to as u16) << 6) | (flags << 12)) }
    #[inline(always)] pub fn from(self) -> usize { (self.0 & 63) as usize }
    #[inline(always)] pub fn to(self) -> usize { ((self.0 >> 6) & 63) as usize }
    #[inline(always)] pub fn flags(self) -> u16 { self.0 >> 12 }
    #[inline(always)] pub fn is_capture(self) -> bool { self.flags() & CAPTURE != 0 }
    #[inline(always)] pub fn is_promo(self) -> bool { self.flags() & PROMO != 0 }
    #[inline(always)] pub fn is_castle(self) -> bool { self.flags() == KING_CASTLE || self.flags() == QUEEN_CASTLE }
    #[inline(always)] pub fn is_ep(self) -> bool { self.flags() == EP_CAPTURE }
    #[inline(always)] pub fn is_tactical(self) -> bool { self.flags() & (CAPTURE | PROMO) != 0 }
    #[inline(always)] pub fn promo_type(self) -> usize { (self.flags() & 3) as usize + KNIGHT }
    #[inline(always)] pub fn is_null(self) -> bool { self.0 == 0 }

    pub fn to_uci(self, chess960: bool) -> String {
        if self.is_null() { return "0000".to_string(); }
        let _ = chess960;
        let sq = |s: usize| format!("{}{}", (b'a' + (s % 8) as u8) as char, (b'1' + (s / 8) as u8) as char);
        let mut s = format!("{}{}", sq(self.from()), sq(self.to()));
        if self.is_promo() { s.push(['n', 'b', 'r', 'q'][(self.flags() & 3) as usize]); }
        s
    }
}

pub fn sq_name(s: usize) -> String { format!("{}{}", (b'a' + (s % 8) as u8) as char, (b'1' + (s / 8) as u8) as char) }

pub struct MoveList { pub moves: [Move; 256], pub len: usize }
impl MoveList {
    #[inline(always)]
    pub fn new() -> Self { MoveList { moves: [Move::NULL; 256], len: 0 } }
    #[inline(always)]
    pub fn push(&mut self, m: Move) { unsafe { *self.moves.get_unchecked_mut(self.len) = m; } self.len += 1; }
    pub fn as_slice(&self) -> &[Move] { &self.moves[..self.len] }
}
