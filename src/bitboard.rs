// Bitboard helpers and attack tables. Square 0 = a1, 63 = h8.
use std::sync::OnceLock;

pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_H: u64 = FILE_A << 7;
pub const RANK_1: u64 = 0xFF;
pub const RANK_2: u64 = RANK_1 << 8;
pub const RANK_4: u64 = RANK_1 << 24;
pub const RANK_5: u64 = RANK_1 << 32;
pub const RANK_7: u64 = RANK_1 << 48;
pub const RANK_8: u64 = RANK_1 << 56;

#[inline(always)]
pub fn lsb(b: u64) -> usize { b.trailing_zeros() as usize }
#[inline(always)]
pub fn popcnt(b: u64) -> u32 { b.count_ones() }
#[inline(always)]
pub fn bit(sq: usize) -> u64 { 1u64 << sq }

pub struct BitIter(pub u64);
impl Iterator for BitIter {
    type Item = usize;
    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 { None } else { let s = self.0.trailing_zeros() as usize; self.0 &= self.0 - 1; Some(s) }
    }
}

#[derive(Clone, Copy, Default)]
struct Magic { mask: u64, magic: u64, shift: u32, offset: usize }

pub struct Tables {
    pub knight: [u64; 64],
    pub king: [u64; 64],
    pub pawn: [[u64; 64]; 2],
    bmag: [Magic; 64],
    rmag: [Magic; 64],
    slide: Vec<u64>,
    pub between: Vec<[u64; 64]>,
    pub line: Vec<[u64; 64]>,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

#[inline(always)]
pub fn t() -> &'static Tables { TABLES.get_or_init(build) }

pub fn init() { let _ = t(); }

fn slider_attacks(sq: usize, occ: u64, dirs: &[(i32, i32)]) -> u64 {
    let mut a = 0u64;
    let (r0, f0) = ((sq / 8) as i32, (sq % 8) as i32);
    for &(dr, df) in dirs {
        let (mut r, mut f) = (r0 + dr, f0 + df);
        while (0..8).contains(&r) && (0..8).contains(&f) {
            let s = (r * 8 + f) as usize;
            a |= bit(s);
            if occ & bit(s) != 0 { break; }
            r += dr; f += df;
        }
    }
    a
}
const BDIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const RDIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

fn edge_mask(sq: usize) -> u64 {
    let r = sq / 8; let f = sq % 8;
    let mut e = 0;
    if r != 0 { e |= RANK_1 } if r != 7 { e |= RANK_8 }
    if f != 0 { e |= FILE_A } if f != 7 { e |= FILE_H }
    e
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 >> 12; self.0 ^= self.0 << 25; self.0 ^= self.0 >> 27; self.0.wrapping_mul(2685821657736338717) }
    fn sparse(&mut self) -> u64 { self.next() & self.next() & self.next() }
}

fn find_magics(dirs: &[(i32, i32)], slide: &mut Vec<u64>, rng: &mut Rng) -> [Magic; 64] {
    let mut out = [Magic::default(); 64];
    for sq in 0..64 {
        let mask = slider_attacks(sq, 0, dirs) & !edge_mask(sq);
        let bits = popcnt(mask);
        let n = 1usize << bits;
        let mut occs = Vec::with_capacity(n);
        let mut atts = Vec::with_capacity(n);
        let mut sub = 0u64;
        loop {
            occs.push(sub); atts.push(slider_attacks(sq, sub, dirs));
            sub = sub.wrapping_sub(mask) & mask;
            if sub == 0 { break; }
        }
        let shift = 64 - bits;
        let offset = slide.len();
        slide.resize(offset + n, 0);
        let mut used = vec![0u32; n];
        let mut epoch = 0u32;
        'search: loop {
            let magic = rng.sparse();
            if popcnt(mask.wrapping_mul(magic) & 0xFF00_0000_0000_0000) < 6 { continue; }
            epoch += 1;
            for i in 0..n {
                let idx = (occs[i].wrapping_mul(magic) >> shift) as usize;
                if used[idx] != epoch { used[idx] = epoch; slide[offset + idx] = atts[i]; }
                else if slide[offset + idx] != atts[i] { continue 'search; }
            }
            out[sq] = Magic { mask, magic, shift, offset };
            break;
        }
    }
    out
}

fn build() -> Tables {
    let mut knight = [0u64; 64];
    let mut king = [0u64; 64];
    let mut pawn = [[0u64; 64]; 2];
    for sq in 0..64 {
        let (r, f) = ((sq / 8) as i32, (sq % 8) as i32);
        for (dr, df) in [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)] {
            let (rr, ff) = (r + dr, f + df);
            if (0..8).contains(&rr) && (0..8).contains(&ff) { knight[sq] |= bit((rr * 8 + ff) as usize); }
        }
        for dr in -1..=1 { for df in -1..=1 {
            if dr == 0 && df == 0 { continue; }
            let (rr, ff) = (r + dr, f + df);
            if (0..8).contains(&rr) && (0..8).contains(&ff) { king[sq] |= bit((rr * 8 + ff) as usize); }
        }}
        for df in [-1, 1] {
            let ff = f + df;
            if !(0..8).contains(&ff) { continue; }
            if r < 7 { pawn[0][sq] |= bit(((r + 1) * 8 + ff) as usize); }
            if r > 0 { pawn[1][sq] |= bit(((r - 1) * 8 + ff) as usize); }
        }
    }
    let mut slide = Vec::new();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let bmag = find_magics(&BDIRS, &mut slide, &mut rng);
    let rmag = find_magics(&RDIRS, &mut slide, &mut rng);
    let mut between = vec![[0u64; 64]; 64];
    let mut line = vec![[0u64; 64]; 64];
    for a in 0..64 { for b in 0..64 {
        if a == b { continue; }
        for dirs in [&BDIRS[..], &RDIRS[..]] {
            let aa = slider_attacks(a, 0, dirs);
            if aa & bit(b) != 0 {
                between[a][b] = slider_attacks(a, bit(b), dirs) & slider_attacks(b, bit(a), dirs);
                line[a][b] = (aa & slider_attacks(b, 0, dirs)) | bit(a) | bit(b);
            }
        }
    }}
    Tables { knight, king, pawn, bmag, rmag, slide, between, line }
}

#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    let t = t(); let m = unsafe { t.bmag.get_unchecked(sq) };
    unsafe { *t.slide.get_unchecked(m.offset + (((occ & m.mask).wrapping_mul(m.magic)) >> m.shift) as usize) }
}
#[inline(always)]
pub fn rook_attacks(sq: usize, occ: u64) -> u64 {
    let t = t(); let m = unsafe { t.rmag.get_unchecked(sq) };
    unsafe { *t.slide.get_unchecked(m.offset + (((occ & m.mask).wrapping_mul(m.magic)) >> m.shift) as usize) }
}
#[inline(always)]
pub fn queen_attacks(sq: usize, occ: u64) -> u64 { bishop_attacks(sq, occ) | rook_attacks(sq, occ) }
#[inline(always)]
pub fn knight_attacks(sq: usize) -> u64 { unsafe { *t().knight.get_unchecked(sq) } }
#[inline(always)]
pub fn king_attacks(sq: usize) -> u64 { unsafe { *t().king.get_unchecked(sq) } }
#[inline(always)]
pub fn pawn_attacks(c: usize, sq: usize) -> u64 { unsafe { *t().pawn.get_unchecked(c).get_unchecked(sq) } }
#[inline(always)]
pub fn between(a: usize, b: usize) -> u64 { t().between[a][b] }
#[inline(always)]
pub fn line(a: usize, b: usize) -> u64 { t().line[a][b] }
