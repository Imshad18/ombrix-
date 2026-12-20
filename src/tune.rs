//! Search parameters, adjustable through UCI options so they can be tuned.
use std::sync::atomic::{AtomicI32, Ordering::Relaxed};

pub struct Param { pub name: &'static str, pub min: i32, pub max: i32 }

macro_rules! params {
    ($($idx:ident = $i:expr, $name:expr, $def:expr, $min:expr, $max:expr;)*) => {
        $(pub const $idx: usize = $i;)*
        pub static PARAMS: &[Param] = &[$(Param { name: $name, min: $min, max: $max }),*];
        pub static VALUES: [AtomicI32; 22] = [$(AtomicI32::new($def)),*];
    };
}

params! {
    RFP_MARGIN = 0, "RfpMargin", 75, 30, 160;
    RFP_DEPTH = 1, "RfpDepth", 10, 4, 12;
    RAZOR = 2, "Razor", 194, 80, 450;
    NMP_BASE = 3, "NmpBase", 4, 2, 6;
    NMP_DIV = 4, "NmpDiv", 172, 80, 400;
    PROBCUT = 5, "ProbCut", 228, 80, 350;
    FUT_BASE = 6, "FutBase", 114, 30, 260;
    FUT_MULT = 7, "FutMult", 117, 40, 220;
    HIST_PRUNE = 8, "HistPrune", 3470, 800, 7000;
    SEE_QUIET = 9, "SeeQuiet", 47, 10, 90;
    SEE_NOISY = 10, "SeeNoisy", 102, 40, 220;
    LMR_BASE = 11, "LmrBase", 66, 30, 130;
    LMR_DIV = 12, "LmrDiv", 200, 140, 360;
    LMR_HQ = 13, "LmrHistQuiet", 7379, 3000, 18000;
    LMR_HN = 14, "LmrHistNoisy", 4883, 2500, 14000;
    SE_DOUBLE = 15, "SeDouble", 12, 4, 40;
    ASP = 16, "Aspiration", 11, 6, 35;
    HBONUS = 17, "HistBonus", 159, 80, 320;
    HMALUS = 18, "HistMalus", 235, 80, 320;
    LMP_BASE = 19, "LmpBase", 5, 1, 7;
    DEEPER = 20, "Deeper", 45, 15, 110;
    CHECK_EXT_DEPTH = 21, "CheckExtDepth", 5, 2, 12;
}

#[inline(always)]
pub fn p(i: usize) -> i32 { VALUES[i].load(Relaxed) }

pub fn set(name: &str, v: i32) -> bool {
    for (i, q) in PARAMS.iter().enumerate() {
        if q.name.eq_ignore_ascii_case(name) { VALUES[i].store(v.clamp(q.min, q.max), Relaxed); return true; }
    }
    false
}
