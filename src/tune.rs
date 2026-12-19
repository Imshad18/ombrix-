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
    RFP_MARGIN = 0, "RfpMargin", 80, 30, 160;
    RFP_DEPTH = 1, "RfpDepth", 8, 4, 12;
    RAZOR = 2, "Razor", 220, 80, 450;
    NMP_BASE = 3, "NmpBase", 4, 2, 6;
    NMP_DIV = 4, "NmpDiv", 200, 80, 400;
    PROBCUT = 5, "ProbCut", 200, 80, 350;
    FUT_BASE = 6, "FutBase", 120, 30, 260;
    FUT_MULT = 7, "FutMult", 110, 40, 220;
    HIST_PRUNE = 8, "HistPrune", 3000, 800, 7000;
    SEE_QUIET = 9, "SeeQuiet", 40, 10, 90;
    SEE_NOISY = 10, "SeeNoisy", 100, 40, 220;
    LMR_BASE = 11, "LmrBase", 75, 30, 130;
    LMR_DIV = 12, "LmrDiv", 225, 140, 360;
    LMR_HQ = 13, "LmrHistQuiet", 8000, 3000, 18000;
    LMR_HN = 14, "LmrHistNoisy", 6000, 2500, 14000;
    SE_DOUBLE = 15, "SeDouble", 16, 4, 40;
    ASP = 16, "Aspiration", 15, 6, 35;
    HBONUS = 17, "HistBonus", 170, 80, 320;
    HMALUS = 18, "HistMalus", 200, 80, 320;
    LMP_BASE = 19, "LmpBase", 3, 1, 7;
    DEEPER = 20, "Deeper", 50, 15, 110;
    CHECK_EXT_DEPTH = 21, "CheckExtDepth", 6, 2, 12;
}

#[inline(always)]
pub fn p(i: usize) -> i32 { VALUES[i].load(Relaxed) }

pub fn set(name: &str, v: i32) -> bool {
    for (i, q) in PARAMS.iter().enumerate() {
        if q.name.eq_ignore_ascii_case(name) { VALUES[i].store(v.clamp(q.min, q.max), Relaxed); return true; }
    }
    false
}
