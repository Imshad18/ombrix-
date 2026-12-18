// Millisecond clock that also works in the browser (WebAssembly).
#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" { fn js_now() -> f64; }

#[cfg(target_arch = "wasm32")]
pub fn now_ms() -> u64 { unsafe { js_now() as u64 } }

#[cfg(not(target_arch = "wasm32"))]
pub fn now_ms() -> u64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_millis() as u64
}
