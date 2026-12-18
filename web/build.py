#!/usr/bin/env python3
"""Put the engine's WebAssembly file inside the board page, so the page is
one file that works anywhere, even opened straight from disk.

usage: python3 web/build.py target/wasm32-unknown-unknown/release/ombrix.wasm docs/index.html
"""
import base64, sys, pathlib
here = pathlib.Path(__file__).parent
wasm, out = sys.argv[1], sys.argv[2]
page = (here / "board.html").read_text()
data = base64.b64encode(pathlib.Path(wasm).read_bytes()).decode()
pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(out).write_text(page.replace("__WASM_BASE64__", data))
print(f"wrote {out} ({len(data) // 1024} KB of engine)")
