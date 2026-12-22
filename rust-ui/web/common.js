export const $ = id => document.getElementById(id);
export const embedded = typeof window !== "undefined" && window.parent !== window && new URLSearchParams(location.search).has("streamlitUrl");
export function message(text = "") { $("message").textContent = text; }

const encoder = new TextEncoder(), decoder = new TextDecoder();
let wasm;
export async function init() {
  const response = await fetch("./xrd_ui.wasm");
  if (!response.ok) throw Error("Build the Rust workspace first (missing xrd_ui.wasm).");
  wasm = (await WebAssembly.instantiate(await response.arrayBuffer())).instance.exports;
}
export function run(op, args = {}) {
  const bytes = encoder.encode(JSON.stringify({op, ...args}));
  const start = wasm.input(bytes.length);
  new Uint8Array(wasm.memory.buffer, start, bytes.length).set(bytes);
  const out = wasm.run();
  const result = JSON.parse(decoder.decode(new Uint8Array(wasm.memory.buffer, out, wasm.length())));
  if (result.Err) throw Error(result.Err);
  return result.Ok;
}
export function save(filename, content) {
  const link = document.createElement("a");
  link.download = filename;
  link.href = URL.createObjectURL(new Blob([content]));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
}
export function context(canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight, ratio = devicePixelRatio;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return ctx;
}
export function swatch(parent, color, name) {
  const dot = document.createElement("i");
  dot.style.backgroundColor = color;
  parent.append(dot, name);
}
export function frame(draw) {
  let pending = false;
  return () => {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; draw(); });
  };
}
