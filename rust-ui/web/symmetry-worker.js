import { init, run } from "./common.js";

// Separate from the powder worker. A large cell cannot delay the live
// pattern, and the editor survives if the search fails badly.
const ready = init();
let original, cache = {};
self.onmessage = async ({data}) => {
  const {id, model, reference, tolerance} = data;
  try {
    await ready;
    if (reference) { original = reference; cache = {}; }
    if (!cache[tolerance]) {
      try { const {number,symbol} = run("symmetry",{model:original,tolerance}); cache[tolerance] = {number,symbol}; }
      catch (e) { if (e instanceof WebAssembly.RuntimeError) throw e; }
    }
    self.postMessage({id, original:cache[tolerance], found:run("symmetry",{model,tolerance})});
  } catch (e) {
    self.postMessage({id, error:e.message, crashed:e instanceof WebAssembly.RuntimeError});
  }
};
