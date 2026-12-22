import { init, run } from "./common.js";

// The renderer has its own WebAssembly instance. Powder enumeration never
// holds the UI thread, even when the working cell changes on every frame.
const ready = init();
self.onmessage = async ({data}) => {
  const {epoch, original, model, options} = data;
  try {
    await ready;
    self.postMessage({epoch, ...run("compare", {original, model, ...options})});
  } catch (e) {
    self.postMessage({epoch, error:e.message});
  }
};
