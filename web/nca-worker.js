// The decoder in a Web Worker: textures are grown off the main thread, so a page that is drawing does not stall
// while a material grows (about 0.1 to 0.25 s for 1,024 px on a laptop GPU). One file for both sides:
//
//   import { createNCAWorker } from "./nca-worker.js";
//   const nca = createNCAWorker();                                    // starts this same file as a module worker
//   const mat = await nca.load(await (await fetch("materials/gravel_fast.nca")).arrayBuffer());
//   const t = await nca.textures(mat, { quality: 4, seed: 1 });       // { size, colour, maps, seconds }
//   const p = await nca.pieceTextures(mat, 3, -2, { quality: 4 });    // one piece of an endless surface
//   nca.close();
//
// `colour` and `maps` are Uint8Arrays (RGBA, rows from the top of the picture; maps: normal in rgb, roughness in
// alpha; null for a material without maps), moved to the page without copying. web/nca-three.js takes this object
// wherever it takes the decoder itself. Needs module workers and OffscreenCanvas with WebGL2 (current Chrome,
// Edge, Firefox and Safari 17 or later); where the worker cannot start, the first call rejects and a page can
// fall back to createNCA() on the main thread.

const inWorker = typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope;

if (inWorker) {
  let nca = null;
  const mats = new Map();
  const ready = import("./nca.js").then(({ createNCA }) => { nca = createNCA(new OffscreenCanvas(1, 1), { budget: Infinity }); });
  self.onmessage = async e => {
    const { id, op, mat, bytes, px, py, options } = e.data;
    try {
      await ready;
      if (op === "load") {
        const m = nca.load(bytes);
        mats.set(mat, m);
        return self.postMessage({ id, bytes: m.bytes });
      }
      if (op === "drop") { mats.delete(mat); return self.postMessage({ id }); }
      const m = mats.get(mat);
      if (!m) throw new Error("no such material");
      const set = { ...options, budget: Infinity, onProgress: undefined, cancelled: undefined };   // no pauses: nothing here needs the frames
      const t = op === "piece" ? await nca.piece(m, px, py, { quality: 4, maps: true, cells: 64, ...set })
                               : await nca.grow(m, { quality: 4, area: 64, seed: 1, ...set });
      const size = op === "piece" ? (set.cells || 64) << (set.quality ?? 4) : t.size;
      const colour = nca.pixels(t.img, size), maps = t.maps ? nca.pixels(t.maps, size) : null;
      nca.free(t.img); nca.free(t.maps);
      self.postMessage({ id, size, colour, maps, seconds: t.seconds }, maps ? [colour.buffer, maps.buffer] : [colour.buffer]);
    } catch (err) {
      self.postMessage({ id, error: String(err && err.message || err) });
    }
  };
}

// The page's side. url: where this file is served from, if not next to the importing module.
export function createNCAWorker(url = new URL("./nca-worker.js", import.meta.url)) {
  const worker = new Worker(url, { type: "module" });
  const waiting = new Map();
  let next = 1, dead = null;
  worker.onmessage = e => {
    const w = waiting.get(e.data.id);
    waiting.delete(e.data.id);
    if (w) e.data.error ? w.reject(new Error(e.data.error)) : w.resolve(e.data);
  };
  worker.onerror = e => {                                    // the worker could not start, or died: nothing more will answer
    dead = new Error("NCA worker failed: " + (e.message || "could not start"));
    for (const w of waiting.values()) w.reject(dead);
    waiting.clear();
  };
  const ask = (msg, transfer = []) => new Promise((resolve, reject) => {
    if (dead) return reject(dead);
    const id = next++;
    waiting.set(id, { resolve, reject });
    worker.postMessage({ id, ...msg }, transfer);
  });
  return {
    // a material from a file's bytes (ArrayBuffer or Uint8Array; copied, so the caller keeps its own)
    async load(data) {
      const bytes = data instanceof Uint8Array ? data.slice() : new Uint8Array(data.slice(0));
      const mat = next++;
      const r = await ask({ op: "load", mat, bytes }, [bytes.buffer]);
      return { id: mat, bytes: r.bytes };
    },
    // one texture set; options as nca.grow takes (quality, area, seed, often, maps)
    textures: (material, options = {}) => ask({ op: "grow", mat: material.id, options }),
    // piece (px, py) of an endless surface; options as nca.piece takes (quality, seed, often, maps, cells)
    pieceTextures: (material, px, py, options = {}) => ask({ op: "piece", mat: material.id, px, py, options }),
    drop: material => ask({ op: "drop", mat: material.id }),
    close() { worker.terminate(); dead = new Error("NCA worker closed"); },
  };
}
