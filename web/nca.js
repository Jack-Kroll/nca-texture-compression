// NCA materials: the decoder. A material is a small file of rules (see nca/export.py) and no stored image; this
// grows textures from it on the GPU with WebGL2. No dependencies. The explorer page (demo/template.html) is built
// with this same file inlined (scripts/build_demo.py), and it can be imported as a module on its own:
//
//   import { createNCA } from "./nca.js";
//   const nca = createNCA();                                   // its own hidden canvas; or pass a canvas
//   const mat = nca.load(await (await fetch("gravel_fast.nca")).arrayBuffer());
//   const t = await nca.grow(mat, { quality: 4, area: 64, seed: 1 });   // 1,024 px, as wide as the photo
//   const rgba = nca.pixels(t.img), maps = nca.pixels(t.maps);   // or use t.img.tex / t.maps.tex in nca.gl
//   nca.free(t.img); nca.free(t.maps);
//
// See web/README.md. Needs WebGL2 and rendering to float textures.
// target: a canvas, a WebGL2 context, or nothing (a canvas is made). opts: attributes (for getContext),
// onError(message) (called before an error is thrown), budget (cells grown per frame before a pause, 12e6).
export function createNCA(target, opts = {}) {
  const canvas = target && typeof target.getContext === "function" ? target : target ? target.canvas : document.createElement("canvas");
  const gl = target && typeof target.getContext !== "function" ? target : canvas.getContext("webgl2", opts.attributes);
  function fail(msg) { if (opts.onError) opts.onError(msg); throw new Error(msg); }
  if (!gl) fail("This page needs WebGL2.");
  if (!gl.getExtension("EXT_color_buffer_float") && !gl.getExtension("EXT_color_buffer_half_float")) fail("This GPU cannot render to float textures.");
  const BUDGET = opts.budget || 12e6;

  // ---------- .nca parsing (see nca/export.py): one or more rules back to back ----------
  function parseNCA(data) {                // a file's bytes (Uint8Array or ArrayBuffer), or the same as base64 text
    const raw = typeof data === "string" ? Uint8Array.from(atob(data), c => c.charCodeAt(0)) : new Uint8Array(data instanceof Uint8Array ? data.slice() : data);
    const dv = new DataView(raw.buffer);
    const rules = [];
    let off = 0, decoder = null, mapsDecoder = null;
    const half = o => {                                      // a 16-bit float
      const h = dv.getUint16(o, true), e = (h >> 10) & 31, m = h & 1023, s = h >> 15 ? -1 : 1;
      return s * (e === 0 ? m * 2 ** -24 : e === 31 ? Infinity : (1 + m / 1024) * 2 ** (e - 15));
    };
    const tensor = (n, rows, bits) => {                      // one tensor: its scale(s), then n weights
      const sc = new Float32Array(rows || 1);
      if (rows) { for (let r = 0; r < rows; r++) sc[r] = half(off + 2 * r); off += 2 * rows; }
      else { sc[0] = dv.getFloat32(off, true); off += 4; }
      const per = n / sc.length, out = new Float32Array(n);
      if (bits === 8) { const q = new Int8Array(raw.buffer, off, n); off += n; for (let i = 0; i < n; i++) out[i] = q[i] * sc[Math.floor(i / per)]; return out; }
      const qmax = (1 << (bits - 1)) - 1;                    // below 8 bits: bit-packed, value + qmax, high bit first
      for (let i = 0, bit = 0; i < n; i++) {
        let v = 0;
        for (let k = 0; k < bits; k++, bit++) v = (v << 1) | ((raw[off + (bit >> 3)] >> (7 - (bit & 7))) & 1);
        out[i] = (v - qmax) * sc[Math.floor(i / per)];
      }
      off += Math.ceil(n * bits / 8);
      return out;
    };
    const layer = (n, m, bits) => ({ n, m, w: tensor(m * n, bits < 8 ? m : 0, bits), b: tensor(m, 0, bits) });   // a decoder's layer
    while (off < raw.length) {
      if (raw[off] === 78 && raw[off + 1] === 67 && raw[off + 2] === 77) {   // "NCM1", "NCM2": a one-pass decoder for the maps rule's last level
        const [chn, hidden, layers, level] = raw.slice(off + 4, off + 8), bits = raw[off + 3] === 50 ? raw[off + 8] : 8;
        off += bits === 8 ? 8 : 9;
        const L = [];
        for (let i = 0; i < layers; i++) L.push(layer(i ? hidden : chn + 27 + 6, hidden, bits));
        L.push(layer(hidden, 4, bits));
        mapsDecoder = { chn, hidden, level, L };
        continue;
      }
      if (raw[off] === 78 && raw[off + 1] === 67 && raw[off + 2] === 68) {   // "NCD1", "NCD2": a one-pass decoder for the refine rule's last doubling(s)
        const [chn, hidden, scale, noise, layers, kind, level] = raw.slice(off + 4, off + 11), bits = raw[off + 3] === 50 ? raw[off + 11] : 8;
        off += bits === 8 ? 11 : 12;
        const first = kind ? (chn + noise) * 9 : chn + 6 + noise, L = [];
        for (let i = 0; i < layers; i++) L.push(layer(i ? hidden : first, hidden, bits));
        L.push(layer(hidden, kind ? 3 * scale * scale : 3, bits));
        decoder = { chn, hidden, scale, noise, level, kind, L };
        continue;
      }
      const ver = raw[off + 3] - 48, v2 = ver >= 2;         // "NCA2" adds update rate and start noise, "NCA3" map smoothing, "NCA4" row scales
      const [chn, hidden, gchn, gres, steps, bits, scale] = raw.slice(off + 4, off + 11);
      const rate = v2 ? raw[off + 11] / 100 : 0.5, noise = v2 ? raw[off + 12] / 100 : 0;
      const blur = ver >= 3 ? [raw[off + 13] / 10, raw[off + 14] / 10] : [1, 1];   // variation-map smoothing: down, across
      if (hidden === 0 || bits > 8) throw new Error("this page reads rules with a hidden layer and at most 8 bits per weight");
      const flags = ver >= 4 ? raw[off + 15] : 0;            // "NCA4" flags: 1 = one scale per row of a weight matrix,
      const flags2 = ver >= 5 ? raw[off + 16] : 0;           // "NCA5": a second byte of flags (see cells below)
      const rowScales = (flags & 1) === 1, cascade = (flags & 2) === 2;   //  2 = a maps rule that works up through the quality levels
      const carryUp = (flags & 4) === 4;                     //  4 = a refine rule whose hidden channels continue from one level to the next
      if (ver > 5) throw new Error("this file is newer than this decoder");
      off += [11, 13, 15, 16, 17][ver - 1];
      const beat = [];                                       //  8 = a rule for a regular pattern: the frequencies of its beat follow
      if (flags & 8) { const k = raw[off]; for (let i = 0; i < k; i++) beat.push([dv.getInt8(off + 1 + 2 * i), dv.getInt8(off + 2 + 2 * i)]); off += 1 + 2 * k; }
      const lines = [];                                      // 16 = it also knows where the pattern's lines run: (across, down, offset in 256ths) per family
      if (flags & 16) { const k = raw[off]; for (let i = 0; i < k; i++) lines.push([dv.getInt8(off + 1 + 3 * i), dv.getInt8(off + 2 + 3 * i), raw[off + 3 + 3 * i]]); off += 1 + 3 * k; }
      const spots = [];                                      // 32 = it can draw the photo's rare spots (a knot) where it is told: the radius of each kind, in quarter layout cells,
      let spotShare = 0;                                     //      then in how many 256ths of the photo-sized areas each kind appears
      if (flags & 32) { const k = raw[off]; for (let i = 0; i < k; i++) spots.push(raw[off + 1 + i] / 4); spotShare = raw[off + 1 + k]; off += 2 + k; }
      let joints = null;                                     // 64 = a regular pattern's rule that knows where the short joints across its courses are (a brick wall's
      if (flags & 64) { joints = Array.from(raw.slice(off, off + 6)); off += 6; }   //      head joints): line family, bricks per photo, start, step (256ths of a brick), spread (32nds of a cell), 1 = a number per brick too
      let paths = null;                                      // 128 = a rule that draws long cracks along paths laid out for it: twelve numbers saying what the photo's are like
      if (flags & 128) { paths = Array.from(raw.slice(off, off + 12)); off += 12; }
      let cells = null;                                      // second flags, 1 = a rule for separate things packed side by side (pebbles) that is told where each one's
      if (flags2 & 1) { cells = [raw[off], raw[off + 1] / 100]; off += 2; }   //   outline is: things across one photo, spread of their sizes
      let slabs = null;                                      // second flags, 2 = a rule for slabs in courses that is told where the lines between them are: courses to a photo,
      if (flags2 & 2) { slabs = Array.from(raw.slice(off, off + 6)); off += 6; }
      let blobs = null;                                      // second flags, 4 = a rule for a few large things on a plain ground that is told where they are: things to a photo,
      if (flags2 & 4) { blobs = Array.from(raw.slice(off, off + 6)); off += 6; }   //   radius (quarter layout cells), spread (200ths), length over width (50ths), which way (254ths of a half turn; 255 = any), rim wobble (400ths)   //   spread of their heights (200ths), slabs along, spread of their lengths (200ths), step (254ths; 255 = anywhere), 1 = courses run down
      const nIn = chn * 4 + gchn;
      const read = (n, rows) => tensor(n, rows, bits);
      const b1 = read(hidden, 0), w1 = read(hidden * nIn, rowScales && hidden), w2 = read(chn * hidden, rowScales && chn);  // sorted names
      let palette = null;                                   // a layout rule's macro colours, if it follows a variation map
      if (gres) { palette = raw.slice(off, off + gres * gres * 3); off += gres * gres * 3; }
      rules.push({ chn, hidden, gchn, steps, scale, rate, noise, blur, nIn, b1, w1, w2, palette, cascade, carryUp, beat, lines, spots, spotShare, joints, paths, cells, slabs, blobs, period: gres * scale,
        levels: Math.max(0, gchn - 3 - 2 * beat.length - 2 * lines.length - (spots.length ? 5 : 0) - (joints ? 2 + (joints[5] & 1) : 0) - (paths ? 2 : 0) - (cells ? 3 : 0) - (slabs ? 3 : 0) - (blobs ? 3 : 0)) });   // inputs after the colour: one per quality level, two per wave, two per family of lines, five for rare spots, two or three for head joints
    }
    rules.forEach(r => { if (!r.period) r.period = rules[0].period || 64; });   // a refine rule's waves go by the layout's picture size
    return { rules, decoder, mapsDecoder, bytes: raw.length };
  }
  // The one-pass decoder for the maps rule's last level (nca.decoder.MapsDecoder): for each pixel, the maps rule's
  // state from one level down, smoothly enlarged; the finished colour at the pixel and its eight neighbours; where
  // the pixel sits in its coarse cell. Out comes the correction to the enlarged normal and roughness.
  function mapsDecodeShader(d) {
    const T = d.chn / 4, first = d.L[0], groups = n => Math.ceil(n / 4), G = groups(d.hidden), NG = T + 9 + 2;
    // input groups: the state's textures; then the colour at neighbour k (PyTorch's number for channel c there is chn + 9 c + k); then position
    const w0 = (o, g, e) => {
      const i = g < T ? 4 * g + e : g < T + 9 ? (e < 3 ? d.chn + 9 * e + (g - T) : -1) : d.chn + 27 + 4 * (g - T - 9) + e;
      return i < 0 || i >= first.n ? 0 : first.w[o * first.n + i];
    };
    let s = `#version 300 es
  precision highp float; precision highp int;
  uniform ivec2 isz, goff, gsz; uniform int gwrap; uniform sampler2D guide;
  ${Array.from({ length: T }, (_, t) => `uniform sampler2D s${t};`).join("\n")}
  layout(location=0) out vec4 o0;
  ivec2 gat(ivec2 q) { return gwrap == 1 ? (q + gsz) % gsz : clamp(q, ivec2(0), gsz - 1); }   // a whole texture repeats; a piece of an endless one has a rim to spare
  void main() {
    ivec2 p = ivec2(gl_FragCoord.xy); vec2 uv = gl_FragCoord.xy / vec2(isz), at = fract(gl_FragCoord.xy / 2.);
  `;
    for (let t = 0; t < T; t++) s += `  vec4 i${t} = texture(s${t}, uv);\n`;
    for (let k = 0; k < 9; k++) s += `  vec4 i${T + k} = vec4(texelFetch(guide, gat(p + goff + ivec2(${k % 3 - 1}, ${Math.floor(k / 3) - 1})), 0).rgb, 0.);\n`;
    s += `  vec4 i${T + 9} = vec4(sin(6.2831853 * at.x), cos(6.2831853 * at.x), sin(6.2831853 * at.y), cos(6.2831853 * at.y)), i${T + 10} = vec4(at.x - .5, at.y - .5, 0., 0.);\n`;
    s += `  vec4 x1[${G}];\n`;
    for (let g = 0; g < G; g++) {
      const terms = [];
      for (let j = 0; j < NG; j++) {
        const m = [];
        for (let k = 0; k < 4; k++) for (let e = 0; e < 4; e++) m.push(f(4 * g + e < first.m ? w0(4 * g + e, j, k) : 0));
        terms.push(`mat4(${m.join(",")})*i${j}`);
      }
      s += `  x1[${g}] = max(${terms.join("+")} + vec4(${[0, 1, 2, 3].map(e => f(4 * g + e < first.m ? first.b[4 * g + e] : 0)).join(",")}), 0.);\n`;
    }
    d.L.slice(1).forEach((layer, li) => {
      const gi = groups(layer.n), go = groups(layer.m), last = li === d.L.length - 2;
      const w = (o, i) => o < layer.m && i < layer.n ? layer.w[o * layer.n + i] : 0;
      s += `  vec4 x${li + 2}[${go}];\n`;
      for (let g = 0; g < go; g++) {
        const terms = [];
        for (let j = 0; j < gi; j++) {
          const m = [];
          for (let k = 0; k < 4; k++) for (let e = 0; e < 4; e++) m.push(f(w(4 * g + e, 4 * j + k)));
          terms.push(`mat4(${m.join(",")})*x${li + 1}[${j}]`);
        }
        const b = [0, 1, 2, 3].map(e => f(4 * g + e < layer.m ? layer.b[4 * g + e] : 0));
        s += `  x${li + 2}[${g}] = ${last ? "" : "max("}${terms.join("+")} + vec4(${b.join(",")})${last ? "" : ", 0.)"};\n`;
      }
    });
    return s + `  o0 = i0 + x${d.L.length}[0];\n}\n`;   // normal less its flat value, roughness less a half, as the maps rule keeps them
  }
  // The one-pass decoder (nca/decoder.py, "pixel" kind): each output pixel reads the grown grid's whole state, smoothly
  // enlarged to where it is, plus where it sits inside its coarse cell and a little noise, and a small network gives
  // its colour: no neighbours, no steps. Replaces the refine rule's last doubling at about a fiftieth of that level's work.
  // The "cell" kind reads a coarse cell and its eight neighbours as they are (and a little noise for each), and gives
  // all scale x scale pixels of the cell. decodeShader can draw it with every output pixel working its own cell out
  // again (measured 2026-12-04: 40 ms at 1,024 px, eight times the per-pixel kind); cellPrograms below shares the
  // work: the network's hidden layers once per coarse cell, into textures, then each pixel reads its cell's hidden
  // values and applies its own three rows of the last layer.
  function cellPrograms(d) {
    const T = d.chn / 4, N = (d.chn + d.noise) * 9, groups = n => Math.ceil(n / 4), G = groups(d.hidden), hidden = d.L.slice(0, -1), last = d.L[d.L.length - 1];
    // The inputs as groups of four with no arrays or loops (a shader compiler handles straight-line code far better:
    // 29 ms -> see the log): group (t, k) is state texture t at neighbour k as it is fetched, then one group of noise
    // per neighbour. PyTorch's input number for channel c at neighbour k (row ky, column kx; k = 3 ky + kx) is 9 c + k.
    const first = hidden[0], NG = (T + 1) * 9;
    const w0 = (o, g, e) => {                        // weight of output o for component e of input group g
      const t = Math.floor(g / 9), k = g % 9, c = t < T ? 4 * t + e : (e < d.noise ? d.chn + e : -1);
      return c < 0 ? 0 : first.w[o * first.n + 9 * c + k];
    };
    const body = () => {
      let s = `  ivec2 cell = ivec2(gl_FragCoord.xy);\n`;
      for (let k = 0; k < 9; k++) {
        s += `  ivec2 q${k} = (cell + ivec2(${k % 3 - 1}, ${Math.floor(k / 3) - 1}) + isz) % isz;\n`;
        for (let t = 0; t < T; t++) s += `  vec4 i${t * 9 + k} = texelFetch(s${t}, q${k}, 0);\n`;
        s += `  vec4 i${T * 9 + k} = vec4(${[0, 1, 2, 3].map(e => e < d.noise ? `rnd(vec2(q${k} + org), ${f(e * 7.31 + 1)}) - .5` : "0.").join(", ")});\n`;
      }
      s += `  vec4 x1[${G}];\n`;
      for (let g = 0; g < G; g++) {
        const terms = [];
        for (let j = 0; j < NG; j++) {
          const m = [];
          for (let k = 0; k < 4; k++) for (let e = 0; e < 4; e++) m.push(f(4 * g + e < first.m ? w0(4 * g + e, j, k) : 0));
          terms.push(`mat4(${m.join(",")})*i${j}`);
        }
        s += `  x1[${g}] = max(${terms.join("+")} + vec4(${[0, 1, 2, 3].map(e => f(4 * g + e < first.m ? first.b[4 * g + e] : 0)).join(",")}), 0.);\n`;
      }
      hidden.slice(1).forEach((layer, li) => {
        const gi = groups(layer.n), w = (o, i) => o < layer.m && i < layer.n ? layer.w[o * layer.n + i] : 0;
        s += `  vec4 x${li + 2}[${G}];\n`;
        for (let g = 0; g < G; g++) {
          const terms = [];
          for (let j = 0; j < gi; j++) {
            const m = [];
            for (let k = 0; k < 4; k++) for (let e = 0; e < 4; e++) m.push(f(w(4 * g + e, 4 * j + k)));
            terms.push(`mat4(${m.join(",")})*x${li + 1}[${j}]`);
          }
          s += `  x${li + 2}[${g}] = max(${terms.join("+")} + vec4(${[0, 1, 2, 3].map(e => f(4 * g + e < layer.m ? layer.b[4 * g + e] : 0)).join(",")}), 0.);\n`;
        }
      });
      return s;
    };
    const head = `#version 300 es
  precision highp float; precision highp int;
  uniform ivec2 isz, org; uniform float seed;
  ${Array.from({ length: T }, (_, t) => `uniform sampler2D s${t};`).join("\n")}
  float rnd(vec2 p, float k) { vec3 a = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973) + seed + k); a += dot(a, a.yzx + 33.33); return fract((a.x + a.y) * a.z); }`;
    const hid = [], counts = [];
    for (let from = 0; from < G; from += 8) {       // at most eight textures can be written at once
      const n = Math.min(8, G - from);
      hid.push(program(`${head}\n${outs(n)}\nvoid main() {\n${body()}${Array.from({ length: n }, (_, i) => `  o${i} = x${hidden.length}[${from + i}];`).join("\n")}\n}\n`));
      counts.push(n);
    }
    // each pixel: its cell's hidden values, its own three rows of the last layer (kept in a small texture: a row per
    // output, four weights a texel, the bias last), added to the grid's colour smoothly enlarged
    const S2 = d.scale * d.scale, rows = last.m, data = new Float32Array((G + 1) * rows * 4);
    for (let r = 0; r < rows; r++) {
      for (let i = 0; i < last.n; i++) data[(r * (G + 1)) * 4 + i] = last.w[r * last.n + i];
      data[(r * (G + 1) + G) * 4] = last.b[r];
    }
    const wl = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, wl);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, G + 1, rows, 0, gl.RGBA, gl.FLOAT, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    const pick = program(`#version 300 es
  precision highp float; precision highp int;
  uniform ivec2 off, fsz; uniform sampler2D s0, wl;   // off: where this output starts in the decoded grid; fsz: that grid's size in pixels
  ${Array.from({ length: G }, (_, g) => `uniform sampler2D h${g};`).join("\n")}
  layout(location=0) out vec4 o0;
  void main() {
    ivec2 p = ivec2(gl_FragCoord.xy) + off, cell = p / ${d.scale}, sub = p - cell * ${d.scale};
    vec4 h[${G}];
  ${Array.from({ length: G }, (_, g) => `  h[${g}] = texelFetch(h${g}, cell, 0);`).join("\n")}
    int me = sub.y * ${d.scale} + sub.x; vec3 add;
    for (int ch = 0; ch < 3; ch++) {
      int row = ch * ${S2} + me; float a = texelFetch(wl, ivec2(${G}, row), 0).r;
      for (int g = 0; g < ${G}; g++) a += dot(texelFetch(wl, ivec2(g, row), 0), h[g]);
      add[ch] = a;
    }
    o0 = vec4(texture(s0, (gl_FragCoord.xy + vec2(off)) / vec2(fsz)).rgb + add, 0.);
  }
  `);
    return { hid, counts, pick, wl, G, scale: d.scale };
  }
  const hiddenSets = new Map();                    // "size|count|part" -> textures for the hidden layers, kept between textures:
  function hiddenSet(size, n, part) {              // making 12 half-float textures afresh cost more than filling them (2026-12-04)
    const key = size + "|" + n + "|" + part;
    if (!hiddenSets.has(key)) {
      const fbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      const tex = Array.from({ length: n }, (_, t) => {
        const x = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, x);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, size, size, 0, gl.RGBA, gl.HALF_FLOAT, null);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + t, gl.TEXTURE_2D, x, 0);
        return x;
      });
      gl.drawBuffers(tex.map((_, t) => gl.COLOR_ATTACHMENT0 + t));
      hiddenSets.set(key, { fbo, tex });
    }
    return hiddenSets.get(key);
  }
  // org: where the state's first cell is on an endless surface (its noise goes by that); off: where the output starts
  // inside the decoded grid. A whole texture: both zero, and the output is the whole decoded grid.
  function cellDecode(out, D, state, seed, org = [0, 0], off = [0, 0]) {   // the two steps of cellPrograms: hidden layers per coarse cell, then every pixel
    const hid = D.hid.map((prog, i) => {
      const own = hiddenSet(state.size, D.counts[i], i);   // a set of its own for each part of the hidden layer
      gl.bindFramebuffer(gl.FRAMEBUFFER, own.fbo); gl.viewport(0, 0, state.size, state.size); gl.useProgram(prog);
      state.bufs[state.cur].tex.forEach((t, u) => { gl.activeTexture(gl.TEXTURE0 + u); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(U(prog, "s" + u), u); });
      gl.uniform2i(U(prog, "isz"), state.size, state.size); gl.uniform2i(U(prog, "org"), org[0], org[1]); gl.uniform1f(U(prog, "seed"), seed);
      quad();
      return own;
    });
    gl.bindFramebuffer(gl.FRAMEBUFFER, out.bufs[1 - out.cur].fbo); gl.viewport(0, 0, out.size, out.size); gl.useProgram(D.pick);
    let u = 0;
    for (const set of hid) for (const t of set.tex) { gl.activeTexture(gl.TEXTURE0 + u); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(U(D.pick, "h" + u), u); u++; }
    gl.activeTexture(gl.TEXTURE0 + u); gl.bindTexture(gl.TEXTURE_2D, state.bufs[state.cur].tex[0]); gl.uniform1i(U(D.pick, "s0"), u); u++;
    gl.activeTexture(gl.TEXTURE0 + u); gl.bindTexture(gl.TEXTURE_2D, D.wl); gl.uniform1i(U(D.pick, "wl"), u);
    gl.uniform2i(U(D.pick, "off"), off[0], off[1]); gl.uniform2i(U(D.pick, "fsz"), state.size * D.scale, state.size * D.scale);
    quad(); out.cur = 1 - out.cur;
  }

  function decodeShader(d) {
    const T = d.chn / 4, N = d.kind ? (d.chn + d.noise) * 9 : d.chn + 6 + d.noise, groups = n => Math.ceil(n / 4);
    let s = `#version 300 es
  precision highp float;
  uniform ivec2 isz; uniform float seed;
  ${Array.from({ length: T }, (_, t) => `uniform sampler2D s${t};`).join("\n")}
  layout(location=0) out vec4 o0;
  float rnd(vec2 p, float k) { vec3 a = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973) + seed + k); a += dot(a, a.yzx + 33.33); return fract((a.x + a.y) * a.z); }
  void main() {
    vec2 fc = gl_FragCoord.xy, uv = fc / vec2(isz), at = fract(fc / ${f(d.scale)});
    float v[${4 * groups(N)}];
  `;
    const c = d.chn;
    if (d.kind) {   // inputs in PyTorch's order for a 3 x 3 convolution: channel, then row, then column
      s += `  ivec2 csz = isz / ${d.scale}, cell = ivec2(fc) / ${d.scale}, sub = ivec2(fc) - cell * ${d.scale};\n  for (int ky = 0; ky < 3; ky++) for (int kx = 0; kx < 3; kx++) {\n    ivec2 q = (cell + ivec2(kx - 1, ky - 1) + csz) % csz; int k = ky * 3 + kx;\n`;
      for (let t = 0; t < T; t++) s += `    { vec4 c = texelFetch(s${t}, q, 0); v[${4*t*9}+k] = c.r; v[${(4*t+1)*9}+k] = c.g; v[${(4*t+2)*9}+k] = c.b; v[${(4*t+3)*9}+k] = c.a; }\n`;
      for (let k = 0; k < d.noise; k++) s += `    v[${(c + k) * 9}+k] = rnd(vec2(q), ${f(k * 7.31 + 1)}) - .5;\n`;
      s += `  }\n`;
    } else {
      for (let t = 0; t < T; t++) s += `  { vec4 c = texture(s${t}, uv); v[${4*t}] = c.r; v[${4*t+1}] = c.g; v[${4*t+2}] = c.b; v[${4*t+3}] = c.a; }\n`;
      s += `  v[${c}] = sin(6.2831853 * at.x); v[${c+1}] = cos(6.2831853 * at.x); v[${c+2}] = sin(6.2831853 * at.y); v[${c+3}] = cos(6.2831853 * at.y); v[${c+4}] = at.x - .5; v[${c+5}] = at.y - .5;\n`;
      for (let k = 0; k < d.noise; k++) s += `  v[${c + 6 + k}] = rnd(fc, ${f(k * 7.31 + 1)}) - .5;\n`;
    }
    for (let k = N; k < 4 * groups(N); k++) s += `  v[${k}] = 0.;\n`;
    s += `  vec4 x0[${groups(N)}];\n  for (int i = 0; i < ${groups(N)}; i++) x0[i] = vec4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);\n`;
    d.L.forEach((layer, li) => {
      const gi = groups(layer.n), go = groups(layer.m), last = li === d.L.length - 1;
      const w = (o, i) => o < layer.m && i < layer.n ? layer.w[o * layer.n + i] : 0;
      s += `  vec4 x${li + 1}[${go}];\n`;
      for (let g = 0; g < go; g++) {
        const terms = [];
        for (let j = 0; j < gi; j++) {
          const m = [];
          for (let k = 0; k < 4; k++) for (let e = 0; e < 4; e++) m.push(f(w(4 * g + e, 4 * j + k)));
          terms.push(`mat4(${m.join(",")})*x${li}[${j}]`);
        }
        const b = [0, 1, 2, 3].map(e => f(4 * g + e < layer.m ? layer.b[4 * g + e] : 0));
        s += `  x${li + 1}[${g}] = ${last ? "" : "max("}${terms.join("+")} + vec4(${b.join(",")})${last ? "" : ", 0.)"};\n`;
      }
    });
    if (!d.kind) return s + `  o0 = vec4(vec3(v[0], v[1], v[2]) + x${d.L.length}[0].rgb, 0.);\n}\n`;   // colour less a half, as every grid keeps it
    // the cell's network gives every pixel of the cell (colour, then row, then column); this pixel takes its own three,
    // and adds them to the grid's colour smoothly enlarged
    const S2 = d.scale * d.scale, out = `x${d.L.length}`;
    s += `  int me = sub.y * ${d.scale} + sub.x; vec3 add;\n  for (int ch = 0; ch < 3; ch++) { int o = ch * ${S2} + me; add[ch] = ${out}[o / 4][o % 4]; }\n`;
    return s + `  o0 = vec4(texture(s0, uv).rgb + add, 0.);\n}\n`;
  }

  // ---------- shaders (weights are baked in as constants) ----------
  const f = v => { const s = v.toPrecision(5); return s.includes(".") || s.includes("e") ? s : s + ".0"; };
  const outs = T => Array.from({length:T}, (_, t) => `layout(location=${t}) out vec4 o${t};`).join("\n");
  // the guide is the previous stage's state, where colour is stored as rgb - 0.5; with gflat = 1 it is
  // an ordinary baked colour texture instead (its mipmaps give the shrunk colour a cascading maps rule reads)
  // gmap: where this grid sits in its guide (pixel position + offset, times scale). org: where it sits on the
  // whole surface; start noise, the update lottery and a pattern's waves all go by that position, so a piece
  // of an endless surface grows the same whichever grid it is grown in.
  const GUIDE = `uniform sampler2D guide; uniform float gflat; uniform vec4 gmap; uniform ivec2 org;
  vec3 guideAt(vec2 uv) { return clamp(texture(guide, uv).rgb + .5 - .5 * gflat, 0., 1.) - .5; }
  vec2 guv(vec2 fc) { return (fc + gmap.xy) * gmap.zw; }`;
  // Rare spots (a knot in bark). The file says how large each kind is; where they go is worked out from the place
  // alone, so any piece of an endless surface agrees with its neighbours: the surface is divided into areas the
  // size of the photo, and an area gets a spot of each kind (or, in a share of the areas the file gives, none of
  // that kind) at a cell picked by a hash of the area's number (a spot that would overlap one already placed in
  // its area tries up to three other cells). The same sums, in
  // whole numbers, as nca/rare.py. sshare: in how many 256ths of the areas a kind appears (the file's number, times
  // the page's "One-off features" setting). ssalt: depends on the surface's variation number. stile: how many areas across
  // before the surface repeats (0 = never). swrap: the surface is smaller than one area and repeats every this
  // many layout cells (0 = it is not): spots beyond it are left out and the rest reach round its edges.
  const SHASH = `uint shash(ivec3 v) {                  // the same sum as hash() below and _hash in nca/rare.py, kept as a whole number
    uint h = uint(v.x) * 374761393u ^ uint(v.y) * 668265263u ^ uint(v.z) * 1274126177u;
    h = (h ^ (h >> 13)) * 2246822519u; h = (h ^ (h >> 15)) * 3266489917u; return h ^ (h >> 16);
  }`;
  // The short joints across the courses of a regular pattern (a brick wall's head joints). Bricks are as long as
  // they were cut, so these are on no lattice; the file says how they are laid out (bricks per photo, how far
  // along the first course starts and how much further each next one does, how far a joint may be off its place)
  // and joint j of course c is put at (j + start + c * step) bricks along, off by an amount that depends only on
  // c and j. Returns how far a place is from the nearest joint (its own course's, or the end of one in the course
  // above or below), in pixels of a 1,024-pixel photo, and a number in 0..1 for the brick the place is in (a hash
  // of its course and of the joint at its left end), which lets bricks differ from each other as wholes. The same
  // sums as nca.paths.joint_channels. jtile: how many photo widths across before the surface repeats (0 = never);
  // courses and joints are then numbered round it.
  function jointCode(m) {
    const [fam, bricks, start, step, spread, last] = m.joints, [fx, fy, off] = m.lines[fam], n = Math.abs(fy || fx), len = 1024 / bricks;
    // long: the share of pairs of bricks laid as one brick twice as long (the joint between the two is left out, by a
    // hash of the course and the pair); byCourse: in every pair of every second course and none of the others
    const long = ((last >> 1) & 63) / 63, byCourse = last >> 7;
    return `uniform int jsalt, jtile;
  float jointNear(vec2 pc, out float shade) {
    ${fy ? "" : "pc = pc.yx;"}
    int c0 = int(floor(pc.y * ${f(n / 1024)} - ${f(off / 256)})), mine = 0, row = 0;
    float best = 1e9, left = -1e9;
    for (int dc = -1; dc <= 1; dc++) {
      int c = c0 + dc;
      float top = (float(c) + ${f(off / 256)}) * ${f(1024 / n)}, away = dc == 0 ? 0. : dc < 0 ? max(pc.y - top - ${f(1024 / n)}, 0.) : max(top - pc.y, 0.);
      int cn = ${n} * jtile, jn = ${bricks} * jtile, cw = jtile > 0 ? c - cn * int(floor(float(c) / float(cn))) : c;
      float along = ${f(start / 256)} + float(cw) * ${f(step / 256)};
      int j0 = int(floor(pc.x / ${f(len)} - along + .5));
      ${long ? "int par = int(shash(ivec3(cw, 0, jsalt + 3)) & 1u);" : ""}
      for (int dj = ${long ? -2 : -1}; dj <= 1; dj++) {
        int j = j0 + dj, jw = jtile > 0 ? j - jn * int(floor(float(j) / float(jn))) : j; uint h = shash(ivec3(cw, jw, jsalt));
        float w = (float((h & 255u) + ((h >> 8) & 255u) + ((h >> 16) & 255u) + (h >> 24)) - 510.) / 147.224;
        float xj = floor(${f(len)} * (float(j) + along) + w * ${f(spread / 32 * 1024 / m.period)}) + .5;
        ${long ? `{ int q = jw + par; bool inner = q - 2 * int(floor(float(q) / 2.)) == 1;   // the joint between the two bricks of a pair
          if (jtile > 0 && jn - 2 * (jn / 2) == 1 && jw == jn - 1) inner = false;               // an odd count round the surface: its last joint stays
          if (inner && ${byCourse ? "cw - 2 * int(floor(float(cw) / 2.)) == 0" : `float(shash(ivec3(cw, int(floor(float(q) / 2.)), jsalt + 2)) >> 8) / 16777216. < ${f(long)}`}) xj = 1e9; }` : ""}
        best = min(best, length(vec2(pc.x - xj, away)));
        if (dc == 0 && xj <= pc.x && xj > left) { left = xj; mine = jw; row = cw; }   // the brick this place is in starts at the nearest joint to its left
      }
    }
    shade = float(shash(ivec3(row, mine, jsalt + 1)) >> 24) / 255.;
    return best;
  }`;
  }
  function spotCode(m) {
    const K = m.spots.length, P = m.period;
    return `uniform int ssalt, stile, sshare; uniform float swrap;
  const float SR[${K}] = float[${K}](${m.spots.map(f).join(", ")});
  float nearSpot(vec2 c, out vec2 where, out float kind) {   // c: this cell in layout cells (across, down)
    float best = 0.; where = vec2(0.); kind = 0.;
    ivec2 home = ivec2(floor((c + .5) / ${f(P)})), side = ivec2(step(${f(P / 2)}, c + .5 - vec2(home) * ${f(P)})) * 2 - 1;   // the three areas nearest besides its own
    for (int n = 0; n < 4; n++) {
      ivec2 a = home + ivec2(n & 1, n >> 1) * side, id = stile > 0 ? a - stile * ivec2(floor(vec2(a) / float(stile))) : a;
      vec2 put[${K}];
      for (int k = 0; k < ${K}; k++) {
        put[k] = vec2(1e9);
        if (int(shash(ivec3(id, ssalt + 1015 + k)) >> 24) >= sshare) continue;   // this area has none of this kind
        for (int t = 0; t < 4; t++) {
          int salt = ssalt + 2 * k + 20 * t;
          put[k] = vec2(int((shash(ivec3(id, salt)) >> 8) * ${P}u >> 24), int((shash(ivec3(id, salt + 1)) >> 8) * ${P}u >> 24)) + vec2(a * ${P}) + .5;
          bool clear = true;
          for (int q = 0; q < k; q++) { vec2 d = put[k] - put[q]; float r = SR[k] + SR[q]; if (dot(d, d) < r * r) clear = false; }
          if (clear) break;
        }
        vec2 d = c - put[k];
        if (swrap > 0.) { d -= swrap * floor(d / swrap + .5); if (any(greaterThanEqual(put[k] - vec2(a * ${P}), vec2(swrap)))) continue; }
        float deep = clamp(1. - length(d) / SR[k], 0., 1.);
        if (deep > best) { best = deep; where = d / SR[k]; kind = float(k + 1) / ${f(K)}; }
      }
    }
    return best;
  }`;
  }
  // Separate things packed side by side (pebbles). The file says how many lie across one photo and how much their
  // sizes vary; where each one is is worked out from the place alone, so any piece of an endless surface agrees
  // with its neighbours: one thing to every square of a grid, its middle moved off the square's middle and its
  // size drawn from a hash of the square's number. A place belongs to the thing whose edge it is nearest (its
  // distance from the middle less that thing's allowance); how far it is from the outline comes from the borders
  // with the two next nearest, joined smoothly, which rounds each thing's corners. Returns that distance in pixels
  // of a 1,024-pixel photo and, in shade, a number in 0..1 for the thing. The same sums as nca.cells.cell_channels.
  // ctile: how many photo widths across before the surface repeats (0 = never).
  function cellCode(m) {
    const [across, spread] = m.cells, pitch = 1024 / across, JIT = 0.42, GROW = 0.6, ROUND = 0.2;
    return `uniform int csalt, ctile;
  float cellNear(vec2 pc, out float shade) {
    ivec2 g0 = ivec2(floor(pc / ${f(pitch)}));
    float d0 = 1e9, d1 = 1e9, d2 = 1e9; vec2 u0 = vec2(0.), u1 = vec2(0.), u2 = vec2(0.); uint mine = 0u;
    int n = ${across} * ctile;
    for (int di = -2; di <= 2; di++) for (int dj = -2; dj <= 2; dj++) {
      int i = g0.y + di, j = g0.x + dj;
      int iw = ctile > 0 ? i - n * int(floor(float(i) / float(n))) : i, jw = ctile > 0 ? j - n * int(floor(float(j) / float(n))) : j;
      float ry = float(shash(ivec3(iw, jw, csalt + 11)) >> 8) / 16777216., rx = float(shash(ivec3(iw, jw, csalt + 12)) >> 8) / 16777216.;
      vec2 c = vec2((float(j) + .5 + (2. * rx - 1.) * ${f(JIT)}) * ${f(pitch)}, (float(i) + .5 + (2. * ry - 1.) * ${f(JIT)}) * ${f(pitch)});
      uint h = shash(ivec3(iw, jw, csalt + 13));
      float w = clamp((float((h & 255u) + ((h >> 8) & 255u) + ((h >> 16) & 255u) + (h >> 24)) - 510.) / 147.224, -2., 2.) * ${f(GROW * pitch * spread)};
      vec2 v = pc - c; float dist = length(v) + 1e-4, d = dist - w; vec2 u = v / dist;
      if (d < d0) { d2 = d1; u2 = u1; d1 = d0; u1 = u0; d0 = d; u0 = u; mine = shash(ivec3(iw, jw, csalt + 14)); }
      else if (d < d1) { d2 = d1; u2 = u1; d1 = d; u1 = u; }
      else if (d < d2) { d2 = d; u2 = u; }
    }
    float e2 = (d1 - d0) / (length(u1 - u0) + 1e-4), e3 = (d2 - d0) / (length(u2 - u0) + 1e-4);
    float k = ${f(ROUND * pitch)}, hh = max(k - abs(e2 - e3), 0.) / k;
    shade = float((mine >> 8) & 65535u) / 65535.;
    return clamp(min(e2, e3) - hh * hh * k / 4., 0., 40.);
  }`;
  }
  // Slabs in courses that are no beat (marble slabs, a wall whose course lines drift). The file says how many
  // courses a photo holds and how much their heights vary, how many slabs lie along it and how much their lengths
  // vary, and how each course starts against the one above; where every line is is worked out from the place
  // alone. Course line c lies at (c + its own wobble) course heights, joint j of course c at (j + the course's
  // start + its own wobble) slab lengths; the wobbles are hashes, never more than 0.4 either way, so lines keep
  // their order. Returns the distance to the nearest line in pixels of a 1,024-pixel photo and, in shade, a number
  // in 0..1 for the slab. Where the file gives a share of slabs laid as two halves (a wall of whole and half bricks),
  // a slab is one of those by a hash and has one more joint halfway between its two. The same sums as
  // nca.slabs.slab_channels. btile: as ctile above.
  function slabCode(m) {
    const [n, hs0, along, ls0, step, last] = m.slabs, hs = hs0 / 200 / Math.SQRT2, ls = ls0 / 200 / Math.SQRT2, H = 1024 / n, L = 1024 / along;
    const upright = last & 1, cut = (last >> 1) / 127;   // cut: the share of slabs laid as two halves, each a slab of its own
    return `uniform int bsalt, btile;
  float bwob(int a, int b, int k) { uint h = shash(ivec3(a, b, k)); return (float((h & 255u) + ((h >> 8) & 255u) + ((h >> 16) & 255u) + (h >> 24)) - 510.) / 147.224; }
  int bmod(int a, int q) { return a - q * int(floor(float(a) / float(q))); }
  float bedge(int c) { int cw = btile > 0 ? bmod(c, ${n} * btile) : c; return ${f(H)} * (float(c) + clamp(bwob(cw, 0, bsalt + 21) * ${f(hs)}, -.4, .4)); }
  float bjoint(int j, int cw, float start) { int jw = btile > 0 ? bmod(j, ${along} * btile) : j; return ${f(L)} * (float(j) + start + clamp(bwob(cw, jw, bsalt + 23) * ${f(ls)}, -.4, .4)); }
  float slabNear(vec2 pc, out float shade) {
    ${upright ? "pc = pc.yx;" : ""}
    int c = int(floor(pc.y / ${f(H)}));
    if (pc.y < bedge(c)) c -= 1; else if (pc.y >= bedge(c + 1)) c += 1;
    float best = min(pc.y - bedge(c), bedge(c + 1) - pc.y);
    int cw = btile > 0 ? bmod(c, ${n} * btile) : c;
    float start = ${step === 255 ? "float(shash(ivec3(cw, 0, bsalt + 22)) >> 8) / 16777216." : `fract(float(cw) * ${f(step / 254)})`};
    int j0 = int(floor(pc.x / ${f(L)} - start));
    float left = -1e9; int mine = 0; bool second = false;
    for (int dj = -1; dj <= 2; dj++) {
      int j = j0 + dj, jw = btile > 0 ? bmod(j, ${along} * btile) : j;
      float xj = bjoint(j, cw, start);
      best = min(best, abs(pc.x - xj));
      bool nearer = xj <= pc.x && xj > left;
      if (nearer) { left = xj; mine = jw; second = false; }
      ${cut ? `if (float(shash(ivec3(cw, jw, bsalt + 25)) >> 8) / 16777216. < ${f(cut)}) {
        float mid = (xj + bjoint(j + 1, cw, start)) / 2.;
        best = min(best, abs(pc.x - mid));
        if (nearer) second = pc.x >= mid;
      }` : ""}
    }
    shade = float(shash(ivec3(cw, mine, bsalt + (second ? 26 : 24))) >> 24) / 255.;
    return best;
  }`;
  }
  // A few large things on a plain ground (scars on aspen bark). The file says how many a photo holds, how large they
  // are and how much that varies, how much longer than wide they are, which way they lie and how far a rim strays
  // from an oval; where each one is is worked out from the place alone. The surface is divided into squares, enough
  // across a photo for every thing to have one; a square holds a thing or not, somewhere in its middle 0.7. Returns
  // 0 on the ground or 0.5..1 for the thing a place is in and, in within, where the place lies along and across
  // the nearest thing (0.5 at its middle, fading back to 0.5 by 1.3 times its size; 0.5 away from all of them). The
  // same sums as nca.blobs.blob_channels. otile: as ctile above.
  function blobCode(m) {
    const [n, r4, sp200, e50, way, wb400] = m.blobs, r0 = r4 * 4, sp = sp200 / 200, e0 = Math.max(e50 / 50, 1), wb = wb400 / 400, REACH = 1.3;
    const g = Math.ceil(Math.sqrt(n)), pitch = 1024 / g, R = Math.ceil(r0 * Math.exp(2 * sp) * Math.sqrt(1 + 1.6 * (e0 - 1)) * Math.max(REACH, 1 + 2 * wb) / pitch + 0.5);
    const WAVES = [2, 3, 4, 5, 6], WAVE = Math.sqrt(2 / WAVES.reduce((t, k) => t + 1 / (k * k), 0));   // the rim's waves, the slow ones strongest, together of unit spread
    return `uniform int osalt, otile;
  float ou(ivec2 q, int k) { return float(shash(ivec3(q.y, q.x, osalt + k)) >> 8) / 16777216.; }
  float ow(ivec2 q, int k) { uint h = shash(ivec3(q.y, q.x, osalt + k)); return clamp((float((h & 255u) + ((h >> 8) & 255u) + ((h >> 16) & 255u) + (h >> 24)) - 510.) / 147.224, -2., 2.); }
  float blobIn(vec2 pc, out vec2 within) {
    ivec2 g0 = ivec2(floor(pc / ${f(pitch)}));
    float nearest = ${f(REACH)}, inside = 0.; within = vec2(.5);
    int nn = ${g} * otile;
    for (int di = -${R}; di <= ${R}; di++) for (int dj = -${R}; dj <= ${R}; dj++) {
      int i = g0.y + di, j = g0.x + dj;
      ivec2 q = otile > 0 ? ivec2(j - nn * int(floor(float(j) / float(nn))), i - nn * int(floor(float(i) / float(nn)))) : ivec2(j, i);
      if (ou(q, 31) >= ${f(n / (g * g))}) continue;
      vec2 v = pc - vec2((float(j) + .15 + .7 * ou(q, 33)) * ${f(pitch)}, (float(i) + .15 + .7 * ou(q, 32)) * ${f(pitch)});
      float r = ${f(r0)} * exp(${f(sp)} * ow(q, 34));
      float turn = ${way === 255 ? "3.14159265 * ou(q, 35)" : `${f(way / 254 * Math.PI)} + .2 * ow(q, 36)`}, cs = cos(turn), sn = sin(turn);
      if (abs(cs) >= abs(sn) ? cs < 0. : sn < 0.) { cs = -cs; sn = -sn; }   // the long axis points right, or down if the thing stands
      float se = sqrt(1. + ${f(e0 - 1)} * (.4 + 1.2 * ou(q, 45)));   // some nearly round, some half as long again as the middle one
      vec2 l = vec2(v.x * cs + v.y * sn, -v.x * sn + v.y * cs), ab = vec2(r * se, r / se);
      float qq = length(l / ab), th = atan(l.y, l.x + 1e-9);
      float rim = 1. + ${f(wb * WAVE)} * (${WAVES.map(k => `cos(${k}. * th + 6.2831853 * ou(q, ${50 + k})) / ${k}.`).join(" + ")});
      if (qq < nearest) { nearest = qq; within = clamp(.5 + l / (${f(2 * REACH)} * ab) * clamp((${f(REACH)} - qq) / ${f(REACH - 1)}, 0., 1.), 0., 1.); }
      if (qq < rim) inside = .5 + .5 * float(shash(ivec3(q.y, q.x, osalt + 44)) >> 24) / 255.;
    }
    return inside;
  }`;
  }
  function stepShader(m) {
    // extra read-only inputs after the guide colour: a refine rule's level, or a regular pattern's waves (four per input)
    const NW = 2 * m.beat.length + 2 * m.lines.length + (m.spots.length ? 5 : 0) + (m.joints ? 2 + (m.joints[5] & 1) : 0) + (m.paths ? 2 : 0) + (m.cells ? 3 : 0) + (m.slabs ? 3 : 0) + (m.blobs ? 3 : 0), T = m.chn / 4, H = m.hidden / 4, LV = m.levels ? 1 : 0, NI = T * 4 + 1 + LV + Math.ceil(NW / 4);
    // torch input index for shader input j, component k (-1 = bias, -2 = unused)
    const idx = (j, k) => j < T * 4 ? ((Math.floor(j / 4) * 4 + k) * 4 + (j % 4))
      : j === T * 4 ? (k === 3 ? -1 : (m.gchn ? m.chn * 4 + k : -2))
      : LV && j === T * 4 + 1 ? (k < m.levels ? m.chn * 4 + 3 + k : -2)
      : ((j - T * 4 - 1 - LV) * 4 + k < NW ? m.chn * 4 + 3 + m.levels + (j - T * 4 - 1 - LV) * 4 + k : -2);
    const w1 = (o, i) => i === -1 ? m.b1[o] : i === -2 ? 0 : m.w1[o * m.nIn + i];
    let s = `#version 300 es
  precision highp float; precision highp int;
  uniform float seed; uniform ivec2 isz; uniform vec4 level; uniform int fine;
  ${GUIDE}
  ${Array.from({length:T}, (_, t) => `uniform sampler2D s${t};`).join("\n")}
  ${outs(T)}
  ${m.spots.length || m.joints || m.cells || m.slabs || m.blobs ? SHASH : ""}
  ${m.spots.length ? spotCode(m) : ""}
  ${m.joints ? jointCode(m) : ""}
  ${m.cells ? cellCode(m) : ""}
  ${m.slabs ? slabCode(m) : ""}
  ${m.blobs ? blobCode(m) : ""}
  ${m.paths ? "uniform sampler2D pathmap;" : ""}
  vec4 at(sampler2D s, ivec2 p) { return texelFetch(s, (p + isz) % isz, 0); }
  float rnd(vec2 p) { vec3 a = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973) + seed); a += dot(a, a.yzx + 33.33); return fract((a.x + a.y) * a.z); }
  void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec4 x[${NI}];
  `;
    for (let t = 0; t < T; t++) s += `  { vec4 c=at(s${t},p), l=at(s${t},p+ivec2(-1,0)), r=at(s${t},p+ivec2(1,0)), u=at(s${t},p+ivec2(0,-1)), d=at(s${t},p+ivec2(0,1)),
        ul=at(s${t},p+ivec2(-1,-1)), ur=at(s${t},p+ivec2(1,-1)), dl=at(s${t},p+ivec2(-1,1)), dr=at(s${t},p+ivec2(1,1));
      x[${t*4}]=c; x[${t*4+1}]=((ur+2.*r+dr)-(ul+2.*l+dl))/8.; x[${t*4+2}]=((dl+2.*d+dr)-(ul+2.*u+ur))/8.;
      x[${t*4+3}]=(ul+ur+dl+dr+2.*(l+r+u+d)-12.*c)/16.; }\n`;
    s += `  x[${T*4}] = vec4(guideAt(guv(vec2(p) + .5)), 1.);\n`;
    if (m.levels) s += `  x[${T*4+1}] = level;\n`;
    if (NW) {   // waves at the pattern's frequencies: whole cycles per photo (period layout cells), so they continue over any area.
      // fine: cells of this grid across one layout cell (1 for the layout, 2, 4, 8... for refine levels); a cell takes the phase
      // of its own centre, in half-cells so everything stays a whole number
      const w = [];
      s += `  ivec2 hp = 2 * (p + org) + 1 - fine; int den = 2 * fine * ${m.period};\n`;
      m.beat.forEach(([fx, fy], i) => {
        s += `  int w${i} = (${fx}) * hp.x + (${fy}) * hp.y;\n`;      // % is undefined below zero, so wrap by hand
        s += `  float ph${i} = 6.2831853 * float(w${i} - den * int(floor(float(w${i}) / float(den)))) / float(den);\n`;
        w.push(`.5*cos(ph${i})`, `.5*sin(ph${i})`);
      });
      // closeness to the pattern's nearest line, exact: 1 on the line, 0 a layout cell away; then the same over two cells of this grid
      if (m.lines.length) s += `  ivec2 lp = 2 * (p + org) + 1;\n`;
      m.lines.forEach(([fx, fy, off], i) => {
        s += `  int lw${i} = (${fx}) * lp.x + (${fy}) * lp.y;\n`;
        s += `  float lc${i} = float(lw${i} - den * int(floor(float(lw${i}) / float(den)))) / float(den) - ${f(off / 256)}; lc${i} -= floor(lc${i} + .5);\n`;
        s += `  float ld${i} = abs(lc${i}) * float(fine) * ${f(m.period / Math.hypot(fx, fy))};\n`;
        w.push(`clamp(1. - ld${i} / float(fine), 0., 1.) - .5`, `clamp(1. - ld${i} / 2., 0., 1.) - .5`);
      });
      if (m.spots.length) {   // rare spots: how deep inside the nearest one this cell is, where in it (down, across), and which kind
        s += `  vec2 sv; float sk, sd = nearSpot((vec2(p + org) + .5) / float(fine) - .5, sv, sk), sf = clamp(3. * sd, 0., 1.); sf = .5 * sf * sf * (3. - 2. * sf);\n`;
        w.push(`sd * sd * (3. - 2. * sd) - .5`, `sf * sv.y`, `sf * sv.x`, `sf * cos(6.2831853 * sk)`, `sf * sin(6.2831853 * sk)`);
      }
      if (m.joints) {         // head joints: how close the nearest one is, within a layout cell and within two cells of this grid
        s += `  float jpx = ${f(1024 / m.period)} / float(fine), jshade, jd = jointNear((vec2(p + org) + .5) * jpx, jshade);\n`;
        w.push(`clamp(1. - jd / 16., 0., 1.) - .5`, `clamp(1. - jd / (2. * jpx), 0., 1.) - .5`);
        if (m.joints[5] & 1) w.push(`jshade - .5`);
      }
      if (m.paths) {          // long cracks: how close the nearest path is, worked out on the page (pathField) and read cell by cell
        s += `  vec2 pm = texelFetch(pathmap, p, 0).rg;\n`;
        w.push(`pm.r`, `pm.g`);
      }
      if (m.cells) {          // packed things: how close the nearest outline is, within a layout cell and within two cells of this grid, and a number for the thing
        s += `  float cpx = ${f(1024 / m.period)} / float(fine), cshade, cd = cellNear((vec2(p + org) + .5) * cpx, cshade);\n`;
        w.push(`clamp(1. - cd / 16., 0., 1.) - .5`, `clamp(1. - cd / (2. * cpx), 0., 1.) - .5`, `cshade - .5`);
      }
      if (m.slabs) {          // slabs in courses: how close the nearest line between them is, the same two ways, and a number for the slab
        s += `  float bpx = ${f(1024 / m.period)} / float(fine), bshade, bd = slabNear((vec2(p + org) + .5) * bpx, bshade);\n`;
        w.push(`clamp(1. - bd / 16., 0., 1.) - .5`, `clamp(1. - bd / (2. * bpx), 0., 1.) - .5`, `bshade - .5`);
      }
      if (m.blobs) {          // a few large things on a plain ground: where this place lies along and across the nearest one, and 0 on the ground or a number for the thing inside one
        s += `  vec2 owi; float oin = blobIn((vec2(p + org) + .5) * ${f(1024 / m.period)} / float(fine), owi);\n`;
        w.push(`owi.x - .5`, `owi.y - .5`, `oin - .5`);
      }
      while (w.length % 4) w.push("0.");
      for (let b = 0; b < w.length / 4; b++) s += `  x[${T*4+1+LV+b}] = vec4(${w.slice(4 * b, 4 * b + 4).join(", ")});\n`;
    }
    for (let i = 0; i < H; i++) {
      const terms = [];
      for (let j = 0; j < NI; j++) {
        const v = [];
        for (let k = 0; k < 4; k++) for (let e = 0; e < 4; e++) v.push(f(w1(4 * i + e, idx(j, k))));
        terms.push(`mat4(${v.join(",")})*x[${j}]`);
      }
      s += `  vec4 h${i} = max(${terms.join("+")}, 0.);\n`;
    }
    for (let t = 0; t < T; t++) {
      const terms = [];
      for (let i = 0; i < H; i++) {
        const v = [];
        for (let k = 0; k < 4; k++) for (let e = 0; e < 4; e++) v.push(f(m.w2[(4 * t + e) * m.hidden + 4 * i + k]));
        terms.push(`mat4(${v.join(",")})*h${i}`);
      }
      s += `  vec4 d${t} = ${terms.join("+")};\n`;
    }
    s += `  float mask = step(rnd(vec2(p + org)), ${f(m.rate)});\n`;
    for (let t = 0; t < T; t++) s += `  o${t} = x[${t*4}] + d${t} * mask;\n`;
    return s + "}\n";
  }
  const VS = `#version 300 es
  in vec2 a; out vec2 uv; void main(){ uv = a * .5 + .5; gl_Position = vec4(a, 0., 1.); }`;
  const seedShader = T => `#version 300 es
  precision highp float; uniform ivec2 isz; uniform float guided, noise, seed;
  ${GUIDE}
  ${outs(T)}
  float rnd(vec2 p, float k) { vec3 a = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973) + seed + k * 7.31); a += dot(a, a.yzx + 33.33); return fract((a.x + a.y) * a.z); }
  void main(){ vec2 fc = gl_FragCoord.xy, p = fc + vec2(org);
    ${Array.from({length:T}, (_, t) => `o${t}=noise*(vec4(rnd(p,${t*4}.),rnd(p,${t*4+1}.),rnd(p,${t*4+2}.),rnd(p,${t*4+3}.))-.5);`).join(" ")}
    if (guided > .5) o0.rgb = guideAt(guv(fc)); }`;
  // a cascading maps rule moving up one level: the state smoothly enlarged, with fresh noise in the hidden channels only
  const carryShader = T => `#version 300 es
  precision highp float; uniform ivec2 isz, org; uniform float noise, seed;
  ${Array.from({length:T}, (_, t) => `uniform sampler2D s${t};`).join("\n")}
  ${outs(T)}
  float rnd(vec2 p, float k) { vec3 a = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973) + seed + k * 7.31); a += dot(a, a.yzx + 33.33); return fract((a.x + a.y) * a.z); }
  void main(){ vec2 fc = gl_FragCoord.xy, p = fc + vec2(org), uv = fc / vec2(isz);
    o0 = texture(s0, uv);
    ${Array.from({length:T - 1}, (_, i) => { const t = i + 1; return `o${t}=texture(s${t},uv)+noise*(vec4(rnd(p,${t*4}.),rnd(p,${t*4+1}.),rnd(p,${t*4+2}.),rnd(p,${t*4+3}.))-.5);`; }).join(" ")} }`;
  // a refine rule that carries its hidden channels up a level: colour = the enlarged colour as usual,
  // every other channel = the level below, smoothly enlarged, plus fresh noise
  const upShader = T => `#version 300 es
  precision highp float; uniform ivec2 isz; uniform float noise, seed;
  ${GUIDE}
  ${Array.from({length:T}, (_, t) => `uniform sampler2D s${t};`).join("\n")}
  ${outs(T)}
  float rnd(vec2 p, float k) { vec3 a = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973) + seed + k * 7.31); a += dot(a, a.yzx + 33.33); return fract((a.x + a.y) * a.z); }
  void main(){ vec2 fc = gl_FragCoord.xy, p = fc + vec2(org), uv = guv(fc);
    o0 = vec4(guideAt(uv), texture(s0, uv).a + noise * (rnd(p, 3.) - .5));
    ${Array.from({length:T - 1}, (_, i) => { const t = i + 1; return `o${t}=texture(s${t},uv)+noise*(vec4(rnd(p,${t*4}.),rnd(p,${t*4+1}.),rnd(p,${t*4+2}.),rnd(p,${t*4+3}.))-.5);`; }).join(" ")} }`;
  const BAKE = `#version 300 es
  precision highp float; in vec2 uv; uniform sampler2D s0; uniform vec4 add, rect; out vec4 o;
  // colour: rgb + 0.5.  maps: normal = rgb + (0.5, 0.5, 1), roughness = a + 0.5 kept in alpha.  rect: the part of the grid to keep
  void main(){ vec4 s = texture(s0, rect.xy + uv * rect.zw); o = vec4(clamp(s.rgb + add.rgb, 0., 1.), mix(1., clamp(s.a + .5, 0., 1.), add.a)); }`;

  // ---------- GL plumbing ----------
  function program(fs, vs = VS) {
    const p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const sh = gl.createShader(type); gl.shaderSource(sh, src); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) fail(gl.getShaderInfoLog(sh));
      gl.attachShader(p, sh);
    }
    gl.bindAttribLocation(p, 0, "a"); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) fail(gl.getProgramInfoLog(p));
    return p;
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  const U = (p, n) => gl.getUniformLocation(p, n);
  const progBake = program(BAKE);
  const aniso = gl.getExtension("EXT_texture_filter_anisotropic");   // keeps the floor sharp where it is seen at a low angle
  function sharpen(t) {
    if (!aniso || !t) return;
    gl.bindTexture(gl.TEXTURE_2D, t.tex);
    gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
  }
  const quad = () => gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

  // A grid of cells: two sets of float textures that take turns being read and written.
  function makeGrid(size, T) {
    const g = { size, T, cur: 0, bufs: [] };
    g.bufs = [0, 1].map(() => {
      const fbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      const tex = Array.from({ length: T }, (_, t) => {
        const x = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, x);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, size, size, 0, gl.RGBA, gl.HALF_FLOAT, null);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);   // the next stage reads it smoothly enlarged
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + t, gl.TEXTURE_2D, x, 0);
        return x;
      });
      gl.drawBuffers(tex.map((_, t) => gl.COLOR_ATTACHMENT0 + t));
      return { fbo, tex };
    });
    return g;
  }
  function freeGrid(g) { if (g) for (const b of g.bufs) { b.tex.forEach(t => gl.deleteTexture(t)); gl.deleteFramebuffer(b.fbo); } }
  function pass(g, prog, guide, set, from) {            // from: read the state of another grid (default: this one)
    gl.bindFramebuffer(gl.FRAMEBUFFER, g.bufs[1 - g.cur].fbo); gl.viewport(0, 0, g.size, g.size);
    gl.useProgram(prog);
    (from || g).bufs[(from || g).cur].tex.forEach((t, i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(U(prog, "s" + i), i); });
    gl.activeTexture(gl.TEXTURE0 + 7); gl.bindTexture(gl.TEXTURE_2D, guide ? guide.bufs[guide.cur].tex[0] : null);
    gl.uniform1i(U(prog, "guide"), 7); gl.uniform2i(U(prog, "isz"), g.size, g.size);
    gl.uniform4f(U(prog, "gmap"), 0, 0, 1 / g.size, 1 / g.size); gl.uniform2i(U(prog, "org"), 0, 0);   // a grid that is the whole surface
    gl.uniform1i(U(prog, "fine"), 1);
    if (set) set(prog);
    quad(); g.cur = 1 - g.cur;
  }

  // ---------- materials and the textures grown from them ----------
  // A material is a layout rule followed by a refine rule (applied once per quality
  // step) or a single enlarge-by-`scale` detail rule. Each becomes one stage.
  function load(data) {                    // a material's rules, and their compiled shaders (made on first use, or by compile())
    const M = parseNCA(data);
    let made = null;
    const compiled = () => made || (made = { mapsDecode: M.mapsDecoder ? program(mapsDecodeShader(M.mapsDecoder)) : null, decode: !M.decoder ? null : M.decoder.kind ? cellPrograms(M.decoder) : program(decodeShader(M.decoder)), progs: M.rules.map(r => ({ step: program(stepShader(r)), seed: program(seedShader(r.chn / 4)), carry: r.cascade ? program(carryShader(r.chn / 4)) : null, up: r.carryUp ? program(upShader(r.chn / 4)) : null })) });
    return { M, bytes: M.bytes, compile() { compiled(); return this; }, get mapsDecode() { return compiled().mapsDecode; }, get decode() { return compiled().decode; }, get progs() { return compiled().progs; } };
  }
  const mapsRule = M => M.rules.findIndex((r, i) => i > 0 && r.scale === 1);   // -1 if the material has no maps rule
  // copy a grid's first texture into an ordinary 8-bit texture with mipmaps: what a game would keep in memory
  function bake(grid, add, skip = 0) {            // skip: leave out a margin this many cells wide all round
    const size = grid.size - 2 * skip, out = { tex: gl.createTexture(), fbo: gl.createFramebuffer(), size };
    gl.bindTexture(gl.TEXTURE_2D, out.tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, out.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, out.tex, 0);
    gl.viewport(0, 0, size, size); gl.useProgram(progBake);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, grid.bufs[grid.cur].tex[0]);
    gl.uniform1i(U(progBake, "s0"), 0); gl.uniform4fv(U(progBake, "add"), add);
    gl.uniform4f(U(progBake, "rect"), skip / grid.size, skip / grid.size, size / grid.size, size / grid.size);
    quad();
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));   // wait for the GPU, so the time is honest
    gl.bindTexture(gl.TEXTURE_2D, out.tex); gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    return out;
  }
  const freeTex = t => { if (t) { gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fbo); } };
  // A baked texture's pixels: RGBA bytes, a row at a time from the top of the picture as the explorer shows it
  // (row 0 of the GL texture). Colour: alpha is 1. Maps: the normal in rgb (0..1 for -1..1), roughness in alpha.
  function pixels(t, size = t.size) {
    const out = new Uint8Array(size * size * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbo); gl.readPixels(0, 0, size, size, gl.RGBA, gl.UNSIGNED_BYTE, out);
    return out;
  }
  function rng(s) { return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  // A new large-scale variation map: smooth tileable noise, recoloured dark-to-light
  // with the material's own macro colours (same idea as random_macro in nca/data.py).
  function macroMap(rule, n, rand) {
    const gauss = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(6.2832 * rand());
    const raw = Float32Array.from({ length: n * n }, gauss);
    const blur = (src, dx, dy, sigma) => {                 // wrap-around Gaussian smoothing along one direction
      const rad = Math.min(n, Math.ceil(3 * sigma)), k = [];
      for (let j = -rad; j <= rad; j++) k.push(Math.exp(-j * j / (2 * sigma * sigma)));
      return src.map((_, i) => { let v = 0; const x = i % n, y = (i - x) / n;
        for (let j = -rad; j <= rad; j++) v += k[j + rad] * src[((y + j * dy + rad * n) % n) * n + (x + j * dx + rad * n) % n]; return v; });
    };
    const field = blur(blur(raw, 1, 0, rule.blur[1]), 0, 1, rule.blur[0]);   // more smoothing down than across gives tall bands
    const np = rule.palette.length / 3, pal = [];             // stored as three planes: all reds, all greens, all blues
    for (let i = 0; i < np; i++) pal.push([rule.palette[i], rule.palette[np + i], rule.palette[2 * np + i]]);
    pal.sort((a, b) => a[0] + a[1] + a[2] - b[0] - b[1] - b[2]);
    const order = [...field.keys()].sort((a, b) => field[a] - field[b]), data = new Float32Array(n * n * 4);
    order.forEach((cell, r) => {
      const t = r / Math.max(1, n * n - 1) * (pal.length - 1), lo = Math.floor(t), hi = Math.min(lo + 1, pal.length - 1), w = t - lo;
      for (let c = 0; c < 3; c++) data[cell * 4 + c] = (pal[lo][c] * (1 - w) + pal[hi][c] * w) / 255 - 0.5;
    });
    const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, n, n, 0, gl.RGBA, gl.FLOAT, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    return { size: n, T: 1, cur: 0, bufs: [{ tex: [tex], fbo: null }] };
  }
  function stages(M, grid, quality, maps = true) {   // maps: false leaves the maps rule out
    const out = [{ rule: 0, size: grid, level: 0, guided: M.rules[0].gchn > 0 }];
    const r = M.rules[1], mi = mapsRule(M);
    if (r && r.scale !== 1) {
      if (!r.levels) out.push({ rule: 1, size: grid * r.scale, level: 0, guided: true, fine: r.scale });
      else for (let l = 0; l < quality; l++) out.push({ rule: 1, size: grid << (l + 1), level: Math.min(l, r.levels - 1), guided: true, up: r.carryUp && l > 0, fine: 2 << l });
      const d = M.decoder;                         // a one-pass decoder does the last doubling when exactly its size is asked for
      if (d && r.levels && quality === d.level + Math.log2(d.scale)) { out.length = 1 + d.level; out.push({ decode: true, size: grid << quality }); }
    }
    if (maps && mi > 0) {                          // the maps rule reads the finished colour and never changes it
      const last = out[out.length - 1], top = Math.max(r && r.scale !== 1 && r.levels ? quality - 1 : out.length - 2, 0), lv = l => Math.min(l, M.rules[mi].levels - 1);   // by size, however the colour got there
      // fine: cells to a layout cell, for a maps rule that is told where a regular pattern's waves and lines are
      if (!M.rules[mi].cascade) out.push({ rule: mi, size: last.size, level: lv(top), guided: false, maps: true, fine: 2 << top });
      else for (let k = 0; k <= top; k++)            // coarse relief first, on the colour shrunk to that level
        out.push({ rule: mi, size: last.size >> (top - k), level: lv(k), guided: false, maps: true, carry: k > 0, fine: 2 << k });
      const md = M.mapsDecoder;                      // a one-pass decoder does the maps' last level when exactly its size is asked for
      if (md && M.rules[mi].cascade && top > 0 && quality === md.level) { out.pop(); out.push({ mapsDecode: true, maps: true, size: last.size }); }
    }
    return out;
  }

  // Grow one whole texture from a material (load): `area` layout cells across (64 = as wide as the photo; it
  // repeats seamlessly at its edges), `quality` doublings of that grid (4 = 1,024 px for an area of 64), `seed`
  // picks the variation, `often` how often a material's one-off features turn up against what its file says.
  // maps: false leaves normal and roughness out. Work is spread over frames, `budget` cells a frame (Infinity:
  // all at once); onProgress(share done) is called before each pause and cancelled() asked after it. Returns
  // { size, img, maps, seconds, stages } (img and maps: bake's textures, { tex, fbo, size }; maps null without a
  // maps rule; stages: per-stage times, filled only with timed: true, which waits for the GPU after each stage),
  // or null if cancelled.
  async function grow(mat, { quality = 3, area = 64, seed = 1, often = 1, maps = true, onProgress = null, cancelled = null, budget = BUDGET, timed = false } = {}) {
    const gone = () => !!cancelled && cancelled();
    const { M, progs } = mat, t0 = performance.now(), rand = rng(seed * 7919 + 17);
    const list = stages(M, area, quality, maps);
    const total = list.reduce((a, s) => a + s.size * s.size * (s.decode || s.mapsDecode ? 1 : M.rules[s.rule].steps), 0);
    let done = 0, grid = null, colour = null, plain = null, below = null, stageAt = performance.now();
    const stageLog = [];
    let prev = M.rules[0].gchn ? macroMap(M.rules[0], Math.max(1, Math.round(list[0].size / M.rules[0].scale)), rand) : null;
    for (const st of list) {
      if (st.decode) {                                 // one pass over the output: every pixel from the state of the grid below
        grid = makeGrid(st.size, 1);
        const D = mat.decode, sd = rand() * 100;
        if (M.decoder.kind) cellDecode(grid, D, prev, sd); else pass(grid, D, null, p => gl.uniform1f(U(p, "seed"), sd), prev);
        if (timed) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, grid.bufs[grid.cur].fbo); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, new Float32Array(4));
          const now = performance.now(); stageLog.push({ decode: true, size: st.size, ms: +(now - stageAt).toFixed(2) }); stageAt = now;
        }
        freeGrid(prev); prev = grid;
        continue;
      }
      if (st.mapsDecode) {                             // the maps' last level in one pass: the maps state below, and the colour itself
        grid = makeGrid(st.size, 1);
        pass(grid, mat.mapsDecode, prev, p => { gl.uniform2i(U(p, "goff"), 0, 0); gl.uniform2i(U(p, "gsz"), prev.size, prev.size); gl.uniform1i(U(p, "gwrap"), 1); }, below);
        if (timed) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, grid.bufs[grid.cur].fbo); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, new Float32Array(4));
          const now = performance.now(); stageLog.push({ decode: true, maps: true, size: st.size, ms: +(now - stageAt).toFixed(2) }); stageAt = now;
        }
        freeGrid(below); colour = prev; below = grid;
        continue;
      }
      const rule = M.rules[st.rule], P = progs[st.rule], lv = [0, 0, 0, 0]; lv[st.level] = 1;
      grid = makeGrid(st.size, rule.chn / 4);
      let guide = prev;
      if (st.maps && rule.cascade) {                   // read the colour through an ordinary mipmapped texture
        if (!plain) plain = bake(prev, [0.5, 0.5, 0.5, 0]);
        guide = { cur: 0, bufs: [{ tex: [plain.tex] }] };
      }
      const start = p => { gl.uniform1f(U(p, "guided"), st.guided ? 1 : 0); gl.uniform1f(U(p, "noise"), rule.noise); gl.uniform1f(U(p, "seed"), rand() * 100); };
      if (st.carry) { pass(grid, P.carry, null, start, below); freeGrid(below); }
      else if (st.up) pass(grid, P.up, prev, start, prev);   // hidden channels continue from the level below
      else pass(grid, P.seed, prev, start);
      const perFrame = Math.max(1, Math.floor(budget / (st.size * st.size)));
      const cracks = rule.paths ? pathTexture(rule, 0, 0, st.size, st.fine || 1, seed, Math.max(1, Math.round(area / rule.period)), often) : null;
      for (let i = 0; i < rule.steps; i++) {
        pass(grid, P.step, guide, p => { if (cracks) usePaths(p, cracks); gl.uniform1f(U(p, "seed"), rand() * 100); gl.uniform4fv(U(p, "level"), lv); gl.uniform1f(U(p, "gflat"), guide === prev ? 0 : 1); gl.uniform1i(U(p, "fine"), st.fine || 1);
          if (rule.spots.length) { gl.uniform1i(U(p, "sshare"), Math.min(256, Math.round(rule.spotShare * often))); gl.uniform1i(U(p, "ssalt"), (7919 * seed + 101) | 0); gl.uniform1i(U(p, "stile"), Math.max(1, Math.ceil(area / rule.period))); gl.uniform1f(U(p, "swrap"), area < rule.period ? area : 0); }
          if (rule.joints) { gl.uniform1i(U(p, "jsalt"), (7919 * seed + 211) | 0); gl.uniform1i(U(p, "jtile"), Math.max(1, Math.round(area / rule.period))); }
          if (rule.cells) { gl.uniform1i(U(p, "csalt"), (7919 * seed + 523) | 0); gl.uniform1i(U(p, "ctile"), Math.max(1, Math.round(area / rule.period))); }
          if (rule.slabs) { gl.uniform1i(U(p, "bsalt"), (7919 * seed + 733) | 0); gl.uniform1i(U(p, "btile"), Math.max(1, Math.round(area / rule.period))); }
          if (rule.blobs) { gl.uniform1i(U(p, "osalt"), (7919 * seed + 839) | 0); gl.uniform1i(U(p, "otile"), Math.max(1, Math.round(area / rule.period))); } });
        done += st.size * st.size;
        if (i % perFrame === perFrame - 1) {
          if (onProgress) onProgress(done / total);
          await new Promise(requestAnimationFrame);
          if (gone()) { freeGrid(grid); freeGrid(prev); freeTex(plain); gl.deleteTexture(cracks); return null; }
        }
      }
      gl.deleteTexture(cracks);
      if (timed) {                                     // wait for the GPU to finish this stage, and note how long it took
        gl.bindFramebuffer(gl.FRAMEBUFFER, grid.bufs[grid.cur].fbo); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, new Float32Array(4));
        const now = performance.now();
        stageLog.push({ rule: st.rule, size: st.size, steps: rule.steps, hidden: rule.hidden, maps: !!st.maps, ms: +(now - stageAt).toFixed(2) }); stageAt = now;
      }
      if (st.maps) { colour = prev; below = grid; } else { freeGrid(prev); prev = grid; }
    }
    freeTex(plain);
    if (!colour) { colour = grid; grid = null; }       // no maps rule: the last grid is the colour
    const out = { size: colour.size, img: bake(colour, [0.5, 0.5, 0.5, 0]), maps: grid ? bake(grid, [0.5, 0.5, 1, 1]) : null };
    sharpen(out.img); sharpen(out.maps);
    freeGrid(colour); freeGrid(grid);
    out.seconds = (performance.now() - t0) / 1000; out.stages = stageLog;
    return out;
  }

  // ---------- long cracks ----------
  // A crack a photo wide is a few hundred pixels in a million, and a rule that sees only its neighbours cannot decide
  // to run one across the surface. So where cracks run is worked out here: each photo-sized area of the surface gets
  // about as many paths as the photo had, each a wandering, jagged line with the photo's lengths, headings and
  // wiggle (twelve numbers in the file), every draw a hash of the area's number, the path's and the draw's, so any
  // piece of an endless surface agrees with its neighbours. The rules read how close each cell is to the nearest
  // path and draw the crack along it. The same sums as nca/paths.py (area_paths, path_channels).
  function hash32(x, y, k) {                       // hash() as a whole number
    let h = (Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(k, 1274126177)) >>> 0;
    h = Math.imul(h ^ (h >>> 13), 2246822519) >>> 0; h = Math.imul(h ^ (h >>> 15), 3266489917) >>> 0;
    return (h ^ (h >>> 16)) >>> 0;
  }
  const STEP = 24;
  function course(p, width) {                      // a path averaged over `width` of its points, the ends held
    const h = width >> 1, n = p.length, out = new Array(n);
    for (let i = 0; i < n; i++) {
      let y = 0, x = 0;
      for (let d = -h; d <= h; d++) { const q = p[Math.min(n - 1, Math.max(0, i + d))]; y += q[0]; x += q[1]; }
      out[i] = [y / width, x / width];
    }
    return out;
  }
  function areaPaths(st, i, j, salt) {             // st: the twelve stored numbers; paths starting in area (i across, j down), in pixels of 1,024 to an area
    const [count, q1, q2, q3, q4, q5, favour, strength] = st, swing = st[8] / 128, m = st[9] / 256, jag = st[10] / 32, jm = Math.min(st[11] / 256, 0.98);
    const area = hash32(i, j, salt), u = (k, n) => (hash32(area, k, n) + 0.5) / 4294967296;
    const bell = (k, n) => Math.sqrt(-2 * Math.log(u(k, n))) * Math.cos(2 * Math.PI * u(k, n + 1));
    let nPaths = 0, p = Math.exp(-count), cum = p; const r = u(-1, 0);
    while (r > cum && nPaths < 4 * count + 8) { nPaths++; p *= count / nPaths; cum += p; }
    const out = [];
    for (let k = 0; k < nPaths; k++) {
      const pick = Math.floor(u(k, 0) * 20);    // three quarters from the first three lengths, a fifth from the fourth, one in twenty the longest
      const steps = Math.max(1, Math.floor((pick < 15 ? [q1, q2, q3][Math.floor(pick / 5)] : pick < 19 ? q4 : q5) * 4 / STEP + 0.5));
      const h = strength < 26 ? 2 * Math.PI * u(k, 1)
        : favour / 256 * Math.PI + bell(k, 20) * Math.sqrt(-2 * Math.log(strength / 255)) / 2 + (u(k, 1) < 0.5 ? Math.PI : 0);
      const q = [[(j + u(k, 2)) * 1024, (i + u(k, 3)) * 1024]]; let s = bell(k, 4) * swing;
      for (let t = 0; t < steps; t++) {
        const a = q[q.length - 1];
        q.push([a[0] + STEP * Math.sin(h + s), a[1] + STEP * Math.cos(h + s)]);
        s = m * s + bell(k, 30 + 2 * t) * swing * Math.sqrt(1 - m * m);
      }
      const n = steps * STEP + 1; let d = new Array(n);
      for (let t = 0; t < n; t++) {                // a point per pixel along the course
        const f = t * steps / (n - 1), a = Math.min(Math.floor(f), steps - 1), w = f - a;
        d[t] = [q[a][0] * (1 - w) + q[a + 1][0] * w, q[a][1] * (1 - w) + q[a + 1][1] * w];
      }
      d = course(d, STEP | 1);
      const path = new Array(n); let v = 0;
      for (let t = 0; t < n; t++) {                // pushed to one side or the other, pixel by pixel
        const a = d[Math.max(t - 1, 0)], b = d[Math.min(t + 1, n - 1)], g = t === 0 || t === n - 1 ? 1 : 2;
        let ay = (b[0] - a[0]) / g, ax = (b[1] - a[1]) / g; const len = Math.hypot(ay, ax) + 1e-9; ay /= len; ax /= len;
        v = jm * v + bell(k, 100000 + 2 * t) * jag * Math.sqrt(1 - jm * jm);
        path[t] = [d[t][0] + v * ax, d[t][1] - v * ay];
      }
      out.push(path);
    }
    return out;
  }
  // How far every cell of an n x n grid is from the nearest marked cell, exactly (in cells; at most `reach`).
  function distanceField(mark, n, reach) {
    const INF = 1e12, g = new Float64Array(n * n), f = new Float64Array(n), v = new Int32Array(n), z = new Float64Array(n + 1), out = new Float32Array(n * n);
    for (let x = 0; x < n; x++) {                  // down each column, then along each row (lower envelope of parabolas)
      for (let y = 0; y < n; y++) f[y] = mark[y * n + x] ? 0 : INF;
      edt1(f, n, v, z, (y, d) => { g[y * n + x] = d; });
    }
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) f[x] = g[y * n + x];
      edt1(f, n, v, z, (x, d) => { out[y * n + x] = Math.min(Math.sqrt(d), reach); });
    }
    return out;
  }
  function edt1(f, n, v, z, put) {
    let k = 0; v[0] = 0; z[0] = -1e20; z[1] = 1e20;
    for (let q = 1; q < n; q++) {
      let s;
      do { const p = v[k]; s = ((f[q] + q * q) - (f[p] + p * p)) / (2 * q - 2 * p); } while (s <= z[k] && --k >= 0);
      k++; v[k] = q; z[k] = s; z[k + 1] = 1e20;
    }
    k = 0;
    for (let q = 0; q < n; q++) { while (z[k + 1] < q) k++; const p = v[k]; put(q, (q - p) * (q - p) + f[p]); }
  }
  // What a rule that follows paths reads, for an n x n grid whose first cell is (ox, oy) on the whole surface and
  // which has `fine` cells to a layout cell (`period` layout cells = one photo = 1,024 pixels): for every cell, how
  // close the nearest path is, within 16 pixels and within two cells of this grid (each less a half, as the rule
  // reads them). The paths are drawn into a grid of `texel`-pixel squares (1 pixel, or a quarter of a cell if that
  // is more), distances measured there and averaged over each cell. tile: areas across before the surface repeats.
  function pathField(st, ox, oy, n, fine, period, salt, tile) {
    const px = 1024 / (period * fine), texel = Math.max(1, px / 4), per = Math.round(px / texel), reach = 40, edge = Math.ceil(reach / texel);
    const N = n * per + 2 * edge, mark = new Uint8Array(N * N), x0 = ox * px - edge * texel, y0 = oy * px - edge * texel;
    const far = 4 * Math.max(st[1], st[2], st[3], st[4], st[5]) + STEP + reach;        // no path reaches further than this from where it starts
    const lo = v => Math.floor((v - far) / 1024), hi = v => Math.floor((v + N * texel + far) / 1024), wrap = v => tile > 0 ? ((v % tile) + tile) % tile : v;
    for (let j = lo(y0); j <= hi(y0); j++) for (let i = lo(x0); i <= hi(x0); i++) {
      const dy = (j - wrap(j)) * 1024, dx = (i - wrap(i)) * 1024;
      for (const path of areaPaths(st, wrap(i), wrap(j), salt)) {
        let py = 0, pxx = 0;
        for (let t = 0; t < path.length; t++) {
          const y = path[t][0] + dy, x = path[t][1] + dx;
          for (const [a, b] of t ? [[(y + py) / 2, (x + pxx) / 2], [y, x]] : [[y, x]]) {   // the point, and the one half-way from the last, so the line has no gaps
            const r = Math.floor((a - y0) / texel), c = Math.floor((b - x0) / texel);
            if (r >= 0 && r < N && c >= 0 && c < N) mark[r * N + c] = 1;
          }
          py = y; pxx = x;
        }
      }
    }
    const d = distanceField(mark, N, edge), out = new Float32Array(n * n * 4);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      let sum = 0;
      for (let b = 0; b < per; b++) for (let a = 0; a < per; a++) sum += d[(edge + y * per + b) * N + edge + x * per + a];
      const dist = sum / (per * per) * texel;
      out[(y * n + x) * 4] = Math.min(Math.max(1 - dist / 16, 0), 1) - 0.5;
      out[(y * n + x) * 4 + 1] = Math.min(Math.max(1 - dist / (2 * px), 0), 1) - 0.5;
    }
    return out;
  }
  function pathTexture(rule, ox, oy, n, fine, seed, tile, often) {   // pathField as a texture the step shader reads cell by cell; often: paths per area against the file's number
    const tex = gl.createTexture(), st = rule.paths.slice(); st[0] = Math.round(st[0] * often);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, n, n, 0, gl.RGBA, gl.FLOAT, pathField(st, ox, oy, n, fine, rule.period, (7919 * seed + 311) | 0, tile));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    return tex;
  }
  const usePaths = (p, tex) => { gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(U(p, "pathmap"), 6); };

  // ---------- an endless surface, grown piece by piece ----------
  // With "Endless" the flat view has no edge. The surface is cut into pieces one photo wide, and a piece is
  // grown the first time it comes into view. A cell's start noise, its variation-map colour and every step's
  // update lottery depend only on where the cell is on the whole surface, and each piece is grown with a
  // margin as wide as the number of steps (a change travels one cell per step). What is kept of a piece is
  // therefore exactly what one enormous grid would have grown there, and neighbours meet without a seam.
  const PIECE = 64;                                // layout cells in a piece
  function hash(x, y, k) {                         // a number in 0..1 that depends only on the three whole numbers
    let h = (Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(k, 1274126177)) >>> 0;
    h = Math.imul(h ^ (h >>> 13), 2246822519) >>> 0; h = Math.imul(h ^ (h >>> 15), 3266489917) >>> 0;
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }
  // The variation map for map cells x0..x0+n-1, y0..y0+n-1 of the endless surface: the same smoothed noise as
  // macroMap, but from position alone, and turned into colours by how likely each value is instead of by
  // ranking a whole finite map (over a large area the colours come out in the same proportions).
  function macroPiece(rule, x0, y0, n, seed) {
    const kern = sigma => { const r = Math.ceil(3 * sigma), k = []; for (let j = -r; j <= r; j++) k.push(Math.exp(-j * j / (2 * sigma * sigma))); return k; };
    const kx = kern(rule.blur[1]), ky = kern(rule.blur[0]), rx = (kx.length - 1) / 2, ry = (ky.length - 1) / 2;
    const W = n + 2 * rx, H = n + 2 * ry, raw = new Float32Array(W * H), mid = new Float32Array(n * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const gx = x0 - rx + x, gy = y0 - ry + y;
      raw[y * W + x] = Math.sqrt(-2 * Math.log(1 - hash(gx, gy, 2 * seed + 1))) * Math.cos(6.2832 * hash(gx, gy, 2 * seed + 2));
    }
    for (let y = 0; y < H; y++) for (let x = 0; x < n; x++) { let v = 0; for (let j = 0; j < kx.length; j++) v += kx[j] * raw[y * W + x + j]; mid[y * n + x] = v; }
    const spread = Math.sqrt(kx.reduce((a, k) => a + k * k, 0) * ky.reduce((a, k) => a + k * k, 0));
    const np = rule.palette.length / 3, pal = [];
    for (let i = 0; i < np; i++) pal.push([rule.palette[i], rule.palette[np + i], rule.palette[2 * np + i]]);
    pal.sort((a, b) => a[0] + a[1] + a[2] - b[0] - b[1] - b[2]);
    const data = new Float32Array(n * n * 4);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      let v = 0; for (let j = 0; j < ky.length; j++) v += ky[j] * mid[(y + j) * n + x];
      const z = v / spread / Math.SQRT2, t0 = 1 / (1 + 0.3275911 * Math.abs(z));   // share of values below this one (normal curve)
      const erf = 1 - (((((1.061405429 * t0 - 1.453152027) * t0) + 1.421413741) * t0 - 0.284496736) * t0 + 0.254829592) * t0 * Math.exp(-z * z);
      const t = 0.5 * (1 + (z < 0 ? -erf : erf)) * (pal.length - 1), lo = Math.min(Math.floor(t), pal.length - 1), hi = Math.min(lo + 1, pal.length - 1), w = t - lo;
      for (let c = 0; c < 3; c++) data[(y * n + x) * 4 + c] = (pal[lo][c] * (1 - w) + pal[hi][c] * w) / 255 - 0.5;
    }
    const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, n, n, 0, gl.RGBA, gl.FLOAT, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    return { size: n, T: 1, cur: 0, bufs: [{ tex: [tex], fbo: null }] };
  }
  // Grow piece (px, py) of the endless surface: `cells` layout cells across, with `quality` doublings and the
  // variation `seed`; maps: true grows normal and roughness too. Progress, pauses and cancelling as in grow.
  // Returns { img, maps } (bake's textures; maps null unless asked for), or null if cancelled.
  // The maps rule reads the finished colour, so for a lit piece the colour is grown over a wider margin: far
  // enough that the relief inside the piece is what one enormous surface would have had there (a cascading
  // maps rule starts on the colour shrunk several times, where its steps reach further).
  // A material's one-pass stages (a per-cell colour decoder for the last doubling or two, a maps decoder for the
  // maps' last level) are used as in a whole texture, when exactly their size is asked for. A one-pass stage has no
  // steps, so it needs no margin of its own: only the cell beside each cell it reads, which the level below always has.
  async function piece(mat, px, py, { quality: q = 3, seed = 1, often = 1, maps: lit = false, cells = PIECE, onProgress = null, cancelled = null, budget = BUDGET } = {}) {
    const { M, progs, decode: D, mapsDecode: MD } = mat, lay = M.rules[0], ref = M.rules[1], rand = rng(seed * 7919 + 17);
    const mi = lit ? mapsRule(M) : -1, mr = mi > 0 ? M.rules[mi] : null, top = Math.max(q - 1, 0), first = mr && mr.cascade ? 0 : top;
    const dec = M.decoder && M.decoder.kind && ref.levels && q === M.decoder.level + Math.log2(M.decoder.scale) ? M.decoder : null;
    const mdec = mr && mr.cascade && M.mapsDecoder && top > 0 && q === M.mapsDecoder.level ? M.mapsDecoder : null;
    let extra = 0;                                   // colour needed beyond the piece, in finest cells
    if (mr) { let m = mdec ? 2 : mr.steps; for (let k = top; k > first; k--) m = Math.ceil(m / 2) + 1 + mr.steps; extra = m << (top - first); }
    // which cells each level has to grow, coarsest first: the piece plus its margin, then whatever that reads from below
    const G = [];
    let o = [px * cells * (1 << q) - extra, py * cells * (1 << q) - extra], n = (cells << q) + 2 * extra;
    const whole = { o, n };                          // the colour a lit piece reads: the piece and `extra` all round
    for (let l = q; l >= 0;) {
      const one = dec && l === q, pad = one ? 0 : (l ? ref : lay).steps;
      const k = one ? dec.scale : l ? 2 : lay.scale;   // cells of this level under one cell of the level it reads
      const g = { l, one, k, o: [o[0] - pad, o[1] - pad], n: n + 2 * pad, pad };
      G.unshift(g);
      o = g.o.map(v => Math.floor(v / k) - 1); n = Math.ceil(g.n / k) + 3;
      l = one ? dec.level : l - 1;
    }
    const fin = G[G.length - 1];
    let prev = lay.gchn ? macroPiece(lay, o[0], o[1], n, seed) : null, prevO = o, prevN = n;
    let total = G.reduce((a, g) => a + g.n * g.n * (g.one ? 2 : g.pad), 0), done = 0;
    for (let k = first; mr && k <= top; k++) total += (whole.n >> (top - k)) ** 2 * (mdec && k === top ? 1 : mr.steps * 0.5);   // the maps rule is about half the work per cell
    const tick = async grids => {                    // let the page breathe; false if the piece is no longer wanted
      if (onProgress) onProgress(done / total);
      await new Promise(requestAnimationFrame);
      if (!cancelled || !cancelled()) return true;
      grids.forEach(freeGrid); return false;
    };
    for (const g of G) {
      const l = g.l, k = g.k;
      if (g.one) {                                   // the last doubling(s) in one pass, from the state of the grid below
        const grid = makeGrid(g.n, 1);
        cellDecode(grid, D, prev, rand() * 100, prevO, [g.o[0] - k * prevO[0], g.o[1] - k * prevO[1]]);
        done += 2 * g.n * g.n;
        freeGrid(prev); prev = grid; prevO = g.o; prevN = g.n;
        if (budget !== Infinity && !await tick([prev])) return null;   // with no budget nothing pauses, here as in the steps
        continue;
      }
      const rule = l ? ref : lay, P = progs[l ? 1 : 0], lv = [0, 0, 0, 0];
      if (l) lv[Math.min(l - 1, ref.levels - 1)] = 1;
      const grid = makeGrid(g.n, rule.chn / 4);
      const place = p => { gl.uniform4f(U(p, "gmap"), g.o[0] - k * prevO[0], g.o[1] - k * prevO[1], 1 / (k * prevN), 1 / (k * prevN)); gl.uniform2i(U(p, "org"), g.o[0], g.o[1]); };
      const start = p => { gl.uniform1f(U(p, "guided"), prev ? 1 : 0); gl.uniform1f(U(p, "noise"), rule.noise); gl.uniform1f(U(p, "seed"), rand() * 100); place(p); };
      if (l > 1 && ref.carryUp) pass(grid, P.up, prev, start, prev); else pass(grid, P.seed, prev, start);
      const perFrame = Math.max(1, Math.floor(budget / (g.n * g.n)));
      const cracks = rule.paths ? pathTexture(rule, g.o[0], g.o[1], g.n, 1 << l, seed, 0, often) : null;
      for (let i = 0; i < rule.steps; i++) {
        pass(grid, P.step, prev, p => { if (cracks) usePaths(p, cracks); gl.uniform1f(U(p, "seed"), rand() * 100); gl.uniform4fv(U(p, "level"), lv); gl.uniform1f(U(p, "gflat"), 0); gl.uniform1i(U(p, "fine"), 1 << l); place(p);
          if (rule.spots.length) { gl.uniform1i(U(p, "sshare"), Math.min(256, Math.round(rule.spotShare * often))); gl.uniform1i(U(p, "ssalt"), (7919 * seed + 101) | 0); gl.uniform1i(U(p, "stile"), 0); gl.uniform1f(U(p, "swrap"), 0); }
          if (rule.joints) { gl.uniform1i(U(p, "jsalt"), (7919 * seed + 211) | 0); gl.uniform1i(U(p, "jtile"), 0); }
          if (rule.cells) { gl.uniform1i(U(p, "csalt"), (7919 * seed + 523) | 0); gl.uniform1i(U(p, "ctile"), 0); }
          if (rule.slabs) { gl.uniform1i(U(p, "bsalt"), (7919 * seed + 733) | 0); gl.uniform1i(U(p, "btile"), 0); }
          if (rule.blobs) { gl.uniform1i(U(p, "osalt"), (7919 * seed + 839) | 0); gl.uniform1i(U(p, "otile"), 0); } });
        done += g.n * g.n;
        if (i % perFrame === perFrame - 1 && !await tick([grid, prev])) { gl.deleteTexture(cracks); return null; }
      }
      gl.deleteTexture(cracks);
      freeGrid(prev); prev = grid; prevO = g.o; prevN = g.n;
    }
    const clampEdges = t => { gl.bindTexture(gl.TEXTURE_2D, t.tex); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE); return t; };
    const out = { img: clampEdges(bake(prev, [0.5, 0.5, 0.5, 0], fin.pad + extra)), maps: null };
    if (!mr) { freeGrid(prev); return out; }
    // normal and roughness: the maps rule on the colour with its extra margin, read through an ordinary mipmapped texture
    const plain = bake(prev, [0.5, 0.5, 0.5, 0], fin.pad), guide = { cur: 0, bufs: [{ tex: [plain.tex] }] }, P = progs[mi];
    if (!mdec) { freeGrid(prev); prev = null; }      // a maps decoder reads the colour grid itself
    let below = null;
    for (let k = first; k <= top; k++) {             // a cascading rule works up from the colour shrunk to the coarsest level
      const sh = top - k, size = whole.n >> sh, at = [whole.o[0] >> sh, whole.o[1] >> sh], lv = [0, 0, 0, 0];
      lv[Math.min(k, mr.levels - 1)] = 1;
      if (mdec && k === top) {                       // the maps' last level in one pass: the maps state below, and the colour itself
        const grid = makeGrid(size, 1);
        pass(grid, MD, prev, p => { gl.uniform2i(U(p, "goff"), fin.pad, fin.pad); gl.uniform2i(U(p, "gsz"), prev.size, prev.size); gl.uniform1i(U(p, "gwrap"), 0); }, below);
        done += size * size;
        freeGrid(below); below = grid;
        continue;
      }
      const grid = makeGrid(size, mr.chn / 4), place = p => gl.uniform2i(U(p, "org"), at[0], at[1]);
      const start = p => { gl.uniform1f(U(p, "guided"), 0); gl.uniform1f(U(p, "noise"), mr.noise); gl.uniform1f(U(p, "seed"), rand() * 100); place(p); };
      if (below) { pass(grid, P.carry, null, start, below); freeGrid(below); } else pass(grid, P.seed, null, start);
      const perFrame = Math.max(1, Math.floor(budget / (size * size)));
      for (let i = 0; i < mr.steps; i++) {
        pass(grid, P.step, guide, p => { gl.uniform1f(U(p, "seed"), rand() * 100); gl.uniform4fv(U(p, "level"), lv); gl.uniform1f(U(p, "gflat"), 1); gl.uniform1i(U(p, "fine"), 2 << k); place(p); });
        done += size * size * 0.5;
        if (i % perFrame === perFrame - 1 && !await tick([grid, prev])) { freeTex(plain); freeTex(out.img); return null; }
      }
      below = grid;
    }
    out.maps = clampEdges(bake(below, [0.5, 0.5, 1, 1], extra));
    freeGrid(below); freeGrid(prev); freeTex(plain);
    return out;
  }

  // What a caller uses is the first line; the rest is the explorer page's way in to the same machinery (not a
  // promise to other callers: it changes with the page).
  return { gl, canvas, load, grow, piece, pixels, free: freeTex, PIECE,
    program, freeGrid, macroPiece, f, U, progBake, aniso, quad, mapsRule, freeTex };
}
