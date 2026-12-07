# The decoder as a module

`web/nca.js` grows textures from `.nca` material files on the GPU. It is one ES module with no dependencies,
and it is the same code the explorer page runs: `scripts/build_demo.py` writes this file into
`demo/template.html` when the page is built, so the page stays a single self-contained file.

```js
import { createNCA } from "./nca.js";

const nca = createNCA();                                    // a hidden WebGL2 canvas of its own
const mat = nca.load(await (await fetch("materials/gravel_fast.nca")).arrayBuffer());
const t = await nca.grow(mat, { quality: 4, area: 64, seed: 1 });   // 1,024 x 1,024 px, repeats at its edges
const colour = nca.pixels(t.img);                           // Uint8Array, RGBA, t.size * t.size * 4
const maps = nca.pixels(t.maps);                            // normal in rgb, roughness in alpha
nca.free(t.img); nca.free(t.maps);
```

`web/example.html` does this and shows colour, normal and roughness on three canvases. Serve the repository's
root (`python -m http.server`) and open `web/example.html`, or `web/example.html?file=../materials/brick_fast.nca&seed=2`.

## API

- `createNCA(target, { attributes, onError, budget })`: `target` is a canvas, a WebGL2 context, or nothing (a
  canvas is made). `attributes` go to `getContext`. `onError(message)` is called before an error is thrown.
  `budget` is how many cells are grown per frame before a pause (default 12 million).
- `nca.load(data)`: a material from a file's bytes (`ArrayBuffer`, `Uint8Array`) or the same as base64 text.
  `material.bytes` is the file's size, `material.M` the parsed rules. Shaders are compiled on first use
  (`material.compile()` does it at once).
- `nca.grow(material, { quality = 3, area = 64, seed = 1, often = 1, maps = true, onProgress, cancelled, budget, timed })`
  resolves to `{ size, img, maps, seconds, stages }`, or `null` if `cancelled()` returned true at a pause.
  The texture is `area << quality` pixels across: `area` is in layout cells (64 = as wide as the photo, 128 = two
  photos wide and all of it new), `quality` is the number of doublings (4 = 1,024 px for an area of 64).
  `seed` picks the variation. `often` scales how often a material's one-off features (a knot) turn up.
  `maps: false` leaves normal and roughness out. `onProgress(share)` is called before each pause.
  `timed: true` waits for the GPU after each stage and fills `stages` with their times.
- `nca.piece(material, px, py, { quality = 3, seed = 1, often = 1, maps = false, cells = 64, onProgress, cancelled, budget })`
  resolves to `{ img, maps }`: piece (`px`, `py`) of an endless surface, `cells << quality` pixels across.
  Neighbouring pieces meet exactly, and a piece is the same whenever it is grown.
- `nca.pixels(texture)`: the texture's bytes, RGBA, a row at a time from the top of the picture.
- `nca.free(texture)`: delete a texture that `grow` or `piece` returned.
- `nca.gl`, `nca.canvas`: the context and canvas in use. `img.tex` and `maps.tex` are `WebGLTexture`s in it,
  mipmapped, 8 bits a channel.

The object has more on it (`program`, `macroPiece`, …): that is the explorer page's way in to the same
machinery and changes with the page.

## Off the main thread

`web/nca-worker.js` runs the same decoder in a Web Worker, so a page that is drawing does not stand still while
a texture grows:

```js
import { createNCAWorker } from "./nca-worker.js";

const nca = createNCAWorker();
const mat = await nca.load(await (await fetch("materials/gravel_fast.nca")).arrayBuffer());
const t = await nca.textures(mat, { quality: 4, seed: 1 });        // { size, colour, maps, seconds }: Uint8Arrays, rows from the top
const p = await nca.pieceTextures(mat, 3, -2, { quality: 4 });     // piece (3, -2) of the endless surface
```

`web/nca-three.js` takes this object wherever it takes the decoder. Measured in `web/example-three.html` (29
texture sets of 1,024 px; a training job on the same GPU, so the totals are not timings to quote): the page's
longest pause was 407 ms growing on its own thread and 27 ms with `?worker`, for the same total time and the
same bytes (a texture and an endless piece compared byte for byte, colour and maps: no difference). Needs module
workers and OffscreenCanvas with WebGL2.

## What a caller gets, and limits

- Textures live in the module's own WebGL2 context. To use them in another renderer, read them with `pixels`
  and upload the bytes there (4 MB per 1,024-px texture). Handing the module a context that something else
  also draws with is possible (a context made elsewhere and passed in grows the same bytes), but it leaves the framebuffer, viewport, program, active texture and vertex
  attribute 0 as it last set them.
- The saving is in the download, not on the GPU. What is grown is plain RGBA, 8 bits a channel: 5.6 MB for a
  1,024-px texture with its mipmaps, 11 MB for colour and maps, 17 MB for the three textures three.js wants
  (roughness is a texture of its own there). A KTX2 texture stays compressed on the GPU, about 1.4 MB a map.
  The downloads side by side: the demo scene's five materials are 2.4 MB as
  KTX2 (ETC1S), 2.4 MB as AVIF, 4.4 MB as JPEG.
- Needs WebGL2 and rendering to float textures (`EXT_color_buffer_float` or `EXT_color_buffer_half_float`).
- `createNCA` runs on the main thread. Pauses are `requestAnimationFrame`, which a hidden tab does not run; with
  `budget: Infinity` there are no pauses and the page waits until the texture is done (about 0.1 s for a
  fast-decoding material at 1,024 px on an M5). `createNCAWorker` (above) avoids both.
- A material's one-pass stages (the "fast" files) are used only at the size they were trained for: 1,024 px per
  photo width, `quality: 4`. At other qualities the same file is grown step by step.
- Checked in one browser on one machine (a Chromium-based browser, Apple M5). The same settings give
  the same bytes there on every run; nothing says they do across GPUs.

## three.js

`web/nca-three.js` turns a grown texture set into three.js textures and a `MeshStandardMaterial`
(`ncaTextures`, `ncaStandardMaterial`). It takes three.js from the caller, so the decoder still has no dependency:

```js
import * as THREE from "three";
import { createNCA } from "./nca.js";
import { ncaStandardMaterial } from "./nca-three.js";

const nca = createNCA();
const mat = nca.load(await (await fetch("materials/gravel_fast.nca")).arrayBuffer());
mesh.material = await ncaStandardMaterial(THREE, nca, mat, { seed: 3, repeat: 2 });
```

`ncaPieceTextures(THREE, nca, material, px, py, options)` gives one piece of an endless surface the same way: a
floor of tiles, each wearing its own piece, never repeats.

`web/example-three.html` is a small scene made this way (a wall, a ball, a log and a rock on a floor of 25 endless
pieces: five material files, 109 KB in all). Serve the repository's root and open it; it takes three.js from unpkg
(0.170.0), or from wherever `?three=` says.

Run against three.js r170 on 2026-12-05 in one browser on one machine: the scene draws, no errors. The direction
of the normal map follows from the row order (worked out in `nca-three.js`), and has not been measured against a
reference renderer.
