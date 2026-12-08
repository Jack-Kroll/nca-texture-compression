# NCA Texture Compression

A surface material stored as about 15 KB of rules and no image. A small decoder grows the texture from those
rules on the GPU: colour, a normal map and a roughness map, at whatever size you ask for, seamless, and as wide
as you like without ever repeating. The rules are learned from one photograph in about 40 minutes on a laptop.

![Thirty-two materials, each grown from its file and lit](docs/gallery.jpg)

*The 32 materials in `materials/`, each grown from its own file: 509 KB for all of them together. The same
colour, normal and roughness maps as 1,024-pixel JPEGs come to about 0.9 MB for each one.*

**[Try it in the browser](https://jack-kroll.github.io/nca-texture-compression/)**: a flat view to pan and zoom
(including an endless surface that grows as you move) and a small 3D scene whose objects you can re-cover.
It needs WebGL2 and nothing else.

By Jack Kroll. More projects at [jackish.com](https://jackish.com).

## Using it

**In a web page.** `web/nca.js` is the decoder as one ES module with no dependencies. `web/README.md` has the
whole API; `web/nca-three.js` gives three.js textures and `web/nca-worker.js` runs it off the main thread.

```js
import { createNCA } from "./web/nca.js";

const nca = createNCA();
const mat = nca.load(await (await fetch("materials/brick.nca")).arrayBuffer());   // 17 KB
const t = await nca.grow(mat, { quality: 4, seed: 1 });   // 1,024 x 1,024 px; t.img and t.maps are WebGL textures
```

**Making a material from your own photo**, or from a few words (which looks for a matching CC0 texture on Poly
Haven or ambientCG and learns from that):

```sh
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python make.py my_wall.jpg --name my_wall      # about 40 min on an Apple M5; writes materials/my_wall.nca
.venv/bin/python make.py my_wall.jpg --plan              # only say what it finds in the photo and would do
.venv/bin/python prompt.py "old mossy brick wall" --make
.venv/bin/python serve.py                                # the explorer with an upload box, at http://127.0.0.1:8765
```

`make.py` looks at the photo first and says what it decides: whether it tiles, whether it was taken at a slant
(it straightens it), whether it has a regular pattern, brick joints or slabs in courses (those are laid out by
formula so that lines stay straight), whether the light is hard, and whether the picture is one surface at all.

**Building the explorer page yourself:** `sh scripts/build_site.sh` writes `demo/index.html`, one
self-contained file with no libraries.

**Checking that it works** without training anything: `.venv/bin/python tests/test_materials.py` reads every
material file, grows a few and checks the layouts that are worked out by formula. About a minute on a CPU.

## How it works

A material file holds three small rules. Each is a cellular automaton: a grid of cells that all run the same
tiny network and look only at their neighbours.

1. **Layout rule**: grows the large features (cracks, patches, courses) on a coarse grid of 64 x 64 cells.
2. **Refine rule**: doubles the resolution and adds the detail that belongs at the new scale. Applied one to four
   times it gives 128 to 1,024 pixels of the same pattern.
3. **Maps rule**: reads the finished colour and grows a normal map and a roughness map.

Some things a rule like that cannot do: keep a line straight across a wall, close the outline of a pebble,
count bricks. Those are worked out by a few lines of ordinary code from a handful of numbers in the file, the
same sums in the PyTorch decoder (`nca/render.py`) and the WebGL2 one (`web/nca.js`), and handed to the rules
as extra inputs. The file format is described at the top of `nca/export.py`.

## What it does not do well

- Fine structure is softer than in the photos: hairline cracks, crisp outlines.
- A photo taken in hard sun keeps its shadows as part of the material. `make.py` says so; it does not fix it.
- A wall whose joints are hidden (painted brick) gets its courses right and its bricks too long.
- A repeated ornament (a damask, wallpaper) is not learned.
- A few large one-off shapes (scars on bark) only work when asked for with `--blobs`.
- Training is slow, and has only been run on Apple silicon and on a CPU.

## Where things are

| | |
| --- | --- |
| `materials/` | the material files (`.nca`); `_fast` files decode three to six times as fast for about 6 KB more, `_tiny` files are about 4 KB and rougher |
| `nca/` | the library: model, file format, decoder, and what is found in a photo (patterns, joints, slabs, slant, light) |
| `make.py`, `train*.py` | from a photo to a material; `prompt.py` from words; `serve.py` the local website |
| `web/` | the WebGL2 decoder as a module, a three.js adapter, a worker, two example pages |
| `demo/` | the explorer page's source (`template.html`) and the 3D scene's meshes |
| `scripts/` | the steps `make.py` runs, the page build, and a few tools |
| `tests/` | checks that need no training and no photos |

Photos are not in the repository. `sh scripts/fetch_textures.sh` downloads the CC0 ones the materials were
learned from, from Poly Haven, into `data/`.

## References

- [Self-Organising Textures](https://distill.pub/selforg/2021/textures/)
- [μNCA: Ultra-Compact Neural Cellular Automata](https://arxiv.org/abs/2111.13545)
- [NVIDIA Neural Texture Compression](https://research.nvidia.com/publication/2023-08_random-access-neural-compression-material-textures)
- [RTXNTC](https://github.com/NVIDIA-RTX/RTXNTC)

Also relevant: [Neural Cellular Automata: From Cells to Pixels](https://arxiv.org/abs/2506.22899) (NCA on a coarse grid plus a small decoder for high resolution).

## Credits

Reference photos and the 3D scene's models are CC0 assets from [Poly Haven](https://polyhaven.com). A few materials (clean brick, pebbles, aspen bark, sandstone wall) are made from ordinary photographs on Wikimedia Commons, CC0 or public domain; which file each came from is in `materials/photo_sources.json`. Models (geometry only, simplified by `scripts/build_meshes.py`): dead tree trunk by Rob Tuytel, boulder 01 by Rico Cilliers, rock 07 by Jenelle van Heerden, concrete road barrier 02 by Amal Kumar, barrel 03 by Serhii Khromov.

## Licence

[MIT](LICENSE) for the code and the material files. The photographs the materials were learned from are CC0 or public domain and are not in the repository.
