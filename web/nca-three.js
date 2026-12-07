// NCA materials in three.js. Not a dependency of the decoder: this file only turns what web/nca.js grows into
// three.js textures, and takes three.js from whoever calls it.
//
//   import * as THREE from "three";
//   import { createNCA } from "./nca.js";
//   import { ncaStandardMaterial } from "./nca-three.js";
//   const nca = createNCA();                                      // the decoder, on a hidden canvas of its own
//   const mat = nca.load(await (await fetch("materials/gravel_fast.nca")).arrayBuffer());
//   mesh.material = await ncaStandardMaterial(THREE, nca, mat, { seed: 3, repeat: 2 });
//
// The texture is grown in the decoder's own WebGL2 context, read back (4 MB for 1,024 px) and uploaded to three.js's
// context as ordinary textures: nothing is shared between the two, so it works with any renderer three.js has.
// `nca` may be the decoder (createNCA) or the decoder in a worker (createNCAWorker, web/nca-worker.js: the page
// does not stall while a texture grows); materials come from that same object's load().
//
// Run against three.js r170 (2026-12-05, web/example-three.html): the scene draws with no errors. Needs r152 or
// later (`colorSpace`). The normal map's direction, measured on brick: across a bed joint the grown map's green goes
// below the middle at the joint's upper edge and above it at the lower edge, as the photo's OpenGL-convention map
// does (green = up the picture); with the rows turned bottom-first that is +v, which is what three.js expects.

// A picture's rows from the top (what nca.pixels gives) as three.js wants a DataTexture: first row at v = 0, the
// bottom. Without this the picture is upside down and a normal map's green points the wrong way.
function bottomFirst(src, n) {
  const out = new Uint8Array(src.length), row = n * 4;
  for (let y = 0; y < n; y++) out.set(src.subarray(y * row, (y + 1) * row), (n - 1 - y) * row);
  return out;
}

// The grown pixels, rows from the top: from the decoder in a worker (web/nca-worker.js: it sends them), or from the
// decoder itself (grown here, read back, its textures freed).
async function pixelsOf(nca, viaWorker, here, size) {
  if (typeof nca.textures === "function") return viaWorker(nca);
  const t = await here(nca);
  if (!t) return null;
  const n = size || t.size, out = { size: n, colour: nca.pixels(t.img, n), maps: t.maps ? nca.pixels(t.maps, n) : null, seconds: t.seconds };
  nca.free(t.img); nca.free(t.maps);
  return out;
}

// Grow one texture set. options: what nca.grow takes (quality, area, seed, often, maps; default 1,024 px, one photo
// wide, all in one go) plus `repeat` (how many times the texture repeats across a mesh's 0..1 texture coordinates).
// Resolves to { map, normalMap, roughnessMap, size, seconds }; the two maps are null for a material without them.
export async function ncaTextures(THREE, nca, material, options = {}) {
  const { repeat = 1, ...grow } = options;
  const raw = await pixelsOf(nca, n => n.textures(material, grow),
                             n => n.grow(material, { quality: 4, area: 64, seed: 1, budget: Infinity, ...grow }));
  if (!raw) return null;                                     // cancelled
  const n = raw.size, colour = bottomFirst(raw.colour, n), maps = raw.maps ? bottomFirst(raw.maps, n) : null;
  const t = raw;
  const texture = (data, srgb) => {
    const x = new THREE.DataTexture(data, n, n, THREE.RGBAFormat, THREE.UnsignedByteType);
    x.wrapS = x.wrapT = THREE.RepeatWrapping;                // every finite NCA texture repeats at its edges
    x.repeat.set(repeat, repeat);
    x.magFilter = THREE.LinearFilter; x.minFilter = THREE.LinearMipmapLinearFilter; x.generateMipmaps = true;
    if (srgb) x.colorSpace = THREE.SRGBColorSpace;           // the colour is a photo's; the maps are plain numbers
    x.needsUpdate = true;
    return x;
  };
  for (let i = 3; i < colour.length; i += 4) colour[i] = 255;
  let normal = null, rough = null;
  if (maps) {                                                // the decoder keeps normal in rgb and roughness in alpha
    normal = new Uint8Array(maps); rough = new Uint8Array(maps.length);
    for (let i = 0; i < maps.length; i += 4) {
      normal[i + 3] = 255;
      rough[i] = rough[i + 1] = rough[i + 2] = maps[i + 3]; rough[i + 3] = 255;   // three.js reads roughness from green
    }
  }
  return { map: texture(colour, true), normalMap: normal && texture(normal, false), roughnessMap: rough && texture(rough, false), size: n, seconds: t.seconds };
}

// One piece of an endless surface as textures: piece (px, py) is one photo wide, meets its neighbours exactly and
// is the same whenever it is grown, so a floor of tiles, each wearing its own piece, never repeats. options: what
// nca.piece takes (quality, seed, often, maps, cells; default 1,024 px with maps). The textures do not repeat:
// lay tile (px, py) with px to the right and py towards the viewer (down the picture).
export async function ncaPieceTextures(THREE, nca, material, px, py, options = {}) {
  const set = { quality: 4, seed: 1, maps: true, cells: 64, budget: Infinity, ...options };
  const raw = await pixelsOf(nca, n => n.pieceTextures(material, px, py, options), n => n.piece(material, px, py, set), set.cells << set.quality);
  if (!raw) return null;
  const n = raw.size, colour = bottomFirst(raw.colour, n), maps = raw.maps ? bottomFirst(raw.maps, n) : null;
  const texture = (data, srgb) => {
    const x = new THREE.DataTexture(data, n, n, THREE.RGBAFormat, THREE.UnsignedByteType);
    x.wrapS = x.wrapT = THREE.ClampToEdgeWrapping;
    x.magFilter = THREE.LinearFilter; x.minFilter = THREE.LinearMipmapLinearFilter; x.generateMipmaps = true;
    if (srgb) x.colorSpace = THREE.SRGBColorSpace;
    x.needsUpdate = true;
    return x;
  };
  for (let i = 3; i < colour.length; i += 4) colour[i] = 255;
  let normal = null, rough = null;
  if (maps) {
    normal = new Uint8Array(maps); rough = new Uint8Array(maps.length);
    for (let i = 0; i < maps.length; i += 4) { normal[i + 3] = 255; rough[i] = rough[i + 1] = rough[i + 2] = maps[i + 3]; rough[i + 3] = 255; }
  }
  return { map: texture(colour, true), normalMap: normal && texture(normal, false), roughnessMap: rough && texture(rough, false), size: n };
}

// A MeshStandardMaterial wearing one grown texture set. options: as ncaTextures, plus `metalness` (default 0) and
// `normalScale` (default 1: the relief as the photo's maps had it).
export async function ncaStandardMaterial(THREE, nca, material, options = {}) {
  const { metalness = 0, normalScale = 1, ...rest } = options;
  const t = await ncaTextures(THREE, nca, material, rest);
  if (!t) return null;
  const m = new THREE.MeshStandardMaterial({ map: t.map, metalness, roughness: 1 });   // roughness 1: the map alone decides
  if (t.normalMap) { m.normalMap = t.normalMap; m.normalScale.set(normalScale, normalScale); }
  if (t.roughnessMap) m.roughnessMap = t.roughnessMap;
  m.userData.nca = { size: t.size, seconds: t.seconds, bytes: material.bytes };
  return m;
}
