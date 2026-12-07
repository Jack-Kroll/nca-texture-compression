"""From words to a material: find the texture that fits a description among the CC0 textures of Poly Haven and
ambientCG and make a material from it.

    python prompt.py "old mossy brick wall"                 # the eight best matches, and results/prompt_matches.jpg
    python prompt.py "old mossy brick wall" --make          # fetch the best match's maps and run make.py on it
    python prompt.py "old mossy brick wall" --make --pick 3 --name garden_wall

This is retrieval, not generation: the words are matched against each texture's name, tags, categories and one-line
description, and the material is then grown from a real photograph with its real normal and roughness maps, exactly
as from an upload. It can only find what the two catalogues hold (856 Poly Haven textures and 2,047 ambientCG
materials on 2026-12-05; about two thirds of ambientCG's are built from photos in a material editor, not scanned).
They are fetched once from api.polyhaven.com and ambientcg.com and kept in data/ for a week. An ambientCG id is
written acg_NAME here (acg_Tiles069); its maps come as one zip of about 8 MB, of which three pictures are kept.
"""
import argparse
import io
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request
import zipfile

CATALOGUE = "data/polyhaven_textures.json"
ACG = "data/ambientcg_materials.json"
ACG_THUMB = "https://acg-media.struffelproductions.com/file/ambientCG-Web/media/thumbnail/256-JPG-242424"
AGENT = {"User-Agent": "texture-research-script"}
FILES = "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k"
STOP = set("a an the of with and in on for to some very that is are as at by from texture material surface".split())


def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r:
        return r.read()


def stale(path):
    return not os.path.exists(path) or time.time() - os.path.getmtime(path) > 7 * 86400


def ambientcg():
    """ambientCG's materials as a list of {id, name, category, tags, downloads}; [] if it cannot be reached and
    there is no copy from before."""
    if stale(ACG):
        try:
            out, off = [], 0
            while True:
                d = json.loads(fetch(f"https://ambientcg.com/api/v2/full_json?type=Material&limit=250&offset={off}&include=tagData,displayData"))
                got = d.get("foundAssets", [])
                out += [{"id": a["assetId"], "name": a.get("displayName") or a["assetId"], "category": a.get("displayCategory") or "",
                         "tags": a.get("tags", []), "downloads": a.get("downloadCount", 0)} for a in got]
                off += len(got)
                if not got or off >= d.get("numberOfResults", 0):
                    break
                time.sleep(1)
            if out:
                json.dump(out, open(ACG, "w"))
        except Exception as e:
            print(f"[prompt] ambientCG's list could not be fetched ({e})", file=sys.stderr)
    return json.load(open(ACG)) if os.path.exists(ACG) else []


def catalogue():
    """id -> {name, tags, categories, description, download_count}: Poly Haven's textures under their own ids,
    ambientCG's materials under acg_ID."""
    if stale(CATALOGUE):
        os.makedirs("data", exist_ok=True)
        data = fetch("https://api.polyhaven.com/assets?t=textures")
        json.loads(data)  # only kept if it is what it should be
        open(CATALOGUE, "wb").write(data)
    cat = {k: v for k, v in json.load(open(CATALOGUE)).items() if re.fullmatch(r"[A-Za-z0-9_]+", k)}
    for a in ambientcg():
        if re.fullmatch(r"[A-Za-z0-9]+", a["id"]):
            cat["acg_" + a["id"]] = {"name": a["name"], "tags": [t for t in a["tags"] if not t.isdigit() and t.lower() != a["id"].lower()],
                                     "categories": [a["category"]], "description": "", "download_count": a["downloads"]}
    return cat


def thumb_url(k):
    return f"{ACG_THUMB}/{k[4:]}.jpg" if k.startswith("acg_") else f"{FILES}/{k}/{k}_diff_1k.jpg"


def page(k):
    return f"ambientcg.com/a/{k[4:]}" if k.startswith("acg_") else f"polyhaven.com/a/{k}"


def stem(w):
    """mossy, moss -> moss; cracked, cracks -> crack; wooden -> wood: enough to match a tag to a word."""
    for end in ("ing", "ed", "en", "es", "s", "y"):
        if w.endswith(end) and len(w) - len(end) >= 3:
            return w[: -len(end)]
    return w


def words(text):
    return [stem(w) for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP]


def search(query, cat, most=8):
    """[(score, id)], best first. A word of the query counts by how rare it is in the catalogue and by where it is
    found: in the name 4, a tag or category 2, the description 1."""
    fields = {k: [(4, words(v.get("name", "") + " " + k.replace("_", " "))), (2, words(" ".join(v.get("tags", []) + v.get("categories", [])))),
                  (1, words(v.get("description", "")))] for k, v in cat.items()}
    q = list(dict.fromkeys(words(query)))
    seen = {w: sum(any(w in f for _, f in fs) for fs in fields.values()) for w in q}
    rare = {w: math.log((len(cat) + 1) / (seen[w] + 1)) for w in q}
    scored = []
    for k, fs in fields.items():
        s = sum(rare[w] * max([weight for weight, f in fs if w in f], default=0) for w in q)
        if s > 0:
            scored.append((s, cat[k].get("download_count", 0), k))
    return [(s, k) for s, _, k in sorted(scored, reverse=True)[:most]], [w for w in q if not seen[w]]


def sheet(found, cat, out="results/prompt_matches.jpg"):
    from PIL import Image, ImageDraw

    V, pad = 256, 6
    im = Image.new("RGB", (len(found) * (V + pad) + pad, V + 34 + 2 * pad), (22, 22, 22))
    d = ImageDraw.Draw(im)
    for i, (s, k) in enumerate(found):
        x = pad + i * (V + pad)
        try:
            thumb = Image.open(io.BytesIO(fetch(thumb_url(k)))).convert("RGB").resize((V, V), Image.LANCZOS)
            im.paste(thumb, (x, pad + 34))
        except Exception as e:  # a texture without a colour map under the usual name
            d.text((x, pad + 60), f"(no colour map: {type(e).__name__})", fill=(200, 120, 120))
        d.text((x, pad), f"{i + 1}. {cat[k].get('name', k)[:34]}", fill=(240, 240, 240))
        d.text((x, pad + 14), f"{k[:30]}  score {s:.1f}", fill=(170, 170, 170))
    os.makedirs("results", exist_ok=True)
    im.save(out, quality=88)
    return out


def get_maps(k):
    """The texture's colour, normal (OpenGL) and roughness at 1K, where make.py looks for them."""
    os.makedirs("data/reference", exist_ok=True)
    os.makedirs("data/pbr", exist_ok=True)
    paths = {"diff": f"data/reference/{k}.jpg", "nor_gl": f"data/pbr/{k}_normal.jpg", "rough": f"data/pbr/{k}_rough.jpg"}
    if k.startswith("acg_"):                      # one zip holds every map: three pictures are taken out of it in memory
        if not all(os.path.exists(p) for p in paths.values()):
            name = k[4:]
            try:
                z = zipfile.ZipFile(io.BytesIO(fetch(f"https://ambientcg.com/get?file={name}_1K-JPG.zip")))
            except Exception as e:
                raise ValueError(f"{k} could not be fetched ({e}); pick another match")
            inside = {os.path.basename(i.filename): i for i in z.infolist()}
            for kind, path in zip(("Color", "NormalGL", "Roughness"), paths.values()):
                info = inside.get(f"{name}_1K-JPG_{kind}.jpg")
                data = z.read(info) if info and info.file_size < 30e6 else b""
                if data[:2] == b"\xff\xd8":
                    open(path, "wb").write(data)
                elif kind == "Color":
                    raise ValueError(f"{k} has no colour map under the usual name; pick another match")
                else:
                    print(f"[prompt] no {kind} map for {k}: make.py will estimate it from the photo")
        return paths["diff"]
    for kind, path in paths.items():
        if not os.path.exists(path):
            try:
                open(path, "wb").write(fetch(f"{FILES}/{k}/{k}_{kind}_1k.jpg"))
            except Exception as e:
                if kind == "diff":
                    raise ValueError(f"{k} has no colour map under the usual name ({e}); pick another match")
                print(f"[prompt] no {kind} map for {k}: make.py will estimate it from the photo")
    return paths["diff"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("words")
    p.add_argument("--make", action="store_true", help="fetch the pick's maps and run make.py on it")
    p.add_argument("--pick", type=int, default=1, help="which match to make (1 = best)")
    p.add_argument("--name", help="the material's name (default: the texture's)")
    p.add_argument("--no-sheet", action="store_true")
    p.add_argument("--decoders", action="store_true", help="with --make: also the fast-decoding file (make.py --decoders)")
    a = p.parse_args()
    cat = catalogue()
    found, unknown = search(a.words, cat)
    if unknown:
        print(f"[prompt] no texture mentions: {', '.join(unknown)}")
    if not found:
        raise SystemExit("[prompt] nothing in the catalogue matches")
    for i, (s, k) in enumerate(found):
        print(f"{i + 1}. {k:34s} {s:5.1f}  {(cat[k].get('description') or ', '.join(cat[k].get('tags', [])))[:90]}")
    if not a.no_sheet:
        print("[prompt]", sheet(found, cat))
    if a.make:
        k = found[a.pick - 1][1]
        try:
            photo = get_maps(k)
        except ValueError as e:
            raise SystemExit(f"[prompt] {e}")
        print(f"[prompt] making a material from {k} ({cat[k].get('name', k)}, CC0, {page(k)})", flush=True)
        sys.exit(subprocess.call([sys.executable, "make.py", photo, "--name", a.name or k] + (["--decoders"] if a.decoders else [])))
