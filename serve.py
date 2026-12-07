"""The website, with uploads: explore materials and make new ones from your own images.

    python serve.py            then open http://127.0.0.1:8765

Every file in materials/ is listed. Uploading an image saves it to
data/uploads/ and runs make.py on it in the background, one job at a time.
A material can also be asked for in words: the description is matched against
the CC0 textures of Poly Haven and ambientCG (prompt.py), and the one picked
is fetched with its real maps and made the same way.
Only listens on this computer. NCA_SERVE_NO_TRAIN=1: jobs are accepted and
fail at once without training (for trying the page while the GPU is busy).
NCA_SERVE_ITERS=12,6,6 with NCA_DEVICE=cpu: a few steps of each training on
the CPU, to try the whole upload flow in half a minute (the material is noise).
"""
import base64
import io
import json
import os
import queue
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from PIL import Image

import prompt
from nca.data import heic_to_jpeg, is_heic, plan_sizes

PORT = 8765
MAX_UPLOAD = 40 * 1024 * 1024
LAYOUT_ITERS, REFINE_ITERS, MAPS_ITERS = (int(v) for v in os.environ.get("NCA_SERVE_ITERS", "4000,3000,3000").split(","))
jobs, todo = {}, queue.Queue()  # name -> {"state", "message"}


def label(name):
    return name.replace("_", " ").capitalize()


def materials():
    out = {}
    for f in sorted(os.listdir("materials")) if os.path.isdir("materials") else []:
        if f.endswith(".nca"):
            out[label(f[:-4])] = base64.b64encode(open(f"materials/{f}", "rb").read()).decode()
    return out


def last_iter(path):
    try:
        hits = re.findall(r"^it\s+(\d+)", open(path).read(), re.M)
        return int(hits[-1]) if hits else 0
    except OSError:
        return 0


def progress(name):
    """0..100 from the three training logs: layout, refine and maps take about 25%, 40% and 35% of the time."""
    a = min(1.0, last_iter(f"runs/logs/{name}_layout.log") / LAYOUT_ITERS)
    b = min(1.0, last_iter(f"runs/logs/{name}_refine.log") / REFINE_ITERS)
    c = min(1.0, last_iter(f"runs/logs/{name}_maps.log") / MAPS_ITERS)
    return round(100 * (0.25 * a + 0.4 * b + 0.35 * c))


NOTES = [  # what make.py decided about the photo (its log), in a visitor's words
    (r"the photo was taken at a slant", "The photo was taken at a slant; it was straightened first, from its own lines."),
    (r"using the largest even square, (\d+) px", "Only the most even part of the photo is used ({0} px across): the rest is lit differently or shows something else."),
    (r"may not be a picture of one surface at all", "This does not look like a picture of one surface (a scene, or several things in view): expect a poor result, and try a photo that one surface fills from edge to edge."),
    (r"no square of at least 0.4 of its width is even: using the middle as it is$", "The photo is uneven (a shadow, or more than one surface in view) and no large even part was found; the result may show it."),
    (r"regular pattern .*(exact lines|whole number)", "A regular pattern was found; its lines are kept straight."),
    (r"both rules are told where they are", "Brick joints were found and are laid out in bond."),
    (r"both rules are told where the lines are", "Slabs in courses were found; their joints are laid out afresh."),
    (r"shadows will be learned as part of the surface", "The photo was taken in hard light: its shadows become part of the material. A photo in shade or under cloud works better."),
    (r"no normal/roughness maps given", "Lighting maps are estimated from the photo."),
]


def notes(name):
    try:
        text = open(f"runs/logs/{name}_make.log").read()
    except OSError:
        return ""
    found = [(re.search(pattern, text, re.M), say) for pattern, say in NOTES]
    return " ".join(say.format(*m.groups()) for m, say in found if m)


def worker():
    while True:
        name, path, extra = todo.get()
        jobs[name] = {"state": "running", "message": ""}
        if os.environ.get("NCA_SERVE_NO_TRAIN"):
            jobs[name] = {"state": "failed", "message": "training is switched off on this server (NCA_SERVE_NO_TRAIN)"}
            continue
        os.makedirs("runs/logs", exist_ok=True)
        with open(f"runs/logs/{name}_make.log", "w") as log:
            r = subprocess.run([sys.executable, "make.py", path, "--name", name, "--layout-iters", str(LAYOUT_ITERS),
                                "--refine-iters", str(REFINE_ITERS), "--maps-iters", str(MAPS_ITERS)] + extra, stdout=log, stderr=subprocess.STDOUT)
        ok = r.returncode == 0 and os.path.exists(f"materials/{name}.nca")
        jobs[name] = {"state": "done" if ok else "failed", "message": "" if ok else open(f"runs/logs/{name}_make.log").read()[-400:]}


class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind="application/json", code=200):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            html = open("demo/template.html").read()
            html = html.replace("/*MODELS*/{}", json.dumps(materials())).replace("/*UPLOADS*/false", "true")
            html = html.replace("/*NCA_CORE*/", open("web/nca.js").read().replace("export function createNCA", "function createNCA"))   # the decoder, as scripts/build_demo.py writes it in
            if os.path.exists("demo/meshes.json"):
                html = html.replace("/*MESHES*/{}", open("demo/meshes.json").read())
            self.send(html.encode(), "text/html; charset=utf-8")
        elif url.path == "/api/status":
            self.send({"jobs": {n: j | {"percent": progress(n) if j["state"] == "running" else 0, "label": label(n), "notes": notes(n)}
                                for n, j in jobs.items()}})
        elif url.path == "/api/materials":
            self.send(materials())
        elif url.path == "/api/search":  # words -> the textures that fit them
            try:
                cat = prompt.catalogue()
            except Exception as e:
                return self.send({"error": f"Could not fetch the catalogue: {e}"}, code=502)
            found, unknown = prompt.search(parse_qs(url.query).get("q", [""])[0][:200], cat)
            self.send({"matches": [{"id": k, "name": cat[k].get("name", k), "score": round(s, 1)} for s, k in found], "unknown": unknown})
        elif url.path == "/api/thumb":  # a small picture of a texture, fetched once and kept
            k = parse_qs(url.query).get("id", [""])[0]
            if not re.fullmatch(r"[A-Za-z0-9_]{1,80}", k) or k not in prompt.catalogue():
                return self.send({"error": "not found"}, code=404)
            path = f"data/thumbs/{k}.jpg"
            if not os.path.exists(path):
                try:
                    im = Image.open(io.BytesIO(prompt.fetch(prompt.thumb_url(k)))).convert("RGB").resize((192, 192), Image.LANCZOS)
                except Exception:
                    return self.send({"error": "no picture"}, code=404)
                os.makedirs("data/thumbs", exist_ok=True)
                im.save(path, quality=85)
            self.send(open(path, "rb").read(), "image/jpeg")
        else:
            self.send({"error": "not found"}, code=404)

    def do_POST(self):
        url = urlparse(self.path)
        if url.path == "/api/make":  # a texture found by words: fetch its maps and make it as an upload is made
            k = parse_qs(url.query).get("id", [""])[0]
            if not re.fullmatch(r"[A-Za-z0-9_]{1,80}", k) or k not in prompt.catalogue():
                return self.send({"error": "No such texture."}, code=400)
            name = k.lower()[:40]
            while name in jobs or os.path.exists(f"materials/{name}.nca"):
                name += "_2"
            try:
                path = prompt.get_maps(k)
                top, levels = plan_sizes(path)
            except Exception as e:
                return self.send({"error": str(e)}, code=400)
            jobs[name] = {"state": "queued", "message": ""}
            todo.put((name, path, []))
            return self.send({"job": name, "label": label(name), "top": top, "levels": levels})
        if url.path != "/api/upload":
            return self.send({"error": "not found"}, code=404)
        size = int(self.headers.get("Content-Length", 0))
        if not 0 < size <= MAX_UPLOAD:
            return self.send({"error": "The file is empty or larger than 40 MB."}, code=400)
        data = self.rfile.read(size)
        raw = parse_qs(url.query).get("name", ["upload"])[0]
        name = re.sub(r"[^a-z0-9]+", "_", os.path.splitext(raw)[0].lower()).strip("_")[:40] or "upload"
        while name in jobs or os.path.exists(f"materials/{name}.nca"):
            name += "_2"
        os.makedirs("data/uploads", exist_ok=True)
        if is_heic(data[:16]):  # an iPhone photo: converted by macOS, since Pillow cannot read it
            raw_path, path = f"data/uploads/{name}.heic", f"data/uploads/{name}.jpg"
            open(raw_path, "wb").write(data)
            try:
                heic_to_jpeg(raw_path, path)
            except ValueError as e:
                return self.send({"error": str(e).capitalize() + "."}, code=400)
            finally:
                os.remove(raw_path)
        else:
            try:
                im = Image.open(io.BytesIO(data))
                im.verify()
                ext = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}[im.format]
            except Exception:
                return self.send({"error": "That file is not a JPEG, PNG, WebP or iPhone (HEIC) image."}, code=400)
            path = f"data/uploads/{name}.{ext}"
            open(path, "wb").write(data)
        try:
            top, levels = plan_sizes(path)
        except ValueError as e:
            os.remove(path)
            return self.send({"error": f"Too small: {e}."}, code=400)
        jobs[name] = {"state": "queued", "message": ""}
        todo.put((name, path, ["--cells"] if parse_qs(url.query).get("cells") == ["1"] else []))   # the visitor ticked "separate things"
        self.send({"job": name, "label": label(name), "top": top, "levels": levels})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    threading.Thread(target=worker, daemon=True).start()
    print(f"NCA materials: http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
