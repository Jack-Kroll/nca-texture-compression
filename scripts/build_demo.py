"""Embed material files into the website.

Usage: python scripts/build_demo.py "Label=path/to/file.nca" ... [-o demo/index.html] [--bare]

The page is demo/template.html with the materials, the scene's models and the decoder (web/nca.js) written in.

--bare writes just the title, styles, markup and script, without the html/head/body
wrapper and without the PNG download button, for hosts that wrap the page themselves
and block downloads.
"""
import argparse
import base64
import json
import re

p = argparse.ArgumentParser()
p.add_argument("models", nargs="+", help='"Label=path.nca"')
p.add_argument("-o", "--out", default="demo/index.html")
p.add_argument("--bare", action="store_true")
a = p.parse_args()

models = {}
for item in a.models:
    label, path = item.split("=", 1)
    models[label] = base64.b64encode(open(path, "rb").read()).decode()
html = open("demo/template.html").read().replace("/*MODELS*/{}", json.dumps(models))
# the decoder is a module of its own (web/nca.js); the page gets it written in, so it stays one file with no imports
html = html.replace("/*NCA_CORE*/", open("web/nca.js").read().replace("export function createNCA", "function createNCA"))
html = html.replace("/*MESHES*/{}", open("demo/meshes.json").read())   # the 3D scene's models
if a.bare:
    html = html.replace('<button id="save">Download PNG</button>', '<button id="save" hidden>Download PNG</button>')
    title = re.search(r"<title>.*?</title>", html, re.S).group(0)
    style = re.search(r"<style>.*?</style>", html, re.S).group(0)
    body = re.search(r"<body>(.*)</body>", html, re.S).group(1)
    html = f"{title}\n{style}\n{body}"
open(a.out, "w").write(html)
print(f"wrote {a.out}: {len(models)} materials, {len(html) / 1024:.0f} KB")
