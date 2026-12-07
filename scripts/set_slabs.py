"""Measure a material's photo for slabs again and write the six bytes into the material file as it stands: for a
change to what nca.slabs.stored_slabs measures that the rules need no new training for (they were trained on the
photo's own lines; the six bytes only say how a decoder lays lines out afresh).

    python scripts/set_slabs.py pale_brick          (the photo is looked up in materials/refs.json)

The file before is kept as runs/before/NAME.nca.
"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nca import export
from nca.slabs import find_slabs, stored_slabs

name = sys.argv[1]
path = f"materials/{name}.nca"
blob = open(path, "rb").read()
old = {tuple(r["model"].slabs) for r in export.unpack_all(blob) if getattr(r["model"], "slabs", None)}
if len(old) != 1:
    sys.exit(f"{path}: {len(old)} different slab records, expected one")
old = bytes(old.pop())
segs, laid = find_slabs(json.load(open("materials/refs.json"))[name])
new = bytes(stored_slabs(laid))
if new == old:
    sys.exit(f"{path}: already {tuple(new)}")
n = blob.count(old)
out = blob.replace(old, new)
got = [tuple(r["model"].slabs) for r in export.unpack_all(out) if getattr(r["model"], "slabs", None)]
if n != len(got) or any(g != tuple(new) for g in got):   # the six bytes also turned up among the weights: leave the file alone
    sys.exit(f"{path}: the record is not the only place its bytes occur ({n} places, {len(got)} rules); nothing written")
os.makedirs("runs/before", exist_ok=True)
shutil.copy(path, f"runs/before/{name}.nca")
open(path, "wb").write(out)
print(f"{path}: {tuple(old)} -> {tuple(new)} in {n} rules")
