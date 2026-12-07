"""Measure a material's photo for head joints again and write the six numbers into the material file as it
stands: for a change to what nca.paths.stored_joints measures that the rules need no new training for (they were
trained on the photo's own joints; the numbers only say how a decoder lays joints out afresh).

    python scripts/set_joints.py mossy_brick          (the photo is looked up in materials/refs.json)

The file before is kept as runs/before/NAME.nca.
"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nca import export
from nca.data import find_lines, whole_cycles
from nca.paths import find_joints, stored_joints

name = sys.argv[1]
photo = json.load(open("materials/refs.json"))[name.replace("_fast", "").replace("_tiny", "")]
path = f"materials/{name}.nca"
blob = open(path, "rb").read()
old = {tuple(r["model"].joints) for r in export.unpack_all(blob) if getattr(r["model"], "joints", None)}
if not old:
    sys.exit(f"{path}: no rule with joints")
keep, found = whole_cycles(photo)
lines = find_lines(photo, found)
segs, laid = find_joints(photo, lines)
if not laid:
    sys.exit(f"{path}: no joints found in {photo} now")
out, n = blob, 0
for o in old:
    new = bytes(stored_joints(laid, lines, o[5] & 1))
    if bytes(o[:5]) != new[:5]:
        sys.exit(f"{path}: the photo now measures {tuple(new)}, the file has {o}: more than the last number differs; train it again")
    n += out.count(bytes(o))
    out = out.replace(bytes(o), new)
got = [tuple(r["model"].joints) for r in export.unpack_all(out) if getattr(r["model"], "joints", None)]
want = {tuple(stored_joints(laid, lines, o[5] & 1)) for o in old}
if n != len(got) or set(got) != want:   # the six bytes also turned up among the weights: leave the file alone
    sys.exit(f"{path}: the record is not the only place its bytes occur ({n} places, {len(got)} rules); nothing written")
if out == blob:
    sys.exit(f"{path}: already {sorted(old)}")
os.makedirs("runs/before", exist_ok=True)
shutil.copy(path, f"runs/before/{name}.nca")
open(path, "wb").write(out)
print(f"{path}: {sorted(old)} -> {sorted(want)} in {n} rules")
