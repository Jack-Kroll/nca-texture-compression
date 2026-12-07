"""Find the training runs behind a material file, and train a refine rule again the way a run was, with changes.

    python scripts/retrain_like.py which MATERIAL.nca
        prints the layout, refine and maps runs whose rules are in the file (matched byte for byte against
        runs/*/NAME.nca), with the photo and maps each was trained on
    python scripts/retrain_like.py refine RUN NEW_NAME [--steps 6 10 ...]      (or "show" for "refine": print only)
        runs train_refine.py with RUN's recorded settings (its run.json), the name changed and any further
        options given here taking the place of the recorded ones
"""
import glob
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nca import export

NOT_OPTIONS = {"tileable", "params", "steps_out", "train_seconds", "torch", "device", "bytes", "bytes_zlib"}
FLAGS = {"row_scales", "carry", "ridge_coherent", "adv_bounded"}   # on or off, no value


def which(path):
    blob, off, parts = open(path, "rb").read(), 0, []
    while off < len(blob):
        rule, end = export.unpack(blob, off)
        if rule.get("model") is not None:
            parts.append(("layout" if not parts else "maps" if rule["scale"] == 1 else "refine", blob[off:end]))
        off = end
    found = {}
    for f in glob.glob("runs/*/*.nca"):
        data = open(f, "rb").read()
        for kind, part in parts:
            if data == part and kind not in found:
                found[kind] = os.path.basename(os.path.dirname(f))
    return found


def command(run, name, extra):
    info = json.load(open(f"runs/{run}/run.json"))["info"]
    given = {a[2:].replace("-", "_") for a in extra if a.startswith("--")}
    cmd = [sys.executable, "train_refine.py"]
    for k, v in info.items():
        if k in NOT_OPTIONS or k in given or v is None or v == [] or k == "name":
            continue
        flag = "--" + k.replace("_", "-")
        if k in FLAGS:
            cmd += [flag] if v else []
        elif isinstance(v, (list, tuple)):
            cmd += [flag, *map(str, v)]
        else:
            cmd += [flag, str(v)]
    return cmd + ["--name", name] + extra


if __name__ == "__main__":
    if sys.argv[1] == "which":
        runs = which(sys.argv[2])
        maps = json.load(open(f"runs/{runs['maps']}/run.json"))["info"] if "maps" in runs else {}
        ref = json.load(open(f"runs/{runs['refine']}/run.json"))["info"]
        print(runs.get("layout", "-"), runs.get("refine", "-"), runs.get("maps", "-"), ref["image"], maps.get("normal", "-"), maps.get("rough", "-"))
    else:  # "refine" runs it; "show" only prints the command
        cmd = command(sys.argv[2], sys.argv[3], sys.argv[4:])
        print(" ".join(cmd), flush=True)
        if sys.argv[1] == "refine":
            sys.exit(subprocess.run(cmd).returncode)
