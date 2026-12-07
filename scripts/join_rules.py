"""Put a material file together from trained runs without retraining anything.

Usage: python scripts/join_rules.py OUT_NAME LAYOUT_RUN REFINE_RUN [MATERIAL_WITH_MAPS]

Writes materials/OUT_NAME.nca: the layout rule, the refine rule, and, if a
material is named, its maps rule (the rule with scale 1) unchanged. For trying a
new refine rule in the browser next to the published material.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nca import export

out, layout, refine = sys.argv[1:4]
blob = b"".join(open(f"runs/{r}/{r}.nca", "rb").read() for r in (layout, refine))
if len(sys.argv) > 4:
    src, off = open(f"materials/{sys.argv[4]}.nca", "rb").read(), 0
    while off < len(src):
        rule, end = export.unpack(src, off)
        if rule["scale"] == 1:
            blob += src[off:end]
        off = end
open(f"materials/{out}.nca", "wb").write(blob)
print(f"materials/{out}.nca: {len(blob)} bytes, {len(export.unpack_all(blob, 'cpu'))} rules")
