"""Append trained one-pass decoders to a material file (and take off any that are already there).

Usage: python scripts/add_decoder.py MATERIAL.nca OUT.nca [--colour DECODER_RUN] [--maps MAPS_DECODER_RUN]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from nca import export
from nca.decoder import Decoder, MapsDecoder

p = argparse.ArgumentParser()
p.add_argument("src")
p.add_argument("out")
p.add_argument("--colour")
p.add_argument("--maps")
p.add_argument("--bits", type=int, help="bits per weight the decoders are stored at (default: what each was trained for)")
a = p.parse_args()
blob, off = open(a.src, "rb").read(), 0
while off < len(blob) and blob[off : off + 3] not in (b"NCD", b"NCM"):
    off = export.unpack(blob, off)[1]
blob, note = blob[:off], []
if a.colour:
    info = json.load(open(f"runs/{a.colour}/run.json"))["info"]
    dec = Decoder(12, info["hidden"], info["scale"], info["noise"], info["layers"], info.get("kind", "pixel"))
    dec.load_state_dict(torch.load(f"runs/{a.colour}/model.pt", map_location="cpu"))
    rec = export.pack_decoder(dec, info["levels"], a.bits or info.get("bits", 8))
    blob += rec
    note.append(f"colour decoder {len(rec)} bytes (after {info['levels']} doublings, x{dec.scale}, {dec.kind})")
if a.maps:
    info = json.load(open(f"runs/{a.maps}/run.json"))["info"]
    dec = MapsDecoder(info["chn"], info["hidden"], info["layers"])
    dec.load_state_dict(torch.load(f"runs/{a.maps}/model.pt", map_location="cpu"))
    rec = export.pack_maps_decoder(dec, (info["top"] // 64).bit_length() - 1, a.bits or info.get("bits", 8))
    blob += rec
    note.append(f"maps decoder {len(rec)} bytes")
open(a.out, "wb").write(blob)
export.unpack_all(blob)
print(f"{a.out}: {len(blob)} bytes; " + "; ".join(note))
