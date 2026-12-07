#!/bin/sh
# Rebuild the explorer page from materials/: one entry a material, its ordinary file.
#   scripts/build_site.sh   -> demo/nca-materials.html (bare: for hosts that wrap the page themselves)
#                              demo/index.html (complete, self-contained: open it or upload it anywhere)
cd "$(dirname "$0")/.."
label() { echo "$1" | sed 's/_/ /g' | awk '{print toupper(substr($0,1,1)) substr($0,2)}'; }
set --
# the first ten were what the method was built on; those after `tiles` were made afterwards with one command each, untuned
for n in bark cracked_mud rust concrete_wall red_ground lichen_rock gravel mossy_rock brick tiles denim asphalt snow forest_floor leaves cobblestone planks deck_planks tile_floor pavers sandstone_brick mossy_brick marble_slabs pale_brick sandstone_wall grey_brick concrete_slabs block_wall corrugated_iron clean_brick pebbles aspen_bark; do
  # One file a material: the ordinary one (about 15 KB). It is the one every material has and the one each was
  # judged by eye on, and it grows in about a third of a second at 1,024 px in a browser, so the page gains nothing
  # it needs from the others. The small files (about 4 KB, visibly rougher) and the fast-decoding files (about 6 KB
  # larger, three to six times as fast, made for twelve materials) stay in materials/ for whoever needs them.
  [ -f materials/$n.nca ] && set -- "$@" "$(label $n)=materials/$n.nca"
done
.venv/bin/python scripts/build_demo.py "$@" --bare -o demo/nca-materials.html
.venv/bin/python scripts/build_demo.py "$@" -o demo/index.html   # a complete page of its own (with Download PNG): for any ordinary web host
