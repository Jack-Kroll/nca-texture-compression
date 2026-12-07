#!/bin/sh
# Download the CC0 reference materials (1K maps) from Poly Haven:
# colour into data/reference/, normal (OpenGL) and roughness into data/pbr/.
# Usage: sh scripts/fetch_textures.sh
set -e
mkdir -p data/reference data/pbr
base=https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k
get() { [ -f "$2" ] || { curl -sf -A "texture-research-script" "$1" -o "$2" && echo "fetched $2"; }; }
# The ten the method was built on, then three groups it was only tried on afterwards (other kinds of surface,
# walls and floors in courses): each was made with make.py and nothing else.
DEV="mossy_rock lichen_rock gravel_floor_02 bark_brown_02 rust_coarse_01 cracked_red_ground mud_cracked_dry_03 cracked_concrete_wall red_brick_03 floor_tiles_06"
HELD="weathered_brown_planks denmin_fabric_02 asphalt_02 snow_02 forrest_ground_01 cobblestone_floor_04 corrugated_iron marble_01"
MORE="worn_tile_floor rectangular_paving seaworn_sandstone_brick weathered_planks leaves_forest_ground grey_stone_path brick_wall_07 floral_jacquard"
WALLS="painted_worn_brick ribbed_block_wall brick_wall_08 concrete_tiles_02 mossy_brick"
for a in $DEV $HELD $MORE $WALLS; do
  get "$base/$a/${a}_diff_1k.jpg" "data/reference/$a.jpg"
  get "$base/$a/${a}_nor_gl_1k.jpg" "data/pbr/${a}_normal.jpg"
  get "$base/$a/${a}_rough_1k.jpg" "data/pbr/${a}_rough.jpg"
done
