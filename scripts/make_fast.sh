#!/bin/sh
# A fast-decoding version of a material that is already in materials/ (2026-12-05; the setting that held up on
# nine of ten materials): the layout rule and maps rule as they are, with
#   an 8-step refine rule trained as the material's own was (scripts/retrain_like.py finds its settings),
#   a per-cell one-pass decoder for the last doubling (512 cells -> 1,024 px): 24 hidden units, 5 bits a weight,
#   a one-pass decoder for the maps rule's last level: 48 hidden units, 5 bits, trained on that decoder's colour
#   (a maps decoder trained on another decoder's colour gives poorer maps; measured 2026-12-05).
# Writes materials/NAME_fast.nca (about 6 KB more than the material, about a third of the time at 1,024 px) and
# results/fast_NAME.jpg (the material, the fast version, numbers). About 45 minutes on an M5; one GPU job.
#   sh scripts/make_fast.sh NAME [OWN]     OWN: share of decoder training grids from the photo's own layout
#                                          (default 0.5; 0 for a wall whose joints are laid out by formula)
cd "$(dirname "$0")/.."
n=$1; own=${2:-0.5}; py=.venv/bin/python; tmp=runs/fast; mkdir -p $tmp runs/logs
set -- $($py scripts/retrain_like.py which materials/$n.nca)
lay=$1; ref=$2; img=$4; normal=$5; rough=$6
[ -f runs/${n}_refine_s8/${n}_refine_s8.nca ] || $py scripts/retrain_like.py refine $ref ${n}_refine_s8 --steps 6 10 --layout $lay > runs/logs/${n}_refine_s8.log 2>&1 || exit 1
$py train_decoder.py --image $img --layout $lay --refine ${n}_refine_s8 --levels 3 --scale 2 --kind cell --hidden 24 --bits 5 --own $own --name ${n}_dec2_h24b5 > runs/logs/${n}_dec2_h24b5.log 2>&1 || exit 1
$py scripts/join_rules.py zz_fast_$n $lay ${n}_refine_s8 $n > runs/logs/${n}_fast2_join.log 2>&1 || exit 1
mv materials/zz_fast_$n.nca $tmp/${n}_slow_maps.nca
$py scripts/add_decoder.py $tmp/${n}_slow_maps.nca $tmp/${n}_colour_c24.nca --colour ${n}_dec2_h24b5 >> runs/logs/${n}_fast2_join.log 2>&1 || exit 1
$py train_maps_decoder.py --image $img --normal $normal --rough $rough --material $tmp/${n}_colour_c24.nca --hidden 48 --bits 5 --name ${n}_mdec3_h48b5 > runs/logs/${n}_mdec3_h48b5.log 2>&1 || exit 1
$py scripts/add_decoder.py $tmp/${n}_slow_maps.nca materials/${n}_fast.nca --colour ${n}_dec2_h24b5 --maps ${n}_mdec3_h48b5 >> runs/logs/${n}_fast2_join.log 2>&1 || exit 1
$py scripts/compare_files.py $img results/fast_$n.jpg --maps $normal $rough "As made=materials/$n.nca" "Fast=materials/${n}_fast.nca"
