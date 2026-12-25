#!/usr/bin/env bash
# Renders the Toy Workshop's pictures and packs them into the game (README.md). BLENDER and PY may be set.
set -e
OUT="$1"; [ -n "$OUT" ] || { echo "usage: build.sh <folder for the renders>"; exit 2; }
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd -W 2>/dev/null || pwd)"; HERE="$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)"
B="${BLENDER:-/c/Users/Kevin/Apps/blender-5.2.3-windows-x64/blender.exe}"; PY="${PY:-/c/Users/Kevin/Apps/ComfyUI/.venv/Scripts/python.exe}"
r() { "$B" -b --factory-startup --python-exit-code 1 --python "$HERE/$1.py" -- "$OUT/$2" 0 0 "${@:3}" > "$OUT/$1-$BASHPID.log" 2>&1 || { grep -E "Error|line [0-9]" "$OUT/$1-$BASHPID.log"; return 1; }; }
r sprites elves --who 0-red,1-red,2-red --spp 24 & a=$!
r sprites elves --who 3-red,0-green,1-green --spp 24 & b=$!
( r room room --w 2560 --spp 64 --all && r props props --spp 64 && r sprites elves --who 2-green,3-green --spp 24 ) & c=$!
wait $a; wait $b; wait $c
"$PY" "$HERE/pack.py" "$OUT"
