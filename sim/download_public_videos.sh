#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/home/adb/ai_guard/test_videos}"
LIST_FILE="${2:-/home/adb/ai_guard/sim/videos.txt}"
mkdir -p "$OUT_DIR"

cd "$OUT_DIR"

i=1
while IFS= read -r url; do
  [[ -z "$url" ]] && continue
  [[ "$url" =~ ^# ]] && continue

  ext="${url##*.}"
  fn="sample_${i}.${ext}"

  if [[ -s "$fn" ]]; then
    echo "exists: $fn"
  else
    echo "downloading: $fn"
    wget -q --show-progress -O "$fn" "$url"
  fi

  i=$((i+1))
done < "$LIST_FILE"

echo "Done. Files in $OUT_DIR:"
ls -lah "$OUT_DIR" | sed -n '1,200p'
