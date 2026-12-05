#!/usr/bin/env bash
# Download the three M5 files used here into data/raw/ (about 325 MB).
# Source: Zenodo mirror of the Kaggle M5 competition data posted by the
# University of Nicosia (https://zenodo.org/records/10203108).
# The data follow the M5 competition terms (non-commercial / academic use).
# Raw files are gitignored and never committed.
set -euo pipefail
DEST="${1:-data/raw}"
mkdir -p "$DEST"
BASE="https://zenodo.org/api/records/10203108/files"
for f in calendar.csv sales_train_evaluation.csv sell_prices.csv; do
  if [ -s "$DEST/$f" ]; then echo "exists: $DEST/$f"; continue; fi
  echo "downloading $f"
  curl -fL --retry 3 -o "$DEST/$f.part" "$BASE/$f/content"
  mv "$DEST/$f.part" "$DEST/$f"
done
ls -l "$DEST"
