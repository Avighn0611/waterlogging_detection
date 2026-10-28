#!/bin/zsh
set -e
cd -- "$(dirname "$0")"
.venv/bin/python -m waterdetect.predict \
  --model results/models/optical_rf.joblib \
  --s1 data/sen1floods11/handlabeled/S1Hand/India_1017769_S1Hand.tif \
  --s2 data/sen1floods11/handlabeled/S2Hand/India_1017769_S2Hand.tif \
  --output results/live_example/India_1017769
open results/live_example/India_1017769_preview.png
