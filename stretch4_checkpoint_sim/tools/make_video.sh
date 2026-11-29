#!/usr/bin/env bash
# 4단계 녹화 프레임 -> webm 조각 (output/video/) + 결과 페이지 데이터. setup.sh --video 먼저.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/output/video"
"$ROOT/.venv_video/bin/python" -I "$ROOT/tools/encode_video.py" "$ROOT/output/step4/video_frames" "$ROOT/output/video" 4 380 960
python3 "$ROOT/tools/make_demo_data.py" "$ROOT/output/step4.log" "$ROOT/output/step4/video_frames" "$ROOT/output/video/data.json" 4
echo "영상: $ROOT/output/video/demo_*.webm"
