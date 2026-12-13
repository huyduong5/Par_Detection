#!/usr/bin/env bash
set -euo pipefail
par_project=/mnt/data8tb/huydq/projects/Pedestrain-Attribute-Recognition
par_release="$par_project/eopar/releases/20261103_v6/repo"
par_output="$par_project/eopar/research/verification/20261103_v6/devices/gpu$1"
par_variant=B1
if [[ "$1" == 1 ]]; then par_variant=P3; elif [[ "$1" != 0 ]]; then exit 2; fi
export CC=/usr/bin/gcc-12 CXX=/usr/bin/g++-12
export CUDA_VISIBLE_DEVICES="$1" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$par_output"
cd "$par_release"
/mnt/data8tb/huydq/miniconda3/envs/pedestrian-par/bin/python -c 'import json;from eopar.train.runtime import source_hashes;r=json.load(open("/mnt/data8tb/huydq/projects/Pedestrain-Attribute-Recognition/eopar/research/verification/20261103_v6/cpu.json"));assert r["state"]=="PASS" and r["source_hashes"]==source_hashes(),"CPU verification stale or failed"'
exec flock -n "/tmp/eopar-$(id -u)-gpu$1.lock" /mnt/data8tb/huydq/miniconda3/envs/pedestrian-par/bin/python -u -m eopar.verification.gpu --physical-gpu "$1" --variant "$par_variant" --diagnostics-only --output "$par_output"
