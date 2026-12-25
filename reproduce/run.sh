#!/bin/bash
# In an empty working directory containing these scripts and the four
# source trees named below. Activate the PPU SDK / PyTorch environment first.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HGGC_ENABLE_COMPRESS=1
export FLASH_ATTENTION_ENABLE_QSA=FALSE FLASH_ATTENTION_ENABLE_DECOUPLED=FALSE
export FLASH_ATTENTION_DISABLE_PAGEDKV=TRUE FLASH_ATTENTION_DISABLE_FP8=TRUE
export FLASH_ATTENTION_DISABLE_HDIM64=TRUE FLASH_ATTENTION_DISABLE_HDIM96=TRUE
export FLASH_ATTENTION_DISABLE_HDIM128=TRUE FLASH_ATTENTION_DISABLE_HDIM192=TRUE
export MAX_JOBS=16
root=$PWD
for v in head upstream finalbase optfull; do
    (cd "$v/hopper"; python3 -B setup.py build_ext --build-lib "$root/$v/lib" >../build2.log 2>&1)
done
python3 -B variants.py probe early each
python3 -B alt.py
python3 -B link.py finalbase optfull upstream probe early each lookup
export PYTHONPATH="$root/head/lib:$root/head/hopper:$root"
export PREQUEUE=1
mkdir -p docs
python3 -B loc.py optfull 44a246538fd80421e2b9c5366aee301267bbf4fa cf4e06a5b4c3b76c90b236207bb9dcb62a02441a docs/added-lines.csv
CUDA_VISIBLE_DEVICES=1 python3 -Bu measure.py abtrace3 2>switches.log
for run in r3 combined ab3 guard mem; do
    mkdir -p "results/$run"
    pids=()
    for gpu in 0 1 2; do
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            trap 'echo $? >"results/$run/$gpu.rc"' EXIT
            if [[ "$run" == mem ]]; then
                python3 -Bu peaks.py
            else
                python3 -Bu measure.py "$run"
            fi
        ) >"results/$run/$gpu.jsonl" 2>"results/$run/$gpu.log" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
done
python3 -B report.py
