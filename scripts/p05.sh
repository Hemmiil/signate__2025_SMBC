#!/bin/sh

# スレッド数制限（念のため）
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
exec > >(tee log.txt)
exec 2>&1
# cpulimitでCPU使用率を最大30%に制限
# cpulimit -l 30 --
python3 /Users/henmi_note/signate/scripts/x05_SelectFeat.py
echo "hello"
