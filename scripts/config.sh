#!/bin/bash
# uso: ./config.sh B0 ACC0 B1 ACC1
[ $# -eq 4 ] || { echo "uso: $0 B0 ACC0 B1 ACC1"; exit 1; }
B0=$1; A0=$2; B1=$3; A1=$4
SRC=/opt/llmc/train_gpt2.cu

echo "[1/4] alterando o codigo no Guilherme..."
ssh 10.0.0.2 "sed -i -E 's/int B_rank0 = [0-9]+, accum_rank0 = [0-9]+;/int B_rank0 = $B0, accum_rank0 = $A0;/' $SRC && sed -i -E 's/int B_rank1 = [0-9]+, accum_rank1 = [0-9]+;/int B_rank1 = $B1, accum_rank1 = $A1;/' $SRC"
ssh 10.0.0.2 "grep -nE 'int B_rank[01] =' $SRC"
ssh 10.0.0.2 "grep -q 'int B_rank0 = $B0, accum_rank0 = $A0;' $SRC && grep -q 'int B_rank1 = $B1, accum_rank1 = $A1;' $SRC" || { echo "ERRO: a alteracao nao foi aplicada"; exit 1; }

echo "[2/4] compilando no Guilherme (1-2 min)..."
ssh 10.0.0.2 "cd /opt/llmc && /usr/local/cuda/bin/nvcc --threads=0 -t=0 --use_fast_math -std=c++17 -O3 --generate-code arch=compute_75,code=[compute_75,sm_75] -DMULTI_GPU -DUSE_MPI -DENABLE_FP32 train_gpt2.cu -I/usr/local/include -L/usr/local/lib -Xlinker -rpath,/usr/local/lib -lcublas -lcublasLt -lnvidia-ml -lnccl -lmpi -o train_gpt2cu > /tmp/compila.log 2>&1" || { echo "ERRO na compilacao:"; ssh 10.0.0.2 "grep -i error /tmp/compila.log | head"; exit 1; }

echo "[3/4] copiando o binario para o PC..."
scp -q 10.0.0.2:/opt/llmc/train_gpt2cu /opt/llmc/train_gpt2cu || { echo "ERRO no scp"; exit 1; }

echo "[4/4] conferindo..."
md5sum /opt/llmc/train_gpt2cu; ssh 10.0.0.2 'md5sum /opt/llmc/train_gpt2cu'
echo "OK: rank0 = $B0 x $A0 = $((B0*A0)) seq | rank1 = $B1 x $A1 = $((B1*A1)) seq | total = $((B0*A0+B1*A1))"
