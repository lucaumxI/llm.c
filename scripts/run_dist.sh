#!/bin/bash
# uso: [STEPS=N] ./run_dist.sh NOME [variaveis NCCL extras...]
set -e
NOME=${1:?informe um nome}; shift
REMOTE=$(sed -n 2p /opt/llmc/hosts.txt | awk '{print $1}')
EXTRA=""; for v in "$@"; do EXTRA="$EXTRA -x $v"; done
cd /opt/llmc
rm -f metrics_rank0.csv metrics_rank1.csv
ssh $REMOTE 'rm -f /opt/llmc/metrics_rank0.csv /opt/llmc/metrics_rank1.csv'
/usr/local/bin/mpirun -np 2 --prefix /usr/local \
  --hostfile /opt/llmc/hosts.txt --wdir /opt/llmc \
  --mca btl_tcp_if_include 10.0.0.0/24 \
  --mca oob_tcp_if_include 10.0.0.0/24 \
  --mca oob_tcp_static_ipv4_ports 50000-50050 \
  --mca btl_tcp_port_min_v4 50051 --mca btl_tcp_port_range_v4 50 \
  -x NCCL_CUMEM_ENABLE=0 -x NCCL_GRAPH_MIXING_SUPPORT=0 -x NCCL_SOCKET_FAMILY=AF_INET \
  -x NCCL_IB_DISABLE=1 -x NCCL_P2P_DISABLE=1 -x NCCL_DEBUG=INFO \
  $EXTRA \
  /opt/llmc/nccl_wrap.sh ./train_gpt2cu -e gpt2_124M.bin -t 256 -x ${STEPS:-15} -w 0 -v 1000 -m 1 -s 0 ${TRAIN_ARGS} \
  2>&1 | tee ${NOME}.log
mv metrics_rank0.csv ${NOME}_rank0.csv
scp -q $REMOTE:/opt/llmc/metrics_rank1.csv ./${NOME}_rank1.csv
echo "salvos: ${NOME}.log ${NOME}_rank0.csv ${NOME}_rank1.csv"
