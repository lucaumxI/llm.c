#!/bin/bash
export NCCL_SOCKET_IFNAME=$(ip -o -4 addr show | awk '/ 10\.0\.0\./{print $2; exit}')
exec "$@"
