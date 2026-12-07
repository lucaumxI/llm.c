#!/usr/bin/env bash
# =============================================================================
#  run_baseline.sh  -  Baseline de 1 GPU (gabarito de loss) para o llm.c-hetero
#
#  Roda o treino em UMA GPU com o MESMO macro-batch global do teste distribuído
#  (14 sequências por passo), usando acumulação de gradientes para caber na VRAM.
#  A matemática independe do micro-batch B: B x accum = 14 em qualquer perfil.
#
#  ---------------------------------------------------------------------------
#  PARÂMETROS PARA NÃO ESTOURAR A VRAM  (T=512, FP32, sem cuDNN, -w 0)
#  ---------------------------------------------------------------------------
#   GPU                     B (-b)   accum   VRAM estimada    Observação
#   GTX 1650  (4 GB)          2        7       ~3,2 GiB      padrão (mesmo B do rank 0)
#                             1       14       ~2,7 GiB      use se B=2 der OOM
#   GTX 1660 Super (6 GB)     2        7       ~3,2 GiB      padrão, com boa folga
#                             7        2       ~5,5 GiB      não recomendado (folga mínima)
#
#   * B precisa dividir 14 (opções: 1, 2, 7, 14). B=4 NÃO serve para o baseline
#     (14 não é múltiplo de 4), embora seja o B do rank 1 no teste distribuído.
#   * B=14 (sem acumulação) precisa de ~8,8 GiB: não cabe em nenhuma das duas.
#   * Se mudar T (-t), o consumo muda muito (a atenção cresce com T^2).
#     Use o MESMO T no baseline e no teste distribuído.
#   * O script estima a VRAM e reduz o B automaticamente se não couber.
#
#  Uso:
#      ./run_baseline.sh                      # detecta a GPU e usa o perfil dela
#      ./run_baseline.sh --profile 1650       # força o perfil da GTX 1650
#      ./run_baseline.sh --profile 1660s      # força o perfil da GTX 1660 Super
#      ./run_baseline.sh --runs 2             # nº de execuções (padrão 2: mede o ruído)
#      ./run_baseline.sh --gpu 0              # escolhe o índice da GPU (se houver várias)
#      ./run_baseline.sh --B 1                # força o micro-batch
#      ./run_baseline.sh --steps 15 --T 512 --macro 14   # (mantenha iguais ao teste de 2 GPUs)
#
#  Saídas:
#      baseline_1gpu_runK.log          log completo de cada execução
#      baseline_metrics_runK.csv       CSV de métricas de cada execução
#      baseline_result.txt             resumo com a loss do último passo
# =============================================================================
set -euo pipefail

# ------------------------- valores padrão (devem casar com o teste de 2 GPUs) -----
PROFILE="auto"
RUNS=2
STEPS=15
T=512
MACRO=14                  # macro-batch global (6 + 8 do teste distribuído)
B_FORCED=""
GPU_INDEX=""
WEIGHTS="gpt2_124M.bin"
BIN="./train_gpt2cu"
MARGIN_MIB=300            # folga mínima de VRAM livre exigida

# Micro-batch padrão de cada perfil (ver tabela acima)
B_1650=2
B_1660S=2

say()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[aviso]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[erro]\033[0m %s\n' "$*" >&2; exit 1; }

# ------------------------- argumentos -------------------------------------------
while [ $# -gt 0 ]; do
    case "$1" in
        --profile) PROFILE="$2"; shift 2 ;;
        --runs)    RUNS="$2";    shift 2 ;;
        --steps)   STEPS="$2";   shift 2 ;;
        --T)       T="$2";       shift 2 ;;
        --macro)   MACRO="$2";   shift 2 ;;
        --B)       B_FORCED="$2"; shift 2 ;;
        --gpu)     GPU_INDEX="$2"; shift 2 ;;
        -h|--help) sed -n '2,38p' "$0"; exit 0 ;;
        *) die "Argumento desconhecido: $1 (use --help)" ;;
    esac
done

# ------------------------- verificações -----------------------------------------
[ -x "$BIN" ]      || die "Binário $BIN não encontrado. Compile antes: make train_gpt2cu PRECISION=FP32 (ou rode ./requisitos.sh)."
[ -f "$WEIGHTS" ]  || die "Pesos $WEIGHTS não encontrados. Rode: python train_gpt2.py"
[ -f dev/data/tinyshakespeare/tiny_shakespeare_train.bin ] || die "Dataset não encontrado. Rode: python dev/data/tinyshakespeare.py"
command -v nvidia-smi >/dev/null || die "nvidia-smi não encontrado."
command -v python3 >/dev/null    || die "python3 não encontrado."

if [ -n "$GPU_INDEX" ]; then export CUDA_VISIBLE_DEVICES="$GPU_INDEX"; fi
QUERY_ID="${GPU_INDEX:-0}"

GPU_NAME="$(nvidia-smi -i "$QUERY_ID" --query-gpu=name --format=csv,noheader | head -1)"
GPU_TOTAL_MIB="$(nvidia-smi -i "$QUERY_ID" --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')"
GPU_FREE_MIB="$(nvidia-smi -i "$QUERY_ID" --query-gpu=memory.free  --format=csv,noheader,nounits | head -1 | tr -d ' ')"

# ------------------------- perfil -----------------------------------------------
if [ "$PROFILE" = "auto" ]; then
    case "$GPU_NAME" in
        *1650*) PROFILE="1650" ;;
        *1660*) PROFILE="1660s" ;;
        *)      PROFILE="1660s"; warn "GPU '$GPU_NAME' não reconhecida; usando o perfil '1660s' (B=2) com checagem de VRAM." ;;
    esac
fi
case "$PROFILE" in
    1650)  B_REQ="$B_1650" ;;
    1660s) B_REQ="$B_1660S" ;;
    *) die "Perfil inválido: $PROFILE (use 1650, 1660s ou auto)" ;;
esac
[ -n "$B_FORCED" ] && B_REQ="$B_FORCED"

# ------------------------- estimativa de VRAM (MiB) -----------------------------
# GPT-2 124M, FP32, sem cuDNN, recompute=1, -w 0 (sem cópia mestre).
# Estático: params + grads + m + v (4 x 475 MiB). Ativações: proporcionais a B.
estimate_mib() {   # $1 = B, $2 = T
    python3 - "$1" "$2" <<'EOF'
import sys
B, T = int(sys.argv[1]), int(sys.argv[2])
L, C, NH, Vp = 12, 768, 12, 50304
per_sample = (T*C + L*T*C + 2*L*T + L*T*C + L*NH*T*T + L*T*C + L*T*C + 2*L*T
              + L*T*4*C + T*4*C + L*T*C + T*C + 2*T + T + L*T*3*C
              + T*max(3*C, max(NH*T, Vp)) + T*4*C + T*C) * 4 / 2**20
static = 4 * 124475904 * 4 / 2**20
context = 400
print(int(static + B*per_sample + context))
EOF
}

if [ $(( MACRO % B_REQ )) -ne 0 ]; then
    die "B=$B_REQ não divide o macro-batch ($MACRO). Use B em {1, 2, 7, 14}."
fi

# Reduz B automaticamente (apenas divisores do macro-batch) até caber na VRAM livre
B="$B_REQ"
for cand in 14 7 2 1; do
    [ "$cand" -gt "$B_REQ" ] && continue
    [ $(( MACRO % cand )) -ne 0 ] && continue
    need="$(estimate_mib "$cand" "$T")"
    if [ $(( need + MARGIN_MIB )) -le "$GPU_FREE_MIB" ]; then B="$cand"; break; fi
    B=0
done
[ "$B" -ne 0 ] || die "Nem B=1 cabe na VRAM livre (${GPU_FREE_MIB} MiB) com T=$T. Feche programas que usam a GPU ou reduza --T."

ACCUM=$(( MACRO / B ))
TOTAL_TOKENS=$(( MACRO * T ))
NEED_MIB="$(estimate_mib "$B" "$T")"

say "Configuração do baseline"
printf '  GPU            : %s (índice %s)  |  VRAM total %s MiB, livre %s MiB\n' "$GPU_NAME" "$QUERY_ID" "$GPU_TOTAL_MIB" "$GPU_FREE_MIB"
printf '  Perfil         : %s (B solicitado %s)\n' "$PROFILE" "$B_REQ"
[ "$B" -ne "$B_REQ" ] && warn "B reduzido de $B_REQ para $B para caber na VRAM livre."
printf '  Micro-batch B  : %s   |  accum : %s   |  macro-batch : %s sequências\n' "$B" "$ACCUM" "$MACRO"
printf '  T              : %s   |  -d (tokens/passo) : %s   |  passos : %s\n' "$T" "$TOTAL_TOKENS" "$STEPS"
printf '  VRAM estimada  : ~%s MiB\n' "$NEED_MIB"

# ------------------------- execuções --------------------------------------------
CMD=("$BIN" -e "$WEIGHTS" -t "$T" -b "$B" -d "$TOTAL_TOKENS" -x "$STEPS" -w 0 -v 1000 -m 1 -s 0)
echo "  Comando        : ${CMD[*]}"

LOSSES=()
for run in $(seq 1 "$RUNS"); do
    say "Execução $run/$RUNS  (aguarde o prompt voltar; não use Ctrl+C)"
    rm -f metrics_rank0.csv metrics_rank1.csv
    LOG="baseline_1gpu_run${run}.log"

    if ! "${CMD[@]}" 2>&1 | tee "$LOG"; then
        die "O treino falhou. Se foi 'out of memory', rode com um B menor (--B 1) ou feche apps que usam a GPU. Log: $LOG"
    fi
    [ -f metrics_rank0.csv ] && cp metrics_rank0.csv "baseline_metrics_run${run}.csv"

    LOSS="$(sed -n -E "s/.*step +${STEPS}\/${STEPS} \| loss +([0-9.]+).*/\1/p" "$LOG" | tail -1)"
    [ -n "$LOSS" ] || die "Não encontrei a linha 'step ${STEPS}/${STEPS}' no log $LOG."
    LOSSES+=("$LOSS")
    echo
    echo ">>> Loss do passo ${STEPS}/${STEPS} (execução $run): $LOSS"
done

# ------------------------- resumo -----------------------------------------------
{
    echo "Baseline 1 GPU  -  $(date '+%Y-%m-%d %H:%M:%S')"
    echo "GPU: $GPU_NAME | perfil: $PROFILE | B=$B accum=$ACCUM macro=$MACRO T=$T passos=$STEPS"
    echo "Comando: ${CMD[*]}"
    for i in "${!LOSSES[@]}"; do echo "execucao $((i+1)): loss passo ${STEPS} = ${LOSSES[$i]}"; done
    if [ "${#LOSSES[@]}" -ge 2 ]; then
        python3 - "${LOSSES[@]}" <<'EOF'
import sys
v = [float(x) for x in sys.argv[1:]]
print(f"diferenca maxima entre execucoes (piso de ruido): {max(v)-min(v):.8f}")
EOF
    fi
} | tee baseline_result.txt

say "Pronto. Guarde o valor acima como gabarito para o teste de 2 GPUs."
echo "No teste distribuído, use o MESMO T ($T) e -x $STEPS, sem -b/-d."