#!/bin/bash
# compare_loss.sh - compara a loss de treino: baseline (1 GPU) x distribuido (2 GPUs)
#
# Rodar no PC (192.168.15.75), dentro de /opt/llmc.
# Uso: ./compare_loss.sh [log_baseline] [log_distribuido]
#   padrao: baseline_T256.log  dist_lan_T256.log
# Se o log do baseline nao estiver no PC, ele e buscado no Guilherme (192.168.15.26).

cd /opt/llmc || exit 1

BASE=${1:-baseline_T256.log}
DIST=${2:-dist_lan_T256.log}
REMOTE=10.0.0.2
OUT=comparacao_loss.csv

# 1. garante que os dois logs estao aqui
if [ ! -f "$BASE" ]; then
  echo "Buscando $BASE no Guilherme ($REMOTE)..."
  scp -q "$REMOTE:/opt/llmc/$BASE" . || { echo "ERRO: $BASE nao encontrado no PC nem no Guilherme"; exit 1; }
fi
[ -f "$DIST" ] || { echo "ERRO: $DIST nao encontrado em /opt/llmc"; exit 1; }

# 2. extrai "passo loss" de cada log (linhas: "step    N/M | loss X.XXXXXX | ...")
extract() {
  grep -oP 'step\s+\d+/\d+ \| loss [0-9.]+' "$1" | awk '{split($2, a, "/"); print a[1], $5}'
}

# 3. tabela + CSV + resumo
echo "step,loss_baseline,loss_distribuido,diferenca,diferenca_rel_pct" > "$OUT"
echo
echo "Baseline:    $BASE"
echo "Distribuido: $DIST"
echo
echo "step |  baseline    | distribuido  |  diferenca  |  dif. rel."
echo "-----+--------------+--------------+-------------+-----------"

awk -v out="$OUT" '
  NR == FNR { b[$1] = $2; next }
  ($1 in b) {
    d   = b[$1] - $2
    ad  = (d < 0) ? -d : d
    rel = 100 * ad / b[$1]
    printf "%4d | %12.6f | %12.6f | %+11.6f | %8.4f%%\n", $1, b[$1], $2, d, rel
    printf "%d,%.6f,%.6f,%.6f,%.6f\n", $1, b[$1], $2, d, rel >> out
    n++; soma += ad
    if (ad > maxd) { maxd = ad; maxs = $1 }
    if ($1 == 1) d1 = ad
    ult = $1; relfinal = rel
  }
  END {
    if (n == 0) { print "\nERRO: nenhum passo em comum entre os dois logs."; exit 1 }
    print  ""
    print  "================ RESUMO ================"
    printf "passos comparados:        %d\n", n
    printf "diferenca no step 1:      %.6f\n", d1
    printf "maior diferenca:          %.6f (step %d)\n", maxd, maxs
    printf "diferenca media:          %.6f\n", soma / n
    printf "diferenca rel. no step %d: %.4f%%\n", ult, relfinal
    print  ""
    if (d1 < 1e-4 && relfinal < 1.0)
      print "RESULTADO: OK - step 1 identico e curvas dentro do ruido de FP32."
    else if (d1 >= 1e-4)
      print "RESULTADO: ATENCAO - step 1 diferente: verifique a divisao dos dados entre os ranks."
    else
      print "RESULTADO: ATENCAO - diferenca final acima de 1%: verifique a normalizacao do gradiente."
  }
' <(extract "$BASE") <(extract "$DIST")

# 4. val loss (apenas informativa: cada configuracao avalia sequencias de validacao diferentes)
echo
echo "val loss final (informativo, NAO comparavel):"
echo "  baseline:    $(grep -oP 'val loss \K[0-9.]+' "$BASE" | tail -1)"
echo "  distribuido: $(grep -oP 'val loss \K[0-9.]+' "$DIST" | tail -1)"
echo
echo "Tabela salva em /opt/llmc/$OUT"
