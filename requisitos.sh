#!/usr/bin/env bash
# =============================================================================
#  requisitos.sh  -  Setup completo do ambiente para o llm.c-hetero
#
#  Faz, de forma idempotente (pode ser executado várias vezes):
#    1. Pacotes de sistema (build, GCC 13, OpenMPI, SSH, Python/venv)
#    2. CUDA Toolkit (repositório NVIDIA; detecta WSL2 x Linux nativo)
#    3. NCCL (casando com a versão do CUDA, quando possível)
#    4. Variáveis de ambiente (PATH / LD_LIBRARY_PATH) no ~/.bashrc
#    5. Correção do conflito CUDA x glibc novo (cospi/sinpi/rsqrt), se necessário
#    6. venv Python + requirements, dataset tinyshakespeare e pesos GPT-2 124M
#    7. Compilação em FP32 (make train_gpt2cu PRECISION=FP32)
#    8. (Opcional) Tailscale e execução do baseline de 1 GPU
#
#  Uso (na raiz do repositório llm.c, em Debian/Ubuntu):
#      chmod +x requisitos.sh
#      ./requisitos.sh
#
#  Variáveis opcionais:
#      CUDA_VERSION=12-6        versão do toolkit (formato apt: 12-6, 12-8, ...)
#      INSTALL_TAILSCALE=1      instala o Tailscale (topologia WAN)
#      RUN_BASELINE=1           roda o baseline de 1 GPU ao final
#      BASELINE_T=512           comprimento de sequência do baseline
#      BASELINE_B=2             micro-batch do baseline
#      MACRO_BATCH=14           macro-batch global (sequências por passo)
# =============================================================================
set -euo pipefail

CUDA_VERSION="${CUDA_VERSION:-12-6}"
CUDA_DOT="${CUDA_VERSION//-/.}"            # 12-6 -> 12.6
INSTALL_TAILSCALE="${INSTALL_TAILSCALE:-0}"
RUN_BASELINE="${RUN_BASELINE:-0}"
BASELINE_T="${BASELINE_T:-512}"
BASELINE_B="${BASELINE_B:-2}"
MACRO_BATCH="${MACRO_BATCH:-14}"
VENV_DIR="venv_llmc"

say()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[aviso]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[erro]\033[0m %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# 0. Verificações iniciais
# ---------------------------------------------------------------------------
[ -f train_gpt2.cu ] || die "Execute este script na raiz do repositório llm.c (train_gpt2.cu não encontrado)."
command -v apt-get >/dev/null || die "Este script suporta apenas Debian/Ubuntu (apt)."
[ "$(id -u)" -eq 0 ] && SUDO="" || SUDO="sudo"

. /etc/os-release
IS_WSL=0
if grep -qiE "microsoft|wsl" /proc/version 2>/dev/null; then IS_WSL=1; fi
say "Sistema: ${PRETTY_NAME}  |  WSL: ${IS_WSL}  |  CUDA alvo: ${CUDA_DOT}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
    warn "nvidia-smi não encontrado. No WSL2, instale/atualize o driver NVIDIA no WINDOWS (não dentro do Linux)."
    warn "Em Linux nativo, instale o driver NVIDIA antes de continuar. Prosseguindo com a instalação das ferramentas."
fi

# ---------------------------------------------------------------------------
# 1. Pacotes de sistema
# ---------------------------------------------------------------------------
say "[1/8] Instalando pacotes de sistema"
$SUDO apt-get update
$SUDO apt-get install -y \
    build-essential make git wget curl ca-certificates gnupg pkg-config \
    python3 python3-venv python3-pip \
    openmpi-bin openmpi-doc libopenmpi-dev \
    openssh-client openssh-server \
    net-tools iproute2

# GCC 13: o CUDA 12.x não aceita GCC mais novo que 13 como compilador host.
GCC_MAJOR="$(gcc -dumpversion | cut -d. -f1)"
HOST_CC_FLAG=""
if [ "$GCC_MAJOR" -gt 13 ]; then
    say "GCC padrão é ${GCC_MAJOR} (> 13): instalando gcc-13/g++-13 para o nvcc"
    $SUDO apt-get install -y gcc-13 g++-13 || die "Não foi possível instalar gcc-13/g++-13 neste sistema."
    HOST_CC_FLAG="-ccbin g++-13"
fi

# ---------------------------------------------------------------------------
# 2. CUDA Toolkit (sem driver!)
# ---------------------------------------------------------------------------
say "[2/8] CUDA Toolkit ${CUDA_DOT}"
if [ -x "/usr/local/cuda-${CUDA_DOT}/bin/nvcc" ]; then
    echo "CUDA ${CUDA_DOT} já instalado."
else
    if [ "$IS_WSL" -eq 1 ]; then
        REPO="wsl-ubuntu"
    else
        REPO="ubuntu${VERSION_ID//./}"
    fi
    KEYRING_URL="https://developer.download.nvidia.com/compute/cuda/repos/${REPO}/x86_64/cuda-keyring_1.1-1_all.deb"
    echo "Repositório NVIDIA: ${REPO}"
    wget -q -O /tmp/cuda-keyring.deb "$KEYRING_URL" || die "Falha ao baixar ${KEYRING_URL}"
    $SUDO dpkg -i /tmp/cuda-keyring.deb
    $SUDO apt-get update
    # IMPORTANTE: instalar apenas o toolkit. NÃO instalar 'cuda', 'cuda-drivers' ou 'nvidia-driver-*'
    # (no WSL2 eles sobrescrevem o driver virtual e quebram a GPU).
    $SUDO apt-get install -y "cuda-toolkit-${CUDA_VERSION}"
fi

# ---------------------------------------------------------------------------
# 3. NCCL
# ---------------------------------------------------------------------------
say "[3/8] NCCL"
NCCL_VER="$(apt-cache madison libnccl2 2>/dev/null | awk '{print $3}' | grep "+cuda${CUDA_DOT}" | head -1 || true)"
if [ -n "$NCCL_VER" ]; then
    echo "Instalando NCCL ${NCCL_VER} (casando com CUDA ${CUDA_DOT})"
    $SUDO apt-get install -y --allow-downgrades "libnccl2=${NCCL_VER}" "libnccl-dev=${NCCL_VER}"
else
    warn "Não achei build do NCCL para CUDA ${CUDA_DOT}; instalando a versão padrão do repositório."
    $SUDO apt-get install -y libnccl2 libnccl-dev
fi

# ---------------------------------------------------------------------------
# 4. Variáveis de ambiente
# ---------------------------------------------------------------------------
say "[4/8] PATH / LD_LIBRARY_PATH"
MARK="# >>> llm.c-hetero CUDA >>>"
if ! grep -qF "$MARK" "$HOME/.bashrc" 2>/dev/null; then
    cat >> "$HOME/.bashrc" <<EOF
$MARK
export PATH=/usr/local/cuda/bin:\$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/wsl/lib:\$LD_LIBRARY_PATH
# <<< llm.c-hetero CUDA <<<
EOF
    echo "Linhas adicionadas ao ~/.bashrc"
fi
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}
command -v nvcc >/dev/null || die "nvcc não está no PATH após a instalação."
nvcc --version | tail -2

NVCC_CMD="/usr/local/cuda/bin/nvcc ${HOST_CC_FLAG}"
NVCC_CMD="${NVCC_CMD% }"

# ---------------------------------------------------------------------------
# 5. Conflito CUDA x glibc novo (cospi / sinpi / rsqrt)
# ---------------------------------------------------------------------------
say "[5/8] Teste de compatibilidade nvcc x glibc"
PROBE_DIR="$(mktemp -d)"
cat > "$PROBE_DIR/probe.cu" <<'EOF'
#include <cmath>
#include <cuda_runtime.h>
int main() { return 0; }
EOF
if $NVCC_CMD -std=c++17 -o "$PROBE_DIR/probe" "$PROBE_DIR/probe.cu" >"$PROBE_DIR/log.txt" 2>&1; then
    echo "OK: nvcc compila contra o glibc deste sistema. Nenhum patch necessário."
elif grep -q "exception specification is incompatible" "$PROBE_DIR/log.txt"; then
    warn "Conflito CUDA x glibc detectado. Aplicando 'noexcept (true)' nas declarações de rsqrt/sinpi/cospi."
    HDR="/usr/local/cuda/targets/x86_64-linux/include/crt/math_functions.h"
    [ -f "$HDR" ] || die "Cabeçalho não encontrado: $HDR"
    $SUDO cp -n "$HDR" "${HDR}.bak"
    $SUDO sed -i -E \
      's/^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (double|float)[[:space:]]+(rsqrtf?|sinpif?|cospif?)\((double|float) x\))[[:space:]]*;/\1 noexcept (true);/' \
      "$HDR"
    if $NVCC_CMD -std=c++17 -o "$PROBE_DIR/probe" "$PROBE_DIR/probe.cu" >"$PROBE_DIR/log2.txt" 2>&1; then
        echo "Patch aplicado com sucesso (backup em ${HDR}.bak)."
    else
        cat "$PROBE_DIR/log2.txt" | head -20
        die "O patch não resolveu. Veja o erro acima (restaure com: sudo cp ${HDR}.bak ${HDR})."
    fi
else
    cat "$PROBE_DIR/log.txt" | head -20
    die "O nvcc falhou no teste por outro motivo. Veja o erro acima."
fi
rm -rf "$PROBE_DIR"

# ---------------------------------------------------------------------------
# 6. Python venv, dataset e pesos
# ---------------------------------------------------------------------------
say "[6/8] Ambiente Python, dataset e pesos"
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
    echo "venv criado."
fi
# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip
if [ -f requirements.txt ]; then
    pip install -r requirements.txt
else
    warn "requirements.txt não encontrado; instalando dependências mínimas."
    pip install torch numpy tiktoken transformers requests tqdm
fi

if [ ! -f dev/data/tinyshakespeare/tiny_shakespeare_train.bin ]; then
    python dev/data/tinyshakespeare.py
else
    echo "Dataset tinyshakespeare já existe."
fi

if [ ! -f gpt2_124M.bin ]; then
    # Gera gpt2_124M.bin (FP32), gpt2_124M_bf16.bin e os debug states
    python train_gpt2.py
else
    echo "Pesos gpt2_124M.bin já existem."
fi
[ -f gpt2_124M.bin ] || die "gpt2_124M.bin não foi gerado."

# ---------------------------------------------------------------------------
# 7. Compilação em FP32
# ---------------------------------------------------------------------------
say "[7/8] Compilando train_gpt2cu (FP32, multi-GPU com MPI + NCCL)"
make clean
make train_gpt2cu PRECISION=FP32 NVCC="$NVCC_CMD"
[ -x ./train_gpt2cu ] || die "Binário train_gpt2cu não foi gerado."
echo "Binário gerado: $(ls -la train_gpt2cu)"

# ---------------------------------------------------------------------------
# 8. Opcionais: Tailscale e baseline
# ---------------------------------------------------------------------------
if [ "$INSTALL_TAILSCALE" = "1" ]; then
    say "[8/8] Instalando Tailscale (topologia WAN)"
    if ! command -v tailscale >/dev/null 2>&1; then
        curl -fsSL https://tailscale.com/install.sh | sh
    fi
    echo "Autentique com:  sudo tailscale up"
else
    say "[8/8] Tailscale não solicitado (use INSTALL_TAILSCALE=1 para instalar)"
fi

BASELINE_D=$(( MACRO_BATCH * BASELINE_T ))
BASELINE_CMD="./train_gpt2cu -e gpt2_124M.bin -t ${BASELINE_T} -b ${BASELINE_B} -d ${BASELINE_D} -x 15 -w 0 -v 1000 -m 1 -s 0"

echo
echo "=========================================================="
echo "  Ambiente configurado com sucesso!"
echo "=========================================================="
echo "Antes de rodar, ative o ambiente em cada novo terminal:"
echo "    source ${VENV_DIR}/bin/activate"
echo "    source ~/.bashrc"
echo
echo "Baseline de 1 GPU (macro-batch = ${MACRO_BATCH} sequências):"
echo "    rm -f metrics_rank0.csv metrics_rank1.csv"
echo "    ${BASELINE_CMD} 2>&1 | tee baseline_1gpu_run1.log"
echo
echo "Anote a 'loss' da linha 'step 15/15'. Rode duas vezes para medir o ruído numérico."
echo "=========================================================="

if [ "$RUN_BASELINE" = "1" ]; then
    say "Executando o baseline de 1 GPU"
    rm -f metrics_rank0.csv metrics_rank1.csv
    # shellcheck disable=SC2086
    $BASELINE_CMD 2>&1 | tee baseline_1gpu_run1.log
    echo
    echo "Loss do passo 15:"
    grep -E "step +15/15" baseline_1gpu_run1.log || true
fi