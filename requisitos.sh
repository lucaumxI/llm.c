#!/bin/bash

# Interrompe a execução caso qualquer comando falhe
set -e

echo "=========================================================="
echo "  Iniciando configuração do ambiente para o llm.c"
echo "=========================================================="

# 1. Verificar e instalar dependências do sistema (Debian/Ubuntu)
# Descomente o bloco abaixo caso esteja configurando uma máquina do zero
# echo "[1/5] Instalando dependências de sistema (MPI)..."
# sudo apt-get update
# sudo apt-get install -y python3-venv python3-pip openmpi-bin openmpi-doc libopenmpi-dev

# 2. Configurar o Ambiente Virtual Python (venv)
echo "[1/4] Configurando o Python venv..."
if [ ! -d "venv_llmc" ]; then
    python3 -m venv venv_llmc
    echo "Venv criado."
else
    echo "Venv já existe."
fi

# Ativa o venv
source venv_llmc/bin/activate
echo "Venv ativado. Versão do Python: $(python --version)"

# Atualizar pip e instalar requirements
echo "Instalando dependências do requirements.txt..."
pip install --upgrade pip
pip install -r requirements.txt

# 3. Baixar os dados (Dataset e Pesos Iniciais)
echo "[2/4] Preparando o dataset (tinyshakespeare)..."
python dev/data/tinyshakespeare.py

echo "[3/4] Baixando os pesos do GPT-2 (124M) e gerando o .bin..."
# Este script original do repositório gera o gpt2_124M_bf16.bin e os debug states
python train_gpt2.py

# 4. Compilar o projeto em C/CUDA
echo "[4/4] Compilando o train_gpt2cu com Make..."
# Se quiser usar o cuDNN futuramente, adicione USE_CUDNN=1 ao final do comando
make train_gpt2cu

echo "=========================================================="
echo "  Ambiente configurado com sucesso!"
echo "=========================================================="
echo ""
echo ">> Iniciando o teste de Baseline local (1 GPU) para extrair o gabarito..."
echo ">> Rodando com Batch=24 por 15 steps."
echo ""

# Executa o baseline
./train_gpt2cu -b 24 -x 15

echo ""
echo "=========================================================="
echo "Anote o valor do 'loss' no step 15/15 impresso acima!"
echo "Para rodar o MPI depois, lembre-se de ativar o venv primeiro executando:"
echo "source venv_llmc/bin/activate"
echo "=========================================================="