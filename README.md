# llm.c-hetero: Acumulação Assimétrica de Gradientes em Clusters Heterogêneos de GPUs

> Fork do [`karpathy/llm.c`](https://github.com/karpathy/llm.c) (C/CUDA + OpenMPI + NCCL) para treinar o **GPT-2 124M** em duas GPUs de capacidades diferentes, em máquinas diferentes, medindo quanto do tempo de cada passo é **computação**, **comunicação de rede** (`All-Reduce`) e **espera pelo nó mais lento**.

Trabalho prático da disciplina de **Programação Paralela e Distribuída**.

📄 Relatório completo: [`resultados/llmc_hetero_analise.pdf`](resultados/llmc_hetero_analise.pdf) · Registro técnico da configuração: [`resultados/llmc_hetero_execucao.pdf`](resultados/llmc_hetero_execucao.pdf)

---

## Sumário

1. [Visão geral](#1-visão-geral)
2. [O problema e a solução](#2-o-problema-e-a-solução)
3. [Alterações no código](#3-alterações-no-código)
4. [Ambiente](#4-ambiente)
5. [Instalação](#5-instalação)
6. [Rede](#6-rede)
7. [Como executar](#7-como-executar)
8. [Métricas](#8-métricas)
9. [Resultados](#9-resultados)
10. [Estrutura do repositório](#10-estrutura-do-repositório)
11. [Créditos](#11-créditos)

---

## 1. Visão geral

| Item | Descrição |
|---|---|
| **Modelo** | GPT-2 124M, dataset *tinyshakespeare*, T = 256 |
| **Base** | `llm.c` (C/CUDA), OpenMPI 5.0.5 para iniciar os processos, NCCL 2.32.7 para a comunicação |
| **Precisão** | **FP32** (as GTX 16xx são Turing, `sm_75`, sem BF16) |
| **Rank 0** | GTX 1650, 4 GB: **95,4 ms/seq** |
| **Rank 1** | GTX 1660 SUPER, 6 GB: **58,7 ms/seq** |
| **Ambiente** | Windows + WSL2 (Ubuntu), rede `mirrored` |
| **Redes avaliadas** | Wi-Fi (via roteador) e cabo Gigabit direto entre os PCs |

**Hipótese:** em um cluster heterogêneo, dividir o lote de forma **assimétrica**, dando a cada GPU um micro-batch e um número de micro-passos de acumulação proporcionais à sua capacidade, evita que a GPU rápida fique ociosa, e aumentar o trabalho entre sincronizações dilui o custo fixo do `All-Reduce`.

## 2. O problema e a solução

No paralelismo de dados síncrono, o `All-Reduce` é uma barreira: o passo dura o tempo da GPU mais lenta mais o tempo da comunicação. Com GPUs diferentes, a divisão simétrica deixa a mais rápida ociosa (o *straggler effect*) e limita o micro-batch à VRAM da menor.

Na **acumulação assimétrica**, cada rank processa `B_r × accum_r` sequências e sincroniza **uma vez** por passo:

| Rank | GPU | B | accum | Sequências/passo |
|---|---|---|---|---|
| 0 | GTX 1650 | 2 | 3 | 6 |
| 1 | GTX 1660 SUPER | 4 | 2 | 8 |
| **Total** | | | | **14 × 256 tokens** |

Os valores ficam em `train_gpt2.cu` (bloco `num_processes == 2`, linhas `int B_rank0 = …, accum_rank0 = …;`) e podem ser trocados com `scripts/config.sh`.

## 3. Alterações no código

- **Carga assimétrica** (`train_gpt2.cu`): `B` e `accum` por rank, `global_macro_B` igual à soma das fatias e `offset_B` igual ao início da fatia de cada rank.
- **Leitor de dados** (`llmc/dataloader.h`): avança `global_macro_B × T` tokens por passo. Cada rank lê uma fatia disjunta do mesmo macro-batch, com a mesma seed (42) de embaralhamento nos dois.
- **Normalização:** `dloss = N / (M·T)` com `ncclAvg` nos gradientes. A loss global é somada com `ncclSum` e dividida por `M·T`. O gradiente resultante é igual ao de uma GPU com lote `M`, qualquer que seja a divisão.
- **Instrumentação:** eventos CUDA medem `compute_ms`, `exposed_comm_ms` e `wait_ms`, gravados em `metrics_rank{0,1}.csv`.
- **Log por passo:** inclui `loss`, `norm` (norma do gradiente antes do *clipping*), tempos e espera.

## 4. Ambiente

| | Nó 0: PC | Nó 1: Guilherme |
|---|---|---|
| GPU | GTX 1650 (4 GB) | GTX 1660 SUPER (6 GB) |
| SO | Ubuntu recente no WSL2 (GLIBC 2.42+, GCC 15) | Ubuntu 24.04 no WSL2 (GLIBC 2.39, GCC 13) |
| Driver NVIDIA (Windows) | geração CUDA 13 | geração CUDA 13 |
| CUDA Toolkit | 12.x | 12.x |
| OpenMPI | 5.0.5 (fonte, `/usr/local`) | 5.0.5 (fonte, `/usr/local`) |
| NCCL | 2.32.7 (`/usr/local/lib/libnccl.so.2`) | **o mesmo arquivo** |
| IP no cabo | `10.0.0.1` | `10.0.0.2` |
| Diretório | `/opt/llmc` | `/opt/llmc` |

## 5. Instalação

### 5.1 OpenMPI 5.0.5 (nos dois nós)
As bibliotecas internas evitam incompatibilidades de `hwloc`/`pmix` entre versões diferentes do Ubuntu:
```bash
./configure --prefix=/usr/local --with-hwloc=internal --with-pmix=internal \
            --with-prrte=internal --with-libevent=internal
make -j$(nproc) && sudo make install
```

### 5.2 NCCL 2.32.7 (o mesmo arquivo nos dois nós)
O NCCL 2.22 falha nos drivers da geração CUDA 13 no WSL (`CUDA driver is a stub library`, erro 34). O pacote pip da NVIDIA serve nas duas GLIBCs:
```bash
python3 -m venv /tmp/pipenv
/tmp/pipenv/bin/pip download --no-deps nvidia-nccl-cu12 -d /tmp/nccl
cd /tmp/nccl && unzip -o nvidia_nccl_cu12-*.whl 'nvidia/nccl/lib/*'
sudo cp nvidia/nccl/lib/libnccl.so.2 /usr/local/lib/ && sudo ldconfig
# copie o MESMO arquivo para o outro nó e confira com md5sum
```

### 5.3 Dados e pesos
```bash
./dev/download_starter_pack.sh   # gpt2_124M.bin (FP32), tokenizer e tinyshakespeare
```

### 5.4 Compilação (sempre no nó com GCC 13 / GLIBC mais antiga)
```bash
/usr/local/cuda/bin/nvcc --threads=0 -t=0 --use_fast_math -std=c++17 -O3 \
  --generate-code arch=compute_75,code=[compute_75,sm_75] \
  -DMULTI_GPU -DUSE_MPI -DENABLE_FP32 train_gpt2.cu \
  -I/usr/local/include -L/usr/local/lib -Xlinker -rpath,/usr/local/lib \
  -lcublas -lcublasLt -lnvidia-ml -lnccl -lmpi -o train_gpt2cu
```
Depois, copie o binário para o outro nó. O CUDA 12 não aceita GCC > 13, e um binário compilado com GLIBC mais nova não roda na mais antiga.

## 6. Rede

### 6.1 WSL2
- `C:\Users\<usuário>\.wslconfig`:
  ```ini
  [wsl2]
  networkingMode=mirrored
  vmIdleTimeout=-1
  ```
- Firewall do Hyper-V (PowerShell como admin):
  ```powershell
  Set-NetFirewallHyperVVMSetting -Name '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -DefaultInboundAction Allow
  ```
- SSH no WSL na porta **2222**, com login por chave a partir do nó que roda o `mpirun`, e `~/.ssh/config` com `Port`/`User` de cada IP.

### 6.2 Cabo direto (configuração final)
Os PCs ficam ligados por cabo Gigabit com IPs fixos **sem gateway**, e a internet continua pelo Wi-Fi. Em cada nó (PowerShell como admin; use `10.0.0.2` no segundo):
```powershell
Set-NetIPInterface -InterfaceAlias "Ethernet" -Dhcp Disabled
New-NetIPAddress -InterfaceAlias "Ethernet" -IPAddress 10.0.0.1 -PrefixLength 24
New-NetFirewallRule -DisplayName "llmc cabo" -Direction Inbound -RemoteAddress 10.0.0.2 -Action Allow
wsl --shutdown
```
Como o nome da interface do cabo muda entre as máquinas, `scripts/nccl_wrap.sh` define `NCCL_SOCKET_IFNAME` como a interface que tem o IP `10.0.0.x`.

> Um cabo que negocia só 100 Mbps (~11 MB/s) deixa a rede **pior que o Wi-Fi**. Confira com `Get-NetAdapter` (LinkSpeed = 1 Gbps).

## 7. Como executar

Todos os scripts rodam no **nó 0 (PC)**, em `/opt/llmc`.

| Script | Função |
|---|---|
| `scripts/run_dist.sh NOME [VAR=valor…]` | Roda o treino distribuído e salva `NOME.log`, `NOME_rank0.csv` e `NOME_rank1.csv`. `STEPS=N` define os passos, e `TRAIN_ARGS` acrescenta argumentos ao `train_gpt2cu` |
| `scripts/config.sh B0 ACC0 B1 ACC1` | Muda a divisão no código, recompila no nó 1 e copia o binário |
| `scripts/nccl_wrap.sh` | Escolhe a interface do cabo para o NCCL (precisa estar nos dois nós) |
| `scripts/compare_loss.sh BASE.log DIST.log` | Compara a loss passo a passo e dá um veredito |
| `scripts/analisa.py SEQ arq1 arq2 …` | Médias de `total`/`compute`/`comm`/`wait` e ms por sequência a partir dos CSVs |

`hosts.txt` (a primeira linha é o rank 0):
```
10.0.0.1 slots=1
10.0.0.2 slots=1
```

**Baseline (1 GPU, mesmo macro-batch):**
```bash
./train_gpt2cu -e gpt2_124M.bin -b 2 -t 256 -d 3584 -x 15 -w 0 -v 1000 -m 1 -s 0
```
**Distribuído:**
```bash
./scripts/run_dist.sh cabo1g_1x
./scripts/compare_loss.sh baseline_T256.log cabo1g_1x.log
```
**Varredura do `accum` (exemplo 32×, balanceado):**
```bash
export TRAIN_ARGS="-j dev/data/tinyshakespeare/tiny_shakespeare_train.bin"   # a validação (~32k tokens) é menor que o lote
./scripts/config.sh 2 90 4 67 && STEPS=3 ./scripts/run_dist.sh cabo_32x_bal
```

## 8. Métricas

Cada rank grava `metrics_rank{r}.csv` (em modo *append*: apague antes de cada execução):
```
step,total_ms,compute_ms,exposed_comm_ms,wait_ms
```
| Coluna | Significado |
|---|---|
| `total_ms` | Passo completo (forward, backward, reduce, norma e otimizador) |
| `compute_ms` | Soma de forward + backward dos micro-passos (inclui a comunicação sobreposta ao último backward) |
| `exposed_comm_ms` | Comunicação não escondida pelo backward |
| `wait_ms` | Espera na barreira antes do passo (o nó mais rápido espera o *straggler*) |

> No WSL2, a comunicação quase não se sobrepõe ao backward: o `compute_ms` sai igual nos dois ranks. Para comparar desempenho, use `total_ms` e ms por sequência.

## 9. Resultados

**Integridade (14 sequências/passo, 15 passos):**
- a loss do passo 1 é idêntica até 10⁻⁶ (4,788633 contra 4,788634), a diferença final é de 0,05%, e o Wi-Fi e o cabo dão losses idênticas;
- a **norma do gradiente** no passo 1 tem razão **1,00028** entre distribuído e baseline, então a normalização assimétrica está correta.

**Desempenho (mesmo trabalho por passo):**

| Configuração | s/passo | ms/seq |
|---|---|---|
| 1660 SUPER sozinha | 0,90 | 64,5 |
| Distribuído, cabo 1 Gbps | 6,31 | 450,6 |
| Distribuído, Wi-Fi | ≈ 56 | ≈ 4.000 |

**Varredura do `accum` (cabo):** a comunicação fica fixa em ~5,7 s por sincronização.

| Sequências/passo | 1660S sozinha (ms/seq) | Distribuído (ms/seq) | Speedup |
|---|---|---|---|
| 14 | 64,5 | 450,6 | 0,14× |
| 56 | 58,6 | 146,5 | 0,40× |
| 224 | 58,9 | 71,1 | 0,83× |
| 448 (balanceado 40/60) | 65,8 | 51,4 | 1,14× a 1,28× |
| 896 (balanceado 40/60) | 70,0 | 46,2 | **1,27× a 1,52×** |

O intervalo de speedup usa como referência a 1660S em passos curtos (58,7 ms/seq) ou a do mesmo fator, que fica mais lenta em passos longos, provavelmente por aquecimento. Balancear pela velocidade medida (a 1650 com 40% da carga) deu **−9%** no tempo por sequência. O teto teórico é ~1,62×.

**Conclusão:** juntar GPUs heterogêneas compensa com **rede cabeada**, **muita computação entre sincronizações** (≳ 260 sequências por passo neste setup) e **carga proporcional à velocidade medida** de cada GPU. No Wi-Fi, o distribuído fica até ~60× mais lento que uma GPU sozinha.

## 10. Estrutura do repositório

```
.
├── train_gpt2.cu          # treino: acumulação assimétrica, normalização, instrumentação, norma no log
├── llmc/dataloader.h      # leitor com macro-batch, offsets e acumulação
├── scripts/
│   ├── run_dist.sh        # execução distribuída
│   ├── config.sh          # troca B/accum, recompila e distribui o binário
│   ├── nccl_wrap.sh       # escolhe a interface do cabo para o NCCL
│   ├── compare_loss.sh    # comparação de loss baseline × distribuído
│   └── analisa.py         # resumo dos CSVs de métricas
├── hosts.txt              # hostfile do MPI (rank 0 = GTX 1650)
└── resultados/
    ├── llmc_hetero_analise.pdf
    ├── llmc_hetero_execucao.pdf
    ├── logs/              # *.log das rodadas
    └── csv/               # metrics_*.csv e comparações
```

## 11. Créditos

- Baseado em [`karpathy/llm.c`](https://github.com/karpathy/llm.c) (MIT License).
- Modificações para treino heterogêneo, instrumentação e experimentos: *[nomes dos integrantes do grupo]*.
- Disciplina: Programação Paralela e Distribuída: *[instituição / semestre]*.
