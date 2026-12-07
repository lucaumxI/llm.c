# llm.c-hetero: Acumulação Assimétrica de Gradientes em Clusters Heterogêneos de GPUs

> Fork do [`karpathy/llm.c`](https://github.com/karpathy/llm.c) (C/CUDA + OpenMPI + NCCL) para treinar o **GPT-2 124M** em duas GPUs de **VRAM diferente**, medindo com precisão quanto do tempo de um passo de treino é **computação útil** e quanto é **overhead de comunicação de rede** (`All-Reduce`).

Trabalho prático da disciplina de **Programação Paralela e Distribuída**.

---

## Sumário

1. [Visão geral](#1-visão-geral)
2. [O problema: o *Straggler Effect*](#2-o-problema-o-straggler-effect-em-anéis-de-gpus-heterogêneas)
3. [A solução: Acumulação Assimétrica](#3-a-solução-acumulação-assimétrica-de-gradientes)
4. [O que foi modificado no código](#4-o-que-foi-modificado-no-código)
5. [Requisitos de memória (VRAM)](#5-requisitos-de-memória-vram)
6. [Como executar](#6-como-executar)
7. [Teste de integridade matemática (Entrega Parcial)](#7-teste-de-integridade-matemática-entrega-parcial)
8. [Métricas capturadas nos CSVs](#8-métricas-capturadas-nos-csvs)
9. [Topologias de rede avaliadas](#9-topologias-de-rede-avaliadas)
10. [Solução de problemas](#10-solução-de-problemas)
11. [Estrutura do repositório](#11-estrutura-do-repositório)
12. [Créditos e licença](#12-créditos-e-licença)

---

## 1. Visão geral

| Item | Descrição |
|---|---|
| **Modelo** | GPT-2 124M (dataset: *tinyshakespeare*) |
| **Base de código** | `llm.c` (C/CUDA), MPI para *bootstrap*, NCCL para comunicação |
| **Precisão** | **FP32** (GPUs Turing GTX 16xx, sem Tensor Cores utilizáveis para BF16/FP16 no `llm.c`) |
| **Nó A (rank 0)** | GTX 1650, **4 GB** de VRAM |
| **Nó B (rank 1)** | GTX 1660 Super, **6 GB** de VRAM |
| **Sequência (`T`)** | **512** (ver [seção 5](#5-requisitos-de-memória-vram)) |
| **Objetivo** | Separar e quantificar `compute` × `comunicação exposta` × `espera por straggler` em 3 topologias |

**Hipótese central:** em um cluster com nós de capacidades diferentes, a forma de dividir o *batch* determina se a GPU mais rápida fica ociosa esperando a mais lenta na barreira do `All-Reduce`. Com **acumulação de gradientes assimétrica**, cada nó processa um número diferente de *micro-batches*, de modo que ambos terminem o mesmo **macro-batch** aproximadamente ao mesmo tempo, e a razão computação/comunicação aumenta (a rede é usada uma vez por macro-batch, não por micro-batch).

---

## 2. O problema: o *Straggler Effect* em anéis de GPUs heterogêneas

### 2.1 Treino data-parallel síncrono

No paralelismo de dados, cada GPU mantém uma cópia completa do modelo, calcula gradientes sobre uma fração do batch e, ao final de cada passo, todas executam um **All-Reduce** para obter o gradiente médio. O All-Reduce é uma **barreira implícita**: nenhuma GPU pode atualizar seus pesos antes de todas terem contribuído.

```
tempo do passo  =  max_r( T_compute(r) )  +  T_comm
```

### 2.2 O que é o *straggler*

*Straggler* é o nó que chega por último à barreira. Se o particionamento é **simétrico** (mesmo `B` em todos os nós) e as GPUs têm capacidades distintas, o nó mais rápido termina antes e fica **ocioso** em `T_wait = T_compute(lento) − T_compute(rápido)`. Pior: a **VRAM** limita o `B` máximo do nó menor (4 GB), então um particionamento simétrico seria forçado a usar o `B` do menor nó, subutilizando o de 6 GB.

### 2.3 Custo do All-Reduce em anel

Em um anel NCCL com `N` GPUs e gradientes de `S` bytes, a comunicação *bandwidth-bound* é aproximadamente:

$$
T_{comm} \approx \frac{2\,(N-1)}{N}\cdot\frac{S}{BW} + 2\,(N-1)\,\alpha
$$

Para o GPT-2 124M em FP32, `S ≈ 124M × 4 B ≈ 0,5 GB` por passo. Em uma LAN de 1 Gbit/s (~125 MB/s úteis) isso representa alguns segundos; em uma WAN via Tailscale (maior latência `α`, menor `BW`) é ainda pior. O `T_comm` é um custo **fixo por sincronização**: a forma de reduzir seu peso relativo é **fazer mais computação entre sincronizações**, exatamente o que a acumulação de gradientes faz.

---

## 3. A solução: Acumulação Assimétrica de Gradientes

Cada rank processa seu macro-batch local em `accum` micro-batches de tamanho `B`, **acumulando** gradientes localmente e sincronizando via NCCL só no **último** micro-passo.

| Nó | GPU | `B` (micro-batch) | `accum` | Sequências por passo |
|---|---|---|---|---|
| Rank 0 | GTX 1650 (4 GB) | 2 | 3 | 2 × 3 = **6** |
| Rank 1 | GTX 1660 Super (6 GB) | 4 | 2 | 4 × 2 = **8** |
| **Macro-batch global** | | | | **6 + 8 = 14** sequências (`14 × T` tokens) |

- O nó menor usa `B` pequeno para caber na VRAM e compensa com **mais** passos de acumulação.
- O nó maior usa `B` maior e **menos** passos.
- Ambos processam fatias disjuntas do mesmo macro-batch de 14 sequências. A divisão 6/8 é o ponto de partida; o valor de `wait_ms` (seção 8) indica se o balanceamento precisa ser reajustado.

---

## 4. O que foi modificado no código

### 4.1 Particionamento de carga (`train_gpt2.cu`, função `main`)

O bloco *"LÓGICA DE ACUMULAÇÃO ASSIMÉTRICA"* define, para cada caso, o micro-batch `B`, o número de passos de acumulação, o macro-batch global e o *offset* de leitura de cada rank:

```c
int local_accum    = 1;
int global_macro_B = B * multi_gpu_config.num_processes;
int offset_B       = B * multi_gpu_config.process_rank;

if (multi_gpu_config.num_processes == 2) {
    int B_rank0 = 2, accum_rank0 = 3;   // GTX 1650  (4 GB)  -> 6 seq.
    int B_rank1 = 4, accum_rank1 = 2;   // GTX 1660S (6 GB)  -> 8 seq.

    B           = (rank == 0) ? B_rank0     : B_rank1;
    local_accum = (rank == 0) ? accum_rank0 : accum_rank1;

    int macro_B_rank0 = B_rank0 * accum_rank0;               // 6
    int macro_B_rank1 = B_rank1 * accum_rank1;               // 8
    global_macro_B = macro_B_rank0 + macro_B_rank1;          // 14
    offset_B = (rank == 0) ? 0 : macro_B_rank0;
} else if (total_batch_size != -1) {
    // 1 GPU: permite acumular com -b pequeno e -d (ex.: -b 2 -d 7168 -> accum = 7)
    assert(total_batch_size % (B * T) == 0);
    local_accum    = total_batch_size / (B * T);
    global_macro_B = B * local_accum;
}

int grad_accum_steps  = local_accum;
int tokens_per_fwdbwd = global_macro_B * T;
if (total_batch_size == -1) { total_batch_size = tokens_per_fwdbwd; }
assert(total_batch_size == tokens_per_fwdbwd);
```

Pontos importantes:

- Com **2 processos**, `B` e `accum` vêm exclusivamente das constantes acima; as flags `-b` e `-d` são ignoradas (e um `-d` inconsistente aciona o `assert`).
- Com **1 processo**, o ramo `else if` permite reproduzir o macro-batch de 14 sequências **com acumulação** (`-b 2 -d 7168`), o que é essencial para o baseline caber na VRAM.
- O trecho original do `llm.c` que recalculava `grad_accum_steps = total_batch_size / tokens_per_fwdbwd` foi removido: ele sobrescreveria o `accum` assimétrico de cada rank.

### 4.2 Leitor de dados (`dataloader.h`)

`dataloader_init` recebe agora `global_macro_B`, `offset_macro_B` e `accum_steps`:

- O "passo global" no arquivo de tokens avança de **`global_macro_B × T`** em **`global_macro_B × T`** tokens.
- Cada rank começa em `offset_macro_B × T` dentro do macro-batch e, a cada micro-passo, avança `B × T`:

$$
\text{offset} = \underbrace{\text{macro\_step}\cdot M\,T}_{\text{avanço global}} + \underbrace{\text{off}_r\,T}_{\text{fatia do rank}} + \underbrace{\text{micro\_step}\cdot B_r\,T}_{\text{micro-batch}}
$$

em que `M = global_macro_B`, `off_r` é o offset do rank e `B_r` o seu micro-batch.

- A *seed* do embaralhamento é **fixa (42), sem o rank**. Os dois nós sorteiam a mesma permutação de macro-batches e leem **fatias disjuntas** do mesmo macro-batch, sem sobreposição nem duplicação de dados.
- `dataloader_next_batch` só avança de *shard* após `shard_num_samples × accum_steps` micro-passos.

### 4.3 Integridade matemática do gradiente e da loss

Seja `M` o macro-batch global (em sequências), `T` o comprimento de sequência e `N` o número de processos. O objetivo é o gradiente da **média da loss sobre os `M·T` tokens**:

$$
g = \frac{1}{M\,T}\sum_{t=1}^{M T}\nabla \ell_t
$$

O reduce de gradientes do `llm.c` usa `ncclAvg` (soma dividida por `N`). Para compensar essa divisão e ponderar corretamente nós com cargas distintas, o `dloss` passado ao classificador fusionado é:

```c
const float dloss = (float)num_processes / (float)(model->global_macro_batch * T);
```

Cada rank acumula localmente `S_r = (N / (M·T)) · Σ_{t ∈ rank r} ∇ℓ_t` ao longo dos seus micro-passos. Após o `ncclAvg`:

$$
\frac{1}{N}\sum_{r=1}^{N} S_r \;=\; \frac{1}{M\,T}\sum_{t=1}^{M T}\nabla\ell_t \;=\; g
$$

que é o gradiente de um único processo com batch `M`, **independentemente de como `M` foi dividido entre os ranks**.

**Loss global.** A soma da loss por token de cada rank (acumulada em `acts.losses` ao longo dos micro-passos) é reduzida com **`ncclSum`** (antes era `ncclAvg`, que dividiria por `N` indevidamente) e normalizada:

```c
ncclAllReduce(accumulated_mean_loss, accumulated_mean_loss, 1, ncclFloat, ncclSum, ...);
mean_loss /= (float)(global_macro_batch * T);
```

**Validação.** A loss média local é ponderada pelo tamanho do macro-batch do nó antes da soma:

```c
val_loss = multi_gpu_cpu_float_sum(val_loss * (B * grad_accum_steps), &cfg) / global_macro_B;
```

> A *val loss* **não é comparável** entre 1 e 2 GPUs: cada rank consome micro-batches de tamanhos diferentes na validação. A comparação de integridade usa a **loss de treino** (seção 7).

### 4.4 Instrumentação de compute × rede × espera

Eventos CUDA adicionados ao struct `GPT2`:

| Evento | Onde é gravado |
|---|---|
| `ev_wait_start` / `ev_wait_end` | Em torno de um `multi_gpu_barrier` cronometrado, **antes** do início de cada passo |
| `ev_fwd_start` | Início de cada micro-passo (antes do `gpt2_forward`) |
| `ev_compute_end` | Fim do `backward` (na `main_stream`), antes dos reduces finais |
| `ev_nccl_end` | Fim dos reduces finais, gravado na **stream do NCCL** |

A barreira inicial isola o *straggler effect*: o nó mais rápido registra em `wait_ms` o tempo que esperou o mais lento, sem contaminar `compute_ms`. Os resultados são escritos em `metrics_rank0.csv` e `metrics_rank1.csv`.

---

## 5. Requisitos de memória (VRAM)

Estimativa para GPT-2 124M em **FP32, sem cuDNN, `recompute=1`**, com `-w 0` (sem cópia mestre de pesos) e ~0,4 GiB de contexto CUDA. Sem cuDNN o tensor de atenção ocupa `L·B·NH·T²` floats (576 MiB por sequência em `T=1024`), o que domina o consumo.

| `T` | MiB por sequência | `B=1` | `B=2` | `B=4` | `B=14` |
|---|---|---|---|---|---|
| 256 | ~201 | 2,5 GiB | 2,7 GiB | 3,1 GiB | 5,0 GiB |
| **512** | ~475 | 2,7 GiB | **3,2 GiB** | **4,1 GiB** | 8,8 GiB |
| 1024 | ~1238 | 3,5 GiB | 4,7 GiB | 7,1 GiB | 19,2 GiB |

Consequências:

- Com `T=1024` o par `B=2` (4,7 GiB) e `B=4` (7,1 GiB) **não cabe** nas GPUs de 4 GB e 6 GB. Por isso todos os testes usam **`T=512`**.
- O macro-batch de 14 sequências **não cabe de uma vez** em uma única GPU; o baseline usa acumulação (`-b 2 -d 7168`).
- Use **a mesma `T` e as mesmas flags** (`-w 0`, etc.) no baseline e no teste distribuído.
- São estimativas: confirme com `nvidia-smi` e deixe 0,3–0,5 GiB de folga. No WSL2/desktop, feche aplicativos que usem a GPU.

---

## 6. Como executar

### 6.1 Pré-requisitos

- 2 máquinas **Debian/Ubuntu** (ou WSL2) com GPU NVIDIA e **driver já instalado** (no WSL2, o driver fica no **Windows**).
- Mesma versão do código, dos dados e dos pesos em **ambas** as máquinas, no mesmo caminho.
- SSH sem senha entre os nós (necessário ao `mpirun`).

### 6.2 Setup automatizado (recomendado)

O script `requisitos.sh` instala **tudo** e compila o binário. Execute na raiz do repositório, em **cada nó**:

```bash
chmod +x requisitos.sh
./requisitos.sh
```

O que ele faz:

| Etapa | Ação |
|---|---|
| 1 | Pacotes de sistema: `build-essential`, OpenMPI, SSH, Python/venv, e **GCC 13** (se o GCC padrão for > 13) |
| 2 | **CUDA Toolkit** do repositório NVIDIA (detecta WSL2 × Linux nativo; instala só o toolkit, nunca o driver) |
| 3 | **NCCL** casando com a versão do CUDA |
| 4 | `PATH` e `LD_LIBRARY_PATH` no `~/.bashrc` |
| 5 | **Teste de compatibilidade** `nvcc` × glibc e, se necessário, correção automática (ver [seção 10](#10-solução-de-problemas)) |
| 6 | `venv`, `requirements.txt`, dataset *tinyshakespeare* e pesos `gpt2_124M.bin` |
| 7 | Compilação `make train_gpt2cu PRECISION=FP32` |
| 8 | Opcionais: Tailscale e execução do baseline |

Variáveis opcionais:

```bash
CUDA_VERSION=12-6        # versão do toolkit (formato apt)
INSTALL_TAILSCALE=1      # instala o Tailscale (topologia WAN)
RUN_BASELINE=1           # roda o baseline de 1 GPU ao final
```

Exemplo: `INSTALL_TAILSCALE=1 RUN_BASELINE=1 ./requisitos.sh`.

### 6.3 Setup manual (resumo)

```bash
sudo apt-get install -y build-essential python3-venv python3-pip openmpi-bin libopenmpi-dev gcc-13 g++-13
# CUDA Toolkit + NCCL a partir do repositório NVIDIA (cuda-toolkit-12-6, libnccl2, libnccl-dev)

python3 -m venv venv_llmc && source venv_llmc/bin/activate
pip install -r requirements.txt
python dev/data/tinyshakespeare.py     # dataset
python train_gpt2.py                   # gera gpt2_124M.bin (FP32)

export PATH=/usr/local/cuda/bin:$PATH
make clean
make train_gpt2cu PRECISION=FP32 NVCC="/usr/local/cuda/bin/nvcc -ccbin g++-13"
```

> O `make train_gpt2cu` sem `PRECISION=FP32` compila em **BF16** (padrão do `llm.c`), inadequado para Turing. Em uma build FP32 use o checkpoint FP32 (`-e gpt2_124M.bin`).

O cabeçalho do `make` deve mostrar `✓ NCCL found`, `✓ MPI enabled` e `✓ nvcc found`.

### 6.4 Baseline (1 GPU)

Rode na GPU de 6 GB. O baseline define o "gabarito" de loss e usa **o mesmo macro-batch global do teste distribuído (14 sequências)**, obtido por acumulação:

```bash
source venv_llmc/bin/activate
rm -f metrics_rank0.csv metrics_rank1.csv

./train_gpt2cu -e gpt2_124M.bin -t 512 -b 2 -d 7168 -x 15 \
               -w 0 -v 1000 -m 1 -s 0 2>&1 | tee baseline_1gpu_run1.log
```

| Flag | Função |
|---|---|
| `-e gpt2_124M.bin` | Pesos FP32 (o padrão do código é o arquivo `_bf16`) |
| `-t 512` | Sequência de 512 tokens |
| `-b 2 -d 7168` | Micro-batch 2 e batch total de `14 × 512 = 7168` tokens, ou seja, `accum = 7` |
| `-x 15` | 15 passos de treino |
| `-w 0` | Sem cópia mestre em float dos pesos (economiza ~0,46 GiB) |
| `-v 1000 -m 1` | Validação mínima (ela ainda roda no passo 0 e no último) |
| `-s 0` | Sem geração de texto |

Confira no cabeçalho: `micro batch size B = 2`, `total batch size = 7168`, `grad_accum_steps = 7`, `train_num_batches = 15`.

**Quando parar:** o programa termina sozinho. Imprime uma linha por passo até `step 15/15 | loss X.XXXXXX | ...`, faz a validação final e volta ao prompt. **Não interrompa com Ctrl+C** e **mantenha `-x 15`** também no teste de 2 GPUs: o LR segue um cosseno ao longo de `train_num_batches` passos, então rodar mais passos tornaria a loss do passo 15 incomparável.

Rode o baseline **duas vezes** (`baseline_1gpu_run2.log`, apagando antes o `metrics_rank0.csv`). A diferença entre as duas rodadas é o **piso de ruído numérico**.

### 6.5 Teste distribuído (2 GPUs, MPI + NCCL)

Crie `hosts.txt` com um slot por nó, **rank 0 = nó de 4 GB**:

```
IP_NO_1650  slots=1
IP_NO_1660S slots=1
```

```bash
source venv_llmc/bin/activate
rm -f metrics_rank0.csv metrics_rank1.csv

mpirun -np 2 --hostfile hosts.txt \
  --mca btl_tcp_if_include <INTERFACE_DE_REDE> \
  -x PATH -x LD_LIBRARY_PATH \
  -x NCCL_SOCKET_IFNAME=<INTERFACE_DE_REDE> \
  -x NCCL_IB_DISABLE=1 \
  -x NCCL_P2P_DISABLE=1 \
  -x NCCL_DEBUG=INFO \
  ./train_gpt2cu -e gpt2_124M.bin -t 512 -x 15 -w 0 -v 1000 -m 1 -s 0
```

| Variável | Função |
|---|---|
| `NCCL_SOCKET_IFNAME` | Interface do NCCL: Ethernet na **LAN** (ex.: `eth0`) ou `tailscale0` na **WAN** |
| `NCCL_IB_DISABLE=1` | Sem InfiniBand; força transporte por sockets TCP |
| `NCCL_P2P_DISABLE=1` | Sem P2P/NVLink (cada nó tem uma única GPU) |
| `NCCL_DEBUG=INFO` | Mostra o transporte escolhido (confirma a interface usada) |
| `--mca btl_tcp_if_include` | Restringe a interface do *bootstrap* do OpenMPI |

Observações:

- **Não** passe `-b` nem `-d`: `B` e `accum` de cada rank vêm do bloco assimétrico. Passe o **mesmo** `-t`, `-w`, `-x` e demais hiperparâmetros do baseline.
- O `llm.c` usa a inicialização `mpi`; `rank` e `num_processes` vêm do `mpirun`.
- **WAN:** use os IPs `100.x.y.z` do Tailscale no `hosts.txt` e `tailscale0` nas variáveis.
- **WSL2:** por padrão a rede é NAT e o outro nó não alcança o MPI/NCCL. No Windows 11 (22H2+), crie `C:\Users\<você>\.wslconfig` com `[wsl2]` e `networkingMode=mirrored`, depois rode `wsl --shutdown`. Em ambos os nós, inicie o SSH (`sudo service ssh start`).

---

## 7. Teste de integridade matemática (Entrega Parcial)

Prova de que a alocação heterogênea **não altera** o resultado da descida de gradiente estocástica.

| Teste | Configuração | Macro-batch global |
|---|---|---|
| **Baseline** | 1 GPU, `-b 2 -d 7168` (7 micro-batches de 2) | 14 sequências |
| **Distribuído** | 2 GPUs, LAN. Rank 0: `B=2, accum=3` (6 seq.); Rank 1: `B=4, accum=2` (8 seq.) | 6 + 8 = 14 sequências |

**Procedimento**

1. Rodar o baseline (duas vezes) e anotar a `loss` do passo 15.
2. Rodar o teste distribuído com os mesmos dados, pesos iniciais e hiperparâmetros.
3. Comparar a `loss` do passo 15 impressa pelo rank 0.

**Critério de sucesso:** loss **idêntica** ou diferindo apenas por ruído de ponto flutuante FP32 (a ordem de soma muda com o `ncclSum` e com micro-batches de tamanhos diferentes). Use como referência o piso de ruído medido entre as duas rodadas do baseline. Uma divergência já nas primeiras casas decimais indica erro de lógica (`dloss`, offsets).

**Por que deve funcionar:** os dois testes consomem **exatamente o mesmo conjunto de `14 × T` tokens por passo** (no teste distribuído, o rank 0 lê as sequências `[0, 6)` e o rank 1 as `[6, 14)` de cada macro-batch; no baseline, os 7 micro-batches cobrem `[0, 14)`), e as normalizações da seção 4.3 garantem que gradiente e loss sejam a média sobre esses mesmos tokens.

---

## 8. Métricas capturadas nos CSVs

Cada rank grava seu próprio arquivo (`metrics_rank0.csv`, `metrics_rank1.csv`) com uma linha por passo. O arquivo é aberto em modo *append*: **apague os CSVs antes de cada nova execução**.

```csv
step,total_ms,compute_ms,exposed_comm_ms,wait_ms
```

| Coluna | Significado | Como é medida |
|---|---|---|
| `step` | Índice do passo (começa em 1) | n/a |
| `total_ms` | Tempo total do passo no rank (forward, backward, reduce, norma do gradiente e otimizador) | Eventos `start`/`end` em torno de todo o passo |
| `compute_ms` | **Computação útil na GPU**: soma, sobre todos os micro-passos, do tempo de forward + backward | Σ `cudaEventElapsedTime(ev_fwd_start, ev_compute_end)` |
| `exposed_comm_ms` | **Comunicação de rede exposta**: tempo do `All-Reduce` **não escondido** pela computação (do fim do backward até o fim dos reduces na stream do NCCL) | `max(0, ev_nccl_end − ev_compute_end)` no último micro-passo |
| `wait_ms` | **Espera por stragglers**: tempo bloqueado na barreira antes do passo | `ev_wait_start → ev_wait_end` em torno do `multi_gpu_barrier` |

### Como interpretar

- **`exposed_comm_ms`** mede apenas a parte da comunicação **não** sobreposta (*overlap*) ao backward. Os reduces são disparados em *buckets* durante o backward do último micro-passo, e a parte sobreposta fica dentro de `compute_ms`.
- **`wait_ms` alto em um nó** indica que ele é o mais rápido e está ocioso: o balanceamento 6/8 deve ser ajustado. Idealmente `wait_ms` é pequeno em ambos.
- **Fração de comunicação:** `exposed_comm_ms / (compute_ms + exposed_comm_ms)`.
- **Razão computação/comunicação:** `compute_ms / exposed_comm_ms`. Quanto maior, melhor a escalabilidade da topologia.
- Descarte o **passo 1** nas análises (inicialização de cuBLAS/NCCL e *warm-up*).
- `compute_ms + exposed_comm_ms + wait_ms` não precisa somar `total_ms`: o `total_ms` inclui norma do gradiente e otimizador, e `wait_ms` é medido antes do cronômetro do passo.

Análise rápida:

```python
import pandas as pd

for r in (0, 1):
    df = pd.read_csv(f"metrics_rank{r}.csv").iloc[1:]   # descarta o warm-up
    df["comm_frac"] = df.exposed_comm_ms / (df.compute_ms + df.exposed_comm_ms)
    print(f"rank {r}:\n", df[["compute_ms", "exposed_comm_ms", "wait_ms", "comm_frac"]].mean(), "\n")
```

---

## 9. Topologias de rede avaliadas

| # | Topologia | Interface NCCL | Finalidade |
|---|---|---|---|
| 1 | **1 GPU local** | n/a | Baseline de loss (gabarito) e de tempo de compute puro |
| 2 | **2 GPUs via LAN** | Ethernet local | Comunicação de baixa latência (primeiros gráficos de compute × comunicação) |
| 3 | **2 GPUs via WAN (Tailscale)** | `tailscale0` | Comunicação de alta latência e menor largura de banda |

---

## 10. Solução de problemas

| Sintoma | Causa | Solução |
|---|---|---|
| `nvcc not found, skipping GPU/CUDA builds` e `-t=0: not found` | `nvcc` fora do `PATH` | `export PATH=/usr/local/cuda/bin:$PATH` (o `requisitos.sh` grava isso no `~/.bashrc`) |
| `unsupported GNU version! gcc versions later than 13 are not supported` | GCC do sistema mais novo que o suportado pelo CUDA 12.x | Instalar `gcc-13 g++-13` e compilar com `NVCC="/usr/local/cuda/bin/nvcc -ccbin g++-13"` |
| `exception specification is incompatible with that of previous function "cospi"/"sinpi"/"rsqrt"` | glibc novo declara essas funções com `noexcept`; o cabeçalho do CUDA 12.6 não | Adicionar `noexcept (true)` às 6 declarações em `.../targets/x86_64-linux/include/crt/math_functions.h` (feito automaticamente pelo `requisitos.sh`; backup em `math_functions.h.bak`) |
| Centenas de erros em cascata a partir de uma linha como `expected a ";"` | Falta de `}` fechando uma função (ex.: `gpt2_backward_and_reduce`) | Corrigir o primeiro erro de sintaxe e recompilar; os demais desaparecem |
| `out of memory` | `B`/`T` grandes para a VRAM | Reduzir `T`, usar `-w 0`, ou diminuir `B` aumentando `accum` (mantendo `B × accum`) |
| `✗ NCCL is not found` / `✗ MPI not found` | Pacotes ausentes | `sudo apt-get install libnccl2 libnccl-dev openmpi-bin libopenmpi-dev` |

---

## 11. Estrutura do repositório

```
.
├── train_gpt2.cu      # treino (acumulação assimétrica, loss/gradiente corrigidos, instrumentação)
├── dataloader.h       # leitor de dados com macro-batch, offsets e acumulação
├── requisitos.sh      # setup completo: dependências, CUDA, NCCL, venv, dados, pesos e compilação
├── hosts.txt          # (criar) hostfile do mpirun
├── baseline_1gpu_run*.log  # (gerado) logs do baseline
├── metrics_rank0.csv  # (gerado) métricas do rank 0
└── metrics_rank1.csv  # (gerado) métricas do rank 1
```

---

## 12. Créditos e licença

- Baseado em [`karpathy/llm.c`](https://github.com/karpathy/llm.c) (MIT License).
- Modificações para treino heterogêneo e instrumentação: Lucas Nunes Garcia, Guilherme da Silva Barbosa, Gabriely da Silva Barbosa, João Pedro Scarpat Bizineli
- Disciplina: Programação Paralela e Distribuída, UFSCar, 2026/2