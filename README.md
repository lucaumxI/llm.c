# llm.c-hetero: Acumulação Assimétrica de Gradientes em Clusters Heterogêneos de GPUs

> Fork do [`karpathy/llm.c`](https://github.com/karpathy/llm.c) (C/CUDA + OpenMPI + NCCL) para treinar o **GPT-2 124M** em duas GPUs de **VRAM diferente**, medindo com precisão quanto do tempo de um passo de treino é **computação útil** e quanto é **overhead de comunicação de rede** (`All-Reduce`).

Trabalho prático da disciplina de **Programação Paralela e Distribuída**.

---

## Sumário

1. [Visão geral](#1-visão-geral)
2. [O problema: o *Straggler Effect*](#2-o-problema-o-straggler-effect-em-anéis-de-gpus-heterogêneas)
3. [A solução: Acumulação Assimétrica](#3-a-solução-acumulação-assimétrica-de-gradientes)
4. [Detalhamento das alterações no código](#4-detalhamento-das-alterações-no-código)
5. [Como executar](#5-como-executar)
6. [Teste de integridade matemática (Entrega Parcial)](#6-teste-de-integridade-matemática-entrega-parcial)
7. [Métricas capturadas nos CSVs](#7-métricas-capturadas-nos-csvs)
8. [Topologias de rede avaliadas](#8-topologias-de-rede-avaliadas)
9. [Estrutura do repositório](#9-estrutura-do-repositório)
10. [Créditos e licença](#10-créditos-e-licença)

---

## 1. Visão geral

| Item | Descrição |
|---|---|
| **Modelo** | GPT-2 124M (dataset: *tinyshakespeare*) |
| **Base de código** | `llm.c` (C/CUDA), MPI para *bootstrap*, NCCL para comunicação |
| **Precisão** | **FP32** (as GPUs Turing GTX 16xx não possuem Tensor Cores utilizáveis para BF16/FP16 no `llm.c`) |
| **Nó A** | GTX 1650, **4 GB** de VRAM |
| **Nó B** | GTX 1660 Super, **6 GB** de VRAM |
| **Objetivo** | Separar e quantificar `compute` × `comunicação exposta` × `espera por straggler` em 3 topologias |

**Hipótese central:** em um cluster com nós de capacidades diferentes, a forma de dividir o *batch* determina se a GPU mais rápida fica ociosa esperando a mais lenta na barreira do `All-Reduce`. Usando **acumulação de gradientes assimétrica**, cada nó processa um número diferente de *micro-batches*, de modo que ambos terminem o mesmo **macro-batch** aproximadamente ao mesmo tempo, e a razão computação/comunicação aumenta (a rede é usada uma vez por macro-batch, não por micro-batch).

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

Para o GPT-2 124M em FP32, `S ≈ 124M × 4 B ≈ 0,5 GB` por passo. Com `N = 2`, cada nó envia/recebe da ordem de `S` bytes por passo. Em uma LAN de 1 Gbit/s (~125 MB/s úteis) isso representa alguns segundos; em uma WAN via Tailscale (maior latência `α`, menor `BW`) é ainda pior. Por isso o `T_comm` é um custo **fixo por sincronização**: a forma de reduzir seu peso relativo é **fazer mais computação entre sincronizações**, exatamente o que a acumulação de gradientes faz.

---

## 3. A solução: Acumulação Assimétrica de Gradientes

Cada rank processa seu macro-batch local em `accum` micro-batches de tamanho `B`, **acumulando** gradientes localmente e só sincronizando via NCCL no **último** micro-passo.

| Nó | GPU | `B` (micro-batch) | `accum` | Sequências por passo |
|---|---|---|---|---|
| Rank 0 | GTX 1650 (4 GB) | 2 | 3 | 2 × 3 = **6** |
| Rank 1 | GTX 1660 Super (6 GB) | 4 | 2 | 4 × 2 = **8** |
| **Macro-batch global** | | | | **6 + 8 = 14** sequências (`14 × T` tokens) |

- O nó menor usa `B` pequeno para caber na VRAM e compensa com **mais** passos de acumulação.
- O nó maior usa `B` maior e **menos** passos.
- Ambos processam fatias disjuntas do mesmo macro-batch de 14 sequências, e a divisão 6/8 é o ponto de partida para equilibrar o tempo de compute. O valor de `wait_ms` (seção 7) indica se o balanceamento precisa ser reajustado.

> **Importante:** o par `(B, accum)` de cada rank é definido por constantes no bloco *"LÓGICA DE ACUMULAÇÃO ASSIMÉTRICA"* de `train_gpt2.cu` (função `main`). Garanta que esses valores correspondam à tabela acima antes de compilar, e que o macro-batch global (`14`) seja o mesmo usado no baseline de 1 GPU.

---

## 4. Detalhamento das alterações no código

### 4.1 Assimetria de carga (`train_gpt2.cu`)

Para `num_processes == 2`, a configuração é escolhida com base em `multi_gpu_config.process_rank`:

```c
if (multi_gpu_config.num_processes == 2) {
    int B_rank0 = 2, accum_rank0 = 3;   // GTX 1650  (4 GB)
    int B_rank1 = 4, accum_rank1 = 2;   // GTX 1660S (6 GB)

    B           = (rank == 0) ? B_rank0     : B_rank1;
    local_accum = (rank == 0) ? accum_rank0 : accum_rank1;

    int macro_B_rank0 = B_rank0 * accum_rank0;   // 6
    int macro_B_rank1 = B_rank1 * accum_rank1;   // 8
    global_macro_B = macro_B_rank0 + macro_B_rank1;          // 14
    offset_B       = (rank == 0) ? 0 : macro_B_rank0;        // início da fatia do rank
}
grad_accum_steps = local_accum;
```

### 4.2 Aritmética do leitor de dados (`dataloader.h`)

O `dataloader_init` recebe agora `global_macro_B`, `offset_macro_B` e `accum_steps`:

- O "passo global" no arquivo de tokens avança de **`global_macro_B × T` em `global_macro_B × T`** tokens (`total_batch_size_bytes`).
- Cada rank começa em `offset_macro_B × T` dentro do macro-batch (`local_batch_offset_bytes`) e, a cada micro-passo, avança `B × T` (`micro_offset_bytes`).
- O offset de leitura é, portanto:

$$
\text{offset} = \underbrace{\text{macro\_step}\cdot M\,T}_{\text{avanço global}} + \underbrace{\text{off}_r\,T}_{\text{fatia do rank}} + \underbrace{\text{micro\_step}\cdot B_r\,T}_{\text{micro-batch}}
$$

em que `M = global_macro_B`, `off_r` é o offset do rank e `B_r` seu micro-batch.

- A `seed` do embaralhamento é **fixa (42) e independente do rank**. Assim, os dois nós sorteiam a mesma permutação de macro-batches e leem **fatias disjuntas** do mesmo macro-batch, sem sobreposição (sem vazamento/duplicação de dados).
- `dataloader_next_batch` avança de *shard* apenas depois de `shard_num_samples × accum_steps` micro-passos.

### 4.3 Integridade matemática do gradiente e da loss

Seja `M` o macro-batch global (em sequências), `T` o comprimento de sequência e `N` o número de processos. O objetivo é obter o gradiente da **média da loss sobre todos os `M·T` tokens**:

$$
g = \frac{1}{M\,T}\sum_{t=1}^{M T}\nabla \ell_t
$$

O reduce de gradientes do `llm.c` original usa `ncclAvg` (soma dividida por `N`). Para compensar essa divisão e ponderar corretamente nós com cargas distintas, o `dloss` passado ao classificador fusionado é:

```c
const float dloss = (float)num_processes / (float)(model->global_macro_batch * T);
```

Cada rank acumula localmente `S_r = (N / (M·T)) · Σ_{t ∈ rank r} ∇ℓ_t` ao longo dos seus micro-passos. Após o `ncclAvg`:

$$
\frac{1}{N}\sum_{r=1}^{N} S_r \;=\; \frac{1}{M\,T}\sum_{t=1}^{M T}\nabla\ell_t \;=\; g
$$

que é exatamente o gradiente de um único processo com batch `M`, **independentemente de como `M` foi dividido entre os ranks**.

**Loss global.** A soma da loss por token de cada rank (acumulada em `acts.losses` ao longo dos micro-passos) é reduzida com **`ncclSum`** (antes era `ncclAvg`, o que dividiria por `N` indevidamente), e então normalizada:

```c
ncclAllReduce(accumulated_mean_loss, accumulated_mean_loss, 1, ncclFloat, ncclSum, ...);
mean_loss /= (float)(global_macro_batch * T);
```

**Validação.** Cada nó calcula sua loss média local de validação; ela é ponderada pelo seu tamanho de macro-batch antes da soma entre nós:

```c
val_loss = multi_gpu_cpu_float_sum(val_loss * (B * grad_accum_steps), &cfg) / global_macro_B;
```

### 4.4 Instrumentação de compute × rede × espera

Foram adicionados eventos CUDA ao struct `GPT2`:

| Evento | Onde é gravado |
|---|---|
| `ev_wait_start` / `ev_wait_end` | Em torno de um `multi_gpu_barrier` cronometrado, **antes** do início de cada passo |
| `ev_fwd_start` | Início de cada micro-passo (antes do `gpt2_forward`) |
| `ev_compute_end` | Fim do `backward` (na `main_stream`), antes dos reduces finais |
| `ev_nccl_end` | Fim dos reduces finais, gravado na **stream do NCCL** |

A barreira inicial isola o *straggler effect*: o nó mais rápido registra, em `wait_ms`, o tempo que ficou esperando o mais lento antes de começar o passo, sem contaminar `compute_ms`.

---

## 5. Como executar

### 5.1 Pré-requisitos

- 2 máquinas Linux (Debian/Ubuntu) com GPU NVIDIA, driver e **CUDA Toolkit** instalados (`nvcc --version`)
- **NCCL** instalado (`libnccl2` e `libnccl-dev`)
- Mesma versão do código, dos dados e dos pesos em **ambas** as máquinas, no mesmo caminho
- SSH sem senha entre os nós (necessário ao `mpirun`)

### 5.2 Instalação das dependências

```bash
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip openmpi-bin openmpi-doc libopenmpi-dev
```

### 5.3 Ambiente Python, dados e pesos

O script `requisitos.sh` automatiza o ambiente (venv + dependências), o download do dataset, a geração dos pesos iniciais e a compilação:

```bash
chmod +x requisitos.sh
./requisitos.sh
```

Etapas executadas manualmente, se preferir:

```bash
python3 -m venv venv_llmc
source venv_llmc/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

python dev/data/tinyshakespeare.py   # gera dev/data/tinyshakespeare/*.bin
python train_gpt2.py                 # baixa o GPT-2 124M e gera gpt2_124M.bin (FP32) e gpt2_124M_bf16.bin
```

### 5.4 Compilação em FP32

As GPUs Turing exigem **FP32**. Compile explicitamente com:

```bash
make clean
PRECISION=FP32 USE_CUDNN=0 make train_gpt2cu
```

> Atenção: `make train_gpt2cu` sem `PRECISION=FP32` compila em **BF16** (padrão do `llm.c`). Se for usar o `requisitos.sh`, ajuste a linha do `make` para incluir `PRECISION=FP32`.

Em uma build FP32, use o checkpoint FP32 (`-e gpt2_124M.bin`).

Repita a compilação em **cada nó** (ou compile uma vez e copie o binário, se as arquiteturas forem idênticas, que é o caso aqui).

### 5.5 Teste Baseline (1 GPU)

O baseline define o "gabarito" de loss. Ele deve usar **o mesmo macro-batch global do teste distribuído (14 sequências)** e os mesmos hiperparâmetros:

```bash
rm -f metrics_rank0.csv metrics_rank1.csv

./train_gpt2cu -e gpt2_124M.bin -b 14 -x 15
```

Anote o valor de `loss` na linha `step 15/15`:

```
step   15/15 | loss X.XXXXXX | lr ... | total ... ms | compute ... ms | comm exposta ... ms | espera ... ms
```

> Se `B = 14` não couber na VRAM da GPU usada no baseline, reduza `T` igualmente no baseline **e** no teste distribuído, ou use um `B` menor que divida o macro-batch com acumulação (ex.: `-b 2 -d <14·T>`). O ponto crítico é que o conjunto de tokens por passo seja idêntico nos dois testes.

### 5.6 Teste Distribuído (2 GPUs, MPI + NCCL)

Crie um *hostfile* (`hosts.txt`) com um slot por nó, **rank 0 = nó de 4 GB**:

```
# hosts.txt
IP_NO_1650  slots=1
IP_NO_1660S slots=1
```

Execução, a partir do nó que ficará como rank 0:

```bash
source venv_llmc/bin/activate
rm -f metrics_rank0.csv metrics_rank1.csv

mpirun -np 2 --hostfile hosts.txt \
  --mca btl_tcp_if_include <INTERFACE_DE_REDE> \
  -x NCCL_SOCKET_IFNAME=<INTERFACE_DE_REDE> \
  -x NCCL_IB_DISABLE=1 \
  -x NCCL_P2P_DISABLE=1 \
  -x NCCL_DEBUG=INFO \
  ./train_gpt2cu -e gpt2_124M.bin -x 15
```

| Variável | Função |
|---|---|
| `NCCL_SOCKET_IFNAME` | Interface usada pelo NCCL: placa Ethernet na **LAN** (ex.: `eth0`, `enp3s0`) ou `tailscale0` na **WAN** |
| `NCCL_IB_DISABLE=1` | Desativa InfiniBand (não existe neste cluster; força transporte por sockets TCP) |
| `NCCL_P2P_DISABLE=1` | Desativa P2P/NVLink entre GPUs (cada nó tem uma única GPU) |
| `NCCL_DEBUG=INFO` | Imprime a topologia/transporte escolhido: útil para confirmar que o tráfego passa pela interface correta |
| `--mca btl_tcp_if_include` | Restringe a interface usada pelo próprio OpenMPI no *bootstrap* |

Observações:

- **Não** passe `-b` no teste distribuído: `B` e `accum` de cada rank vêm do bloco de acumulação assimétrica.
- O `llm.c` usa o método de inicialização `mpi` por padrão; `rank` e `num_processes` vêm do `mpirun`.
- Para a topologia **WAN**, use os IPs `100.x.y.z` do Tailscale no *hostfile* e `tailscale0` nas variáveis acima.

---

## 6. Teste de integridade matemática (Entrega Parcial)

Prova de que a alocação heterogênea **não altera** o resultado da descida de gradiente estocástica.

| Teste | Configuração | Macro-batch global |
|---|---|---|
| **Baseline** | 1 GPU, `-b 14` | 14 sequências |
| **Distribuído** | 2 GPUs, LAN. Rank 0: `B=2, accum=3` (6 seq.); Rank 1: `B=4, accum=2` (8 seq.) | 6 + 8 = 14 sequências |

**Procedimento**

1. Rodar o baseline e anotar a `loss` no passo 15.
2. Rodar o teste distribuído com os mesmos dados, pesos iniciais e hiperparâmetros (mesmo `-x 15`, mesma `lr`).
3. Comparar a `loss` impressa pelo rank 0 no passo 15.

**Critério de sucesso:** as losses devem ser **idênticas** ou diferir apenas por ruído de ponto flutuante FP32 (a ordem de soma muda com a redução via `ncclSum` e com a acumulação em micro-batches de tamanhos diferentes, portanto são esperadas diferenças da ordem dos últimos dígitos significativos).

**Por que deve funcionar:** os dois testes consomem **exatamente o mesmo conjunto de 14 × T tokens por passo** (o rank 0 lê as sequências `[0, 6)` e o rank 1 as `[6, 14)` de cada macro-batch), e as normalizações da seção 4.3 garantem que gradiente e loss sejam a média sobre esses mesmos tokens.

---

## 7. Métricas capturadas nos CSVs

Cada rank grava seu próprio arquivo (`metrics_rank0.csv`, `metrics_rank1.csv`) com uma linha por passo de treino. O arquivo é aberto em modo *append*: **apague os CSVs antes de cada nova execução**.

```csv
step,total_ms,compute_ms,exposed_comm_ms,wait_ms
```

| Coluna | Significado | Como é medida |
|---|---|---|
| `step` | Índice do passo (começa em 1) | n/a |
| `total_ms` | Tempo total do passo no rank (forward, backward, reduce, norma do gradiente e atualização do otimizador) | Eventos `start`/`end` em torno de todo o passo |
| `compute_ms` | **Computação útil na GPU**: soma, sobre todos os micro-passos, do tempo de forward + backward | Σ `cudaEventElapsedTime(ev_fwd_start, ev_compute_end)` |
| `exposed_comm_ms` | **Comunicação de rede exposta**: tempo do `All-Reduce` **não escondido** pela computação (do fim do backward até o fim dos reduces na stream do NCCL) | `max(0, ev_nccl_end − ev_compute_end)` no último micro-passo |
| `wait_ms` | **Espera por stragglers**: tempo bloqueado na barreira antes do passo, aguardando o outro nó | `ev_wait_start → ev_wait_end` em torno do `multi_gpu_barrier` |

### Como interpretar

- **`exposed_comm_ms`** mede apenas a parte da comunicação que **não** foi sobreposta (*overlap*) ao backward. Os reduces são disparados em *buckets* durante o backward do último micro-passo, e a parte sobreposta fica dentro de `compute_ms`.
- **`wait_ms` alto em um nó** indica que ele é o mais rápido e está ocioso, ou seja, o balanceamento 6/8 deve ser ajustado. Idealmente `wait_ms` é pequeno em ambos os nós.
- **Fração de comunicação** por passo: `exposed_comm_ms / (compute_ms + exposed_comm_ms)`.
- **Razão computação/comunicação:** `compute_ms / exposed_comm_ms`. Quanto maior, melhor a escalabilidade da topologia.
- Descarte o **passo 1** nas análises (inicialização de cuBLAS/NCCL e *warm-up*).
- `compute_ms + exposed_comm_ms + wait_ms` não precisa somar `total_ms`: o `total_ms` também inclui norma do gradiente e otimizador, e `wait_ms` é medido antes do cronômetro do passo.

Exemplo de análise rápida:

```python
import pandas as pd

for r in (0, 1):
    df = pd.read_csv(f"metrics_rank{r}.csv").iloc[1:]   # descarta o warm-up
    df["comm_frac"] = df.exposed_comm_ms / (df.compute_ms + df.exposed_comm_ms)
    print(f"rank {r}:\n", df[["compute_ms", "exposed_comm_ms", "wait_ms", "comm_frac"]].mean(), "\n")
```

---

## 8. Topologias de rede avaliadas

| # | Topologia | Interface NCCL | Finalidade |
|---|---|---|---|
| 1 | **1 GPU local** | n/a | Baseline de loss (gabarito) e de tempo de compute puro |
| 2 | **2 GPUs via LAN** | Ethernet local | Comunicação de baixa latência (primeiros gráficos de compute × comunicação) |
| 3 | **2 GPUs via WAN (Tailscale)** | `tailscale0` | Comunicação de alta latência e menor largura de banda |

---

## 9. Estrutura do repositório

```
.
├── train_gpt2.cu      # treino (acumulação assimétrica, loss/gradiente corrigidos, instrumentação)
├── dataloader.h       # leitor de dados com macro-batch, offsets e acumulação
├── requisitos.sh      # setup: venv, dataset, pesos, compilação, baseline
├── metrics_rank0.csv  # (gerado) métricas do rank 0
└── metrics_rank1.csv  # (gerado) métricas do rank 1
```

---

## 10. Créditos e licença

- Baseado em [`karpathy/llm.c`](https://github.com/karpathy/llm.c) (MIT License).
- Modificações para treino heterogêneo e instrumentação: *[nomes dos integrantes do grupo]*.
- Disciplina: Programação Paralela e Distribuída: *[instituição / semestre]*.
