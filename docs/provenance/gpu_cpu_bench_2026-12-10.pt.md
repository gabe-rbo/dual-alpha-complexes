# Benchmark GPU vs CPU do complexo alfa incremental (cadeia de deltas) (10 dez 2026)

Quatro caminhos para o mesmo cálculo (o complexo alfa A_0 e a cadeia A_0 → A_1 → … → A_K de um par
nuvem de pontos): o **motor Lean** (`DUALALPHA_ENGINE=lean`, Lean 4 → C, CPU, a referência verificada), o **Python em CPU**,
o **Python em MPS** (Apple) e o **Python em CUDA**. `bench.py` mede os quatro; `colab_bench.py` o dirige no Colab
(`run_on_colab.md`). Não usa nenhum modelo: as entradas são nuvens de pontos amostradas de variedades e mapas suaves delas.

## Arquivos

| arquivo | o que é |
|---|---|
| `bench.py`, `colab_bench.py`, `run_on_colab.md` | o benchmark e o roteiro para o Colab |
| `bench-mac-before.md`, `results-mac-before.jsonl` | Mac M1, **antes** das otimizações do caminho Python (commit `8cab9f6`) |
| `bench-mac-after.md`, `results-mac-after.jsonl` | Mac M1, **depois** (commit `baa4be7`) |
| `bench-local-cpu-test.md`, `results-local-cpu-test.jsonl` | teste de fumaça numa VM de 2 vCPU, só CPU |

## Condições do Mac

MacBook com M1 e 8 GB de RAM (8 núcleos, 4 threads do torch, MPS disponível), K = 3 passos de cadeia depois de A_0,
melhor de R = 1 medição depois de 1 aquecimento, janela do motor Lean `DUALALPHA_ENGINE_WINDOW=2`. Tempo = A_0 do zero + a cadeia.
Quatro itens: `klein_bottle:0` (N = 500), `projective_plane_circle:1` (N = 669), `projective_plane_circle:0`
(ppc c0, N = 1688, R^7) e `spherical_space:0` (N = 1667, R^10).

## Resultados no Mac (segundos, total)

| item | Lean | Python CPU antes | Python CPU depois | Python MPS depois |
|---|---|---|---|---|
| klein_bottle:0 | 0,17 | 0,33 | 0,31 | 0,34 |
| ppc c1 | 4,83 | 10,48 | 6,86 | 6,92 |
| **ppc c0** | **627** | 331 | **250** | **249** |
| spherical_space:0 | 464 | 563 | 532 | 698 |

(`bench-mac-before.md` e `bench-mac-after.md` têm as colunas completas: A_0, cadeia, contagens de simplexos.
O Lean do "antes" foi 629 s e 477 s em ppc c0 e spherical_space; o do "depois" é o mesmo motor, sem diferença além do ruído.)

## O que se lê

- **A otimização do Python valeu.** Em ppc c1 o Python CPU foi de 10,5 s para 6,9 s; em ppc c0, de 331 s para 250 s.
  O Lean não mudou entre as duas rodadas (a otimização é do caminho Python).
- **MPS ≈ CPU no M1.** Em klein, ppc c1 e ppc c0 as duas linhas empatam (ppc c0: 250 s na CPU, 249 s na MPS). Em
  `spherical_space:0` a MPS ficou atrás (698 s contra 532 s; o Mac de 8 GB estava sob carga: uma só medição, sem repetição).
  A GPU integrada do M1 não acelera este cálculo; não é uma medida do que uma GPU CUDA faz.
- **O Python ganha do Lean nas cadeias grandes de ppc.** ppc c0: Lean 627 s contra 250 s (CPU) e 249 s (MPS), 2,5 vezes.
  Nos itens pequenos o Lean é mais rápido (klein 0,17 s contra 0,31 s). Em `spherical_space:0` os dois ficam próximos
  e o Lean é um pouco mais rápido (464 s contra 532 s na CPU): a vantagem do Python não vale para toda cadeia grande.
- **Os complexos são idênticos nos quatro caminhos**: mesmos arrays, mesmas linhas inseridas e deletadas, em todos os itens.
- **A única diferença registrada é um diagnóstico**, a coluna "match = NO 1" de ppc c1 na MPS:
  `state 2 insert_tests dim 1: 68759 vs 68760`. É a contagem de candidatos de arestas, que depende da convenção de
  empate em torno de 2r: o Lean conta os pares a distância ≤ 2r exatamente, o Python usa uma margem de arredondamento
  para fora (`topology/verified/engine.py`, "THE RECORD'S COUNTS AT TIES"). O complexo é o mesmo.

## Números parciais na L4 do Colab (12 vCPU)

Rodada interrompida: os runtimes T4 e L4 foram reciclados pelo Colab antes de a rodada terminar. O que chegou:

| item | Lean | Python CPU | Python CUDA (L4) |
|---|---|---|---|
| ppc c1 | 9,1 s | 15,3 s | 8,5 s |
| klein_bottle:0 | 0,31 s | 0,82 s | 0,95 s |
| S³/Q8 | 744 s | não medido | não medido |

Ficou sem medida na GPU CUDA: ppc c0, `spherical_space:0` e S³/Q8, ou seja, os itens grandes em que a GPU deveria pesar mais.
Em ppc c1 a L4 ganha do Lean por pouco (8,5 s contra 9,1 s) e em klein perde (0,95 s contra 0,31 s). A decisão de usar o
Python em GPU como caminho de produção se apoia em ppc c0 (Mac: 2,5 vezes) e no comportamento esperado da GPU nos
complexos duais grandes; **o ganho na CUDA nos itens grandes ainda não foi medido**. Para fechar: `run_on_colab.md`
(A100 `--high-mem` preferida) ou o primeiro job do Flautim (`flautim/README.md`), que registra os tempos por item.
