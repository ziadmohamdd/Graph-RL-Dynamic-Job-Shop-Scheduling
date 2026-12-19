# Self-Adaptive Graph RL for Dynamic Job-Shop Scheduling

Undergraduate project (GNN + RL assignment, Project 2). A heterogeneous
operation–machine graph neural network is trained with PPO to dispatch operations in a
job shop that is hit by **machine breakdowns, uncertain processing times and urgent job
arrivals**. It is compared against classical dispatching rules, an RL agent without a
GNN, a GNN trained without RL (behaviour cloning of a CP-SAT expert), and two ablations.

> **What is new and what is not.** Combining a GNN with PPO for job-shop scheduling is
> *not* new (e.g. Zhang et al. 2020; Park et al. 2021; Song et al. 2023). The specific
> contributions of this project are: (i) an event-driven dynamic JSSP simulator with
> pre-sampled, replayable disruptions and an independent feasibility checker;
> (ii) a heterogeneous op–machine state graph whose machine nodes carry live disruption
> state, trained with domain randomisation over disruption intensity; (iii) an evaluation
> protocol with paired "disruption cost" and backlog "recovery time" measures.

---

## 1. Requirements

* Windows / Linux / macOS, Python **3.12** (3.10–3.12 tested with these packages)
* CPU is enough (all reported experiments ran on CPU). ~2 GB disk for the environment.
* Packages: see `requirements.txt` (PyTorch, PyTorch Geometric, Gymnasium, OR-Tools,
  NumPy, pandas, SciPy, Matplotlib, NetworkX, PyYAML, python-docx, python-pptx).

## 2. Installation

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      Linux/macOS:  source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -r requirements.txt
```

## 3. Data

No dataset has to be downloaded for training: training instances are generated on the fly
(Taillard-style random instances). Public benchmark instances are used **only for testing**:

| Source | Instances | Link |
|---|---|---|
| OR-Library (J.E. Beasley), `jobshop1.txt` | ft, la, abz, orb, swv, yn | http://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/jobshop1.txt |
| JSPLIB (GitHub `tamy0612/JSPLIB`) | Taillard ta01–ta80 + table of optimal / best-known values | https://github.com/tamy0612/JSPLIB |

```bash
python scripts/prepare_data.py          # -> data/benchmarks.json (+ raw files in data/raw/)
```

The instances are distributed freely for research use by their maintainers; please cite
Beasley (1990) and Taillard (1993) when using them.

## 4. Exact commands to reproduce

```bash
# (1) benchmark data
python scripts/prepare_data.py

# (2) train all methods x 5 seeds (resumable; logs in logs/, checkpoints in checkpoints/)
python scripts/run_all.py --parallel 8 --threads 2

#     or a single run, e.g. the proposed method with seed 0:
python scripts/train.py --method gnn_ppo --seed 0

# (3) evaluation on all test suites -> results/raw/*.csv
python scripts/evaluate_all.py --suites main size robust benchmark
python scripts/cpsat_reference.py --time-limit 10      # offline CP-SAT reference (static)
python scripts/benchmark_runtime.py                     # online latency per decision

# (4) tables, figures, report and slides
python scripts/analyze.py          # -> results/tables/*.csv, results/figures/*.png, results/summary.json
python scripts/illustrations.py    # graph example, architecture, Gantt charts
python scripts/make_report.py      # -> deliverables/report.docx
python scripts/make_slides.py      # -> deliverables/presentation.pptx

# quick smoke test (~2 minutes)
python scripts/train.py --method gnn_ppo --seed 0 --decisions 20000
python -m pytest -q tests          # simulator / validator unit tests
```

The **principal experiment** is the 10x10 main test suite (`--suites main`) comparing
GNN-PPO with all baselines over 5 seeds.

### Live demo (seconds, no training needed)

```bash
python scripts/demo.py                  # 20 new disrupted shops: all rules vs trained models (~7 s)
python scripts/demo.py --seed 7         # another 20 shops (any seed 0-300)
python scripts/demo.py --watch          # follow the agent's decisions on one shop (~5 s)
python scripts/demo.py --gantt          # draw rule vs GNN-PPO schedules (~8 s)
python scripts/demo.py --instance ft06  # public benchmark with known optimum (~5 s)
python scripts/demo.py --train          # short live PPO training in a temp folder (~40 s)
```

Demo shops use seeds that training, validation and the reported test suites never use.

## 5. Methods

| Key | Name in results | Description |
|---|---|---|
| `gnn_ppo` | GNN-PPO (proposed) | Heterogeneous op–machine GNN (3 x GATv2 HeteroConv) + PPO, trained with randomised disruptions |
| `mlp_ppo` | MLP-PPO (no GNN) | Same PPO/head/features, per-node MLP encoder (no message passing) |
| `gnn_bc` | GNN-BC (no RL) | Same GNN, trained by behaviour cloning of a clairvoyant CP-SAT expert |
| `abl_disjunctive` | Ablation: disjunctive graph | Replace machine nodes by classic disjunctive arcs between ops |
| `abl_static` | Ablation: static training | Proposed model, trained on undisrupted shops only |
| rules | FIFO, SPT, MWKR, MOR, EDD, CR, Random | Priority dispatching rules |
| `cpsat_reference.py` | CP-SAT (offline) | Offline optimisation reference for static instances |

## 6. Environment (summary)

* **Graph**: operation nodes (unfinished ops of arrived jobs; 13 features), machine nodes
  (9 features: idle/busy/broken, time to availability, remaining load, queue length,
  remaining repair time, downtime and utilisation history), global vector (6 features).
  Edges: job precedence op→op (both directions as two relations) and op↔machine.
  The graph is dynamic: finished ops disappear, arriving jobs add nodes.
* **Decision**: event-driven, non-delay. When an idle, working machine has ≥2 waiting
  ops, the agent picks one (queues of length 1 are dispatched automatically).
  Infeasible actions are masked out, so precedence/capacity/breakdown constraints can
  never be violated (independently verified by `jssp/validate.py`).
* **Reward**: `r = -(LB_{t+1}-LB_t)/S - λ·Σ w_j T_j / S`, a potential-based shaping of
  `-Δt` (sum = −makespan); λ = 0.1, S = 2 x mean processing time, γ = 1.
* **Disruptions** (pre-sampled per scenario, replayable): Poisson machine breakdowns
  with repair 1–4 x mean processing time (preempt-resume), log-normal processing-time
  noise, urgent jobs (weight 2, tight due date) arriving during the first 60 % of the horizon.

## 7. Seeds, splits and leakage control

| Purpose | Seeds |
|---|---|
| PPO training instances | 10,000,000 + 1,000,000·seed + k |
| BC expert instances | ≥ 20,000,000 |
| Validation (checkpoint selection) | 900,000 – 900,063 |
| Test suites | 100,000 – 499,999 |
| Benchmarks (OR-Library, Taillard) | test only |

Learned methods: 5 independent seeds (0–4). Hyper-parameters are in
`configs/experiments.yaml` and are identical for all PPO variants (same budget).

## 7b. Main hyper-parameters and compute

| Setting | Value |
|---|---|
| PPO budget | 200,000 agent decisions per run (every PPO variant) |
| Rollout | 16 parallel environments × 64 steps = 1024 transitions per update |
| PPO | 4 epochs, minibatch 256, lr 3e-4 (linear decay), γ = 1, GAE λ = 0.95, clip 0.2, entropy 0.01, value 0.5, grad-norm 0.5 |
| Network | hidden 64, 3 message-passing layers, 2 attention heads |
| Training instances | 8–15 jobs × 5–10 machines, disruption level randomised per episode |
| Validation | every 10 updates on 64 fixed scenarios; `best.pt` = best validation return |
| GNN-BC | 500 CP-SAT expert instances (5 s each), 30 epochs, batch 256, lr 1e-3 |
| Objective weight | λ = 0.1 (J = C_max + 0.1·TWT) |

All reported runs used the CPU only (`device: cpu`), 8 PPO runs in parallel with 2 threads
each (`run_all.py --parallel 8 --threads 2`). Indicative wall-clock per run under that load:
GNN-PPO ≈ 1.5 h, MLP-PPO ≈ 17 min, disjunctive ablation ≈ 1.75 h, GNN-BC ≈ 50 min (plus
≈ 16 min to generate the CP-SAT expert data). Full evaluation of all methods ≈ 70 min with
8 worker processes. Training curves are also written as TensorBoard logs
(`tensorboard --logdir checkpoints`).

## 8. Repository layout

```
jssp/           simulator (env.py), instances & scenarios, rules, validator, CP-SAT,
                GNN/MLP models, PPO, behaviour cloning, evaluation, test suites
scripts/        data preparation, training, evaluation, analysis, figures, report, slides
configs/        experiments.yaml (all hyper-parameters)
checkpoints/    trained models: <method>/seed<k>/{best.pt,last.pt,curve.csv,config.json,train_info.json}
results/        raw CSVs, tables, figures, summary.json
deliverables/   report (.docx) and presentation (.pptx)
tests/          unit tests for the simulator and validator
```

## 9. Reused code and libraries

* No third-party project code was copied. Libraries used: PyTorch, PyTorch Geometric
  (GATv2Conv, HeteroConv), Gymnasium (environment interface), Google OR-Tools CP-SAT,
  NumPy, pandas, SciPy, Matplotlib, NetworkX, python-docx, python-pptx.
* PPO is implemented from scratch following Schulman et al. (2017) because
  Stable-Baselines3 does not support variable-size graph observations with changing action sets.
* No pretrained models were used.
* All results are produced by the code in this repository; nothing was edited by hand.
