# DP-FL + GRNN: Differentially Private Federated Learning and Gradient Inversion Attacks

A research-grade PyTorch implementation of:

1. **FedAvg** federated learning on MNIST with LeNet clients.
2. **Manually implemented** client-level differential privacy (DP) mechanisms:
   - Laplace mechanism with L1 clipping.
   - Gaussian mechanism with L2 clipping.
   - Simple-composition privacy accountant for multi-round FL.
3. A **GRNN-style gradient inversion attack** (Ren et al., 2021) used to visualise
   how much information leaks from a single client update — and how DP defends
   against it.

This project corresponds to **Option 2 (Differential Privacy)** of the course
final assignment.

---

## 1. Threat model

We assume an **honest-but-curious server** that observes every client's model
update. After a client finishes local SGD on its private data, it computes the
update `Δ_k = θ_local − θ_global` and sends it to the server. The attacker
(equal to the server) can therefore see the *clipped + noised* update, never
the raw gradient. **DP noise is therefore added on the client side, before the
update leaves the device**. This is the same setting as Geyer et al. 2017
("Differentially Private Federated Learning: A Client-Level Perspective") and
is what makes the GRNN attack a meaningful defense benchmark.

For the GRNN attack itself we consider the standard small-batch setting (batch
size 1) so that the reconstruction is well-defined.

---

## 2. Project layout

```
dpfl_grnn_project/
├── README.md
├── requirements.txt
├── configs/
│   ├── base.yaml            # default FedAvg / DP-FL experiment
│   ├── sweep_eps.yaml       # grid over mechanism × ε_total × clip
│   └── grnn_attack.yaml     # GRNN attack configuration
├── dpfl/                    # main Python package
│   ├── data.py              # MNIST + IID/Dirichlet partitioning
│   ├── utils.py             # seeding, device, parameter vectorisation
│   ├── logging_utils.py     # JSON / CSV logger
│   ├── models/lenet.py      # LeNet-5 for 1×28×28
│   ├── fl/
│   │   ├── client.py        # local SGD on a client
│   │   ├── server.py        # global model + aggregation
│   │   └── fedavg.py        # one full FedAvg round
│   ├── privacy/
│   │   ├── clipping.py      # L1 / L2 clipping of vectors
│   │   ├── mechanisms.py    # Laplace / Gaussian / none
│   │   └── accountant.py    # simple-composition accountant
│   └── attacks/
│       ├── grnn.py          # GRNN generator + attack loop
│       ├── losses.py        # cosine / MSE gradient-matching, TV
│       ├── metrics.py       # MSE / PSNR / SSIM
│       └── visualization.py # comparison grids
├── scripts/
│   ├── train_dpfl.py        # one DP-FL run
│   ├── run_sweep.py         # multi-config experiment sweep
│   ├── run_grnn_attack.py   # GRNN reconstruction under DP
│   └── plot_results.py      # produce all plots
└── tests/
    ├── test_privacy_accountant.py
    └── test_shapes.py
```

---

## 3. Environment setup

```bash
# (recommended) create a fresh environment
conda create -n dpfl python=3.10 -y
conda activate dpfl

# install dependencies
pip install -r requirements.txt
```

PyTorch will run on CPU out of the box; if you have CUDA, install the matching
torch wheel and the code will detect it automatically (`utils.get_device()`).

---

## 4. Dataset

MNIST is downloaded automatically by `torchvision` on first use into
`./data/`. No manual download is required (an internet connection is needed
once). The data module supports:

* **IID** partitioning (shuffle + equal split).
* **Non-IID** Dirichlet partitioning with parameter `alpha` controlling
  heterogeneity. Smaller `alpha` ⇒ more skewed clients.

Client splits are fully determined by `seed` and `data.alpha`, so all
experiments are reproducible.

---

## 5. Running experiments

All scripts read a single YAML config and write to a fresh output directory
under `runs/`.

### 5.1 No-DP FedAvg baseline

```bash
python -m scripts.train_dpfl --config configs/base.yaml \
       --override privacy.mechanism=none output.run_name=baseline_nodp
```

### 5.2 Laplace DP-FL

```bash
python -m scripts.train_dpfl --config configs/base.yaml \
       --override privacy.mechanism=laplace \
                  privacy.epsilon_total=50.0 \
                  privacy.clip_norm=1.0 \
                  output.run_name=laplace_eps50
```

### 5.3 Gaussian DP-FL

```bash
python -m scripts.train_dpfl --config configs/base.yaml \
       --override privacy.mechanism=gaussian \
                  privacy.epsilon_total=50.0 \
                  privacy.delta_total=1e-4 \
                  privacy.clip_norm=1.0 \
                  output.run_name=gaussian_eps50
```

### 5.4 ε-sweep across mechanisms

```bash
python -m scripts.run_sweep --config configs/sweep_eps.yaml
```

This produces one sub-folder per `(mechanism, ε_total, clip_norm)` triple and a
single `summary.csv` with the final accuracy and loss of every run.

### 5.5 GRNN gradient-inversion attack

```bash
python -m scripts.run_grnn_attack --config configs/grnn_attack.yaml
```

For every `(mechanism, ε_total)` listed in the config the script:

1. picks one MNIST victim sample,
2. computes the LeNet gradient on it,
3. applies the corresponding DP mechanism (or none),
4. runs the GRNN generator to reconstruct the input,
5. saves the reconstructed image, label, and MSE / PSNR / SSIM.

### 5.6 Reproducing all paper-style plots

```bash
python -m scripts.plot_results --sweep_dir runs/sweep_eps \
                               --attack_dir runs/grnn_attack \
                               --out_dir runs/figures
```

Generates:

* `accuracy_vs_round.png`     — test acc curves for every mechanism / ε.
* `final_acc_vs_eps.png`      — final accuracy vs ε_total.
* `attack_metrics_vs_eps.png` — MSE / PSNR / SSIM of reconstructions.
* `grnn_grid.png`             — image grid (rows = original / no-DP / ε's).

---

## 6. Output files

Every training run creates `runs/<run_name>/` containing:

| file                  | meaning                                                       |
|-----------------------|---------------------------------------------------------------|
| `config.yaml`         | the *exact* configuration used                                |
| `metrics.csv`         | per-round train loss, test loss, test accuracy, ε spent       |
| `privacy_report.json` | ε_total / ε_round / δ_total / δ_round / σ or b / clip_norm    |
| `checkpoint.pt`       | final global model weights                                    |
| `log.txt`             | concise per-round console log                                 |

Every GRNN attack run produces `runs/grnn_attack/<tag>/`:

| file                  | meaning                                                       |
|-----------------------|---------------------------------------------------------------|
| `original.png`        | the victim image                                              |
| `reconstructed.png`   | best reconstruction                                           |
| `metrics.json`        | MSE / PSNR / SSIM / true label / recovered label              |
| `loss_curve.png`      | matching-loss vs iteration                                    |

---

## 7. Mapping to the assignment requirements

| Assignment requirement                                             | Implementation                                          |
|--------------------------------------------------------------------|---------------------------------------------------------|
| Python + MNIST                                                     | `dpfl/data.py`                                          |
| LeNet on every client                                              | `dpfl/models/lenet.py`                                  |
| FedAvg federated learning                                          | `dpfl/fl/{client,server,fedavg}.py`                     |
| Laplace mechanism                                                  | `dpfl/privacy/mechanisms.py::laplace_mechanism`         |
| Gaussian mechanism                                                 | `dpfl/privacy/mechanisms.py::gaussian_mechanism`        |
| Effect of ε on FL performance                                      | `scripts/run_sweep.py` + `scripts/plot_results.py`      |
| Reproduce GRNN gradient attack                                     | `dpfl/attacks/grnn.py` + `scripts/run_grnn_attack.py`   |
| Simple composition for multi-round FL                              | `dpfl/privacy/accountant.py`                            |
| DP defence against GRNN                                            | `scripts/run_grnn_attack.py` sweeps mechanism × ε       |

---

## 8. Quick sanity checks

```bash
# Pure-numpy unit tests for the accountant (no torch needed)
python -m unittest tests.test_privacy_accountant -v

# Tensor-shape tests (require torch)
python -m unittest tests.test_shapes -v
```

A 2-round smoke experiment that uses only a small MNIST subset:

```bash
python -m scripts.train_dpfl --config configs/base.yaml \
       --override fl.communication_rounds=2 fl.total_clients=4 \
                  fl.clients_per_round=2 data.subset_size=2000 \
                  output.run_name=smoke
```

---

## 9. Notes on differential privacy implementation

* DP is **client-side**: clipping and noise are applied to the *update vector*
  `Δ_k` before it leaves the client. The server never sees the raw update.
* Sensitivity uses the **replace-one** neighbouring relation: replacing one
  client with another can change the average of `m` updates by at most
  `2 · C / m`, but the per-client released quantity changes by at most `2 · C`.
  We therefore noise each client's update independently with
  `sensitivity = 2 · C`.
* **Gaussian mechanism**: `σ = 2 C_2 · √(2 ln(1.25 / δ_round)) / ε_round`,
  i.e. the classical Dwork–Roth bound for `(ε, δ)`-DP.
* **Laplace mechanism**: `b = 2 C_1 / ε_round`, giving pure `ε`-DP.
* **Simple composition**: across `R` rounds we get `(R · ε_round, R · δ_round)`-DP.
  The accountant inverts this so that the user supplies `ε_total`, `δ_total`
  and `R`.

---

## 10. License & citation

Code is released for educational / coursework use. Please cite the original
papers (see `references` block in the project root) when reusing.
