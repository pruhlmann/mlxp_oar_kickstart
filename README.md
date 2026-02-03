# mlxp + OAR Kickstart Tutorial

Manage Python ML experiments with [mlxp](https://github.com/inria-thoth/mlxp) and run them on an OAR cluster. Uses [sbi](https://github.com/sbi-dev/sbi) (simulation-based inference) as the example ML task.

## Quick Start

### Install

```bash
git clone <this-repo>
cd mlxp_oar_kickstart
uv sync
```

### Run a single experiment

```bash
source .venv/bin/activate
python main.py
```

This trains a neural posterior estimator on a simple linear Gaussian simulator and logs results to `./logs/0/`.

### Run with overrides

```bash
python main.py optimizer.lr=1e-3 num_simulations=5000 seed=7
```

### Run a parameter sweep (locally)

Comma-separated values create a grid of jobs:

```bash
python main.py optimizer.lr=5e-4,1e-3 seed=1,2,3
```

This launches 2 x 3 = 6 sequential runs.

---

## The Experiment

### `@mlxp.launch`

The entry point is decorated with `@mlxp.launch`, which handles configuration loading (via Hydra), logging setup, and seeding:

```python
@mlxp.launch(config_path="configs", seeding_function=set_seeds)
def main(ctx: mlxp.Context) -> None:
    cfg = ctx.config       # your hyperparameters
    logger = ctx.logger    # for logging metrics & checkpoints
    ...
```

### The Context object

| Attribute    | Description                                      |
|--------------|--------------------------------------------------|
| `ctx.config` | Your experiment config (from `config.yaml` + overrides) |
| `ctx.mlxp`   | MLXP framework settings                         |
| `ctx.info`   | Runtime metadata (status, hostname, timestamps)  |
| `ctx.logger` | Logger for metrics, checkpoints, and artifacts   |

### SBI walkthrough

The experiment uses a **linear Gaussian simulator**: `x = theta + 1.0 + noise`, where noise is Gaussian with configurable `noise_std`. This has an analytically known posterior, making it easy to verify that the neural network learns correctly.

1. **Prior**: Uniform over `[-2, 2]^dim`
2. **Simulate**: Draw `num_simulations` pairs `(theta, x)`
3. **Train**: Neural Posterior Estimation (NPE) with a Masked Autoregressive Flow (MAF) or Neural Spline Flow (NSF)
4. **Evaluate**: Sample from the learned posterior at `x_obs` and compare the posterior mean to the analytical ground truth `x_obs - 1.0`

---

## Configuration

### Config file: `configs/config.yaml`

```yaml
seed: 42
simulator:
  noise_std: 0.1
  dim: 2
num_simulations: 1000
prior:
  low: -2.0
  high: 2.0
model:
  density_estimator: "maf"
  hidden_features: 50
  num_transforms: 5
optimizer:
  lr: 5.0e-4
training:
  batch_size: 200
  stop_after_epochs: 20
eval:
  num_posterior_samples: 10000
  x_obs: [0.5, 0.5]
```

### Dot-notation overrides

Override any parameter from the command line:

```bash
python main.py model.density_estimator=nsf model.num_transforms=8
```

### Parameter sweeping

Comma-separated values expand into a grid:

```bash
python main.py optimizer.lr=5e-4,1e-3,1e-2 seed=1,2,3
# Creates 3 x 3 = 9 runs
```

---

## Logging

### Metrics

Log scalar metrics with `ctx.logger.log_metrics()`:

```python
ctx.logger.log_metrics(
    {"epoch": 0, "training_log_prob": -1.23},
    log_name="training",
)
```

Each call appends a JSON line to `logs/<id>/metrics/training.json`.

### Checkpoints

Save any serializable object:

```python
ctx.logger.log_checkpoint(posterior, log_name="posterior")
```

Stored via pickle in `logs/<id>/artifacts/pickle/posterior`.

### Log directory structure

```
logs/
├── 0/
│   ├── metadata/
│   │   ├── config.yaml     # Frozen experiment config
│   │   ├── info.yaml       # Runtime info (status, timestamps, host)
│   │   └── mlxp.yaml       # MLXP settings
│   ├── metrics/
│   │   ├── training.json   # Per-epoch training log-probs
│   │   └── eval.json       # Final evaluation metrics
│   └── artifacts/
│       └── pickle/
│           └── posterior    # Saved posterior object
├── 1/
│   └── ...
```

---

## Cluster Submission (OAR)

### The submission script: `script.sh`

```bash
#!/bin/bash
#OAR -l core=1,walltime=1:00:00
#OAR -t besteffort
#OAR -t idempotent

source .venv/bin/activate

python main.py \
    optimizer.lr=5e-4,1e-3,1e-2 \
    model.hidden_features=50,100 \
    num_simulations=500,1000,5000 \
    seed=1,2,3
```

This defines a 3 x 2 x 3 x 3 = 54-job parameter sweep.

### Submitting with `mlxpsub`

```bash
mlxpsub script.sh
```

`mlxpsub` reads the script, expands the parameter grid, and submits one OAR job per configuration. Each job gets its own `#OAR` directives.

### Import placement

`mlxpsub` needs to import and parse `main.py` on the head node to expand the parameter grid. If `torch` or `sbi` are imported at module level, this will fail (or be extremely slow) on a head node without GPU. That's why heavy imports are placed **inside** the decorated function:

```python
@mlxp.launch(config_path="configs", seeding_function=set_seeds)
def main(ctx: mlxp.Context) -> None:
    import torch                          # <-- inside, not at top
    from sbi.inference import NPE
    ...
```

### Monitoring jobs

```bash
oarstat -u          # list your running/waiting jobs
oarstat -fj <JOBID> # details for a specific job
oardel <JOBID>      # cancel a job
```

---

## Analyzing Results

After experiments complete, use `analyze_results.py` to query and visualize:

```bash
python analyze_results.py
```

### Using `mlxp.Reader`

```python
from mlxp import Reader

reader = Reader(src_dir="./logs", refresh=True)

# See available fields
print(reader.searchable)

# Filter runs
df = reader.filter(
    query_string="info.status == COMPLETE",
    result_format="pandas",
)

# Filter by config values
df_lr = reader.filter(
    query_string="config.optimizer.lr == 0.001",
    result_format="pandas",
)
```

### Query syntax

```python
"config.seed == 42"                          # equality
"config.optimizer.lr < 0.01"                 # comparison
"config.seed == 1 & config.optimizer.lr > 0.001"  # AND
"config.seed == 1 | config.seed == 2"        # OR
```

### Aggregating over seeds

```python
summary = (
    df.groupby("config.optimizer.lr")["eval.posterior_mean_error"]
    .agg(["mean", "std"])
)
```

The script produces `results_summary.png` with error vs learning rate and error vs number of simulations plots.
