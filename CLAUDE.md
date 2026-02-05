# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Tutorial/template for managing ML experiments with **mlxp** and running them on HPC clusters via **OAR**. The example task is simulation-based inference (SBI) on the **Two Moons** benchmark from sbibm, supporting NPE, NLE, and NRE estimators.

## Commands

```bash
uv sync                          # Install dependencies
python main.py                   # Run experiment with default config (NPE/MAF)
python main.py estimator=nle     # Run with NLE estimator
python main.py estimator=nre model=resnet  # Run NRE with ResNet classifier
python main.py seed=1,2,3 num_simulations=100,1000  # Parameter sweep (6 runs)
mlxpsub script.sh                # Submit parameter sweep to OAR cluster
python analyze_results.py        # Load posteriors, compute C2ST, generate plots
basedpyright main.py analyze_results.py   # Type checking
```

No test suite exists. There is no linter configured, no CI/CD, no Makefile.

## Architecture

**Experiment flow:** Config (YAML + Hydra) -> `@mlxp.launch` decorator -> train estimator -> log metrics/checkpoint -> eval with `analyze_results.py` (C2ST via sbibm)

### Key files

- `main.py` -- Experiment entry point. Loads Two Moons task from sbibm, dispatches to NPE/NLE/NRE based on config, trains, logs training loss, saves posterior checkpoint.
- `analyze_results.py` -- Post-experiment evaluation. Uses `mlxp.Reader` to load posteriors from completed runs, computes C2ST against sbibm reference samples, aggregates over seeds, produces summary plots.
- `configs/config.yaml` -- Default hyperparameters with Hydra defaults for estimator and model.
- `configs/estimator/{npe,nle,nre}.yaml` -- Estimator configs (name + nn_builder).
- `configs/model/{maf,nsf,resnet}.yaml` -- Model architecture configs.
- `script.sh` -- OAR cluster submission script with parameter grid for `mlxpsub`.

### Estimator dispatch

`main.py` uses dict-based dispatch on `cfg.estimator.name` (npe/nle/nre) and `cfg.estimator.nn_builder` (posterior_nn/likelihood_nn/classifier_nn). NRE uses the `classifier=` kwarg; NPE/NLE use `density_estimator=`. Invalid estimator/model combinations (e.g., NRE with MAF) will error from sbi directly.

### Config composition

Hydra defaults compose estimator + model configs into the top-level config. Override with CLI: `estimator=nle model=nsf`.

### Critical design constraint: heavy imports inside `main()`

`torch`, `sbi`, and `sbibm` are imported **inside** the `@mlxp.launch`-decorated function, not at module level. This is required because `mlxpsub` parses the script on the cluster head node (often without GPU) to expand parameter grids. Module-level torch/sbi imports would fail or be extremely slow on the head node.

### Log structure

Experiment runs log to `logs/<id>/` with:
- `metadata/` -- `config.yaml` (frozen config), `info.yaml` (status, timestamps), `mlxp.yaml`
- `metrics/` -- JSON-lines files (`training.json` with per-epoch loss)
- `artifacts/pickle/` -- Serialized objects (posterior checkpoint)

### Parameter sweeping

Comma-separated CLI values expand into a grid: `seed=1,2,3 num_simulations=100,1000` creates 6 runs. Locally these run sequentially; with `mlxpsub` each becomes a separate OAR job.

### mlxp.Context object

Passed to the decorated `main()` function. Key attributes: `ctx.config` (experiment hyperparameters), `ctx.logger` (for `log_metrics()` and `log_checkpoint()`), `ctx.info` (runtime metadata), `ctx.mlxp` (framework settings).

## Dependencies

Python 3.12+. Managed with **uv**. Key deps: mlxp (experiment framework), sbi (inference algorithms), sbibm (benchmarks + C2ST metric), torch, matplotlib, pandas, numpy.

# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.
