# CAPS-Regularized SAC for Bipedal Locomotion Under Simulated Sensor Degradations

## Coursework task

This project investigates whether adding Conditioning for Action Policy Smoothness (CAPS) regularization to Soft Actor-Critic (SAC) improves action smoothness and locomotion robustness on `Walker2d-v4` under simulated outdoor wearable sensor faults (Gaussian IMU noise, zero-order-hold packet dropout, and observation delay), compared against unmodified `Vanilla SAC` and an equal-noise domain randomization baseline (`DR-SAC`, trained with $\sigma=0.05$ noise) under matched 500,000-step budgets. We hypothesize that `CAPS-SAC` ($\lambda_T=\lambda_S=0.5$) reduces action fluctuation by at least 20% and achieves higher return and survival under Gaussian sensor noise ($\sigma \ge 0.10$) without suffering the value-estimation collapse of naive `DR-SAC`.

## Source paper and repository

- **Method papers**:
  - Haarnoja et al. (2018), *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*, ICML 2018; and *Soft Actor-Critic Algorithms and Applications*, arXiv:1812.05905.
  - Mysore et al. (2021), *Regularizing Action Policies for Smooth Control with Reinforcement Learning* (CAPS), IEEE ICRA 2021, pp. 1810–1816 (`https://ai.bu.edu/caps/`).
- **Source code repositories & versions built from**:
  - `stable-baselines3` (`v2.9.2`, MIT Licence): `https://github.com/DLR-RM/stable-baselines3`
  - `rl-baselines3-zoo` (`v2.9.2`, MIT Licence): `https://github.com/DLR-RM/rl-baselines3-zoo`
  - BIOE70077 Coursework Starter Repository (`src/run_experiment.py`, `scripts/run_all.py`).

## My contribution

- **Inherited unchanged**: `src/run_experiment.py`, `scripts/run_all.py`, and the unmodified `stable_baselines3.SAC` implementation (`v2.9.2`) used for `Vanilla SAC` and `DR-SAC`.
- **My own code & contributions**:
  - `src/caps_sac.py`: Subclasses `SAC` into `CAPSSAC`, adding temporal smoothness $L_T$ (with a `(1 - done)` terminal-transition mask) and spatial smoothness $L_S$ to the actor loss.
  - `src/train_sac.py`: Custom training wrapper integrating `SAC`/`CAPSSAC` with `TrainObsNoiseWrapper` (`DR-SAC`) and logging return, survival length, action fluctuation $\|\Delta a_t\|_2$, and FFT smoothness $Sm$.
  - `scripts/eval_outdoor.py` & `scripts/eval_outdoor_all.py`: `OutdoorSensorWrapper` simulating Gaussian noise, packet dropout, and observation delay, plus paired multi-seed evaluation.
  - `scripts/make_figures.py`, `scripts/export_paper_tables.py`, & `scripts/compute_paired_stats.py`: Scripted generation of 95% bootstrap CI figures (`figures/`), summary tables (`results/`), and paired difference statistics ($\Delta$ and $d_z$).
  - `configs/baseline.yaml`, `configs/dr_sac.yaml`, `configs/caps_light.yaml`, `configs/caps_sac.yaml`: Exact matched hyperparameter configurations.

## Installation

Tested on Windows 11 with Python 3.11.18, PyTorch 2.14.1+cu126, Stable-Baselines3 2.9.2, Gymnasium 1.4.0, and MuJoCo 4.1.0:

    conda create -n rl_exo python=3.11 -y
    conda activate rl_exo
    pip install -r requirements-lock.txt

## Data and environment setup

No external dataset download is required. All experiments interact with the open-access Gymnasium `Walker2d-v4` environment (`gymnasium[mujoco]`, v1.4.0, MuJoCo v4.1.0).

## Running the experiments

All hyperparameters are stored in `configs/*.yaml` (500,000 timesteps, `learning_starts=10000`, `lr=3e-4`, `batch_size=256`, `gamma=0.99`, `tau=0.005`, `ent_coef=auto`, seeds `0, 1, 2, 3, 4`).

| Experiment | Command | Seeds |
|---|---|---|
| Baseline (`Vanilla SAC`) | `python scripts/run_all.py --seeds 0 1 2 3 4 --configs configs/baseline.yaml` | 0, 1, 2, 3, 4 |
| Noise Baseline (`DR-SAC`, $\sigma=0.05$) | `python scripts/run_all.py --seeds 0 1 2 3 4 --configs configs/dr_sac.yaml` | 0, 1, 2, 3, 4 |
| Contribution (`CAPS-SAC`, $\lambda=0.5$) | `python scripts/run_all.py --seeds 0 1 2 3 4 --configs configs/caps_light.yaml` | 0, 1, 2, 3, 4 |
| Strong-CAPS Pilot ($\lambda=2.0$) | `python src/run_experiment.py --config configs/caps_sac.yaml --seed 0` | 0 |
| Outdoor Stress-Test Suite (all 15 checkpoints) | `python scripts/eval_outdoor_all.py` | 0, 1, 2, 3, 4 |

## Expected runtime and hardware

Measured on a single Windows 11 laptop (Intel Core i7-12700H, 32 GB RAM, NVIDIA RTX 3060 Laptop GPU 6 GB):

- `Vanilla SAC`: mean **94.1 min** per seed (7.84 h for 5 seeds)
- `DR-SAC`: mean **88.0 min** per seed (7.33 h for 5 seeds)
- `CAPS-SAC` ($\lambda=0.5$): mean **116.8 min** per seed (9.73 h for 5 seeds)
- `CAPS-SAC` ($\lambda=2.0$ pilot, $n=1$): **111.3 min**
- Total training compute across all 16 completed runs: **26.76 hours**; outdoor batch evaluation (`eval_outdoor_all.py`) takes **~4 minutes**.
- **Version-tracking note**: The 16 training runs in `results/raw/` were executed locally before Git initialization (`git init`), so `metadata.json` records `"git_commit": "not a git repository"`. Each run's exact hyperparameters are preserved in its `config.yaml`, matching the final code under tag `v1.1-submission`.

## Regenerating the figures and tables

Run from the repository root using the saved raw logs in `results/raw/`:

    python scripts/make_figures.py
    python scripts/export_paper_tables.py
    python scripts/compute_paired_stats.py

- **Fig. 1** (`figures/fig1_learning_curves.pdf`): Generated by `scripts/make_figures.py` from `results/raw/*/progress.csv`.
- **Fig. 2** (`figures/fig2_outdoor_noise.pdf`) & **Fig. 3** (`figures/fig3_dropout_delay.pdf`): Generated by `scripts/make_figures.py` from `results/raw/outdoor_eval_per_seed.csv`.
- **Table I** (`results/table1_training.tex`) & **Table II** (`results/table2_outdoor.tex`): Generated by `scripts/export_paper_tables.py` from `results/summary_training.csv` and `results/summary_outdoor.csv`.
- **Paired Difference CIs & $d_z$**: Printed by `scripts/compute_paired_stats.py` from `results/raw/outdoor_eval_per_seed.csv`.

## Known limitations

- `Walker2d-v4` is a planar 2D rigid-body simulation rather than a 3D musculoskeletal-exoskeleton model; results do not constitute clinical or hardware validation.
- Training is scaled to 500,000 steps rather than 1,000,000 steps to fit single-workstation compute under matched budgets.
- Noise, dropout, and delay sweeps were evaluated separately with isotropic Gaussian noise, without combined faults or bias drift.
- The $\lambda=2.0$ over-smoothing pilot was evaluated on a single seed ($n=1$).
- Memoryless MLP policies were used; recurrent or frame-stacked policies were not tested for dropout/delay recovery.

## Generative AI acknowledgement and collaboration

I used **Google Gemini 4** (Google, `https://gemini.google.com/`) to clarify reinforcement learning and CAPS mathematical formulations, help draft Python wrappers, evaluation scripts, and plotting scripts, and assist with manuscript drafting, and **ChatGPT-6** (OpenAI, `https://chatgpt.com/`) to review the manuscript draft and identify reporting gaps. I confirm that the submitted work is my own and that every reported result comes from my own logged runs.

This project was completed individually with no external student collaboration.

## Citation and licence

Please cite Stable-Baselines3 (Raffin et al., JMLR 2021), SAC (Haarnoja et al., ICML 2018; arXiv:1812.05905), CAPS (Mysore et al., ICRA 2021), Gymnasium (Towers et al., 2024), and MuJoCo (Todorov et al., IROS 2012). See `LICENSE_NOTES.md` for full licence details.

## Folder structure

    configs/          one configuration file per experimental condition
    src/              training and algorithm code (run_experiment.py, train_sac.py, caps_sac.py)
    scripts/          run_all.py, eval_outdoor*.py, make_figures.py, export_paper_tables.py, compute_paired_stats.py
    results/raw/      one folder per run (config.yaml, metadata.json, progress.csv) + outdoor_eval_per_seed.csv
    results/          summary CSVs and LaTeX tables made from raw results
    figures/          the figures as they appear in the paper (PDF + PNG)