# Licence and attribution notes

List everything you reused: code, environments, simulators, datasets and trained models. For each, give the
source, the version you used, its licence and how it is used here (Sections 10 and 14 of the brief).

| What | Source and version | Licence | How it is used here |
|---|---|---|---|
| Stable-Baselines3 | https://github.com/DLR-RM/stable-baselines3, PyPI v2.9.2 | MIT | Unchanged `SAC` called from `src/train_sac.py` for Vanilla SAC and DR-SAC; subclassed in `src/caps_sac.py` for `CAPSSAC`. |
| RL Baselines3 Zoo | https://github.com/DLR-RM/rl-baselines3-zoo, PyPI v2.9.2 | MIT | Default `Walker2d-v4` SAC hyperparameters copied into `configs/*.yaml`. |
| Gymnasium | https://github.com/Farama-Foundation/Gymnasium, PyPI v1.4.0 | MIT | Provides `Walker2d-v4` environment and `ObservationWrapper` base class (`src/train_sac.py`, `scripts/eval_outdoor*.py`). |
| MuJoCo | https://github.com/google-deepmind/mujoco, PyPI v4.1.0 | Apache-2.0 | Open-source physics engine backing `Walker2d-v4` simulation. |
| CAPS formulation | Mysore et al. (ICRA 2021), https://ai.bu.edu/caps/ | Academic reference | Temporal/spatial penalties and FFT smoothness metric $Sm$ implemented in `src/caps_sac.py` and `src/train_sac.py`. |
| BIOE70077 Starter Repository | Imperial College London (2026–27) | Coursework permission | `src/run_experiment.py`, `scripts/run_all.py`, and directory structure used as scaffold; `scripts/make_figures.py` adapted for 3-way plots. |

The folder structure and scripts of this starter were provided for BIOE70077 by Dr Faraz Janan, Imperial College
London. You may use and modify them for your coursework, including in a public repository.