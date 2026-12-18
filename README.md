# SFEdit: OGBench experiments

Code for the simulation experiments of *Flow Policy Optimization with Steerable Editing* (ICLR 2027).

[Project page](https://wkguo.github.io/SFEdit) · [Paper](https://openreview.net/forum?id=L9X4O4FNkF)

## Installation

Python 3.11:

```bash
pip install -r requirements.txt
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
```

Runs log to Weights & Biases; set `WANDB_MODE=offline` to keep the logs local.

## Data

The OGBench datasets are downloaded by `ogbench` on first use. cube-quadruple and puzzle-4x4 use the
100M-transition datasets of OGBench (`cube-quadruple-play-100m-v0`, `puzzle-4x4-play-100m-v0`), stored
as sharded `.npz` files; `--data-dir` is the directory that contains these two folders.

## Starting checkpoints

Online runs start from an offline QAM checkpoint per task (an *anchor*), shared by all methods and
seeds. Each anchor is a checkpoint with at most 10% success. Anchors are parameter-only safetensors
files at `anchors/<domain>/task<t>.safetensors`.

To create an anchor, train QAM offline and keep its checkpoints, then convert the chosen one:

```bash
python main.py --agent=agents/qam.py --env_name=antmaze-giant-navigate-singletask-task1-v0 \
    --offline_steps=1000000 --online_steps=0 --save_interval=50000 --auto_cleanup=False \
    --horizon_length=1 --agent.discount=0.995
python scripts/pack_anchor.py --src exp/sfedit_sim/<run_group>/<env_name>/<run>/params_<step>.pkl \
    --out anchors/amg/task1.safetensors --meta domain=amg task=1 source_step=<step>
```

The per-domain discount, action-chunk length and pessimism are in `scripts/hparams.py`.

## Running

`scripts/launch.py` prints the `main.py` command of every run of an experiment, or runs them with
`--run`:

```bash
python scripts/launch.py --preset main --anchors-dir . --data-dir <dir>
python scripts/launch.py --preset main --methods sfedit qam --domains amg --tasks 1 --seeds 10001 \
    --anchors-dir . --data-dir <dir> --run --gpus 0
```

| Preset | Experiment |
|---|---|
| `main` | Online comparison on 10 domains (Figure 3) |
| `steps` | Four instead of ten flow steps (Figure 4) |
| `kappa` | Movement scale times 0.25, 2 and 4 (Figure 4) |
| `transport` | QAM and RLPD with the transport, and SFEdit(QAM) without it (Figure 4) |
| `solver` | 1, 2 and 8 solver iterations (Table 2a) |
| `sites` | Editing only the executed or only the bootstrap action (Table 2b) |
| `noise` | Critic-gradient error with σ = 1 (Table 2c) |
| `o2o` | One million offline updates, then 500k online steps, without anchors (Table 1) |

Each preset defaults to the domains and seeds of the paper. Per-domain settings and baseline
hyperparameters are in `scripts/hparams.py`. Results are written to
`exp/sfedit_sim/<run_group>/<env_name>/<run>/eval.csv` (column `success`, evaluated every 50k steps on
50 episodes).

| `--agent=agents/<file>.py` | Method |
|---|---|
| `sfedit` | SFEdit |
| `sfedit_qam` | SFEdit(QAM) |
| `qam_edit` | QAM-E |
| `iqam`, `qam`, `trqam`, `bam` | iQAM, QAM, TRQAM, BAM |
| `expo`, `fql`, `rlpd`, `dsrl`, `ifql`, `qsm` | EXPO, FQL, RLPD, DSRL, IFQL, QSM |

## Citation

```bibtex
@inproceedings{guo2027sfedit,
  title     = {Flow Policy Optimization with Steerable Editing},
  author    = {Guo, Wenkai and Wang, Ziwei},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

MIT. Parts of the code are derived from the QAM code base (MIT); see `LICENSE`.
