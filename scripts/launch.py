"""Prints or runs the training commands of the experiments.

    python scripts/launch.py --preset main --methods sfedit qam --domains amg hmm --anchors-dir <dir>
    python scripts/launch.py --preset kappa --domains amg --tasks 1 --seeds 10001 --run --gpus 0 1

Presets
  main       every selected method on every (domain, task, seed)
  steps      SFEdit, SFEdit(QAM), iQAM and QAM with 4 instead of 10 flow steps
  kappa      SFEdit with the movement scale multiplied by 0.25, 2 and 4
  transport  QAM and RLPD with the transport, and SFEdit(QAM) without it
  solver     SFEdit with 1, 2 and 8 solver iterations
  sites      SFEdit editing only the executed action or only the bootstrap action
  noise      QAM and SFEdit with a critic-gradient error as large as the gradient
  o2o        SFEdit, QAM and QAM-E trained offline for 1M updates, then online (no anchors)

The domains and seeds of the paper are the defaults of each preset. Without --run the commands
are printed, one per line.
"""
import argparse
import itertools
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hparams import DOMAINS, METHODS, SEEDS, TASKS, method_flags  # noqa: E402

KAPPA_MULTIPLIERS = (0.25, 2.0, 4.0)
SOLVER_STEPS = (1, 2, 8)
LARGE_DATASET = {'cube-quadruple': 'cube-quadruple-play-100m-v0', 'puzzle-4x4': 'puzzle-4x4-play-100m-v0'}
PRESET_DOMAINS = {
    'solver': ('amg', 'cube-triple', 'cube-quadruple', 'puzzle-4x4'),
    'sites': ('amg', 'aml'),
    'noise': ('amg', 'cube-quadruple'),
    'o2o': ('amg', 'hmm', 'hml', 'cube-double', 'cube-triple', 'cube-quadruple', 'puzzle-4x4'),
}
PRESET_SEEDS = {p: SEEDS[:3] for p in ('solver', 'sites', 'noise', 'o2o')}


def jobs(preset, methods):
    """Yields (name, method, agent-flag overrides)."""
    if preset == 'main':
        for m in methods:
            yield m, m, {}
    elif preset == 'steps':
        for m in ('sfedit', 'sfedit_qam', 'iqam', 'qam'):
            yield f'{m}_k4', m, {'flow_steps': 4}
    elif preset == 'kappa':
        for mult in KAPPA_MULTIPLIERS:
            yield f'sfedit_kappa_x{mult:g}', 'sfedit', {'kappa_mult': mult}
    elif preset == 'transport':
        yield 'qam_transport', 'qam', {'kappa_mult': 1.0}
        yield 'rlpd_transport', 'rlpd', {'kappa_mult': 1.0}
        yield 'sfedit_qam_no_transport', 'sfedit_qam', {'exec_endpoint': False, 'td_endpoint': False}
    elif preset == 'solver':
        for m in SOLVER_STEPS:
            yield f'sfedit_M{m}', 'sfedit', {'prox_steps': m}
    elif preset == 'sites':
        yield 'sfedit_exec_only', 'sfedit', {'td_endpoint': False}
        yield 'sfedit_td_only', 'sfedit', {'exec_endpoint': False}
    elif preset == 'noise':
        for m in ('qam', 'sfedit'):
            yield f'{m}_noise1', m, {'critic_grad_noise': 1.0}
    elif preset == 'o2o':
        for m in ('sfedit', 'qam', 'qam_edit'):
            yield f'{m}_o2o', m, {}
    else:
        raise ValueError(preset)


def command(name, method, overrides, domain, task, seed, args):
    d = DOMAINS[domain]
    flags, rename = method_flags(method, domain)
    agent = {'discount': d['gamma'], 'rho': d['rho'], **flags}
    overrides = dict(overrides)
    if 'kappa_mult' in overrides:
        agent['kappa'] = d['kappa'] * overrides.pop('kappa_mult')
    agent.update(overrides)

    env_name = f"{d['env']}-singletask-task{task}-v0"
    parts = [
        'python', 'main.py', f'--agent=agents/{method}.py',
        f'--env_name={env_name}', f'--seed={seed}',
        f'--run_group={args.run_group_prefix}{name}', f'--tags={name}_{domain}_task{task}_s{seed}',
    ]
    if args.preset == 'o2o':
        parts.append('--offline_steps=1000000')
    else:
        anchor = os.path.join(args.anchors_dir, 'anchors', domain, f'task{task}.safetensors')
        parts += [f'--warmstart_from={anchor}', '--offline_steps=0']
    parts += [
        '--online_steps=500000', '--eval_interval=50000',
        '--eval_episodes=50', '--eval_seed=12345', '--save_interval=1000000',
        f"--horizon_length={d['horizon']}", f"--sparse={d['sparse']}",
    ]
    if rename and args.preset != 'o2o':
        parts.append(f'--warmstart_rename={rename}')
    if d['large']:
        parts += [f'--ogbench_dataset_dir={os.path.join(args.data_dir, LARGE_DATASET[domain])}',
                  '--dataset_replace_interval=1000']
    parts += [f'--agent.{k}={v}' for k, v in agent.items()]
    return parts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--preset', required=True,
                    choices=['main', 'steps', 'kappa', 'transport', 'solver', 'sites', 'noise', 'o2o'])
    ap.add_argument('--methods', nargs='+', default=list(METHODS), choices=METHODS)
    ap.add_argument('--domains', nargs='+', default=None, choices=list(DOMAINS))
    ap.add_argument('--tasks', nargs='+', type=int, default=list(TASKS))
    ap.add_argument('--seeds', nargs='+', type=int, default=None)
    ap.add_argument('--anchors-dir', default='.', help='directory that contains anchors/<domain>/task<t>.safetensors')
    ap.add_argument('--data-dir', default='.', help='directory with the 100M-transition datasets')
    ap.add_argument('--run-group-prefix', default='')
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--gpus', nargs='+', type=int, default=[0])
    ap.add_argument('--per-gpu', type=int, default=4)
    args = ap.parse_args()
    if args.domains is None:
        args.domains = list(PRESET_DOMAINS.get(args.preset, DOMAINS))
    if args.seeds is None:
        args.seeds = list(PRESET_SEEDS.get(args.preset, SEEDS))

    cmds = [command(n, m, o, d, t, s, args)
            for (n, m, o), d, t, s in itertools.product(list(jobs(args.preset, args.methods)),
                                                        args.domains, args.tasks, args.seeds)]
    if not args.run:
        for c in cmds:
            print(' '.join(c))
        return

    env = dict(os.environ, MUJOCO_GL='egl', XLA_PYTHON_CLIENT_PREALLOCATE='false')
    running = []
    for i, c in enumerate(cmds):
        while True:
            running = [(p, g) for p, g in running if p.poll() is None]
            free = [g for g in args.gpus if sum(1 for _, gg in running if gg == g) < args.per_gpu]
            if free:
                break
            time.sleep(30)
        gpu = free[0]
        running.append((subprocess.Popen(c, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu))), gpu))
        print(f'[{i + 1}/{len(cmds)}] gpu{gpu}: {c[4]} {c[3]}', flush=True)
    for p, _ in running:
        p.wait()


if __name__ == '__main__':
    main()
