"""Evaluation loop with seeded initial states."""
import json
import os
from collections import defaultdict

import jax
import numpy as np
from tqdm import trange
from functools import partial

EVAL_SEED_STRIDE = 100003


def episode_seed(base_seed, episode_index):
    """Deterministic per-episode environment seed: the same (base, index) gives the same initial state."""
    return int((int(base_seed) * EVAL_SEED_STRIDE + int(episode_index)) % (2**31 - 1))


def seed_episode_env(env, seed):
    """Resets `env` to a reproducible initial state.

    An OGBench reset draws from the global `np.random`, from `env.np_random` and from the action
    space's generator; `env.reset(seed=...)` reaches only the second, so all three are seeded here.
    """
    np.random.seed(int(seed) % (2**32))
    try:
        env.action_space.seed(int(seed))
    except Exception:
        pass
    return env.reset(seed=int(seed))


def supply_rng(f, rng=jax.random.PRNGKey(0)):
    def wrapped(*args, **kwargs):
        nonlocal rng
        rng, key = jax.random.split(rng)
        return f(*args, rng=key, **kwargs)

    return wrapped


def flatten(d, parent_key='', sep='.'):
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if hasattr(v, 'items'):
            items.extend(flatten(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def add_to(dict_of_lists, single_dict):
    for k, v in single_dict.items():
        dict_of_lists[k].append(v)

def evaluate(
    agent,
    env,
    num_eval_episodes=50,
    num_video_episodes=0,
    video_frame_skip=3,
    eval_temperature=0,
    eval_gaussian=None,
    action_shape=None,
    observation_shape=None,
    action_dim=None,
    extra_sample_kwargs={},
    eval_seed=None,
    record_path=None,
    record_meta=None,
):
    """Runs `num_eval_episodes` evaluation episodes (plus `num_video_episodes` rendered ones).

    With `eval_seed` set, the initial states and the policy's sampling key depend only on that seed, so
    different runs and agents are evaluated on identical states, and the global numpy random state is
    restored on exit. Per-episode results are appended to `record_path` as JSON lines.
    """
    if eval_seed is None:
        actor_key = jax.random.PRNGKey(np.random.randint(0, 2**32))
        noise_rng = np.random
        entry_np_state = None
    else:
        actor_key = jax.random.PRNGKey(int(eval_seed))
        noise_rng = np.random.default_rng(int(eval_seed))
        entry_np_state = np.random.get_state()

    actor_fn = supply_rng(partial(agent.sample_actions, **extra_sample_kwargs), rng=actor_key)
    trajs = []
    stats = defaultdict(list)
    episode_records = []

    renders = []
    for i in trange(num_eval_episodes + num_video_episodes):
        traj = defaultdict(list)
        should_render = i >= num_eval_episodes

        if eval_seed is None:
            ep_seed = None
            observation, info = env.reset()
        else:
            ep_seed = episode_seed(eval_seed, i)
            observation, info = seed_episode_env(env, ep_seed)

        observation_history = []
        action_history = []

        done = False
        step = 0
        render = []
        action_chunk_lens = defaultdict(lambda: 0)

        action_queue = []

        gripper_contact_lengths = []
        gripper_contact_length = 0
        while not done:

            action = actor_fn(observations=observation)

            if len(action_queue) == 0:
                have_new_action = True
                action = np.array(action).reshape(-1, action_dim)
                action_chunk_len = action.shape[0]
                for a in action:
                    action_queue.append(a)
            else:
                have_new_action = False

            action = action_queue.pop(0)
            if eval_gaussian is not None:
                action = noise_rng.normal(action, eval_gaussian)

            next_observation, reward, terminated, truncated, info = env.step(np.clip(action, -1, 1))
            done = terminated or truncated
            step += 1

            if should_render and (step % video_frame_skip == 0 or done):
                frame = env.render().copy()
                render.append(frame)

            transition = dict(
                observation=observation,
                next_observation=next_observation,
                action=action,
                reward=reward,
                done=done,
                info=info,
            )
            add_to(traj, transition)

            observation = next_observation
            if "proprio" in info and "gripper_contact" in info["proprio"]:
                gripper_contact = info["proprio"]["gripper_contact"]
            elif "gripper_contact" in info:
                gripper_contact = info["gripper_contact"]
            else:
                gripper_contact = None

            if gripper_contact is not None:
                if info["gripper_contact"] > 0.1:
                    gripper_contact_length += 1
                else:
                    if gripper_contact_length > 0:
                        gripper_contact_lengths.append(gripper_contact_length)
                    gripper_contact_length = 0

        if gripper_contact_length > 0:
            gripper_contact_lengths.append(gripper_contact_length)

        num_gripper_contacts = len(gripper_contact_lengths)

        if num_gripper_contacts > 0:
            avg_gripper_contact_length = np.mean(np.array(gripper_contact_lengths))
        else:
            avg_gripper_contact_length = 0

        add_to(stats, {"avg_gripper_contact_length": avg_gripper_contact_length, "num_gripper_contacts": num_gripper_contacts})

        if i < num_eval_episodes:
            flat_info = flatten(info)
            add_to(stats, flat_info)
            trajs.append(traj)
            episode_records.append(
                {
                    'episode': i,
                    'env_seed': ep_seed,
                    'length': step,
                    'success': float(flat_info.get('success', float('nan'))),
                    'return': float(flat_info.get('episode.return', float('nan'))),
                    'normalized_return': float(
                        flat_info.get('episode.normalized_return', float('nan'))
                    ),
                }
            )
        else:
            renders.append(np.array(render))

    if entry_np_state is not None:
        np.random.set_state(entry_np_state)

    if record_path is not None and episode_records:
        os.makedirs(os.path.dirname(os.path.abspath(record_path)), exist_ok=True)
        meta = dict(record_meta or {})
        meta['eval_seed'] = eval_seed
        with open(record_path, 'a') as f:
            for rec in episode_records:
                f.write(json.dumps({**meta, **rec}) + '\n')

    for k, v in stats.items():
        stats[k] = np.mean(v)

    return stats, trajs, renders
