"""Offline and online training with periodic evaluation; usage is described in README.md."""
import glob, tqdm, wandb, os, json, random, time, jax
from absl import app, flags
from ml_collections import config_flags
from log_utils import setup_wandb, get_exp_name, get_flag_dict, CsvLogger

from envs.env_utils import make_env_and_datasets
from envs.ogbench_utils import make_ogbench_env_and_datasets

from utils.flax_utils import save_agent, restore_agent, warmstart_params_from
from utils.datasets import Dataset, ReplayBuffer

from evaluation import evaluate
from agents import agents
import numpy as np

FLAGS = flags.FLAGS

flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_string('tags', 'Default', 'Wandb tag.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'cube-triple-play-singletask-task2-v0', 'Environment (dataset) name.')
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')

flags.DEFINE_integer('offline_steps', 1000000, 'Number of offline steps.')
flags.DEFINE_integer('online_steps', 500000, 'Number of online steps.')
flags.DEFINE_integer('log_interval', 5000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 50000, 'Evaluation interval.')
flags.DEFINE_integer('save_interval', 50000, 'Checkpoint interval during offline training.')
flags.DEFINE_integer('online_save_interval', 0, 'Checkpoint interval during online training (0 = off).')
flags.DEFINE_integer('start_training', 5000, 'Online step at which gradient updates start.')

flags.DEFINE_integer('utd_ratio', 1, 'Gradient updates per environment step.')

flags.DEFINE_integer('eval_episodes', 50, 'Number of evaluation episodes.')
flags.DEFINE_integer('eval_seed', 12345,
                     'Seed for the evaluation initial states, independent of --seed so that every run '
                     'is evaluated on the same states (-1 = draw them from the training random stream).')
flags.DEFINE_integer('video_episodes', 0, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')

config_flags.DEFINE_config_file('agent', 'agents/sfedit.py', lock_config=False)

flags.DEFINE_float('dataset_proportion', 1.0, 'Proportion of the dataset to use.')
flags.DEFINE_integer('dataset_replace_interval', 1000,
                     'Steps between swaps of the dataset shard (large datasets only).')
flags.DEFINE_string('ogbench_dataset_dir', None, 'Directory of sharded OGBench .npz datasets.')

flags.DEFINE_integer('horizon_length', 5, 'Action chunk length.')
flags.DEFINE_bool('sparse', False, 'Use the sparse reward.')

flags.DEFINE_bool('auto_cleanup', True, 'Remove intermediate checkpoints when the run finishes.')

flags.DEFINE_bool('balanced_sampling', False,
                  'Sample half of each batch from the offline data and half from the online buffer.')

flags.DEFINE_string('warmstart_from', None,
                    'Anchor (.safetensors) or params_*.pkl to initialize from; parameters only.')
flags.DEFINE_string('warmstart_exclude', None,
                    'Comma-separated modules that stay at their initialization.')
flags.DEFINE_string('warmstart_rename', None,
                    'Comma-separated dst:src module pairs for agents that name the same network differently.')


def save_csv_loggers(csv_loggers, save_dir):
    for prefix, csv_logger in csv_loggers.items():
        csv_logger.save(os.path.join(save_dir, f"{prefix}_sv.csv"))


def restore_csv_loggers(csv_loggers, save_dir):
    for prefix, csv_logger in csv_loggers.items():
        if os.path.exists(os.path.join(save_dir, f"{prefix}_sv.csv")):
            csv_logger.restore(os.path.join(save_dir, f"{prefix}_sv.csv"))


class LoggingHelper:
    def __init__(self, csv_loggers, wandb_logger):
        self.csv_loggers = csv_loggers
        self.wandb_logger = wandb_logger
        self.first_time = time.time()
        self.last_time = time.time()

    def log(self, data, prefix, step):
        assert prefix in self.csv_loggers, prefix
        self.csv_loggers[prefix].log(data, step=step)
        self.wandb_logger.log({f'{prefix}/{k}': v for k, v in data.items()}, step=step)


def _check_agent_flag_order(argv):
    """absl requires --agent=<file> to precede every --agent.<key> override."""
    agent_pos = override_pos = None
    for i, a in enumerate(argv):
        if a.startswith('--agent=') and agent_pos is None:
            agent_pos = i
        if a.startswith('--agent.') and override_pos is None:
            override_pos = i
    if override_pos is not None and (agent_pos is None or override_pos < agent_pos):
        raise SystemExit('Put --agent=<config file> before any --agent.<key> override.')


def main(_):
    exp_name = get_exp_name(FLAGS)
    run = setup_wandb(project='sfedit_sim', group=FLAGS.run_group, name=exp_name, tags=FLAGS.tags.split(","),
                      mode=os.environ.get('WANDB_MODE', 'online'))
    FLAGS.save_dir = os.path.join(FLAGS.save_dir, wandb.run.project, FLAGS.run_group, FLAGS.env_name, exp_name)

    if FLAGS.ogbench_dataset_dir is not None:
        assert FLAGS.dataset_replace_interval != 0
        dataset_idx = 0
        dataset_paths = [
            file for file in sorted(glob.glob(f"{FLAGS.ogbench_dataset_dir}/*.npz")) if '-val.npz' not in file
        ]

        if FLAGS.dataset_proportion < 1.:
            num_datasets = len(dataset_paths)
            num_subset_datasets = max(1, int(num_datasets * FLAGS.dataset_proportion))
            print("actual data proportion:", num_subset_datasets / num_datasets)
            dataset_paths = dataset_paths[:num_subset_datasets]

        env, eval_env, train_dataset, val_dataset = make_ogbench_env_and_datasets(
            FLAGS.env_name,
            dataset_path=dataset_paths[dataset_idx],
            compact_dataset=False,
        )
    else:
        env, eval_env, train_dataset, val_dataset = make_env_and_datasets(FLAGS.env_name)

    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    online_rng, rng = jax.random.split(jax.random.PRNGKey(FLAGS.seed), 2)

    config = FLAGS.agent
    discount = FLAGS.agent.discount
    config["horizon_length"] = FLAGS.horizon_length

    def process_train_dataset(ds):
        """Applies the dataset proportion and the sparse-reward option."""
        ds = Dataset.create(**ds)
        if FLAGS.dataset_proportion < 1.0:
            new_size = int(len(ds['masks']) * FLAGS.dataset_proportion)
            ds = Dataset.create(
                **{k: v[:new_size] for k, v in ds.items()}
            )

        if FLAGS.sparse:
            sparse_rewards = (ds["rewards"] != 0.0) * -1.0
            ds_dict = {k: v for k, v in ds.items()}
            ds_dict["rewards"] = sparse_rewards
            ds = Dataset.create(**ds_dict)

        return ds

    train_dataset = process_train_dataset(train_dataset)
    example_batch = train_dataset.sample(())

    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch['observations'],
        example_batch['actions'],
        config,
    )

    params = agent.network.params
    params = {k: v for k, v in params.items() if "target" not in k}

    print(params.keys())
    param_count = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print("param count:", param_count)

    prefixes = ["eval", "env"]
    if FLAGS.offline_steps > 0:
        prefixes.append("offline_agent")
    if FLAGS.online_steps > 0:
        prefixes.append("online_agent")
    csv_loggers = {prefix: CsvLogger(os.path.join(FLAGS.save_dir, f"{prefix}.csv"))
                    for prefix in prefixes}

    if os.path.isdir(FLAGS.save_dir):
        print("trying to load from", FLAGS.save_dir)
        if os.path.exists(os.path.join(FLAGS.save_dir, 'token.tk')):
            print("found existing completed run. Exiting...")
            exit()

        try:
            with open(os.path.join(FLAGS.save_dir, 'progress.tk'), 'r') as f:
                progress = f.read()

            load_stage, load_step = progress.split(",")
            load_step = int(load_step)
            agent = restore_agent(agent, restore_path=FLAGS.save_dir, restore_epoch=load_step)
            restore_csv_loggers(csv_loggers, FLAGS.save_dir)
            assert load_stage == "offline", "online restoring is not supported"
            success = True
        except:
            success = False
            load_stage = None
            load_step = None
    else:
        success = False
        load_stage = None
        load_step = None

    if not success:
        print("failed to load prev run")
        os.makedirs(FLAGS.save_dir, exist_ok=True)
        flag_dict = get_flag_dict()
        with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
            json.dump(flag_dict, f)

    warmstart_report = None
    if FLAGS.warmstart_from is not None and not success:
        agent, warmstart_report = warmstart_params_from(
            agent, FLAGS.warmstart_from,
            exclude=[m.strip() for m in (FLAGS.warmstart_exclude or '').split(',') if m.strip()],
            rename=dict(p.split(':', 1) for p in
                        (m.strip() for m in (FLAGS.warmstart_rename or '').split(','))
                        if p))
        with open(os.path.join(FLAGS.save_dir, 'warmstart.json'), 'w') as f:
            json.dump(warmstart_report, f, indent=2)

    logger = LoggingHelper(
        csv_loggers=csv_loggers,
        wandb_logger=wandb,
    )

    eval_seed = None if FLAGS.eval_seed < 0 else FLAGS.eval_seed
    episode_record_path = os.path.join(FLAGS.save_dir, 'eval_episodes.jsonl')

    def eval_kwargs(policy_stage, global_step):
        return dict(
            eval_seed=eval_seed,
            record_path=episode_record_path,
            record_meta=dict(
                run_id=exp_name,
                seed=FLAGS.seed,
                task=FLAGS.env_name,
                policy_stage=policy_stage,
                global_step=global_step,
                tags=FLAGS.tags,
            ),
        )

    # A warm-started run is evaluated before any update (logged at step 0).
    if warmstart_report is not None:
        eval_info, _, _ = evaluate(
            agent=agent,
            env=eval_env,
            action_dim=example_batch["actions"].shape[-1],
            num_eval_episodes=FLAGS.eval_episodes,
            num_video_episodes=0,
            video_frame_skip=FLAGS.video_frame_skip,
            **eval_kwargs('offline', 0),
        )
        logger.log(eval_info, "eval", step=0)
        print(f"success at step 0 = {eval_info.get('success')}", flush=True)

    if load_stage == "offline" and load_step is not None:
        start_step = load_step + 1
        print(f"restoring from offline step {start_step}")
    else:
        start_step = 1

    # Offline training.
    for i in tqdm.tqdm(range(start_step, FLAGS.offline_steps + 1)):
        log_step = i

        if FLAGS.ogbench_dataset_dir is not None and FLAGS.dataset_replace_interval != 0 and i % FLAGS.dataset_replace_interval == 0:
            dataset_idx = (dataset_idx + 1) % len(dataset_paths)
            print(f"Using new dataset: {dataset_paths[dataset_idx]}", flush=True)
            train_dataset, val_dataset = make_ogbench_env_and_datasets(
                FLAGS.env_name,
                dataset_path=dataset_paths[dataset_idx],
                compact_dataset=False,
                dataset_only=True,
                cur_env=env,
            )
            train_dataset = process_train_dataset(train_dataset)

        batch = train_dataset.sample_sequence(config['batch_size'], sequence_length=FLAGS.horizon_length, discount=discount)

        agent, offline_info = agent.update(batch)

        if i % FLAGS.log_interval == 0:
            logger.log(offline_info, "offline_agent", step=log_step)

        if i == FLAGS.offline_steps or \
            (FLAGS.eval_interval != 0 and i % FLAGS.eval_interval == 0):
            eval_info, _, _ = evaluate(
                agent=agent,
                env=eval_env,
                action_dim=example_batch["actions"].shape[-1],
                num_eval_episodes=FLAGS.eval_episodes,
                num_video_episodes=FLAGS.video_episodes,
                video_frame_skip=FLAGS.video_frame_skip,
                **eval_kwargs('offline', log_step),
            )
            logger.log(eval_info, "eval", step=log_step)

        if FLAGS.save_interval > 0 and i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, log_step)
            save_csv_loggers(csv_loggers, FLAGS.save_dir)
            with open(os.path.join(FLAGS.save_dir, 'progress.tk'), 'w') as f:
                f.write(f"offline,{i}")

    print(train_dataset.keys())
    print(train_dataset["observations"].shape)

    # The replay buffer starts from the offline data, or is empty when sampling is balanced.
    if not FLAGS.balanced_sampling:
        replay_buffer = ReplayBuffer.create_from_initial_dataset(
            dict(train_dataset), size=train_dataset.size + FLAGS.online_steps
        )
    else:
        replay_buffer = ReplayBuffer.create(example_batch, size=FLAGS.online_steps)

    action_dim = example_batch["actions"].shape[-1]

    # Online training.
    update_info = {}
    action_queue = []
    ob, _ = env.reset()

    for i in tqdm.tqdm(range(1, FLAGS.online_steps + 1)):
        log_step = FLAGS.offline_steps + i
        online_rng, key = jax.random.split(online_rng)

        if FLAGS.ogbench_dataset_dir is not None and FLAGS.dataset_replace_interval != 0 and i % FLAGS.dataset_replace_interval == 0:
            dataset_idx = (dataset_idx + 1) % len(dataset_paths)
            print(f"Using new dataset: {dataset_paths[dataset_idx]}", flush=True)
            train_dataset, val_dataset = make_ogbench_env_and_datasets(
                FLAGS.env_name,
                dataset_path=dataset_paths[dataset_idx],
                compact_dataset=False,
                dataset_only=True,
                cur_env=env,
            )
            train_dataset = process_train_dataset(train_dataset)
            size = train_dataset.size

            if not FLAGS.balanced_sampling:
                for k in train_dataset:
                    replay_buffer[k][:size] = train_dataset[k][:]

        # An action chunk is executed in full before the policy is queried again.
        if len(action_queue) == 0:
            if FLAGS.balanced_sampling and i < FLAGS.start_training:
                action = np.random.rand(action_dim) * 2. - 1.
                action = np.clip(action, -1., 1.)
            else:
                action = agent.sample_actions(observations=ob, rng=key)

            action_chunk = np.array(action).reshape(-1, action_dim)
            for action in action_chunk:
                action_queue.append(action)
        action = action_queue.pop(0)

        next_ob, int_reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        env_info = {}
        for key, value in info.items():
            if key.startswith("distance"):
                env_info[key] = value
        logger.log(env_info, "env", step=log_step)

        if FLAGS.sparse:
            assert int_reward <= 0.0
            int_reward = (int_reward != 0.0) * -1.0

        transition = dict(
            observations=ob,
            actions=action,
            rewards=int_reward,
            terminals=float(done),
            masks=1.0 - terminated,
            next_observations=next_ob,
        )
        replay_buffer.add_transition(transition)

        if done:
            ob, _ = env.reset()
            action_queue = []
        else:
            ob = next_ob

        if i >= FLAGS.start_training:
            if FLAGS.balanced_sampling:
                dataset_batch = train_dataset.sample_sequence(config['batch_size'] // 2 * FLAGS.utd_ratio,
                        sequence_length=FLAGS.horizon_length, discount=discount)
                replay_batch = replay_buffer.sample_sequence(FLAGS.utd_ratio * config['batch_size'] // 2,
                    sequence_length=FLAGS.horizon_length, discount=discount)

                batch = {k: np.concatenate([
                    dataset_batch[k].reshape((FLAGS.utd_ratio, config["batch_size"] // 2) + dataset_batch[k].shape[1:]),
                    replay_batch[k].reshape((FLAGS.utd_ratio, config["batch_size"] // 2) + replay_batch[k].shape[1:])], axis=1) for k in dataset_batch}
            else:
                batch = replay_buffer.sample_sequence(config['batch_size'] * FLAGS.utd_ratio,
                            sequence_length=FLAGS.horizon_length, discount=discount)
                batch = jax.tree.map(lambda x: x.reshape((
                    FLAGS.utd_ratio, config["batch_size"]) + x.shape[1:]), batch)

            agent, update_info["online_agent"] = agent.batch_update(batch)

        if i % FLAGS.log_interval == 0:
            for key, info in update_info.items():
                logger.log(info, key, step=log_step)
            update_info = {}

        if i == FLAGS.online_steps or \
            (FLAGS.eval_interval != 0 and i % FLAGS.eval_interval == 0):
            eval_info, _, _ = evaluate(
                agent=agent,
                env=eval_env,
                action_dim=action_dim,
                num_eval_episodes=FLAGS.eval_episodes,
                num_video_episodes=FLAGS.video_episodes,
                video_frame_skip=FLAGS.video_frame_skip,
                **eval_kwargs('online', log_step),
            )
            logger.log(eval_info, "eval", step=log_step)

        if FLAGS.online_save_interval > 0 and i % FLAGS.online_save_interval == 0:
            save_agent(agent, FLAGS.save_dir, log_step)

    for key, csv_logger in logger.csv_loggers.items():
        csv_logger.close()

    # Marks a successfully finished run.
    with open(os.path.join(FLAGS.save_dir, 'token.tk'), 'w') as f:
        f.write(run.url or 'offline')

    if FLAGS.auto_cleanup:
        all_files = os.listdir(FLAGS.save_dir)
        for relative_path in all_files:
            full_path = os.path.join(FLAGS.save_dir, relative_path)
            if os.path.isfile(full_path) and relative_path.startswith("params"):
                print(f"removing {full_path}")
                os.remove(full_path)

    wandb.finish()


if __name__ == '__main__':
    import sys as _sys
    _check_agent_flag_order(_sys.argv)
    app.run(main)
