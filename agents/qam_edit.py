"""QAM-E: QAM with an edit policy (Li and Levine, 2026).

Port of the `edit_scale > 0` branch of `agents/qam.py` in the QAM code base
(github.com/ColinQiyangLi/qam, commit 2726d76). A TanhNormal edit policy `edit_actor(s, a)` adds
`edit_scale * edit` to the QAM flow action. It maximizes the critic with an entropy term whose
temperature `edit_alpha` is tuned towards `-edit_target_entropy_multiplier * dim(A)`. Actions, also for
the TD target: flow action, plus edit, clip, best-of-n under the critic. When warm-started from a QAM
checkpoint, `edit_actor` and `edit_alpha` start from their initialization.
"""
import copy
from functools import partial

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from agents.config_guard import assert_no_foreign_keys
from agents.qam import QAMAgent, get_config as _qam_get_config
from utils.flax_utils import ModuleDict, TrainState
from utils.networks import MLP, ActorVectorField, LogParam, TanhNormal, Value


class QAMEditAgent(QAMAgent):

    def actor_loss(self, batch, grad_params, rng):
        # The last of the five keys split in QAMAgent.actor_loss, as in the original code.
        edit_rng = jax.random.split(rng, 5)[4]
        loss, info = super().actor_loss(batch, grad_params, rng)

        if self.config["action_chunking"]:
            batch_actions = jnp.reshape(batch["actions"], (batch["actions"].shape[0], -1))
        else:
            batch_actions = batch["actions"][..., 0, :]
        batch_size, action_dim = batch_actions.shape

        edit_base_rng, edit_rng = jax.random.split(edit_rng, 2)
        flow_actions = self.compute_flow_actions(
            batch["observations"],
            jax.random.normal(edit_base_rng, (batch_size, action_dim)),
            model="slow,fast" if self.config["residual"] else "fast")

        edit_dist = self.network.select('edit_actor')(
            jnp.concatenate((batch["observations"], flow_actions), axis=-1), params=grad_params)
        edit = edit_dist.sample(seed=edit_rng)
        edit_log_probs = edit_dist.log_prob(edit)

        edited_actions = jnp.clip(flow_actions + edit * self.config["edit_scale"], -1, 1)
        qs = self.network.select('critic')(batch['observations'], actions=edited_actions)
        edit_q_loss = -jnp.mean(qs, axis=0).mean()

        edit_entropy_loss = (edit_log_probs * self.network.select('edit_alpha')()).mean()

        alpha = self.network.select('edit_alpha')(params=grad_params)
        entropy = -jax.lax.stop_gradient(edit_log_probs).mean()
        edit_alpha_loss = (alpha * (entropy - self.config['edit_target_entropy'])).mean()

        info.update(edit_q_loss=edit_q_loss, edit_entropy_loss=edit_entropy_loss,
                    edit_alpha_loss=edit_alpha_loss, edit_entropy=entropy, edit_alpha=alpha)
        return loss + edit_q_loss + edit_entropy_loss + edit_alpha_loss, info

    def _sample_anchor(self, observations, rng):
        """`sample_actions` of the original QAM code with edit_scale > 0."""
        rng, edit_rng = jax.random.split(rng)
        action_dim = self.config['action_dim'] * \
            (self.config['horizon_length'] if self.config["action_chunking"] else 1)
        noises = jax.random.normal(
            rng,
            (*observations.shape[: -len(self.config['ob_dims'])], self.config["best_of_n"], action_dim),
        )
        observations = jnp.repeat(observations[..., None, :], self.config["best_of_n"], axis=-2)

        if self.config["inv_temp"] == 0.:
            actions = self.compute_flow_actions(observations, noises, model="slow")
        else:
            actions = self.compute_flow_actions(
                observations, noises, model="slow,fast" if self.config["residual"] else "fast")
        edit_dist = self.network.select("edit_actor")(jnp.concatenate((observations, actions), axis=-1))
        actions = actions + edit_dist.sample(seed=edit_rng) * self.config["edit_scale"]
        actions = jnp.clip(actions, -1, 1)

        q = self.network.select("critic")(observations, actions).mean(axis=0)
        indices = jnp.argmax(q, axis=-1)
        bshape = indices.shape
        indices = indices.reshape(-1)
        bsize = len(indices)
        return jnp.reshape(actions, (-1, self.config["best_of_n"], action_dim))[jnp.arange(bsize), indices, :].reshape(
            bshape + (action_dim,))

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        assert_no_foreign_keys(config, get_config, 'qam_edit')
        if not config['edit_scale'] > 0.:
            raise ValueError('qam_edit needs edit_scale > 0 (edit_scale = 0 is QAM)')
        if config['kappa'] > config['kappa_eps']:
            raise ValueError('qam_edit has no proximal transport; keep kappa = 0')

        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_times = ex_actions[..., :1]
        ob_dims = ex_observations.shape
        action_dim = ex_actions.shape[-1]
        if config["action_chunking"]:
            full_actions = jnp.concatenate([ex_actions] * config["horizon_length"], axis=-1)
        else:
            full_actions = ex_actions
        full_action_dim = full_actions.shape[-1]

        if config['edit_target_entropy'] is None:
            config['edit_target_entropy'] = -config['edit_target_entropy_multiplier'] * full_action_dim

        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['value_layer_norm'],
            num_ensembles=config['num_qs'],
        )
        actor_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            layer_norm=config['actor_layer_norm'],
            action_dim=full_action_dim,
        )
        edit_actor_def = TanhNormal(partial(MLP, hidden_dims=config["actor_hidden_dims"], activate_final=True),
                                    full_action_dim)

        network_info = dict(
            critic=(critic_def, (ex_observations, full_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, full_actions)),
            actor_fast=(copy.deepcopy(actor_def), (ex_observations, full_actions, ex_times)),
            target_actor_fast=(copy.deepcopy(actor_def), (ex_observations, full_actions, ex_times)),
            actor_slow=(copy.deepcopy(actor_def), (ex_observations, full_actions, ex_times)),
            target_actor_slow=(copy.deepcopy(actor_def), (ex_observations, full_actions, ex_times)),
            edit_actor=(edit_actor_def, jnp.concatenate((ex_observations, full_actions), axis=-1)),
            edit_alpha=(LogParam(), ()),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}
        network_def = ModuleDict(networks)

        if config["clip_grad"]:
            network_tx = optax.chain(optax.clip_by_global_norm(max_norm=1.0),
                                     optax.adam(learning_rate=config["lr"]))
        else:
            network_tx = optax.adam(learning_rate=config["lr"])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network.params
        params['modules_target_critic'] = params['modules_critic']
        params['modules_target_actor_slow'] = params['modules_actor_slow']

        config['ob_dims'] = ob_dims
        config['action_dim'] = action_dim

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = _qam_get_config()
    config['agent_name'] = 'qam_edit'
    config['edit_scale'] = 0.1
    config['edit_target_entropy'] = ml_collections.config_dict.placeholder(float)
    config['edit_target_entropy_multiplier'] = 0.5
    return config
