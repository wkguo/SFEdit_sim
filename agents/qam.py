"""QAM: Q-learning with adjoint matching (Li and Levine, 2026).

The policy is a flow sampler split into a behavior-cloned base field `actor_slow` and a
fine-tuned field `actor_fast`. `actor_fast` is trained by adjoint matching so that the sampler's
terminal distribution is tilted towards exp(inv_temp * Q); `actor_slow` is trained by flow matching
on the data. Actions are the best of `best_of_n` samples under the critic, optionally followed by
the proximal transport of `agents/prox_transport.py` (disabled when kappa = 0).
"""
import copy
from functools import partial
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from agents.adjoint import backward_adjoint_qam, sample_forward
from agents.prox_transport import ProxTransportMixin
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField, Value


class QAMAgent(ProxTransportMixin, flax.struct.PyTreeNode):
    rng: Any
    network: Any
    config: Any = nonpytree_field()

    # QAM draws the sampling noise from a split of the key; the SFEdit agents use the key directly.
    split_anchor_rng = True
    has_target_actor_fast = True

    def critic_loss(self, batch, grad_params, rng):
        if self.config["action_chunking"]:
            batch_actions = jnp.reshape(batch["actions"], (batch["actions"].shape[0], -1))
        else:
            batch_actions = batch["actions"][..., 0, :]

        next_actions = self._next_actions(batch['next_observations'][..., -1, :], rng)
        next_actions = jnp.clip(next_actions, -1, 1)
        next_qs = self.network.select('target_critic')(batch['next_observations'][..., -1, :], next_actions)
        next_q = next_qs.mean(axis=0) - self.config["rho"] * next_qs.std(axis=0)

        target_q = batch['rewards'][..., -1] + \
            (self.config['discount'] ** self.config["horizon_length"]) * batch['masks'][..., -1] * next_q

        q = self.network.select('critic')(batch['observations'], batch_actions, params=grad_params)
        critic_loss = (jnp.square(q - target_q) * batch['valid'][..., -1]).mean()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }

    def _next_actions(self, next_obs, rng):
        return self.sample_actions(next_obs, rng=rng)

    def _terminal_seed(self, obs, a_T, rng):
        """Terminal adjoint lambda_K = -grad of the tilting potential at the sampled action a_T,
        and extra statistics to log. This and `_backward` are the two hooks that the SFEdit
        agents override."""
        critic_network = "target_critic" if self.config["use_target_grad"] else "critic"
        if self.config['clip_adj']:
            grad_fn = jax.grad(lambda x, y: self.network.select(critic_network)(x, jnp.clip(y, -1., 1.)).mean(axis=0).sum(), 1)
        else:
            grad_fn = jax.grad(lambda x, y: self.network.select(critic_network)(x, y).mean(axis=0).sum(), 1)
        grad = grad_fn(obs, a_T)
        info = {}
        sigma = self.config.get('critic_grad_noise', 0.0)
        if sigma > 0:
            # critic-gradient error, as in agents/prox_transport.py
            xi = jax.random.normal(jax.random.fold_in(rng, 11), a_T.shape, a_T.dtype)
            noisy = grad + sigma * jnp.linalg.norm(grad, axis=-1, keepdims=True) * xi / jnp.sqrt(a_T.shape[-1])
            info['grad_noise_cos'] = self._cosine(grad, noisy)
            grad = noisy
        return -grad * self.config["inv_temp"], info

    def _backward(self, obs, xs, lam, flow_steps, actor_slow):
        return backward_adjoint_qam(obs, xs, lam, flow_steps, actor_slow)

    @partial(jax.jit, static_argnames=("flow_steps"))
    def adj_matching(self, obs, rng, flow_steps=None):
        flow_steps = self.config["flow_steps"] if flow_steps is None else flow_steps
        xs, ts, actor_slow = sample_forward(self, obs, rng, flow_steps)

        lam, extra = self._terminal_seed(obs, xs[-1], rng)
        info = {
            "adj_max": jnp.abs(lam).max(),
            "adj_std": jnp.abs(lam).std(),
            "adj_mean": jnp.abs(lam).mean(),
            **extra,
        }
        adjs = self._backward(obs, xs, lam, flow_steps, actor_slow)
        return jnp.stack(xs[:-1], axis=0), jnp.stack(adjs, axis=0), jnp.stack(ts, axis=0), info

    def actor_loss(self, batch, grad_params, rng):
        if self.config["action_chunking"]:
            batch_actions = jnp.reshape(batch["actions"], (batch["actions"].shape[0], -1))
        else:
            batch_actions = batch["actions"][..., 0, :]

        batch_size, action_dim = batch_actions.shape
        rng, x_rng, t_rng, adj_rng, _ = jax.random.split(rng, 5)

        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch_actions
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        pred = self.network.select('actor_slow')(batch['observations'], x_t, t, params=grad_params)
        flow_loss = jnp.mean(jnp.square(pred - vel).mean(axis=-1) * batch["valid"][..., -1])

        actor_slow = self.network.select("target_actor_slow" if self.config["target_actor"] else "actor_slow")

        xs, adjs, ts, pre_adj_info = self.adj_matching(batch["observations"], adj_rng)
        h = 1 / self.config["flow_steps"]
        sigmas = jnp.sqrt(2 * (1 - ts + h) / (ts + h))

        observations = jnp.repeat(batch["observations"][None], self.config["flow_steps"], axis=0)
        vf_fine = self.network.select("actor_fast")(observations, xs, ts, params=grad_params)
        vf_base = actor_slow(observations, xs, ts)

        if self.config["residual"]:
            adj_loss = jnp.sum(jnp.square(vf_fine * 2 / sigmas + sigmas * adjs), axis=-1)
        else:
            adj_loss = jnp.sum(jnp.square((vf_fine - vf_base) * 2 / sigmas + sigmas * adjs), axis=-1)
        adj_loss = jnp.mean(jnp.sum(adj_loss, axis=0))

        return flow_loss + self.config['adj_coef'] * adj_loss, {'flow_loss': flow_loss, "fast_loss": adj_loss,
                                      "adj_loss": adj_loss, **pre_adj_info}

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        info = {}
        rng = rng if rng is not None else self.rng

        rng, actor_rng, critic_rng = jax.random.split(rng, 3)

        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        return critic_loss + actor_loss, info

    def target_update(self, network, module_name):
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @staticmethod
    def _update(agent, batch):
        new_rng, rng = jax.random.split(agent.rng)

        def loss_fn(grad_params):
            return agent.total_loss(batch, grad_params, rng=rng)

        new_network, info = agent.network.apply_loss_fn(loss_fn=loss_fn)
        agent.target_update(new_network, 'critic')
        agent.target_update(new_network, 'actor_slow')

        return agent.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def update(self, batch):
        return self._update(self, batch)

    @jax.jit
    def batch_update(self, batch):
        agent, infos = jax.lax.scan(self._update, self, batch)
        return agent, jax.tree_util.tree_map(lambda x: x.mean(), infos)

    def _sample_anchor(self, observations, rng):
        """Best-of-n sample from the flow policy, before any proximal transport."""
        if self.split_anchor_rng:
            rng, _ = jax.random.split(rng)
        action_dim = self.config['action_dim'] * \
                        (self.config['horizon_length'] if self.config["action_chunking"] else 1)
        noises = jax.random.normal(
            rng,
            (
                *observations.shape[: -len(self.config['ob_dims'])],
                self.config["best_of_n"], action_dim
            ),
        )
        observations = jnp.repeat(observations[..., None, :], self.config["best_of_n"], axis=-2)

        if self.config["inv_temp"] == 0.:
            actions = self.compute_flow_actions(observations, noises, model="slow")
        else:
            actions = self.compute_flow_actions(observations, noises, model="slow,fast" if self.config["residual"] else "fast")
        actions = jnp.clip(actions, -1, 1)

        q = self.network.select("critic")(observations, actions).mean(axis=0)
        indices = jnp.argmax(q, axis=-1)

        bshape = indices.shape
        indices = indices.reshape(-1)
        bsize = len(indices)
        return jnp.reshape(actions, (-1, self.config["best_of_n"], action_dim))[jnp.arange(bsize), indices, :].reshape(
            bshape + (action_dim,))

    @jax.jit
    def sample_actions(self, observations, rng):
        return self.prox_transport(observations, self._sample_anchor(observations, rng))

    @partial(jax.jit, static_argnames="model")
    def compute_flow_actions(
        self,
        observations,
        noises,
        model="slow",
    ):
        actions = noises
        networks = [self.network.select(f'actor_{m}') for m in model.split(",")]

        for i in range(self.config['flow_steps']):
            t = jnp.full((*observations.shape[:-1], 1), i / self.config['flow_steps'])
            vels = sum([network(observations, actions, t) for network in networks])

            actions = actions + vels / self.config['flow_steps']

        actions = jnp.clip(actions, -1, 1)
        return actions

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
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

        network_info = dict(
            critic=(critic_def, (ex_observations, full_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, full_actions)),
            actor_fast=(copy.deepcopy(actor_def), (ex_observations, full_actions, ex_times)),
            target_actor_fast=(copy.deepcopy(actor_def), (ex_observations, full_actions, ex_times)),
            actor_slow=(copy.deepcopy(actor_def), (ex_observations, full_actions, ex_times)),
            target_actor_slow=(copy.deepcopy(actor_def), (ex_observations, full_actions, ex_times)),
        )
        if not cls.has_target_actor_fast:
            network_info.pop('target_actor_fast')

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
    return ml_collections.ConfigDict(
        dict(
            agent_name='qam',
            ob_dims=ml_collections.config_dict.placeholder(list),
            action_dim=ml_collections.config_dict.placeholder(int),

            lr=3e-4,
            batch_size=256,
            actor_hidden_dims=(512, 512, 512, 512),
            actor_layer_norm=False,
            value_hidden_dims=(512, 512, 512, 512),
            value_layer_norm=True,

            horizon_length=ml_collections.config_dict.placeholder(int),
            action_chunking=True,

            num_qs=10,
            rho=0.5,

            discount=0.99,
            tau=0.005,
            flow_steps=10,

            best_of_n=1,

            kappa=0.0,
            kappa_eps=1e-8,
            prox_relaxation=0.5,
            prox_steps=4,

            inv_temp=3.0,
            adj_coef=1.0,

            target_actor=True,
            residual=False,
            clip_adj=True,
            clip_grad=True,
            use_target_grad=True,
            # relative size of the critic-gradient error (agents/prox_transport.py); 0 = off
            critic_grad_noise=0.0,
        )
    )
