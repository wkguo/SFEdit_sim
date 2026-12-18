"""SFEdit(QAM): adjoint matching against the Moreau envelope of the critic, with QAM's backward recursion.

QAM tilts the sampler towards exp(beta * Q). Here the tilting potential is the Moreau envelope
M_kappa[beta * Qbar] of the critic ensemble mean, and the proximal map T_kappa of
`agents/prox_transport.py` is applied at three sites:

  * terminal seed : lambda_K = -(T_kappa(x_K) - x_K) / kappa = -grad M_kappa[beta Qbar](x_K)
  * executed action (`exec_endpoint`) : the environment and the replay buffer see T_kappa(a)
  * TD target action (`td_endpoint`)  : the bootstrap action is T_kappa(a) under the target critic

For kappa -> 0 the map is the identity and the seed is -beta * grad Qbar, i.e. QAM. Everything
else (critic loss, flow-matching loss, adjoint-matching loss, networks) is shared with QAM.
`exec_endpoint = td_endpoint = False` keeps only the terminal seed.
"""
import flax
import jax
import jax.numpy as jnp

from agents.qam import QAMAgent, get_config as _qam_get_config


class SFEditQAMAgent(QAMAgent):
    split_anchor_rng = False
    has_target_actor_fast = False

    # The critic-gradient error (critic_grad_noise > 0) draws from keys folded out of each site's rng,
    # so the sampling stream is the same as without it.
    def _next_actions(self, next_obs, rng):
        next_actions = self._sample_anchor(next_obs, rng=rng)
        if self.config['td_endpoint']:
            noise, _ = self._grad_noise(next_obs, next_actions, jax.random.fold_in(rng, 12))
            next_actions = self._prox_point(next_obs, next_actions, noise)
        return next_actions

    def _terminal_seed(self, obs, a_T, rng):
        noise, g0 = self._grad_noise(obs, a_T, jax.random.fold_in(rng, 11))
        prox, score, resid = self.prox_score_resid(obs, a_T, noise)
        move = jnp.linalg.norm(prox - a_T, axis=-1)
        # prox_resid: last solver step ||y_M - y_{M-1}||
        info = {'prox_move': jnp.mean(move), 'prox_move_max': jnp.max(move),
                'prox_resid': jnp.mean(resid), 'prox_resid_max': jnp.max(resid)}
        if noise is not None:
            info['grad_noise_cos'] = self._cosine(g0, g0 + noise)
        return -score, info

    @jax.jit
    def sample_actions(self, observations, rng):
        actions = self._sample_anchor(observations, rng)
        if self.config['exec_endpoint']:
            noise, _ = self._grad_noise(observations, actions, jax.random.fold_in(rng, 13))
            actions = jnp.clip(self._prox_point(observations, actions, noise), -1, 1)
        return actions

    @staticmethod
    def _update(agent, batch):
        new_rng, rng = jax.random.split(agent.rng)

        def loss_fn(grad_params):
            return agent.total_loss(batch, grad_params, rng=rng)

        # Non-finite gradient entries are set to zero.
        grads, info = jax.grad(loss_fn, has_aux=True)(agent.network.params)
        leaves = jax.tree_util.tree_leaves(grads)
        info['grad/norm'] = jnp.linalg.norm(
            jnp.stack([jnp.linalg.norm(jnp.reshape(x, -1)) for x in leaves]), ord=1)
        all_finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in leaves]))
        info['grad/nonfinite_skipped'] = 1.0 - all_finite.astype(jnp.float32)
        grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g, 0.0), grads)
        new_network = agent.network.apply_gradients(grads=grads)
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


def get_config():
    config = _qam_get_config()
    config['agent_name'] = 'sfedit_qam'
    del config['clip_adj']
    config['kappa'] = 0.02
    config['exec_endpoint'] = True
    config['td_endpoint'] = True
    return config
