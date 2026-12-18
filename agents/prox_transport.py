"""Proximal transport of actions along the critic.

T_kappa(a) = argmax_{a'} { beta * Qbar(s, a') - ||a' - a||^2 / (2 kappa) }

is computed by `prox_steps` projected proximal-ascent steps inside the action box, with step
size `prox_relaxation * kappa`. Qbar is the ensemble mean of the (target) critic. By the envelope
theorem, grad_a M_kappa[beta Qbar](a) = (T_kappa(a) - a) / kappa, which is what `prox_and_score`
returns as the score; for kappa <= kappa_eps the division-free limit T(a) = a,
score = beta * grad Qbar(a) is used instead.

The mixin supplies the executed action and the TD-target action of an agent; agents that
backpropagate through a flow sampler also use the score as the terminal seed of the adjoint recursion.

Critic-gradient error (`critic_grad_noise` = sigma > 0): every critic action-gradient of a solve or a
seed is replaced by grad + sigma * ||grad Qbar(a)|| * xi / sqrt(d), with xi ~ N(0, I) drawn once per
sample. sigma = 0 is the unperturbed computation.
"""
import jax
import jax.numpy as jnp


class ProxTransportMixin:
    def _qbar(self, obs, a):
        net = 'target_critic' if self.config['use_target_grad'] else 'critic'
        return self.network.select(net)(obs, jnp.clip(a, -1.0, 1.0)).mean(axis=0)

    def _grad_qbar(self, obs, a):
        return jax.grad(lambda z: self._qbar(obs, z).sum())(a)

    def _grad_noise(self, obs, a, rng):
        """(noise, grad Qbar(a)), or (None, None) when `critic_grad_noise` is 0."""
        sigma = self.config.get('critic_grad_noise', 0.0)
        if not sigma > 0:
            return None, None
        assert rng is not None, 'critic_grad_noise > 0 needs an rng'
        g0 = self._grad_qbar(obs, jnp.clip(a, -1.0, 1.0))
        xi = jax.random.normal(rng, a.shape, a.dtype)
        return sigma * jnp.linalg.norm(g0, axis=-1, keepdims=True) * xi / jnp.sqrt(a.shape[-1]), g0

    @staticmethod
    def _cosine(g, g_noisy):
        """Mean cosine between the true and the perturbed gradient."""
        return jnp.mean(jnp.sum(g * g_noisy, axis=-1)
                        / (jnp.linalg.norm(g, axis=-1) * jnp.linalg.norm(g_noisy, axis=-1) + 1e-12))

    def _prox_point(self, obs, a, noise=None):
        if self.config['kappa'] <= self.config['kappa_eps']:
            return a
        return self._prox_iterates(obs, a, noise)[1]

    def _prox_iterates(self, obs, a, noise=None):
        """Last two iterates (y_{M-1}, y_M) of the projected proximal ascent; y_M = T_kappa(a)."""
        kappa = self.config['kappa']
        beta = self.config['inv_temp']
        step = self.config['prox_relaxation'] * kappa

        def body(_, carry):
            _, y = carry
            gq = self._grad_qbar(obs, y)
            if noise is not None:
                gq = gq + noise
            g = beta * gq - (y - a) / kappa
            return y, jnp.clip(y + step * g, -1.0, 1.0)

        return jax.lax.fori_loop(0, self.config['prox_steps'], body, (a, a))

    def prox_and_score(self, obs, a, noise=None):
        if self.config['kappa'] <= self.config['kappa_eps']:
            g = self._grad_qbar(obs, a)
            if noise is not None:
                g = g + noise
            return a, self.config['inv_temp'] * g
        a = jnp.clip(a, -1.0, 1.0)
        prox = self._prox_point(obs, a, noise)
        return prox, (prox - a) / self.config['kappa']

    def prox_score_resid(self, obs, a, noise=None):
        """(T_kappa(a), score, ||y_M - y_{M-1}||); the last term is 0 for kappa <= kappa_eps."""
        if self.config['kappa'] <= self.config['kappa_eps']:
            prox, score = self.prox_and_score(obs, a, noise)
            return prox, score, jnp.zeros(a.shape[:-1], a.dtype)
        a = jnp.clip(a, -1.0, 1.0)
        prev, prox = self._prox_iterates(obs, a, noise)
        return prox, (prox - a) / self.config['kappa'], jnp.linalg.norm(prox - prev, axis=-1)

    def prox_transport(self, obs, a, noise=None):
        return self.prox_and_score(obs, a, noise)[0]


def transport_config_defaults():
    return dict(
        kappa=0.0,
        kappa_eps=1e-8,
        inv_temp=3.0,
        prox_relaxation=1.0,
        prox_steps=4,
        use_target_grad=True,
    )
