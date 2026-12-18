"""Forward sampling and backward adjoint recursions shared by the adjoint-matching agents.

The actor is a memoryless flow sampler. `sample_forward` draws a trajectory x_0 .. x_K with the
noise schedule of adjoint matching (the last step is deterministic). A terminal adjoint
lambda_K = -grad of the tilting potential is then propagated backwards through the learned base
drift:

  * `backward_adjoint_qam`  : lambda_i = lambda_{i+1} + h * J_i^T lambda_{i+1}, the conventional
                              recursion of QAM, with the -x/t damping inside the Jacobian.
  * `backward_adjoint_iqam` : the same recursion in the integrating-factor variable
                              g_i = lambda_i / t_i, in which the damping is absorbed exactly
                              and only the drift Jacobian remains; lambda_i = t_i * g_i is returned.

Both return the per-step adjoints in forward order (index i = 0 .. K-1).
"""
import jax
import jax.numpy as jnp


def sample_forward(agent, obs, rng, flow_steps):
    action_dim = agent.config['action_dim'] * (
        agent.config['horizon_length'] if agent.config['action_chunking'] else 1)
    x = jax.random.normal(rng, shape=obs.shape[:-1] + (action_dim,))
    actor_slow = agent.network.select(
        'target_actor_slow' if agent.config['target_actor'] else 'actor_slow')

    h = 1 / flow_steps
    xs, ts = [x], []
    for i, key in zip(range(flow_steps), jax.random.split(rng, flow_steps)):
        t = i / flow_steps * jnp.ones_like(x[..., 0:1])
        sigma = jnp.sqrt(2 * (1 - t + h) / (t + h))
        noise = jax.random.normal(key, x.shape)
        if i != flow_steps - 1:
            if agent.config['residual']:
                v = agent.network.select('actor_fast')(obs, x, t) + actor_slow(obs, x, t)
            else:
                v = agent.network.select('actor_fast')(obs, x, t)
            x = x + h * (2 * v - x / (t + h)) + jnp.sqrt(h) * sigma * noise
        else:
            x = x + h * actor_slow(obs, x, t)
        xs.append(x)
        ts.append(t)
    return xs, ts, actor_slow


def backward_adjoint_qam(obs, xs, lam, flow_steps, actor_slow):
    h = 1.0 / flow_steps
    adjs = []
    for i in reversed(range(flow_steps)):
        t = (i / flow_steps) * jnp.ones_like(xs[0][..., 0:1])

        def fn(xi):
            return 2 * actor_slow(obs, xi, t + h) - xi / (t + h)

        lam = lam + h * jax.vjp(fn, xs[i])[1](lam)[0]
        adjs.append(lam)
    return list(reversed(adjs))


def backward_adjoint_iqam(obs, xs, lam, flow_steps, actor_slow):
    h = 1.0 / flow_steps
    g = lam
    adjs = []
    for i in reversed(range(flow_steps)):
        t = (i / flow_steps) * jnp.ones_like(xs[0][..., 0:1])

        def f_drift(xi):
            return 2 * actor_slow(obs, xi, t + h)

        g = g + h * jax.vjp(f_drift, xs[i])[1](g)[0]
        adjs.append((i / flow_steps) * g)
    return list(reversed(adjs))
