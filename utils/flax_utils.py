"""Flax helpers: module dictionary, train state, checkpointing and warm-starting."""
import functools
import glob
import os
import pickle
from typing import Any, Dict, Mapping, Sequence

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

from utils.anchors import load_anchor

nonpytree_field = functools.partial(flax.struct.field, pytree_node=False)


class ModuleDict(nn.Module):
    modules: Dict[str, nn.Module]

    @nn.compact
    def __call__(self, *args, name=None, **kwargs):
        if name is None:
            if kwargs.keys() != self.modules.keys():
                raise ValueError(
                    f'When `name` is not specified, kwargs must contain the arguments for each module. '
                    f'Got kwargs keys {kwargs.keys()} but module keys {self.modules.keys()}'
                )
            out = {}
            for key, value in kwargs.items():
                if isinstance(value, Mapping):
                    out[key] = self.modules[key](**value)
                elif isinstance(value, Sequence):
                    out[key] = self.modules[key](*value)
                else:
                    out[key] = self.modules[key](value)
            return out

        return self.modules[name](*args, **kwargs)


class TrainState(flax.struct.PyTreeNode):
    step: int
    apply_fn: Any = nonpytree_field()
    model_def: Any = nonpytree_field()
    params: Any
    tx: Any = nonpytree_field()
    opt_state: Any

    @classmethod
    def create(cls, model_def, params, tx=None, **kwargs):
        if tx is not None:
            opt_state = tx.init(params)
        else:
            opt_state = None

        return cls(
            step=1,
            apply_fn=model_def.apply,
            model_def=model_def,
            params=params,
            tx=tx,
            opt_state=opt_state,
            **kwargs,
        )

    def __call__(self, *args, params=None, method=None, **kwargs):
        if params is None:
            params = self.params
        variables = {'params': params}
        if method is not None:
            method_name = getattr(self.model_def, method)
        else:
            method_name = None

        return self.apply_fn(variables, *args, method=method_name, **kwargs)

    def select(self, name):
        return functools.partial(self, name=name)

    def apply_gradients(self, grads, **kwargs):
        updates, new_opt_state = self.tx.update(grads, self.opt_state, self.params)
        new_params = optax.apply_updates(self.params, updates)

        return self.replace(
            step=self.step + 1,
            params=new_params,
            opt_state=new_opt_state,
            **kwargs,
        )

    def apply_loss_fn(self, loss_fn):
        grads, info = jax.grad(loss_fn, has_aux=True)(self.params)

        grad_max = jax.tree_util.tree_map(jnp.max, grads)
        grad_min = jax.tree_util.tree_map(jnp.min, grads)
        grad_norm = jax.tree_util.tree_map(jnp.linalg.norm, grads)

        grad_max_flat = jnp.concatenate([jnp.reshape(x, -1) for x in jax.tree_util.tree_leaves(grad_max)], axis=0)
        grad_min_flat = jnp.concatenate([jnp.reshape(x, -1) for x in jax.tree_util.tree_leaves(grad_min)], axis=0)
        grad_norm_flat = jnp.concatenate([jnp.reshape(x, -1) for x in jax.tree_util.tree_leaves(grad_norm)], axis=0)

        final_grad_max = jnp.max(grad_max_flat)
        final_grad_min = jnp.min(grad_min_flat)
        final_grad_norm = jnp.linalg.norm(grad_norm_flat, ord=1)

        info.update(
            {
                'grad/max': final_grad_max,
                'grad/min': final_grad_min,
                'grad/norm': final_grad_norm,
            }
        )

        return self.apply_gradients(grads=grads), info


def save_agent(agent, save_dir, epoch):
    save_dict = dict(
        agent=flax.serialization.to_state_dict(agent),
    )
    save_path = os.path.join(save_dir, f'params_{epoch}.pkl')
    with open(save_path, 'wb') as f:
        pickle.dump(save_dict, f)

    print(f'Saved to {save_path}')
    return save_path


def _fill_missing_keys(target, state):
    if not isinstance(target, dict) or not isinstance(state, dict):
        return state
    filled = dict(state)
    for k, v in target.items():
        if k not in filled:
            filled[k] = v
        else:
            filled[k] = _fill_missing_keys(v, filled[k])
    return filled


def _fill_missing_agent_fields(agent, state):
    if not isinstance(state, dict):
        return state
    try:
        target = flax.serialization.to_state_dict(agent)
    except Exception:
        return state
    filled = _fill_missing_keys(target, state)
    added = [k for k in target if k not in state]
    if added:
        print(f'  (checkpoint predates {", ".join(added)}; restoring initial values)')
    return filled


def load_params(file_path):
    """Network parameters from an anchor (.safetensors) or from a `params_*.pkl` written by `save_agent`."""
    if file_path.endswith('.safetensors'):
        return jax.tree_util.tree_map(jnp.asarray, load_anchor(file_path)[0])
    with open(file_path, 'rb') as f:
        return pickle.load(f)['agent']['network']['params']


def warmstart_params_from(agent, file_path, exclude=(), rename=None):
    """Initialize `agent.network.params` from a checkpoint written by any agent.

    Only parameters are taken (optimizer state, step and rng are not). A module is loaded when it
    exists on both sides and every leaf shape matches; otherwise it keeps its fresh initialization and
    is reported. `exclude` names modules to leave at initialization; `rename` maps a destination module
    to the source module it should be read from (for agents that name the same network differently).
    Returns (agent, report).
    """
    src = load_params(file_path)
    dst = agent.network.params

    def shapes(tree):
        return [x.shape for x in jax.tree_util.tree_leaves(tree)]

    def canon(name, keys):
        return name if name in keys else f'modules_{name}'

    exclude = {canon(k, dst) for k in (exclude or ())}
    rename = {canon(d, dst): canon(s, src) for d, s in (rename or {}).items()}
    bad_rename = [f'{d}<-{s}' for d, s in rename.items() if d not in dst or s not in src]
    if bad_rename:
        raise ValueError(f'warmstart_rename names a module that does not exist: '
                         f'{", ".join(bad_rename)}; agent has {sorted(dst)}, '
                         f'checkpoint has {sorted(src)}')

    loaded, skipped = [], []
    merged = dict(dst)
    for k in dst:
        sk = rename.get(k, k)
        tag = k if sk == k else f'{k} <- {sk}'
        if k in exclude:
            skipped.append(f'{k} (excluded by request)')
        elif sk not in src:
            skipped.append(f'{tag} (absent from checkpoint)')
        elif shapes(src[sk]) != shapes(dst[k]):
            skipped.append(f'{tag} (shape mismatch)')
        else:
            merged[k] = src[sk]
            loaded.append(tag)
    consumed = {rename.get(k, k) for k in dst}
    extra = [k for k in src if k not in consumed]

    agent = agent.replace(network=agent.network.replace(params=merged))
    report = dict(file=file_path, loaded=loaded, skipped=skipped, ignored_in_file=extra,
                  rename={k: v for k, v in rename.items()})
    print(f'Warm-started params from {file_path}')
    print(f'  loaded   : {", ".join(loaded) if loaded else "(nothing)"}')
    if skipped:
        print(f'  KEPT INIT: {", ".join(skipped)}')
    if extra:
        print(f'  ignored  : {", ".join(extra)} (in file, no such module here)')
    if not loaded:
        raise ValueError(f'warmstart loaded no module from {file_path}')
    return agent, report



def restore_agent(agent, restore_path, restore_epoch):
    candidates = glob.glob(restore_path)

    assert len(candidates) == 1, f'Found {len(candidates)} candidates: {candidates}'

    restore_path = candidates[0] + f'/params_{restore_epoch}.pkl'

    with open(restore_path, 'rb') as f:
        load_dict = pickle.load(f)

    agent = flax.serialization.from_state_dict(
        agent, _fill_missing_agent_fields(agent, load_dict['agent'])
    )

    print(f'Restored from {restore_path}')

    return agent
