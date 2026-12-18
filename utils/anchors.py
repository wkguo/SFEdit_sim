"""Anchor checkpoints: the offline-pretrained parameters that every online run starts from.

An anchor is a safetensors file that holds only `network/params` of an offline QAM run (critic,
target critic, and the flow fields), one file per (domain, task). Optimizer state, step counter
and rng are not stored, because warm-starting never reads them.

Tensor names are '/'-joined flax parameter paths; the first component is the module name
(`modules_critic`, `modules_actor_slow`, ...). Header metadata holds string fields such as
`domain`, `task`, `source_step` and `measured_success`.
"""
import hashlib
import json
import os
import struct

import numpy as np

FORMAT = 'sfedit_anchor_v1'


def anchor_path(root, domain, task):
    return os.path.join(root, 'anchors', domain, f'task{task}.safetensors')


def flatten(tree, prefix=''):
    out = {}
    for k, v in tree.items():
        k = str(k)
        if '/' in k:
            raise ValueError(f"parameter name contains '/': {prefix + k!r}")
        if hasattr(v, 'items'):
            out.update(flatten(v, f'{prefix}{k}/'))
        else:
            out[f'{prefix}{k}'] = np.ascontiguousarray(np.asarray(v))
    return out


def unflatten(flat):
    root = {}
    for path, a in flat.items():
        *parents, leaf = path.split('/')
        node = root
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = a
    return root


def load_anchor(path):
    """Returns (nested dict of numpy parameter arrays, metadata dict)."""
    from safetensors import safe_open
    flat = {}
    with safe_open(path, framework='np') as f:
        meta = dict(f.metadata() or {})
        for k in f.keys():
            flat[k] = f.get_tensor(k)
    if meta.get('format') != FORMAT:
        raise ValueError(f'{path}: format={meta.get("format")!r}, expected {FORMAT!r}')
    return unflatten(flat), meta


def save_anchor(params, path, meta=None):
    """Writes `params` (nested dict of arrays) as an anchor and verifies the round trip bit for bit.
    The output is a deterministic function of the inputs."""
    from safetensors.numpy import save_file
    flat = flatten(params)
    md = {'format': FORMAT, 'modules': ','.join(sorted({k.split('/')[0] for k in flat})),
          'n_leaves': str(len(flat))}
    md.update({str(k): str(v) for k, v in (meta or {}).items()})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    save_file(flat, tmp, metadata=dict(sorted(md.items())))
    _sort_header_metadata(tmp)
    back, _ = load_anchor(tmp)
    back = flatten(back)
    if set(back) != set(flat) or any(
            back[k].dtype != flat[k].dtype or back[k].shape != flat[k].shape
            or back[k].tobytes() != flat[k].tobytes() for k in flat):
        os.remove(tmp)
        raise RuntimeError('anchor round trip is not bit-identical; output removed')
    os.replace(tmp, path)
    os.chmod(path, 0o644)


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def _sort_header_metadata(path):
    # safetensors serializes `__metadata__` from a hash map, so its key order differs between runs;
    # sorting it in place makes identical inputs produce byte-identical files.
    with open(path, 'r+b') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(n))
        if header.get('__metadata__'):
            header['__metadata__'] = dict(sorted(header['__metadata__'].items()))
        new = json.dumps(header, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
        if len(new) > n:
            raise RuntimeError('rewritten header is longer than the original')
        f.seek(8)
        f.write(new + b' ' * (n - len(new)))
