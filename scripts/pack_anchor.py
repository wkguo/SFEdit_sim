"""Converts a `params_*.pkl` written by `main.py` (offline training of QAM) into an anchor.

    python scripts/pack_anchor.py --src exp/.../params_1000000.pkl --out anchors/amg/task1.safetensors \
        --meta domain=amg task=1 source_step=1000000

Only the network parameters are kept; the round trip is verified bit for bit.
"""
import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.anchors import save_anchor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--meta', nargs='*', default=[], help='key=value pairs stored in the file header')
args = ap.parse_args()

with open(args.src, 'rb') as f:
    params = pickle.load(f)['agent']['network']['params']
save_anchor(params, args.out, dict(kv.split('=', 1) for kv in args.meta))
print(f'wrote {args.out}')
