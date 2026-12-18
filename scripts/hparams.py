"""Per-domain protocol and per-method hyperparameters of the OGBench experiments.

Everything that is the same for all domains is a default in `agents/*.py` or a constant in
`launch.py`; this table holds only what differs between domains.
"""

SEEDS = (10001, 20002, 30003, 40004, 50005)
TASKS = (1, 2, 3, 4, 5)

# env: OGBench environment prefix; gamma / horizon / rho: discount, action-chunk length and critic
# pessimism; kappa: proximal scale of the SFEdit agents; sparse: sparse reward; large: 100M-transition dataset.
DOMAINS = {
    'amg':            dict(env='antmaze-giant-navigate',       gamma=0.995, horizon=1, rho=0.5, kappa=0.2,  sparse=False, large=False),
    'aml':            dict(env='antmaze-large-navigate',       gamma=0.995, horizon=1, rho=0.5, kappa=0.02, sparse=False, large=False),
    'hmm':            dict(env='humanoidmaze-medium-navigate', gamma=0.995, horizon=1, rho=0.0, kappa=0.02, sparse=False, large=False),
    'hml':            dict(env='humanoidmaze-large-navigate',  gamma=0.999, horizon=1, rho=0.0, kappa=0.02, sparse=False, large=False),
    'cube-double':    dict(env='cube-double-play',             gamma=0.99,  horizon=5, rho=0.5, kappa=0.02, sparse=False, large=False),
    'cube-triple':    dict(env='cube-triple-play',             gamma=0.995, horizon=5, rho=0.5, kappa=0.02, sparse=False, large=False),
    'cube-quadruple': dict(env='cube-quadruple-play',          gamma=0.99,  horizon=5, rho=0.5, kappa=0.02, sparse=False, large=True),
    'puzzle-3x3':     dict(env='puzzle-3x3-play',              gamma=0.99,  horizon=5, rho=0.5, kappa=0.02, sparse=True,  large=False),
    'puzzle-4x4':     dict(env='puzzle-4x4-play',              gamma=0.99,  horizon=5, rho=0.5, kappa=0.02, sparse=False, large=True),
    'scene':          dict(env='scene-play',                   gamma=0.99,  horizon=5, rho=0.5, kappa=0.02, sparse=True,  large=False),
}

# Published per-domain settings of FQL, DSRL and EXPO (QAM `reproduce.py`); QSM's M_q scales the critic
# action gradient that its score regresses onto.
PER_DOMAIN = {
    'fql':  ('alpha',       dict(amg=3.0, aml=3.0, hmm=30.0, hml=30.0, **{'cube-double': 300.0, 'cube-triple': 30.0, 'cube-quadruple': 100.0, 'puzzle-3x3': 300.0, 'puzzle-4x4': 1.0, 'scene': 300.0})),
    'dsrl': ('noise_scale', dict(amg=1.2, aml=0.8, hmm=0.6, hml=0.8, **{'cube-double': 1.0, 'cube-triple': 1.4, 'cube-quadruple': 1.4, 'puzzle-3x3': 1.0, 'puzzle-4x4': 1.0, 'scene': 0.4})),
    'expo': ('edit_scale',  dict(amg=0.3, aml=0.2, hmm=0.5, hml=0.1, **{'cube-double': 0.2, 'cube-triple': 0.3, 'cube-quadruple': 0.4, 'puzzle-3x3': 0.2, 'puzzle-4x4': 0.8, 'scene': 0.2})),
    'qsm':  ('M_q',         dict(amg=30.0, hmm=30.0, aml=3.0, hml=3.0, **{'cube-triple': 3.0, 'cube-double': 10.0, 'cube-quadruple': 10.0, 'puzzle-3x3': 10.0, 'puzzle-4x4': 10.0, 'scene': 10.0})),
}

# The behavior-cloned flow of these agents is read from the anchor's `actor_slow`.
RENAME = {
    'expo': 'actor_bc_flow:actor_slow',
    'fql':  'actor_bc_flow:actor_slow',
    'dsrl': 'actor_bc_flow:actor_slow,target_actor_bc_flow:target_actor_slow',
    'ifql': 'actor_flow:actor_slow',
}

METHODS = ('sfedit', 'sfedit_qam', 'qam_edit', 'iqam', 'qam', 'trqam', 'expo', 'fql', 'rlpd', 'dsrl', 'ifql', 'bam', 'qsm')
# QAM-E: edit scales of the QAM release (`experiments/reproduce.py`), with the shared inv_temp = 3.
# The release turns the edit off in cube-double and scene; QAM-E uses 0.1 there.
QAM_E_EDIT_SCALE = {
    'amg': 0.1, 'aml': 0.1, 'hmm': 0.1, 'hml': 0.1, 'cube-double': 0.1, 'cube-triple': 0.1,
    'cube-quadruple': 0.1, 'puzzle-3x3': 0.1, 'puzzle-4x4': 0.9, 'scene': 0.1,
}


def method_flags(method, domain):
    """`--agent.<key>` overrides and the warmstart rename for (method, domain)."""
    flags = {}
    if method in ('sfedit', 'sfedit_qam'):
        flags['kappa'] = DOMAINS[domain]['kappa']
    if method == 'qam_edit':
        flags['inv_temp'], flags['edit_scale'] = 3.0, QAM_E_EDIT_SCALE[domain]
    if method in PER_DOMAIN:
        key, table = PER_DOMAIN[method]
        flags[key] = table[domain]
    return flags, RENAME.get(method)
