"""iQAM: QAM with the integrating-factor discretization of the backward adjoint recursion.

Identical to QAM except for `_backward`: the damping term of the adjoint dynamics is absorbed
exactly by an integrating factor, so the discrete recursion only carries the drift Jacobian
(see `agents/adjoint.py`). The critic tilt and the executed actions are unchanged.
"""
from agents.adjoint import backward_adjoint_iqam
from agents.qam import QAMAgent, get_config as _qam_get_config


class IQAMAgent(QAMAgent):
    def _backward(self, obs, xs, lam, flow_steps, actor_slow):
        return backward_adjoint_iqam(obs, xs, lam, flow_steps, actor_slow)


def get_config():
    config = _qam_get_config()
    config['agent_name'] = 'iqam'
    return config
