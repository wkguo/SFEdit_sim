"""SFEdit: SFEdit(QAM) with the integrating-factor discretization of the backward adjoint recursion.

Same envelope target and proximal transport as `agents/sfedit_qam.py`; only the discretization
of the backward recursion differs (see `agents/adjoint.py`).
"""
from agents.adjoint import backward_adjoint_iqam
from agents.sfedit_qam import SFEditQAMAgent, get_config as _sfedit_qam_get_config


class SFEditAgent(SFEditQAMAgent):
    def _backward(self, obs, xs, lam, flow_steps, actor_slow):
        return backward_adjoint_iqam(obs, xs, lam, flow_steps, actor_slow)


def get_config():
    config = _sfedit_qam_get_config()
    config['agent_name'] = 'sfedit'
    return config
