"""Registry mapping `agent_name` to the agent classes."""
from agents.bam import BAMAgent
from agents.dsrl import DSRLAgent
from agents.expo import EXPOAgent
from agents.fql import FQLAgent
from agents.ifql import IFQLAgent
from agents.iqam import IQAMAgent
from agents.qam import QAMAgent
from agents.qam_edit import QAMEditAgent
from agents.qsm import QSMAgent
from agents.rlpd import RLPDAgent
from agents.sfedit import SFEditAgent
from agents.sfedit_qam import SFEditQAMAgent
from agents.trqam import TRQAMAgent

agents = dict(
    sfedit=SFEditAgent,
    sfedit_qam=SFEditQAMAgent,
    iqam=IQAMAgent,
    qam=QAMAgent,
    qam_edit=QAMEditAgent,
    trqam=TRQAMAgent,
    expo=EXPOAgent,
    fql=FQLAgent,
    rlpd=RLPDAgent,
    dsrl=DSRLAgent,
    ifql=IFQLAgent,
    bam=BAMAgent,
    qsm=QSMAgent,
)
