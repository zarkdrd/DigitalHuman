# fei_manager.py

from core.fay_core import FeiFei

_feifei_instance = None

def init_feifei(booter=None):
    global _feifei_instance
    if _feifei_instance is None:
        _feifei_instance = FeiFei(booter=booter)
    return _feifei_instance

def get_feifei_instance():
    global _feifei_instance
    return _feifei_instance
