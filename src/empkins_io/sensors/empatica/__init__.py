from empkins_io.sensors.empatica.empatica import EmpaticaRecording
from empkins_io.utils._deprecation import _renamed_attribute_getter

__all__ = ["EmpaticaRecording"]

__getattr__ = _renamed_attribute_getter(__name__, {"EmpaticaDataset": "EmpaticaRecording"})
