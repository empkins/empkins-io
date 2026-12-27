from empkins_io.sensors.mis.mis import MisRecording
from empkins_io.utils._deprecation import _renamed_attribute_getter

__all__ = ["MisRecording"]

__getattr__ = _renamed_attribute_getter(__name__, {"MisDataset": "MisRecording"})
