from empkins_io.sensors.zebris._zebris import ZebrisRecording
from empkins_io.utils._deprecation import _renamed_attribute_getter

__all__ = ["ZebrisRecording"]

__getattr__ = _renamed_attribute_getter(__name__, {"ZebrisDataset": "ZebrisRecording"})
