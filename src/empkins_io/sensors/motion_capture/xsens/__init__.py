from empkins_io.sensors.motion_capture.xsens._xsens import XSensRecording
from empkins_io.utils._deprecation import _renamed_attribute_getter

__all__ = ["XSensRecording"]

__getattr__ = _renamed_attribute_getter(__name__, {"XSensDataset": "XSensRecording"})
