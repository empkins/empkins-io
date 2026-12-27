from empkins_io.sensors.emrad.convert_file_type import EmradFileConverter
from empkins_io.sensors.emrad.emrad import EmradRecording
from empkins_io.utils._deprecation import _renamed_attribute_getter

__all__ = ["EmradRecording", "EmradFileConverter"]

__getattr__ = _renamed_attribute_getter(__name__, {"EmradDataset": "EmradRecording"})
