from empkins_io.sensors.motion_capture.perception_neuron._perception_neuron import PerceptionNeuronRecording
from empkins_io.utils._deprecation import _renamed_attribute_getter

__all__ = ["PerceptionNeuronRecording"]

__getattr__ = _renamed_attribute_getter(__name__, {"PerceptionNeuronDataset": "PerceptionNeuronRecording"})
