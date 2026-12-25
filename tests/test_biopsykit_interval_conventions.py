"""Guard the BioPsyKit interval convention that empkins-io relies on (BioPsyKit 0.15: exclusive ends)."""

import neurokit2 as nk
import pandas as pd
from biopsykit.signals.ecg.segmentation import HeartbeatSegmentationNeurokit


def test_variable_length_heartbeats_have_exclusive_ends():
    # `MicroBaseDataset.heartbeats` uses `HeartbeatSegmentationNeurokit(variable_length=True)`.
    fs = 500
    ecg = pd.DataFrame({"ecg": nk.ecg_simulate(duration=20, sampling_rate=fs, heart_rate=70, random_state=1)})
    algo = HeartbeatSegmentationNeurokit(variable_length=True)
    algo.extract(ecg=ecg, sampling_rate_hz=fs)
    heartbeats = algo.heartbeat_list_

    # exclusive ends: each heartbeat ends where the next one starts, no `end + 1` compensation is needed
    assert (heartbeats["end_sample"].iloc[:-1].to_numpy() == heartbeats["start_sample"].iloc[1:].to_numpy()).all()
    assert heartbeats["end_sample"].max() <= len(ecg)
