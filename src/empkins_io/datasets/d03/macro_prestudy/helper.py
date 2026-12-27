import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from empkins_io.datasets.d03._utils.dataset_utils import get_uncleaned_openpose_data
from empkins_io.sensors.motion_capture.perception_neuron import PerceptionNeuronRecording
from empkins_io.utils._types import path_t
from empkins_io.utils.exceptions import TimelogNotFoundError


def build_data_path(base_path: path_t, subject_id: str, condition: str) -> Path:
    base_path = Path(base_path)
    path = base_path.joinpath(f"{subject_id}/{condition}")
    assert path.exists()
    return path


def load_mocap_data(base_path: path_t, subject_id: str, condition: str) -> pd.DataFrame:
    data_path = build_data_path(base_path.joinpath("data_per_subject"), subject_id=subject_id, condition=condition)

    mocap_path = data_path.joinpath("mocap/filtered")
    mocap_data = PerceptionNeuronRecording.from_folder(mocap_path)
    return mocap_data.data_as_df(index="time")


def load_speaker_diarization(base_path: path_t, subject_id: str, condition: str):
    data_path = build_data_path(base_path.joinpath("data_per_subject"), subject_id=subject_id, condition=condition)
    data_path = data_path.joinpath("video", "processed", f"{subject_id}_{condition}_speaker_diarization.csv")
    data = pd.read_csv(data_path, index_col="segment_id")
    return data


def get_times_for_mocap(
    base_path: path_t, sampling_rate: float, subject_id: str, condition: str, phase: str | None = "total"
) -> Sequence[float]:
    data_path = build_data_path(base_path.joinpath("data_per_subject"), subject_id=subject_id, condition=condition)
    time_file = data_path.joinpath(f"{subject_id}_times_{condition}.json")
    time_json = json.load(time_file.open(encoding="utf-8"))
    clap_mocap_frame = time_json["mocap"]["clap_frame"]
    clap_video_sec = time_json["video"]["clap_sec"]
    times_video = list(time_json["video"][phase].values())
    # subtract clap time to get relative start/end time
    times_relative = [vid_time - clap_video_sec for vid_time in times_video]
    # convert mocap clap time to seconds and add to start/end times
    times_mocap = [clap_mocap_frame / sampling_rate + time_rel for time_rel in times_relative]
    return times_mocap


def get_times_for_video(base_path: path_t, subject_id: str, condition: str, phase: str | None = "total") -> list:
    data_path = build_data_path(base_path.joinpath("data_per_subject"), subject_id=subject_id, condition=condition)
    time_file = data_path.joinpath(f"{subject_id}_times_{condition}.json")
    try:
        time_json = json.load(time_file.open(encoding="utf-8"))
    except FileNotFoundError as e:
        raise TimelogNotFoundError(f"Video timelogs not found for {subject_id} {condition}!") from e
    times_video = list(time_json["video"][phase].values())
    return times_video


def get_video_path(base_path: path_t, subject_id: str, condition: str):
    data_path = build_data_path(base_path.joinpath("data_per_subject"), subject_id=subject_id, condition=condition)
    data_path = data_path.joinpath("video", "raw", f"{subject_id}_{condition}.mp4")
    assert data_path.exists()
    return data_path


def get_audio_path(base_path: path_t, subject_id: str, condition: str):
    data_path = build_data_path(base_path.joinpath("data_per_subject"), subject_id=subject_id, condition=condition)
    data_path = data_path.joinpath("video", "raw", f"{subject_id}_{condition}.wav")
    assert data_path.exists()
    return data_path


def clean_diarization(diarization) -> pd.DataFrame:
    dia = diarization.iloc[np.where(diarization["speaker"] == "SPEAKER_PANEL_INV")[0]]
    dia = dia.reset_index(drop=True)
    return dia


def identify_test_subject(diarization) -> str:
    panel_inv = "SPEAKER_PANEL_INV"
    diarization = diarization[diarization.speaker != panel_inv].reset_index(drop=True)
    diarization = diarization.set_index("speaker")
    data = diarization[["length"]].groupby("speaker").sum()
    return data["length"].idxmax()


def fix_stop_time(diarization) -> float:
    test_subject = identify_test_subject(diarization)
    last_element = diarization[diarization.speaker == test_subject].tail(1)
    return float(last_element["stop"].iloc[0])


def get_uncleaned_openpose_prestudy_data(base_path: path_t, subject_id: str, condition: str) -> pd.DataFrame:
    data_path = build_data_path(base_path.joinpath("data_per_subject"), subject_id, condition)
    file_path = data_path.joinpath("video/processed/openpose_output.csv")
    return get_uncleaned_openpose_data(file_path)
