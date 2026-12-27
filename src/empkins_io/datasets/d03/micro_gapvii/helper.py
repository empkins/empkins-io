import ast
import warnings
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from biopsykit.io import load_atimelogger_file
from biopsykit.io.biopac import BiopacDataset
from biopsykit.io.nilspod import _handle_counter_inconsistencies_session
from empkins_io.datasets.d03.micro_gapvii._custom_synced_session import (
    CustomSyncedSession,
)
from empkins_io.sensors.emrad import EmradRecording
from empkins_io.utils._types import path_t
from empkins_io.utils.exceptions import (
    NilsPodDataLoadError,
    NilsPodDataNotFoundError,
    SamplingRateMismatchError,
)
from nilspodlib.exceptions import (
    InvalidInputFileError,
    SessionValidationError,
    SynchronisationError,
)
from pandas import DataFrame
from tpcp import Dataset


# pauses which are part of a coarse phase, mapped to this parent phase
_EXPECTED_NESTING = {"Pause_2": "Talk", "Pause_4": "Math"}


# expected order of all phases, used for phases with equal start times (parent phases precede their nested pause)
_PHASE_ORDER = [
    "Prep",
    "Pause_1",
    "Talk",
    "Talk_1",
    "Pause_2",
    "Talk_2",
    "Pause_3",
    "Math",
    "Math_1",
    "Pause_4",
    "Math_2",
    "Pause_5",
]


def _build_data_path(base_path: path_t, participant_id: str, condition: str) -> Path:
    data_path = base_path.joinpath(f"data_per_subject/{participant_id}/{condition}")
    assert data_path.exists()
    return data_path


def _build_timelog_path(base_path: path_t, participant_id: str, condition: str) -> Path:
    # does not require the folder to exist; loading a missing file raises a FileNotFoundError
    return base_path.joinpath(
        f"data_per_subject/{participant_id}/{condition}/timelog/processed/"
        f"{participant_id}_{condition}_processed_timelog.csv"
    )


def _load_biopac_data(
    base_path: path_t,
    participant_id: str,
    condition: str,
    start_time: Optional[pd.Timestamp] = None,
) -> Tuple[pd.DataFrame, int]:
    biopac_dir_path = _build_data_path(base_path, participant_id=participant_id, condition=condition).joinpath(
        "biopac/raw"
    )

    biopac_file_path = biopac_dir_path.joinpath(f"biopac_data_{participant_id}_{condition}.acq")

    dataset_biopac = BiopacDataset.from_acq_file(biopac_file_path)
    biopac_df = dataset_biopac.data_as_df(index="local_datetime", start_time=start_time)
    fs = dataset_biopac._sampling_rate

    # check if biopac sampling rate is the same for each channel
    sampling_rates = set(fs.values())
    if len(sampling_rates) > 1:
        raise SamplingRateMismatchError(
            f"Biopac sampling rates are not the same for every channel! Found sampling rates: {sampling_rates}"
        )

    fs = list(sampling_rates)[0]
    return biopac_df, fs


def _load_radar_data(base_path: path_t, participant_id: str, condition: str) -> tuple[DataFrame, float]:
    radar_dir_path = _build_data_path(base_path, participant_id=participant_id, condition=condition).joinpath(
        "emrad/raw"
    )
    radar_file_path = radar_dir_path.joinpath(f"emrad_data_{participant_id}_{condition}.h5")

    dataset_radar = EmradRecording.from_hd5_file(radar_file_path)
    radar_df = dataset_radar.data_as_df(index="local_datetime")
    # radar_df.index.name = "time"
    fs = dataset_radar.sampling_rate_hz
    return radar_df, fs


def _load_timelog(
    base_path: path_t,
    participant_id: str,
    condition: str,
    phase: str,
    phases_fine: bool = False,
) -> pd.DataFrame:
    timelog_file_path = _build_timelog_path(base_path, participant_id, condition)
    timelog = load_atimelogger_file(timelog_file_path, timezone="Europe/Berlin")

    # a timelog does not necessarily contain the phases of the other granularity
    other_phases = ["Talk", "Math"] if phases_fine else ["Talk_1", "Talk_2", "Math_1", "Math_2"]
    timelog = timelog.drop(columns=other_phases, level=0, errors="ignore")

    # check before selecting the phase, so that the warning also appears for a single phase
    _warn_overlapping_phases(timelog)
    if phase == "all":
        return timelog
    return timelog.iloc[:, timelog.columns.get_level_values(0) == phase]


def _warn_overlapping_phases(timelog: pd.DataFrame) -> None:
    """Warn if a phase ends after the start of the next phase (ordered by start time).

    A pause lying fully within its parent phase (see ``_EXPECTED_NESTING``) is expected and skipped, so that the parent
    phase is compared with the next phase which is not nested.
    """
    if timelog.columns.empty:
        # nothing to compare; the missing phases are reported when they are needed for cutting
        return
    times = pd.DataFrame(
        {key: pd.to_datetime(timelog.xs(key, axis=1, level="start_end").iloc[0], utc=True) for key in ["start", "end"]}
    )
    nested = [
        pause
        for pause, parent in _EXPECTED_NESTING.items()
        if {pause, parent} <= set(times.index)
        and times.loc[pause, "start"] >= times.loc[parent, "start"]
        and times.loc[pause, "end"] <= times.loc[parent, "end"]
    ]
    times = times.drop(index=nested).dropna(subset="start")
    # ties in the start time are resolved by the expected order (by name for unknown phases), not the file order
    order = sorted(times.index, key=lambda p: (_PHASE_ORDER.index(p) if p in _PHASE_ORDER else len(_PHASE_ORDER), p))
    times = times.loc[order].sort_values("start", kind="stable")
    overlaps = times["end"] > times["start"].shift(-1)
    messages = [
        f"'{phase}' ends after the start of '{next_phase}'"
        for phase, next_phase, overlap in zip(times.index, times.index[1:], overlaps)
        if overlap
    ]
    if messages:
        warnings.warn(f"Overlapping phases in timelog: {'; '.join(messages)}.", UserWarning, stacklevel=2)


def _time_convert_to_sec(time: str) -> float:
    if time == "nan":
        return np.nan

    m, s = map(int, time.split(":")[:2])
    return m * 60 + s


def _load_nilspod_session(base_path: path_t, participant_id: str, condition: str) -> Tuple[pd.DataFrame, float]:
    data_path = _build_data_path(base_path, participant_id=participant_id, condition=condition)
    data_path = data_path.joinpath("nilspod/raw")

    nilspod_files = sorted(data_path.glob("NilsPodX-*.bin"))

    if len(nilspod_files) == 0:
        raise NilsPodDataNotFoundError("No NilsPod files found in directory!")

    try:
        session = CustomSyncedSession.from_folder_path(data_path)

        # fix for "classical nilspod bug" where last sample counter is corrupted
        session = session.cut(stop=-20)
        session = session.align_to_syncregion()
    except (
        ZeroDivisionError,
        SynchronisationError,
        SessionValidationError,
        InvalidInputFileError,
        KeyError,
    ) as e:
        raise NilsPodDataLoadError("Cannot load NilsPod data!") from e

    _handle_counter_inconsistencies_session(session, handle_counter_inconsistency="ignore")

    # convert dataset to dataframe and localize timestamp
    df = session.data_as_df(index="local_datetime", concat_df=True)
    df.index.name = "time"
    fs = session.info.sampling_rate_hz[0]
    return df, fs


def load_labeling_borders(file_path: path_t) -> pd.DataFrame:
    data = pd.read_csv(file_path)
    data = data.assign(description=data["description"].apply(lambda s: ast.literal_eval(s)))

    data = data.set_index("timestamp").sort_index()
    return data


def compute_reference_heartbeats(heartbeats: pd.DataFrame) -> pd.DataFrame:
    heartbeats = heartbeats.droplevel("channel")["sample_relative"].unstack("label")
    heartbeats.columns = [f"{col}_sample" for col in heartbeats.columns]
    return heartbeats


def _fill_unlabeled_artefacts(
    points: pd.DataFrame,
    reference_data: pd.DataFrame,
    heartbeats: pd.DataFrame,  # noqa: ARG001
) -> pd.DataFrame:
    # get the indices of reference_icg that are not in b_points.index => they are artefacts but were not labeled
    heartbeat_ids = reference_data.index.get_level_values("heartbeat_id").unique()
    # insert "Artefact" label for artefacts that were not labeled to b_points,
    # set the sample to the middle of the heartbeat
    artefact_ids = list(heartbeat_ids.difference(points.droplevel("channel").index))
    for artefact_id in artefact_ids:
        start_abs, end_abs = reference_data.xs(artefact_id, level="heartbeat_id")["sample_absolute"]
        start_rel, end_rel = reference_data.xs(artefact_id, level="heartbeat_id")["sample_relative"]
        points.loc[(artefact_id, "Artefact"), :] = (
            int((start_abs + end_abs) / 2),
            int((start_rel + end_rel) / 2),
        )

    points = points.sort_index()
    return points


def compute_reference_pep(subset: Dataset) -> pd.DataFrame:
    heartbeats = subset.reference_heartbeats
    reference_icg = subset.reference_labels_icg
    reference_ecg = subset.reference_labels_ecg

    b_points = reference_icg.reindex(["ICG", "Artefact"], level="channel").droplevel("label")
    b_points = _fill_unlabeled_artefacts(b_points, reference_icg, heartbeats)
    b_point_artefacts = b_points.reindex(["Artefact"], level="channel").droplevel("channel")
    b_points = b_points.reindex(["ICG"], level="channel").droplevel("channel")

    q_peaks = reference_ecg.reindex(["ECG", "Artefact"], level="channel").droplevel("label")
    q_peaks = _fill_unlabeled_artefacts(q_peaks, reference_ecg, heartbeats)
    q_peak_artefacts = q_peaks.reindex(["Artefact"], level="channel").droplevel("channel")
    q_peaks = q_peaks.reindex(["ECG"], level="channel").droplevel("channel")

    pep_reference = heartbeats.copy()
    pep_reference.columns = [
        f"heartbeat_{col}" if col != "r_peak_sample" else "r_peak_sample" for col in heartbeats.columns
    ]

    pep_reference = pep_reference.assign(
        q_peak_sample=q_peaks["sample_relative"],
        b_point_sample=b_points["sample_relative"],
        nan_reason=pd.NA,
    )
    # fill nan_reason column with artefact information
    pep_reference.loc[b_point_artefacts.index, "nan_reason"] = "icg_artefact"
    pep_reference.loc[q_peak_artefacts.index, "nan_reason"] = "ecg_artefact"

    pep_reference = pep_reference.assign(pep_sample=pep_reference["b_point_sample"] - pep_reference["q_peak_sample"])
    pep_reference = pep_reference.assign(pep_ms=pep_reference["pep_sample"] / subset.sampling_rate_ecg * 1000)

    # reorder columns
    pep_reference = pep_reference[
        [
            "heartbeat_start_sample",
            "heartbeat_end_sample",
            "q_peak_sample",
            "b_point_sample",
            "pep_sample",
            "pep_ms",
            "nan_reason",
        ]
    ]

    return pep_reference.convert_dtypes(infer_objects=True)
