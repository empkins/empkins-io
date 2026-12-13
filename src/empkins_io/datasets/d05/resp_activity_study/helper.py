import warnings
from pathlib import Path
from typing import Callable, Sequence, Union

from empkins_io.utils._types import path_t

from biopsykit.io.psg import PSGDataset
from empkins_io.sensors.emrad import EmradDataset
from biopsykit.io.biopac import BiopacDataset

from empkins_io.sync import SyncedDataset, SyncedDatasetMSequence

import h5py
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

ACTIVITIES = [
    "empty_bed",
    "enter_bed",
    "leave_bed",
    "sit_up_propping",
    "sit_up_trapeze",
    "incremental_turning",
    "turn_right",
    "turn_left",
    "turn_back",
    "reach_for_cup",
    "talking",
    "others",
]

BREATHING_PATTERNS = [
    "normal",
    "fast",
    "slow",
    "chest",
    "belly",
    "shallow",
    "deep",
    "inhalation_apnea_50",
    "inhalation_apnea_100",
    "exhalation_apnea_50",
    "exhalation_apnea_100",
    "four_phase",
    "coughing",
    "cheyne_stokes"
]

# subjects for which BIOPAC and PSG were started long before the radar, so that their sync sequence lies outside
# the sync search region -> BIOPAC and PSG are cut to the start time of the EMRAD recording before synchronizing
CUT_TO_EMRAD_START = ["VP_01"]

# subjects without a usable BIOPAC recording -> only PSG and EMRAD are synchronized, the synced data contains no
# "biopac" columns
NO_BIOPAC = ["VP_44"]


def build_data_path(base_path: path_t, subject: str) -> path_t:

    return base_path.joinpath("data_per_subject", subject)

def build_intermediate_path(base_path: path_t) -> path_t:

    return base_path.joinpath("data_intermediate")


def get_sensor_file_path(base_path: path_t, subject: str, sensor: str, file_names: Sequence[str]) -> Path:
    """Path of a sensor file of one subject: the file in the ``cleaned`` folder if there is one, otherwise the file
    in the ``raw`` folder.

    Parameters
    ----------
    base_path : path
        Base path of the dataset.
    subject : str
        Subject id.
    sensor : str
        Sensor folder, e.g. "biopac", "emrad" or "psg".
    file_names : list of str
        Accepted file names (e.g. with different file extensions), checked in the given order, first in
        ``<sensor>/cleaned``, then in ``<sensor>/raw``.

    """
    sensor_path = build_data_path(base_path, subject).joinpath(sensor)
    for folder in ("cleaned", "raw"):
        for file_name in file_names:
            path = sensor_path.joinpath(folder, file_name)
            if path.exists():
                return path
    raise FileNotFoundError(
        f"No {sensor} file of subject '{subject}' found in {sensor_path.joinpath('cleaned')} or "
        f"{sensor_path.joinpath('raw')} (accepted file names: {list(file_names)})."
    )


def load_timelog(base_path: path_t, subject: str, data_type: str) -> pd.DataFrame:
    """Load the cleaned study log of one subject.

    The cleaned study log is split into ``<subject>_study_log_activity.csv`` and
    ``<subject>_study_log_breathing.csv``. Depending on ``data_type``, one of them is loaded ("activity" or
    "breathing"/"respiration") or both are combined ("all").

    """
    if data_type == "all":
        log_types = ["activity", "breathing"]
    elif data_type in ("respiration", "breathing"):
        log_types = ["breathing"]
    elif data_type == "activity":
        log_types = ["activity"]
    else:
        raise ValueError(
            f"data_type must be one of ['all', 'respiration', 'breathing', 'activity'], but got {data_type}"
        )

    timelog_path = build_data_path(base_path, subject).joinpath("timelog", "cleaned")
    data = pd.concat(
        [pd.read_csv(timelog_path.joinpath(f"{subject}_study_log_{log_type}.csv")) for log_type in log_types],
        ignore_index=True,
    )

    data["start_time"] = pd.to_datetime(
        data["start_time"], format="%Y-%m-%d %H-%M-%S:%f").dt.tz_localize("Europe/Berlin")
    data["end_time"] = pd.to_datetime(
        data["end_time"], format="%Y-%m-%d %H-%M-%S:%f").dt.tz_localize("Europe/Berlin")

    return data.sort_values(by="start_unix_ms").reset_index(drop=True)


def load_raw_emrad_data(base_path: path_t, subject: str, data_type: str, fs: float) -> pd.DataFrame:
    """Load the EMRAD data of one subject and data type (from ``emrad/cleaned`` if available, else ``emrad/raw``)."""
    data_path = get_sensor_file_path(base_path, subject, "emrad", [f"{subject}_emrad_data_{data_type}.h5"])

    emrad = EmradDataset.from_hd5_file(data_path, sampling_rate_hz=fs)
    emrad_data = emrad.data_as_df(index="local_datetime", add_sync_in=True)

    return emrad_data


def load_biopac_h5(
        path: path_t, channel_mapping: dict, tz: str = "Europe/Berlin", interpolate: bool = True
) -> BiopacDataset:
    """Load a BIOPAC recording stored as .h5 file (``biopac/cleaned``) as :class:`~biopsykit.io.biopac.BiopacDataset`.

    The file is created by the notebook ``Fix_Biopac_Segment_Gaps.ipynb`` for recordings that were stopped and
    restarted: the pauses between the segments of the .acq file are filled with NaN, so that the time axis is
    continuous. The file contains a group ``Biopac`` with one dataset per channel (attribute
    ``samples_per_second``) and the start time of the first segment (attribute ``start_time_utc``).
    Channels are mapped as in :meth:`~biopsykit.io.biopac.BiopacDataset.from_acq_file`.

    Parameters
    ----------
    path : path
        Path to the .h5 file.
    channel_mapping : dict
        Mapping of the channel names in the file to the channel names used in the dataset.
    tz : str, optional
        Timezone of the recording. Default: "Europe/Berlin"
    interpolate : bool, optional
        ``True`` to fill the NaN gaps: signal channels are interpolated linearly, sync channels (name contains
        "sync") are filled with the last valid value, so that no artificial sync edges are created.
        Default: ``True``

    """
    data_dict, sampling_rate_dict = {}, {}
    with h5py.File(path, "r") as hf:
        group = hf["Biopac"]
        start_time = pd.Timestamp(group.attrs["start_time_utc"])
        for name, dataset in group.items():
            fs = dataset.attrs["samples_per_second"]
            for key, ch_name in channel_mapping.items():
                if name.startswith(key):
                    channel_df = pd.DataFrame(
                        dataset[:], index=pd.Index(np.arange(dataset.shape[0]) / fs, name="t"), columns=[ch_name]
                    )
                    if ch_name in data_dict:
                        data_dict[ch_name] = pd.concat([data_dict[ch_name], channel_df], axis=1)
                    else:
                        data_dict[ch_name] = channel_df
                    sampling_rate_dict[ch_name] = fs
                    break

    if interpolate:
        for ch_name, channel_df in data_dict.items():
            if "sync" in ch_name:
                data_dict[ch_name] = channel_df.ffill()
            else:
                data_dict[ch_name] = channel_df.interpolate(method="linear", limit_area="inside")

    return BiopacDataset(data_dict, sampling_rate_dict, start_time=start_time, tz=tz)


def load_raw_biopac_data(
        base_path: path_t,
        subject: str,
        channel_mapping: dict,
        start_time: Union[pd.Timestamp, Callable[[], pd.Timestamp], None] = None,
) -> pd.DataFrame:
    """Load the BIOPAC data of one subject.

    The file in ``biopac/cleaned`` is loaded if available (.h5 file, see :func:`load_biopac_h5`, or .acq file),
    otherwise the .acq file in ``biopac/raw``.

    Parameters
    ----------
    base_path : path
        Base path of the dataset.
    subject : str
        Subject id.
    channel_mapping : dict
        Mapping of the channel names in the .acq file to the channel names used in the dataset.
    start_time : :class:`~pandas.Timestamp` or callable, optional
        Start time of the recording, used if the .acq file does not contain one. The start time of a recording
        is derived from the first event marker of the .acq file. For some recordings this marker does not carry
        a date, in which case the start time of the radar recording is used instead. A callable is only
        evaluated if the start time is actually needed, so that the radar data is not loaded unnecessarily.

    """
    data_path = get_sensor_file_path(
        base_path, subject, "biopac", [f"{subject}_biopac_data.h5", f"{subject}_biopac_data.acq"]
    )
    if data_path.suffix == ".h5":
        biopac = load_biopac_h5(data_path, channel_mapping=channel_mapping, tz="Europe/Berlin")
    else:
        biopac = BiopacDataset.from_acq_file(
            path=data_path,
            channel_mapping=channel_mapping,
            tz="Europe/Berlin"
        )

    # the start time is missing for some recordings, because the first event marker of the .acq file does not
    # carry a date. In that case, the start time of the radar recording is used instead.
    start_time_biopac = biopac.start_time_unix
    if start_time_biopac is None or pd.isna(start_time_biopac):
        if callable(start_time):
            start_time = start_time()
        if start_time is None:
            raise ValueError(
                f"The BIOPAC file of subject '{subject}' does not contain a start time. Please provide one via "
                f"the 'start_time' parameter, e.g., the start time of the radar recording."
            )
        biopac_data = biopac.data_as_df(index="local_datetime", start_time=start_time)
    else:
        biopac_data = biopac.data_as_df(index="local_datetime")

    # binarize sync channel
    biopac_data["sync"] = biopac_data["sync"].apply(lambda x: 1 if x > 2.5 else 0)

    return biopac_data


def load_raw_psg_data(base_path: path_t, subject: str, datastreams: list) -> pd.DataFrame:
    """Load the PSG data of one subject (from ``psg/cleaned`` if available, else ``psg/raw``)."""
    data_path = get_sensor_file_path(base_path, subject, "psg", [f"{subject}_psg_data.edf"])

    psg_sync = PSGDataset.from_edf_file(data_path, datastreams=datastreams)
    psg_data = psg_sync.data_as_df(index="local_datetime")
    psg_data = psg_data.rename(
        columns={
            "Flow": "flow",
            "RIP Abdom": "rip_abd",
            "EKG II": "ecg",
            "SpO2": "spo2",
            "Pulse": "pulse",
            "Pleth": "pleth",
            "AUX": "sync"
        }
    )

    # binarize sync signal
    psg_data["sync"] = psg_data["sync"].apply(lambda x: 1 if x > 500 else 0)

    return psg_data

def get_respiration_data_synced(
        base_path: path_t,
        subject: str,
        sync_sequence_length_s: float,
        fs: dict,
        biopac_channel_mapping: dict,
        psg_datastreams: list,
        perform_sync: bool = False,
) -> pd.DataFrame:
    data_path = build_intermediate_path(base_path)
    data_path = data_path.joinpath("breathing_data_synced", f"{subject}_breathing_data_synced.h5")

    if perform_sync or not data_path.exists():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df = sync_biopac_emrad_psg(base_path, subject, sync_sequence_length_s, fs, biopac_channel_mapping, psg_datastreams)
        df.to_hdf(data_path, key="data", mode="w")
    else:
        df = pd.read_hdf(data_path, key="data")

    return df

def sync_biopac_emrad_psg(
        base_path: path_t,
        subject: str,
        sync_sequence_length_s: float,
        fs: dict,
        biopac_channel_mapping: dict,
        psg_datastreams: list,
        cut_to_emrad_start: Union[bool, None] = None,
) -> pd.DataFrame:
    """Synchronize the BIOPAC, PSG and EMRAD breathing recordings of one subject.

    Parameters
    ----------
    cut_to_emrad_start : bool, optional
        ``True`` to cut the BIOPAC and PSG data to the start time of the EMRAD recording before synchronizing,
        so that their sync sequence lies within the sync search region. ``None`` (default) cuts only for the
        subjects listed in ``CUT_TO_EMRAD_START``.

    For subjects listed in ``NO_BIOPAC``, only PSG and EMRAD are synchronized and the returned data contains no
    "biopac" columns.

    """
    use_biopac = subject not in NO_BIOPAC

    emrad_data = load_raw_emrad_data(base_path, subject, "breathing", fs["emrad"])
    if use_biopac:
        # fall back to the start time of the radar recording if the BIOPAC file does not contain one
        biopac_data = load_raw_biopac_data(
            base_path, subject, biopac_channel_mapping, start_time=emrad_data.index[0]
        )
    psg_data = load_raw_psg_data(base_path, subject, psg_datastreams)

    if cut_to_emrad_start is None:
        cut_to_emrad_start = subject in CUT_TO_EMRAD_START
    if cut_to_emrad_start:
        if use_biopac:
            biopac_data = biopac_data.loc[emrad_data.index[0]:]
        psg_data = psg_data.loc[emrad_data.index[0]:]

    # resampling
    sync = SyncedDatasetMSequence()
    if use_biopac:
        sync.add_dataset("biopac", biopac_data, sampling_rate=fs["biopac"], sync_channel_name="sync")
    sync.add_dataset("psg", psg_data, sampling_rate=fs["psg"], sync_channel_name="sync")
    sync.add_dataset("rad1", emrad_data.rad1, sampling_rate=fs["emrad"], sync_channel_name="Sync_In")
    sync.add_dataset("rad2", emrad_data.rad2, sampling_rate=fs["emrad"], sync_channel_name="Sync_In")
    sync.add_dataset("rad3", emrad_data.rad3, sampling_rate=fs["emrad"], sync_channel_name="Sync_In")
    sync.add_dataset("rad4", emrad_data.rad4, sampling_rate=fs["emrad"], sync_channel_name="Sync_In")

    sync.resample_datasets(fs_out=fs["resampled"], method="dynamic", wave_frequency=29)

    # align start
    sync.align_and_cut_start_m_sequence(
        primary="rad1",
        cut_to_shortest=True,
        reset_time_axis=True,
        sync_params={"sync_region_samples": (0, int(sync_sequence_length_s * fs["resampled"]))}
    )

    # align end
    sync.align_and_cut_end_m_sequence(
        primary="rad1",
        cut_to_shortest=True,
        sync_params={"sync_region_samples": (int(-sync_sequence_length_s * fs["resampled"]), None)}
    )

    data = {"psg": sync.psg_synced_}
    if use_biopac:
        data["biopac"] = sync.biopac_synced_
    data |= {
        "rad1": sync.rad1_synced_,
        "rad2": sync.rad2_synced_,
        "rad3": sync.rad3_synced_,
        "rad4": sync.rad4_synced_,
    }

    df = pd.concat(data, axis=1, names=["type"])

    return df


def get_phase_names(timelog: pd.DataFrame) -> list:
    """Unique name of every row of the breathing timelog.

    "normal" is named by its position ("normal_back", "normal_right", "normal_left"), patterns that occur
    several times are numbered by their order in the timelog ("fast_1", "fast_2", "inhalation_apnea_50_1", ...),
    patterns that occur once keep their name ("slow", "four_phase", ...).
    """
    counts = timelog["pattern"].value_counts()
    occurrence = timelog.groupby("pattern").cumcount() + 1
    names = []
    for (_, row), n in zip(timelog.iterrows(), occurrence):
        if row["pattern"] == "normal" and isinstance(row["position"], str):
            names.append(f"normal_{row['position']}")
        elif counts[row["pattern"]] > 1:
            names.append(f"{row['pattern']}_{n}")
        else:
            names.append(row["pattern"])
    if len(set(names)) != len(names):
        raise ValueError(f"Phase names are not unique: {names}")
    return names


def get_respiration_data_cut(data: pd.DataFrame, timelog: pd.DataFrame) -> dict:
    """Cut the synchronized respiration data into the single breathing phases of the timelog.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        Synchronized respiration data with a datetime index (see :func:`get_respiration_data_synced`).
    timelog : :class:`~pandas.DataFrame`
        Breathing timelog with the columns "pattern", "position", "start_time" and "end_time"
        (see :func:`load_timelog`).

    Returns
    -------
    dict
        Data of every phase (start_time to end_time), keyed by the phase name (see :func:`get_phase_names`),
        in the order of the timelog.

    """
    data_phases = {}
    for name, (_, row) in zip(get_phase_names(timelog), timelog.iterrows()):
        if row["start_time"] < data.index[0] or row["end_time"] > data.index[-1]:
            warnings.warn(
                f"Phase '{name}' ({row['start_time']} - {row['end_time']}) is not completely covered by the "
                f"synchronized data ({data.index[0]} - {data.index[-1]})."
            )
        data_phases[name] = data.loc[row["start_time"]:row["end_time"]]
    return data_phases




