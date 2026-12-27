from collections.abc import Sequence
from itertools import product
from typing import ClassVar
from pathlib import Path
import json

from tpcp import Dataset

import pandas as pd
from biopsykit.utils.file_handling import get_subject_dirs
from empkins_io.sensors.zebris._zebris import ZebrisRecording
from empkins_io.utils._participant import _rename_subject_to_participant
from empkins_io.utils._types import path_t
from empkins_io.datasets.d03.macro_ap01.helper import _get_times_for_mocap
from biopsykit.io import load_atimelogger_file
from empkins_io.sensors.motion_capture.motion_capture_formats import mvnx
from functools import cached_property, lru_cache
from empkins_io.datasets.d03.macro_ap03.helper import _load_mocap_data

# _cached_load_nilspod_data = lru_cache(maxsize=4)(_load_nilspod_session)
_cached_load_mocap_data = lru_cache(maxsize=4)(_load_mocap_data)

__all__ = ["MacroBaseDataset"]

from empkins_io.utils.exceptions import ZebrisDataNotFoundError, TimelogNotFoundError


class MacroBaseDataset(Dataset):
    base_path: path_t
    use_cache: bool

    use_phases: bool
    verbose: bool
    include_prep: bool

    _sample_times_saliva: tuple[int] = (-40, -1, 15, 25, 35, 45, 60, 75)
    _sample_times_bloodspot: tuple[int] = (-40, 60)

    SAMPLING_RATE_MOCAP = 60

    SAMPLING_RATE_ZEBRIS = 60

    CONDITIONS: ClassVar[Sequence[str]] = ["ftsst", "tsst"]

    PHASES: ClassVar[Sequence[str]] = ["prep", "talk", "math"]

    def __init__(
        self,
        base_path: path_t,
        groupby_cols: Sequence[str] | None = None,
        subset_index: Sequence[str] | None = None,
        *,
        use_phases: bool = False,
        include_prep: bool = False,
        exclude_complete_subjects_if_error: bool = True,
        exclude_irregular_mocap_data=True,
        exclude_without_mocap: bool = True,
        exclude_without_zebris: bool = True,
        exclude_skipped_numbers: bool = True,
        exclude_without_body_audio: bool = True,
        exclude_without_body_video: bool = True,
        exclude_discontinuous_body_video: bool = True,
        exclude_truncated_body_video: bool = True,
        exclude_shorter_phases_body_video: bool = True,
        exclude_dropped_out_participants: bool = True,
        use_cache: bool = True,
        verbose: bool = True,
    ):
        # ensure pathlib
        self.base_path = base_path
        self.use_phases = use_phases
        self.include_prep = include_prep
        self.exclude_complete_subjects_if_error = exclude_complete_subjects_if_error
        self.exclude_irregular_mocap_data = exclude_irregular_mocap_data
        self.exclude_without_mocap = exclude_without_mocap
        self.exclude_without_zebris = exclude_without_zebris
        self.exclude_skipped_numbers = exclude_skipped_numbers
        self.exclude_without_body_audio = exclude_without_body_audio
        self.exclude_without_body_video = exclude_without_body_video
        self.exclude_discontinuous_body_video = exclude_discontinuous_body_video
        self.exclude_truncated_body_video = exclude_truncated_body_video
        self.exclude_shorter_phases_body_video = exclude_shorter_phases_body_video
        self.exclude_dropped_out_participants = exclude_dropped_out_participants

        self.use_cache = use_cache
        self.verbose = verbose
        super().__init__(groupby_cols=groupby_cols, subset_index=subset_index)

    @property
    def data_to_exclude(self) -> Sequence[str | tuple[str, ...]]:
        """Derive exclusions from the current parameters, also after ``set_params`` or ``clone``.

        The index is cached in ``subset_index``; use ``set_params(subset_index=None)`` or a new instance to
        rebuild it.
        """
        return self._find_data_to_exclude(self.exclude_complete_subjects_if_error)

    def create_index(self):
        overview_dataset = pd.read_csv(self.base_path.joinpath("overview_dataset.csv"))

        subject_ids = overview_dataset["participant"].tolist()
        if self.use_phases:
            index_cols = ["participant", "condition", "phase"]
            phases = self.PHASES if self.include_prep else self.PHASES[1:]
            index = list(product(subject_ids, self.CONDITIONS, phases))
        else:
            index_cols = ["participant", "condition"]
            index = list(product(subject_ids, self.CONDITIONS))

        index = pd.DataFrame(index, columns=index_cols)
        index = index.set_index(index_cols)
        index = index.drop(index=self.data_to_exclude, errors="ignore").reset_index()

        return index

    """def create_index(self):
        subject_ids = [
            subject_dir.name
            for subject_dir in get_subject_dirs(self.base_path.joinpath("data_per_participant"), "VP_*")
        ]
        index_cols = ["participant", "condition", "phase"]
        phases = self.PHASES if self.include_prep else self.PHASES[1:]
        index = list(product(subject_ids, self.CONDITIONS, phases))

        index = pd.DataFrame(index, columns=index_cols)
        index = index.set_index(index_cols)
        index = index.drop(index=self.data_to_exclude).reset_index()

        return index"""

    def _find_data_to_exclude(self, exclude_complete_subjects_if_error: bool):
        data_to_exclude = []
        json_path = Path(__file__).parent / "_missing_data.json"
        if json_path.is_file():
            with open(json_path, "r") as f:
                missing_data = json.load(f)
        else:
            raise FileNotFoundError(f"No json with missing datasets at {json_path}.")

        if self.exclude_without_mocap:
            data_to_exclude += [tuple(x) for x in missing_data["subsets_without_mocap"]]
        if self.exclude_without_zebris:
            data_to_exclude += [tuple(x) for x in missing_data["subsets_without_zebris"]]
        if self.exclude_skipped_numbers:
            data_to_exclude += [tuple(x) for x in missing_data["subsets_skipped_numbers"]]
        if self.exclude_irregular_mocap_data:
            data_to_exclude += [tuple(x) for x in missing_data["subsets_irregular_mocap_data"]]
        if self.exclude_without_body_audio:
            data_to_exclude += [tuple(x) for x in missing_data["subsets_without_body_audio"]]
        if self.exclude_without_body_video:
            data_to_exclude += [tuple(x) for x in missing_data["subsets_without_body_video"]]
        if self.exclude_discontinuous_body_video:
            data_to_exclude += [tuple(x) for x in missing_data["subsets_multiple_discontinuous_body_videos"]]
        if self.exclude_truncated_body_video:
            data_to_exclude += [tuple(x) for x in missing_data["subsets_truncated_body_videos"]]
        if self.exclude_shorter_phases_body_video:
            data_to_exclude += [tuple(x) for x in missing_data["subsets_shorter_phases_body_video"]]
        if self.exclude_dropped_out_participants:
            data_to_exclude += [tuple(x) for x in missing_data["subsets_dropped_out"]]
        if exclude_complete_subjects_if_error:
            data_to_exclude = [x[0] for x in data_to_exclude]

        return data_to_exclude

    @property
    def participant(self) -> str:
        if not self.is_single("participant"):
            raise ValueError("Subject data can only be accessed for a single participant!")
        return self.index["participant"][0]

    @property
    def condition(self) -> str:
        if not self.is_single("condition"):
            raise ValueError("Condition data can only be accessed for a single condition!")
        return self.index["condition"][0]

    @property
    def phase(self) -> str:
        if not self.is_single("phase"):
            raise ValueError("Phase data can only be accessed for a single phase!")
        return self.index["phase"][0]

    @property
    def sampling_rate(self) -> float:
        """Sampling rate of the MoCap system."""
        return self.SAMPLING_RATE_MOCAP

    @property
    def sample_times_saliva(self) -> Sequence[int]:
        return self._sample_times_saliva

    @property
    def sample_times_bloodspot(self) -> Sequence[int]:
        return self._sample_times_bloodspot

    @property
    def participant_information(self) -> pd.DataFrame:
        overview = pd.read_csv(self.base_path.joinpath("overview_dataset.csv"))
        overview_participant = overview[overview["participant"].isin(self.index["participant"])]
        return overview_participant

    @property
    def gender(self) -> str:
        overview = self.participant_information
        gender = overview["gender"]
        gender = gender.replace({"m": "male", "w": "female"})
        return gender.tolist()

    @property
    def condition_order(self) -> pd.DataFrame:
        overview = self.participant_information
        data = overview.set_index("participant")[["condition_order"]]
        participant_ids = self.index["participant"].unique()
        return data.loc[participant_ids]
        """print(overview)
        #return overview["condition_order"].tolist()
        data = pd.DataFrame(overview["participant", "condition_order"])
        #data = pd.read_csv(self.base_path.joinpath("_extras/condition_order.csv"))
        data = data.set_index("participant")[["condition_order"]]
        subject_ids = self.index["participant"].unique()
        return data.loc[subject_ids]"""

    @property
    def language(self) -> str:
        overview = self.participant_information
        return overview["language"].tolist()

    @property
    def panel(self) -> str:
        overview = self.participant_information
        return overview["panel"].tolist()

    @property
    def date(self) -> pd.DataFrame:
        overview = self.participant_information
        return overview["date"].tolist()

    @property
    def time(self) -> pd.DataFrame:
        overview = self.participant_information
        return overview["time"].tolist()

    @property
    def timelog(self) -> pd.DataFrame:
        participant = self.participant
        condition = self.condition

        data_path = self.base_path.joinpath(f"macro2_data/timelogs/cleaned")
        file_path = data_path.joinpath(f"{participant.lower()}_{condition}_timelog.csv")
        if not file_path.exists():
            raise TimelogNotFoundError(f"No time log data was found for {condition} condition of {participant}!")
        timelog = pd.read_csv(file_path)

        timelog = load_atimelogger_file(file_path, timezone="Europe/Berlin")
        # timelog = load_atimelogger_file(file_path)
        # convert all column names of the multi-level column index to lower case
        timelog.columns = timelog.columns.set_levels([level.str.lower() for level in timelog.columns.levels])

        if self.use_phases:
            phase = self.index["phase"][0] if self.is_single(None) else list(self.index["phase"])
            timelog = timelog[phase]
        return timelog

    @cached_property
    def get_mocap_data(self) -> pd.DataFrame:
        if not self.is_single(["participant", "condition"]):
            raise ValueError("Data can only be accessed for a single recording of a single participant in the subset")

        participant = self.index["participant"][0]
        condition = self.index["condition"][0]
        data, start = self._get_mocap_data(participant, condition, verbose=self.verbose)
        t = data.index.tolist()[-1]
        if self.use_phases and self.is_single(None):
            timelog = self.timelog
            phase = self.index["phase"][0]
            timelog.columns = pd.MultiIndex.from_product([[phase], timelog.columns])
            times = _get_times_for_mocap(timelog, start, phase)
            times = times.loc[phase]

        else:
            times = _get_times_for_mocap(self.timelog, start, phase="total")
            times = times.loc["total"]

        if t < times["end"]:
            print("Mocap recording shorter than phase")
        data_total = data.loc[times["start"] : times["end"]]

        return data_total

    def _get_mocap_data(self, participant: str, condition: str, *, verbose: bool = True) -> pd.DataFrame:
        data_path = self.base_path.joinpath(f"macro2_data")
        if self.use_cache:
            return _cached_load_mocap_data(data_path, participant, condition, verbose=verbose)
        return _load_mocap_data(data_path, participant, condition, verbose=verbose)

    @property
    def zebris(self) -> pd.DataFrame | None:
        if not self.is_single(None):
            raise ValueError("Data can only be accessed for a single recording (participant, condition, phase).")
        p_id = self.group_label.participant
        condition = self.group_label.condition
        phase = self.group_label.phase

        folder_path = self.base_path.joinpath("macro2_data", "zebris", "processed", p_id, condition, phase)
        try:
            zebris_dataset = ZebrisRecording.from_folder(folder_path)
            return zebris_dataset.data_as_df()
        except FileNotFoundError as e:
            raise ZebrisDataNotFoundError(
                f"No Zebris data found for participant {p_id}, condition {condition}, phase {phase}."
            ) from e

    """def zebris(self) -> pd.DataFrame | None:
        if not self.is_single(None):
            raise ValueError("Data can only be accessed for a single recording (participant, condition, phase).")
        p_id = self.group_label.participant
        condition = self.group_label.condition
        phase = self.group_label.phase

        folder_path = self.base_path.joinpath("data_per_participant", p_id, condition, "zebris", "export", phase)
        try:
            # TODO: cut the data according to timelogs once they are available
            zebris_dataset = ZebrisRecording.from_folder(folder_path)
            return zebris_dataset.data_as_df()
        except FileNotFoundError as e:
            raise ZebrisDataNotFoundError(
                f"No Zebris data found for participant {p_id}, condition {condition}, phase {phase}."
            ) from e"""

    @property
    def zebris_cut(self):
        """Return the Zebris data cut to 300 seconds (center of the recording).

        Returns
        -------
            :class:`pd.DataFrame`
                The cut Zebris data with time index in seconds.
        """
        data = self.zebris
        duration = data.index[-1]
        max_duration = min([300, duration])
        slice_start = 0.5 * (duration - max_duration)
        slice_end = slice_start + max_duration
        data = data.loc[slice_start:slice_end].reset_index(drop=True)
        data.index /= self.SAMPLING_RATE_ZEBRIS
        return data

    @property
    def zebris_aggregated(self) -> pd.DataFrame | None:
        if not self.is_single(None):
            raise ValueError(
                "Zebris aggregated data can only be accessed for a single recording (participant, condition, phase)."
            )

        p_id = self.group_label.participant
        condition = self.group_label.condition
        phase = self.group_label.phase
        folder_path = self.base_path.joinpath("macro2_data", "zebris", "processed", p_id, condition, phase)
        try:
            zebris_dataset = ZebrisRecording.from_folder(folder_path)
            return zebris_dataset.aggregated_data
        except FileNotFoundError as e:
            raise ZebrisDataNotFoundError(
                f"No aggregated Zebris data found for participant {p_id}, condition {condition}, phase {phase}."
            ) from e

    """def zebris_aggregated(self) -> pd.DataFrame | None:
        if not self.is_single(None):
            raise ValueError(
                "Zebris aggregated data can only be accessed for a single recording (participant, condition, phase)."
            )

        p_id = self.group_label.participant
        condition = self.group_label.condition
        phase = self.group_label.phase
        folder_path = self.base_path.joinpath("data_per_participant", p_id, condition, "zebris", "export", phase)
        try:
            zebris_dataset = ZebrisRecording.from_folder(folder_path)
            return zebris_dataset.aggregated_data
        except FileNotFoundError as e:
            raise ZebrisDataNotFoundError(
                f"No aggregated Zebris data found for participant {p_id}, condition {condition}, phase {phase}."
            ) from e
"""

    @property
    def body_video_path(self) -> Path:
        if not self.is_single(["participant", "condition"]):
            raise ValueError(
                "Body video path can only be accessed for a single recording of a single participant in the subset."
            )

        path = self.base_path / "video" / "body" / "raw" / f"video_body_{self.participant}_{self.condition}.mp4"
        if not path.is_file():
            raise FileNotFoundError(
                f"No body video found for participant {self.participant} with condition {self.condition}."
            )

        return path

    @property
    def face_video_path(self) -> Path:
        raise NotImplementedError("Face video path property is not implemented yet.")

    @property
    def phase_timelog_body(self) -> pd.DataFrame:
        if not self.is_single(["participant", "condition"]):
            raise ValueError(
                "Phase timelog can only be accessed for a single recording of a single participant in the subset."
            )

        file_path = self.base_path / "timelogs" / "converted_body_labels_macro2.xlsx"
        if not file_path.is_file():
            raise TimelogNotFoundError(f"No phase timelog of the body videos exists at {file_path}.")

        timelog = pd.read_excel(
            file_path, dtype={"start_talk": str, "end_talk": str, "start_math": str, "end_math": str}
        )
        timelog = _rename_subject_to_participant(timelog)
        row = timelog[(timelog["participant"] == self.participant) & (timelog["condition"] == self.condition)]

        if self.use_phases:
            if not self.is_single(["participant", "condition", "phase"]):
                raise ValueError(
                    "Phase timelog can only be accessed for a single recording of a single participant regarding a specific phase in the subset."
                )

            phases = [self.phase]
        else:
            phases = ["talk", "math"]

        timestamps = {}
        for phase in phases:
            timestamps[(phase, "start")] = row[f"start_{phase}"].iloc[0]
            timestamps[(phase, "end")] = row[f"end_{phase}"].iloc[0]

        timelog_df = pd.DataFrame([timestamps])
        timelog_df.columns = pd.MultiIndex.from_tuples(timelog_df.columns, names=["phase", "start_end"])
        timelog_df.index = ["time"]

        return timelog_df

    @property
    def body_video_cut_times(self) -> tuple[str, str]:
        """Start and end time for cutting the body video to the phase(s) of this recording.

        The times are taken unchanged from :attr:`phase_timelog_body`, i.e. as strings in the format of the
        ``converted_body_labels_macro2.xlsx`` timelog (no conversion is applied).

        If ``use_phases`` is ``True``, these are the start and end of the selected phase (:attr:`phase`). Otherwise,
        the start of the "talk" phase and the end of the "math" phase are returned.

        Returns
        -------
        tuple of str
            ``(start, end)`` time of the cut, as read from the timelog. Empty timelog cells are returned as ``NaN``
            (float), unchanged from the timelog content.

        Raises
        ------
        ValueError
            If the subset does not contain a single recording of a single participant. If ``use_phases`` is ``True``
            and the subset contains more than one phase, the error is raised by :attr:`phase_timelog_body`.

        Examples
        --------
        Cutting the body video with openvida (not a dependency of empkins-io, install it separately):

        .. code-block:: python

            from openvida.data import VideoData
            from openvida.media import VideoClipCutter

            t_start, t_end = dataset.body_video_cut_times
            video = VideoData.from_file_path(dataset.body_video_path)
            clip = VideoClipCutter(start_time=t_start, end_time=t_end).transform(video).output_

        """
        if not self.is_single(["participant", "condition"]):
            raise ValueError("Body video cutting requires a single recording of a single participant in the subset.")

        timelog = self.phase_timelog_body

        if self.use_phases:
            t_start = timelog[self.phase]["start"].iloc[0]
            t_end = timelog[self.phase]["end"].iloc[0]
        else:
            t_start = timelog["talk"]["start"].iloc[0]
            t_end = timelog["math"]["end"].iloc[0]

        return t_start, t_end
