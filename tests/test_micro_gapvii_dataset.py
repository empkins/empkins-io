"""Data access of the micro GAPVII dataset on synthetic folders with replaced signal loaders."""

import shutil
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from empkins_io.datasets.d03.micro_gapvii import MicroBaseDataset
from empkins_io.datasets.d03.micro_gapvii import _dataset as micro_module
from empkins_io.datasets.d03.micro_gapvii import helper as micro_helper

TZ = "Europe/Berlin"
ORIGIN = pd.Timestamp("2024-01-01 10:00:00", tz=TZ)
DEVICES = ["biopac", "emrad", "nilspod"]
PATH_PROPERTIES = [
    "face_video_path",
    "body_video_path",
    "diarization",
    "trim_to_talk",
    "trim_with_sp_dia",
    "transcript",
    "speech_features",
    "speech_sentiment",
    "word_count",
]


def _default_times() -> dict[str, tuple[int, int]]:
    """Return start and end (seconds after ``ORIGIN``) of all timelog phases; 60 s per phase, 10 s gaps."""
    times = {phase: (i * 70, i * 70 + 60) for i, phase in enumerate(MicroBaseDataset.PHASES_FINE)}
    # the coarse phases contain their parts and the pause in between ("Pause_2" and "Pause_4")
    times["Talk"] = (times["Talk_1"][0], times["Talk_2"][1])
    times["Math"] = (times["Math_1"][0], times["Math_2"][1])
    return times


def _timestamp(seconds: float) -> pd.Timestamp:
    return ORIGIN + pd.Timedelta(seconds=seconds)


def _write_timelog(base_path: Path, participant: str, condition: str, times: dict) -> None:
    path = base_path / "data_per_subject" / participant / condition / "timelog" / "processed"
    path.mkdir(parents=True, exist_ok=True)

    def _format(seconds):
        return "" if seconds is None else _timestamp(seconds).strftime("%Y-%m-%d %H:%M:%S")

    rows = [{"phase": phase, "start": _format(start), "end": _format(end)} for phase, (start, end) in times.items()]
    pd.DataFrame(rows).to_csv(path / f"{participant}_{condition}_processed_timelog.csv", index=False)


def _write_labels(base_path: Path, participant: str, condition: str) -> None:
    path = base_path / "data_per_subject" / participant / condition / "biopac" / "reference_labels"
    path.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, phase in enumerate(MicroBaseDataset.PHASES_COARSE):
        for j, sample in enumerate((i * 20 + 5, i * 20 + 15)):
            rows.append(
                {
                    "timestamp": i * 2 + j,
                    "sample_absolute": sample,
                    "sample_relative": sample,
                    "description": str({phase: "start" if j == 0 else "end"}),
                }
            )
    pd.DataFrame(rows).to_csv(path / f"{participant}_{condition}_labeling_borders.csv", index=False)
    for channel in ("ecg", "icg"):
        pd.DataFrame(
            {"heartbeat_id": [0, 0], "channel": "heartbeat", "label": ["start", "end"], "sample_absolute": [6, 9]}
        ).to_csv(path / f"{participant}_{condition}_reference_labels_prep_{channel}.csv", index=False)


def _recording() -> pd.DatetimeIndex:
    # 1 Hz, starts 60 s before "Prep" and ends 60 s after "Pause_5"
    return pd.date_range(_timestamp(-60), _timestamp(9 * 70 + 120), freq="1s", name="time")


def _fake_biopac(base_path, participant_id, condition, start_time=None):  # noqa: ARG001
    index = _recording()
    values = np.arange(len(index), dtype=float)
    return pd.DataFrame({"ecg": values, "icg_der": values + 0.5}, index=index), 1000


def _fake_radar(base_path, participant_id, condition):  # noqa: ARG001
    index = _recording()
    return pd.DataFrame({"I": np.arange(len(index), dtype=float)}, index=index), 1953.125


def _fake_nilspod(base_path, participant_id, condition):  # noqa: ARG001
    index = _recording()
    columns = pd.MultiIndex.from_tuples([(MicroBaseDataset.NILSPOD_MAPPING["chest"], "ecg")])
    return pd.DataFrame(-np.arange(len(index), dtype=float)[:, None], index=index, columns=columns), 256.0


FAKE_LOADERS = {
    ("_load_biopac_data", "_cached_get_biopac_data"): _fake_biopac,
    ("_load_radar_data", "_cached_get_radar_data"): _fake_radar,
    ("_load_nilspod_session", "_cached_load_nilspod_data"): _fake_nilspod,
}


@pytest.fixture(autouse=True)
def fake_loaders(monkeypatch):
    for (uncached, cached), loader in FAKE_LOADERS.items():
        monkeypatch.setattr(micro_module, uncached, loader)
        monkeypatch.setattr(micro_module, cached, lru_cache(maxsize=4)(loader))


@pytest.fixture
def base_path(tmp_path):
    for participant in ("VP_001", "VP_002"):
        for condition in MicroBaseDataset.CONDITIONS:
            _write_timelog(tmp_path, participant, condition, _default_times())
    _write_labels(tmp_path, "VP_001", "tsst")
    return tmp_path


def _all_phases(base_path, **kwargs):
    return MicroBaseDataset(base_path, **kwargs).get_subset(participant="VP_001", condition="tsst")


def _single_phase(base_path, phase="Prep", **kwargs):
    return MicroBaseDataset(base_path, **kwargs).get_subset(participant="VP_001", condition="tsst", phase=phase)


def _range(data: pd.DataFrame) -> tuple:
    return data.index[0], data.index[-1], len(data)


def _expected_range(start: int, end: int) -> tuple:
    return _timestamp(start), _timestamp(end), end - start + 1


def test_identifiers(base_path):
    subset = _single_phase(base_path)
    assert (subset.participant, subset.subject, subset.condition, subset.phase) == ("VP_001", "VP_001", "tsst", "Prep")


@pytest.mark.parametrize("name", PATH_PROPERTIES)
def test_path_properties(base_path, name):
    path = getattr(_all_phases(base_path), name)
    assert path.is_relative_to(base_path / "data_per_subject" / "VP_001" / "tsst" / "video")
    assert "tsst" in path.name


def test_sliced_video_path(base_path):
    assert _all_phases(base_path).face_video_path_sliced.name == "video_face_VP_001_tsst_sliced.mp4"
    assert _single_phase(base_path).face_video_path_sliced.name == "video_face_VP_001_tsst_sliced_prep.mp4"


def test_timelog_path_is_the_processed_timelog(base_path):
    expected = base_path / "data_per_subject/VP_001/tsst/timelog/processed/VP_001_tsst_processed_timelog.csv"
    assert _all_phases(base_path).timelog_path == expected
    assert _single_phase(base_path).timelog_path == expected


def test_timelog_reads_the_file_at_timelog_path(base_path, monkeypatch):
    loaded = []
    load = micro_helper.load_atimelogger_file
    monkeypatch.setattr(
        micro_helper, "load_atimelogger_file", lambda path, **kwargs: (loaded.append(path), load(path, **kwargs))[1]
    )
    subset = _single_phase(base_path)
    _ = subset.timelog
    assert loaded == [subset.timelog_path]


@pytest.mark.parametrize(
    "name",
    [
        *DEVICES,
        *PATH_PROPERTIES,
        "participant",
        "condition",
        "phase",
        "icg",
        "ecg",
        "ecg_nilspod",
        "timelog",
        "timelog_path",
        "face_video_path_sliced",
        "labeling_borders",
        "reference_labels_ecg",
    ],
)
def test_multiple_participants_raise_value_error(base_path, name):
    with pytest.raises(ValueError, match=r".+"):
        getattr(MicroBaseDataset(base_path), name)


@pytest.mark.parametrize("name", PATH_PROPERTIES)
def test_video_paths_require_all_phases(base_path, name):
    with pytest.raises(ValueError, match="all phases"):
        getattr(_single_phase(base_path), name)


@pytest.mark.parametrize("name", [*DEVICES, "timelog"])
@pytest.mark.parametrize("only_labeled", [False, True])
def test_partial_phase_selection_raises(base_path, name, only_labeled):
    subset = MicroBaseDataset(base_path, only_labeled=only_labeled).get_subset(
        participant="VP_001", condition="tsst", phase=["Prep", "Pause_1"]
    )
    message = "only available per phase" if only_labeled and name == "biopac" else "all phases or one specific phase"
    with pytest.raises(ValueError, match=message):
        getattr(subset, name)


def test_reference_labels_single_phase(base_path):
    subset = _single_phase(base_path)
    assert list(subset.reference_labels_ecg["sample_relative"]) == [1, 4]
    assert list(subset.reference_labels_icg["sample_relative"]) == [1, 4]
    assert len(subset.labeling_borders) == 2


@pytest.mark.parametrize("use_cache", [True, False])
@pytest.mark.parametrize("phase_fine", [True, False])
@pytest.mark.parametrize("device", DEVICES)
def test_all_phases_are_cut_from_prep_to_pause_5(base_path, device, phase_fine, use_cache):
    data = getattr(_all_phases(base_path, phase_fine=phase_fine, use_cache=use_cache), device)
    assert _range(data) == _expected_range(0, 9 * 70 + 60)


@pytest.mark.parametrize("use_cache", [True, False])
@pytest.mark.parametrize(
    ("phase_fine", "phase"), [(False, "Talk"), (False, "Math"), (False, "Pause_2"), (True, "Talk_2")]
)
@pytest.mark.parametrize("device", DEVICES)
def test_single_phase_cut(base_path, device, phase_fine, phase, use_cache):
    data = getattr(_single_phase(base_path, phase, phase_fine=phase_fine, use_cache=use_cache), device)
    assert _range(data) == _expected_range(*_default_times()[phase])


@pytest.mark.parametrize("use_cache", [True, False])
def test_use_cache_selects_the_loader(base_path, monkeypatch, use_cache):
    calls = []
    for uncached, cached in FAKE_LOADERS:
        for name in (uncached, cached):
            loader = FAKE_LOADERS[(uncached, cached)]
            monkeypatch.setattr(micro_module, name, lambda *args, n=name, f=loader: (calls.append(n), f(*args))[1])
    subset = _all_phases(base_path, use_cache=use_cache)
    for device in DEVICES:
        getattr(subset, device)
    assert calls == [names[int(use_cache)] for names in FAKE_LOADERS]


@pytest.mark.parametrize("phase_fine", [True, False])
def test_timelog_all_phases(base_path, phase_fine):
    timelog = _all_phases(base_path, phase_fine=phase_fine).timelog
    expected = MicroBaseDataset.PHASES_FINE if phase_fine else MicroBaseDataset.PHASES_COARSE
    assert sorted(timelog.columns.get_level_values(0).unique()) == sorted(expected)
    assert timelog["Prep"]["start"].iloc[0] == _timestamp(0)


def test_timelog_fine_without_coarse_phases(base_path):
    times = {phase: value for phase, value in _default_times().items() if phase not in ("Talk", "Math")}
    _write_timelog(base_path, "VP_001", "tsst", times)
    timelog = _all_phases(base_path, phase_fine=True).timelog
    assert list(timelog.columns.get_level_values(0).unique()) == MicroBaseDataset.PHASES_FINE


def test_ecg_is_biopac_and_ecg_nilspod_is_the_chest_sensor(base_path):
    subset = _single_phase(base_path)
    pd.testing.assert_frame_equal(subset.ecg, subset.biopac[["ecg"]])
    pd.testing.assert_frame_equal(subset.ecg_nilspod, subset.nilspod[MicroBaseDataset.NILSPOD_MAPPING["chest"]])
    assert (subset.ecg["ecg"].to_numpy() != subset.ecg_nilspod["ecg"].to_numpy()).all()


def test_ecg_processing_uses_biopac(base_path, monkeypatch):
    class FakePreprocessing:
        def clean(self, ecg, sampling_rate_hz):  # noqa: ARG002
            self.ecg_clean_ = ecg

    class FakeSegmentation:
        def __init__(self, **kwargs):
            pass

        def extract(self, ecg, sampling_rate_hz):  # noqa: ARG002
            self.heartbeat_list_ = ecg

    monkeypatch.setattr(micro_module, "EcgPreprocessingNeurokit", FakePreprocessing)
    monkeypatch.setattr(micro_module, "HeartbeatSegmentationNeurokit", FakeSegmentation)
    subset = _single_phase(base_path)
    expected = subset.biopac[["ecg"]]
    pd.testing.assert_frame_equal(subset.ecg_clean, expected)
    pd.testing.assert_frame_equal(subset.heartbeats, expected)


def test_icg(base_path):
    subset = _single_phase(base_path)
    pd.testing.assert_frame_equal(subset.icg, subset.biopac[["icg_der"]])


@pytest.mark.parametrize("phase", [None, "Math"])
@pytest.mark.parametrize("name", ["timelog", "emrad", "nilspod", "biopac"])
def test_overlapping_phases_warn_and_keep_values(base_path, name, phase):
    times = _default_times()
    times["Prep"] = (0, 75)  # ends after the start of "Pause_1" (70)
    _write_timelog(base_path, "VP_001", "tsst", times)
    subset = _all_phases(base_path) if phase is None else _single_phase(base_path, phase)

    with pytest.warns(UserWarning, match="'Prep' ends after the start of 'Pause_1'"):
        data = getattr(subset, name)

    if name == "timelog":
        for column in data.columns.get_level_values(0).unique():
            assert data[column]["start"].iloc[0] == _timestamp(times[column][0])
            assert data[column]["end"].iloc[0] == _timestamp(times[column][1])
    elif phase is None:
        assert _range(data) == _expected_range(0, 9 * 70 + 60)


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"Prep": (0, 70)},  # end equals the next start
        {"Pause_1": (None, 500)},  # phases without a start time are ignored
        {"Pause_1": (70, None)},
    ],
)
@pytest.mark.parametrize("phase_fine", [True, False])
def test_no_warning_without_overlap(base_path, changes, phase_fine):
    _write_timelog(base_path, "VP_001", "tsst", {**_default_times(), **changes})
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _ = _all_phases(base_path, phase_fine=phase_fine).timelog
        _ = _single_phase(base_path, "Prep", phase_fine=phase_fine).timelog


@pytest.mark.parametrize("phase", [None, "Talk", "Pause_2", "Math", "Pause_4"])
@pytest.mark.parametrize(
    "changes",
    [
        {},  # pauses strictly inside their parent phase
        {"Pause_2": (140, 270), "Pause_4": (490, 620)},  # pauses sharing a boundary with their parent phase
    ],
)
def test_nested_pauses_do_not_warn(base_path, changes, phase):
    _write_timelog(base_path, "VP_001", "tsst", {**_default_times(), **changes})
    subset = _all_phases(base_path) if phase is None else _single_phase(base_path, phase)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _ = subset.timelog


@pytest.mark.parametrize("phase", [None, "Prep"])
@pytest.mark.parametrize(
    ("changes", "message"),
    [
        # pauses which only partly overlap their parent phase
        ({"Pause_2": (210, 345)}, "'Talk' ends after the start of 'Pause_2'"),
        ({"Pause_2": (135, 270)}, "'Pause_2' ends after the start of 'Talk'"),
        ({"Pause_4": (490, 625)}, "'Math' ends after the start of 'Pause_4'"),
        # the parent phase is compared with the next phase which is not nested
        ({"Talk": (140, 360)}, "'Talk' ends after the start of 'Pause_3'"),
        ({"Math": (420, 640)}, "'Math' ends after the start of 'Pause_5'"),
        # no other nesting is expected
        ({"Talk": (140, 420)}, "'Talk' ends after the start of 'Pause_3'"),
        ({"Pause_3": (290, 330)}, "'Talk' ends after the start of 'Pause_3'"),
    ],
)
def test_unexpected_overlap_of_coarse_phases_warns(base_path, changes, message, phase):
    _write_timelog(base_path, "VP_001", "tsst", {**_default_times(), **changes})
    subset = _all_phases(base_path) if phase is None else _single_phase(base_path, phase)
    with pytest.warns(UserWarning) as record:
        _ = subset.timelog
    assert [str(w.message) for w in record] == [f"Overlapping phases in timelog: {message}."]


@pytest.mark.parametrize(("phase", "only_labeled"), [(None, False), ("Prep", False), ("Prep", True)])
def test_cached_frames_are_not_modified(base_path, phase, only_labeled):
    def _access():
        kwargs = {"only_labeled": only_labeled}
        subset = _all_phases(base_path, **kwargs) if phase is None else _single_phase(base_path, phase, **kwargs)
        return [subset.biopac, subset.emrad, subset.nilspod]

    originals = [frame.copy() for frame in _access()]
    for frame in _access():
        frame.iloc[:, :] = -1.0
    for frame, original in zip(_access(), originals):
        pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("subset_micro1_0", ["VP_001", "VP_045"]), ("subset_micro1_1", ["VP_050", "VP_060"])],
)
def test_subset_properties_do_not_modify_the_dataset(tmp_path, name, expected):
    participants = ["VP_001", "VP_045", "VP_046", "VP_050", "VP_060"]
    for participant in participants:
        (tmp_path / "data_per_subject" / participant).mkdir(parents=True)
    dataset = MicroBaseDataset(tmp_path)
    index = dataset.index.copy()

    subset = getattr(dataset, name)

    assert subset is not dataset
    assert sorted(subset.index["participant"].unique()) == expected
    pd.testing.assert_frame_equal(dataset.index, index)


@pytest.mark.parametrize("device", ["biopac", "nilspod"])
def test_data_follows_set_params(base_path, tmp_path_factory, device):
    other_path = tmp_path_factory.mktemp("other")
    shifted = {phase: (start + 5, end + 5) for phase, (start, end) in _default_times().items()}
    _write_timelog(other_path, "VP_001", "tsst", shifted)
    dataset = _all_phases(base_path)
    index = dataset.index
    assert _range(getattr(dataset, device)) == _expected_range(0, 9 * 70 + 60)

    dataset.set_params(subset_index=index[index["phase"] == "Pause_1"].reset_index(drop=True))
    assert _range(getattr(dataset, device)) == _expected_range(*_default_times()["Pause_1"])

    dataset.set_params(base_path=other_path)
    assert _range(getattr(dataset, device)) == _expected_range(*shifted["Pause_1"])

    dataset.set_params(subset_index=index.iloc[:2].reset_index(drop=True))
    with pytest.raises(ValueError, match="all phases or one specific phase"):
        getattr(dataset, device)


def test_biopac_follows_only_labeled(base_path):
    dataset = _all_phases(base_path)
    index = dataset.index
    assert _range(dataset.biopac) == _expected_range(0, 9 * 70 + 60)

    dataset.set_params(only_labeled=True)
    with pytest.raises(ValueError, match="only available per phase"):
        _ = dataset.biopac

    dataset.set_params(subset_index=index[index["phase"] == "Prep"].reset_index(drop=True))
    assert len(dataset.biopac) == 10

    dataset.set_params(subset_index=index)
    with pytest.raises(ValueError, match="only available per phase"):
        _ = dataset.biopac

    dataset.set_params(only_labeled=False)
    assert _range(dataset.biopac) == _expected_range(0, 9 * 70 + 60)


@pytest.mark.parametrize("phase", [None, "Talk"])
@pytest.mark.parametrize("device", DEVICES)
def test_coarse_only_timelog(base_path, device, phase):
    times = {p: v for p, v in _default_times().items() if p in MicroBaseDataset.PHASES_COARSE}
    _write_timelog(base_path, "VP_001", "tsst", times)
    subset = _all_phases(base_path) if phase is None else _single_phase(base_path, phase)
    expected = (0, 9 * 70 + 60) if phase is None else times[phase]
    assert _range(getattr(subset, device)) == _expected_range(*expected)


@pytest.mark.parametrize("phase", [None, "Talk_2"])
@pytest.mark.parametrize("device", DEVICES)
def test_fine_only_timelog(base_path, device, phase):
    times = {p: v for p, v in _default_times().items() if p in MicroBaseDataset.PHASES_FINE}
    _write_timelog(base_path, "VP_001", "tsst", times)
    kwargs = {"phase_fine": True}
    subset = _all_phases(base_path, **kwargs) if phase is None else _single_phase(base_path, phase, **kwargs)
    expected = (0, 9 * 70 + 60) if phase is None else times[phase]
    assert _range(getattr(subset, device)) == _expected_range(*expected)


@pytest.mark.parametrize("phase_fine", [False, True])
@pytest.mark.parametrize("name", [*DEVICES, "timelog", "reference_labels_ecg"])
def test_duplicated_phase_is_not_all_phases(base_path, name, phase_fine):
    dataset = MicroBaseDataset(base_path, phase_fine=phase_fine)
    n_phases = len(MicroBaseDataset.PHASES_FINE if phase_fine else MicroBaseDataset.PHASES_COARSE)
    # right number of rows, but the last phase is replaced by a second copy of the one before
    subset = dataset[[*range(n_phases - 1), n_phases - 2]]
    assert len(subset.index) == n_phases
    with pytest.raises(ValueError, match=r"ALL phases|all phases"):
        getattr(subset, name)


@pytest.mark.parametrize("phase_fine", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_all_phases_in_any_order(base_path, device, phase_fine):
    dataset = MicroBaseDataset(base_path, phase_fine=phase_fine)
    n_phases = len(MicroBaseDataset.PHASES_FINE if phase_fine else MicroBaseDataset.PHASES_COARSE)
    subset = dataset[list(range(n_phases))[::-1]]
    assert _range(getattr(subset, device)) == _expected_range(0, 9 * 70 + 60)


@pytest.mark.filterwarnings("ignore:Overlapping phases")
@pytest.mark.parametrize(
    ("phase", "broken", "times", "message"),
    [
        ("Talk", "Talk", None, "'Talk' is missing"),
        ("Talk", "Talk", (None, 340), "'Talk' has no start or end time"),
        ("Talk", "Talk", (140, None), "'Talk' has no start or end time"),
        ("Talk", "Talk", (340, 140), "'Talk' ends before it starts"),
        (None, "Prep", None, "'Prep' is missing"),
        (None, "Prep", (0, None), "'Prep' has no start or end time"),
        (None, "Pause_5", None, "'Pause_5' is missing"),
        (None, "Pause_5", (None, 690), "'Pause_5' has no start or end time"),
        (None, "Pause_5", (690, 630), "'Pause_5' ends before it starts"),
        (None, "Pause_5", (-40, -20), "'Pause_5' ends before 'Prep' starts"),
    ],
)
@pytest.mark.parametrize("device", DEVICES)
def test_unusable_phase_for_the_cut_raises(base_path, device, phase, broken, times, message):
    all_times = _default_times()
    if times is None:
        del all_times[broken]
    else:
        all_times[broken] = times
    _write_timelog(base_path, "VP_001", "tsst", all_times)
    subset = _all_phases(base_path) if phase is None else _single_phase(base_path, phase)
    with pytest.raises(ValueError, match=message):
        getattr(subset, device)


@pytest.mark.parametrize(("phase", "expected"), [(None, (0, 690)), ("Talk", (140, 340))])
@pytest.mark.parametrize("device", DEVICES)
def test_unrelated_incomplete_phases_are_accepted(base_path, device, phase, expected):
    times = {**_default_times(), "Pause_1": (70, None), "Pause_3": (None, 410)}
    del times["Math"]
    _write_timelog(base_path, "VP_001", "tsst", times)
    subset = _all_phases(base_path) if phase is None else _single_phase(base_path, phase)
    assert _range(getattr(subset, device)) == _expected_range(*expected)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        # a phase without duration which starts together with the following phase
        ({"Prep": (70, 70)}, None),
        # pause starting together with its parent phase, but ending after it
        ({"Pause_2": (140, 345)}, "'Talk' ends after the start of 'Pause_2'"),
        ({"Pause_4": (420, 625)}, "'Math' ends after the start of 'Pause_4'"),
    ],
)
def test_overlap_check_does_not_depend_on_row_order(base_path, changes, message):
    times = {**_default_times(), **changes}
    for rows in (list(times.items()), list(times.items())[::-1]):
        _write_timelog(base_path, "VP_001", "tsst", dict(rows))
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            _ = _all_phases(base_path).timelog
        expected = [] if message is None else [f"Overlapping phases in timelog: {message}."]
        assert [str(w.message) for w in record if w.category is UserWarning] == expected


def test_sample_counts_at_the_device_sampling_rates(base_path, monkeypatch):
    """Pin the before/after numbers of the Prep-to-Pause_5 cut at the real sampling rates."""
    recordings = {}
    for names, fs in zip(FAKE_LOADERS, (1000.0, 1953.125, 256.0)):
        index = pd.date_range(_timestamp(-60), _timestamp(750), freq=pd.Timedelta(seconds=1 / fs))
        data = pd.DataFrame({"value": np.arange(len(index))}, index=index)
        recordings[names] = data
        for name in names:
            monkeypatch.setattr(micro_module, name, lambda *args, d=data, f=fs: (d, f))  # noqa: ARG005
    biopac, emrad, nilspod = recordings.values()

    def _counts(subset):
        return tuple(len(getattr(subset, device)) for device in DEVICES)

    assert _counts(_all_phases(base_path)) == (690001, 1347656, 176641)
    assert _counts(_single_phase(base_path, "Prep")) == (60001, 117188, 15361)
    assert _counts(_single_phase(base_path, "Talk")) == (200001, 390626, 51201)
    # before: Biopac returned the uncut recording, emRad and NilsPod intended to start at "Pause_1"
    assert len(biopac) == 810001
    intended = slice(_timestamp(70), _timestamp(690))
    assert (len(emrad.loc[intended]), len(nilspod.loc[intended])) == (1210937, 158721)


def _write_borders(base_path: Path, phases: list[str]) -> None:
    path = base_path / "data_per_subject/VP_001/tsst/biopac/reference_labels/VP_001_tsst_labeling_borders.csv"
    rows = [
        {"timestamp": 2 * i + j, "sample_relative": i * 4 + sample, "description": str({phase: j})}
        for i, phase in enumerate(phases)
        for j, sample in enumerate((5, 15))
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


# (first value, last value, number of samples), generated with the code of fix/dataset-param-consistency (8bce3c8)
ONLY_LABELED_REFERENCE = [
    (False, "Prep", (65, 74, 10)),
    (False, "Pause_3", (431, 440, 10)),
    (True, "Prep", (65, 74, 10)),
    (True, "Talk_2", (361, 370, 10)),
]


@pytest.mark.parametrize(("phase_fine", "phase", "expected"), ONLY_LABELED_REFERENCE)
def test_only_labeled_matches_base_branch(base_path, phase_fine, phase, expected):
    _write_borders(base_path, MicroBaseDataset.PHASES_FINE if phase_fine else MicroBaseDataset.PHASES_COARSE)
    kwargs = {"only_labeled": True, "phase_fine": phase_fine}
    data = _single_phase(base_path, phase, **kwargs).biopac
    assert (data["ecg"].iloc[0], data["ecg"].iloc[-1], len(data)) == expected


# rows of the coarse index: VP_001 tsst 0-7, VP_001 ftsst 8-15, VP_002 tsst 16-23, VP_002 ftsst 24-31
@pytest.mark.parametrize(
    "rows",
    [
        [0, 16],  # two participants
        [0, 8],  # two conditions
        list(range(16)),  # two conditions, all phases
        [0, 1, 2, 3, 20, 21, 22, 23],  # two participants with complementary halves of the phases
        [0, 1, 2, 3, 12, 13, 14, 15],  # two conditions with complementary halves of the phases
    ],
)
@pytest.mark.parametrize("name", ["labeling_borders", "reference_labels_ecg", "reference_labels_icg"])
def test_labels_require_one_participant_and_condition(base_path, name, rows):
    # provide the files of the first selected recording, so that nothing but the selection check can fail
    _write_all_reference_labels(base_path)
    subset = MicroBaseDataset(base_path)[rows]
    with pytest.raises(ValueError, match="single participant and a single condition"):
        getattr(subset, name)


def _write_all_reference_labels(base_path: Path) -> None:
    _write_labels(base_path, "VP_001", "tsst")
    path = base_path / "data_per_subject/VP_001/tsst/biopac/reference_labels"
    for phase in MicroBaseDataset.PHASES_COARSE:
        for channel in ("ecg", "icg"):
            pd.DataFrame(
                {"heartbeat_id": [0, 0], "channel": "heartbeat", "label": ["start", "end"], "sample_absolute": [6, 9]}
            ).to_csv(path / f"VP_001_tsst_reference_labels_{phase.lower()}_{channel}.csv", index=False)


def test_labels_of_all_phases(base_path):
    _write_all_reference_labels(base_path)
    subset = _all_phases(base_path)
    assert len(subset.labeling_borders) == 2 * len(MicroBaseDataset.PHASES_COARSE)
    labels = subset.reference_labels_ecg
    assert list(labels.index.get_level_values("phase").unique()) == MicroBaseDataset.PHASES_COARSE


@pytest.mark.parametrize(("phase_fine", "only_row"), [(False, "Talk_1"), (True, "Talk")])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("all_phases", [True, False])
def test_timelog_without_phases_of_the_granularity(base_path, device, phase_fine, only_row, all_phases):
    _write_timelog(base_path, "VP_001", "tsst", {only_row: _default_times()[only_row]})
    kwargs = {"phase_fine": phase_fine}
    subset = _all_phases(base_path, **kwargs) if all_phases else _single_phase(base_path, **kwargs)
    with pytest.raises(ValueError, match="'Prep' is missing"):
        getattr(subset, device)


def _not_single_phase(base_path, selection, **kwargs):
    dataset = MicroBaseDataset(base_path, **kwargs)
    if selection == "all phases":
        return dataset.get_subset(participant="VP_001", condition="tsst")
    if selection == "some phases":
        return dataset.get_subset(participant="VP_001", condition="tsst", phase=["Prep", "Pause_1"])
    if selection == "two conditions":
        return dataset.get_subset(participant="VP_001", phase="Prep")
    return dataset.get_subset(condition="tsst", phase="Prep")


NOT_SINGLE_PHASE = ["all phases", "some phases", "two conditions", "two participants"]


@pytest.mark.parametrize("selection", NOT_SINGLE_PHASE)
@pytest.mark.parametrize("phase_fine", [False, True])
@pytest.mark.parametrize("use_cache", [True, False])
def test_only_labeled_requires_a_single_phase(base_path, monkeypatch, selection, phase_fine, use_cache):
    def _fail(*args, **kwargs):
        raise AssertionError("no data must be loaded")

    for name in ("_load_biopac_data", "_cached_get_biopac_data"):
        monkeypatch.setattr(micro_module, name, _fail)
    subset = _not_single_phase(base_path, selection, only_labeled=True, phase_fine=phase_fine, use_cache=use_cache)
    with pytest.raises(ValueError, match="only available per phase.*dataset.groupby"):
        _ = subset.biopac


def test_suggested_iteration_over_phases_works(base_path):
    _write_borders(base_path, MicroBaseDataset.PHASES_COARSE)
    dataset = _all_phases(base_path, only_labeled=True)
    lengths = [len(subset.biopac) for subset in dataset.groupby(["participant", "condition", "phase"])]
    assert lengths == [10] * len(MicroBaseDataset.PHASES_COARSE)


@pytest.mark.parametrize("selection", NOT_SINGLE_PHASE)
@pytest.mark.parametrize("phase_fine", [False, True])
def test_reference_pep_requires_a_single_phase(base_path, selection, phase_fine):
    _write_all_reference_labels(base_path)
    subset = _not_single_phase(base_path, selection, phase_fine=phase_fine)
    with pytest.raises(ValueError, match="only available per phase.*dataset.groupby"):
        _ = subset.reference_pep


def test_reference_pep_single_phase(base_path):
    path = base_path / "data_per_subject/VP_001/tsst/biopac/reference_labels"
    heartbeats = [(0, "heartbeat", "start", 6), (0, "heartbeat", "end", 16)]
    heartbeats += [(1, "heartbeat", "start", 16), (1, "heartbeat", "end", 26)]
    for channel, label, samples in (("ECG", "Q", (7, 17)), ("ICG", "B", (12, 23))):
        rows = heartbeats + [(i, channel, label, sample) for i, sample in enumerate(samples)]
        pd.DataFrame(rows, columns=["heartbeat_id", "channel", "label", "sample_absolute"]).to_csv(
            path / f"VP_001_tsst_reference_labels_prep_{channel.lower()}.csv", index=False
        )

    result = _single_phase(base_path).reference_pep

    # the phase starts at sample 5 of the labeling borders
    assert result.to_dict("list") == {
        "heartbeat_start_sample": [1, 11],
        "heartbeat_end_sample": [11, 21],
        "q_peak_sample": [2, 12],
        "b_point_sample": [7, 18],
        "pep_sample": [5, 6],
        "pep_ms": [5, 6],
        "nan_reason": [None, None],
    }


def _forbid_loading(monkeypatch):
    def _fail(*args, **kwargs):
        raise AssertionError("nothing must be loaded")

    for names in FAKE_LOADERS:
        for name in names:
            monkeypatch.setattr(micro_module, name, _fail)
    monkeypatch.setattr(micro_module, "load_labeling_borders", _fail)
    monkeypatch.setattr(micro_module, "compute_reference_pep", _fail)
    monkeypatch.setattr(micro_module.pd, "read_csv", _fail)


@pytest.mark.parametrize("name", ["biopac", "reference_pep"])
def test_duplicated_rows_are_not_a_single_phase(base_path, monkeypatch, name):
    subset = MicroBaseDataset(base_path, only_labeled=True)[[0, 0]]
    assert len(subset.index) == 2
    _forbid_loading(monkeypatch)
    with pytest.raises(ValueError, match="only available per phase"):
        getattr(subset, name)


@pytest.mark.parametrize("name", ["biopac", "reference_pep"])
@pytest.mark.parametrize(("phase_fine", "phase"), [(False, "Talk"), (True, "Talk_1")])
def test_phase_of_the_other_granularity_raises(base_path, monkeypatch, name, phase_fine, phase):
    subset = _single_phase(base_path, phase, phase_fine=phase_fine, only_labeled=True)
    subset.set_params(phase_fine=not phase_fine)
    _forbid_loading(monkeypatch)
    with pytest.raises(ValueError, match=rf"'{phase}' is not .*set_params\(subset_index=None\)"):
        getattr(subset, name)


@pytest.mark.parametrize("missing", ["folder", "file"])
def test_timelog_path_does_not_require_the_file(base_path, missing):
    subset = _single_phase(base_path)
    expected = base_path / "data_per_subject/VP_001/tsst/timelog/processed/VP_001_tsst_processed_timelog.csv"
    if missing == "folder":
        shutil.rmtree(base_path / "data_per_subject/VP_001/tsst")
    else:
        expected.unlink()

    assert subset.timelog_path == expected
    with pytest.raises(FileNotFoundError, match="VP_001_tsst_processed_timelog.csv"):
        _ = subset.timelog
