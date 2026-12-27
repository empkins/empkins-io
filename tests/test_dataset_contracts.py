"""Contract tests: dataset exclusions follow parameters, cached data is not shared, imports work."""

import importlib
import inspect
import warnings

import pandas as pd
import pytest
from tpcp import clone

from empkins_io.datasets.d03.macro_ap01 import MacroBaseDataset as Macro1
from empkins_io.datasets.d03.macro_ap01 import MacroStudyTsstDataset, MacroStudyTsstDatasetPerPhase
from empkins_io.datasets.d03.macro_ap03 import MacroBaseDataset as Macro3
from empkins_io.datasets.d03.macro_prestudy import MacroPreStudyDataset
from empkins_io.datasets.d03.micro_gapvii import MicroBaseDataset
from empkins_io.datasets.d07.main_study import D07MainStudyDataset
from empkins_io.datasets.d07.pilot_study import D07PilotStudyDataset

EXCLUSION_CASES = [
    (D07PilotStudyDataset, "exclude_missing"),
    (D07MainStudyDataset, "exclude_missing"),
    (Macro1, "exclude_without_mocap"),
    (Macro3, "exclude_without_mocap"),
]


@pytest.fixture
def patched_main_study_exclusions(monkeypatch):
    # The main study has no known exclusions yet, so provide some to make the parameter observable.
    monkeypatch.setattr(D07MainStudyDataset, "SUBSETS_NO_MOCAP", [("VP_07", "Control", "sock_test")])


@pytest.mark.parametrize(("cls", "parameter"), EXCLUSION_CASES)
def test_exclusions_follow_set_params_and_clone(cls, parameter, tmp_path, patched_main_study_exclusions):
    dataset = cls(tmp_path)
    assert getattr(dataset, parameter) is True
    with_exclusions = list(dataset.data_to_exclude)
    assert with_exclusions

    dataset.set_params(**{parameter: False})
    without_exclusions = list(dataset.data_to_exclude)
    assert len(without_exclusions) < len(with_exclusions)
    assert dataset.clone().data_to_exclude == without_exclusions

    dataset.set_params(**{parameter: True})
    assert list(dataset.data_to_exclude) == with_exclusions

    cloned = clone(dataset)
    assert cloned.get_params()[parameter] is True
    assert list(cloned.data_to_exclude) == with_exclusions


@pytest.mark.parametrize(("cls", "parameter"), EXCLUSION_CASES)
def test_data_to_exclude_is_not_a_parameter_and_read_only(cls, parameter, tmp_path):
    dataset = cls(tmp_path)
    assert "data_to_exclude" not in dataset.get_params()
    with pytest.raises(AttributeError):
        dataset.data_to_exclude = []


def test_main_study_index_follows_params_at_construction(tmp_path, monkeypatch):
    monkeypatch.setattr(D07MainStudyDataset, "SUBSETS_NO_MOCAP", [("VP_01", "Control", "sock_test")])
    (tmp_path / "data_per_participant" / "VP_01").mkdir(parents=True)
    dataset = D07MainStudyDataset(tmp_path)
    n_excluded = len(dataset)
    # the index is cached in ``subset_index`` (also carried over by clones); resetting it rebuilds the index
    assert len(D07MainStudyDataset(tmp_path, exclude_missing=False)) == n_excluded + 1
    assert len(dataset.clone()) == n_excluded
    dataset.set_params(exclude_missing=False, subset_index=None)
    assert len(dataset) == n_excluded + 1


def test_pilot_subset_and_clone_keep_index_selection(tmp_path):
    participants = tmp_path / "data_per_participant"
    (participants / "VP_01").mkdir(parents=True)
    (participants / "VP_02").mkdir()
    dataset = D07PilotStudyDataset(tmp_path, exclude_missing=False)
    subset = dataset.get_subset(participant=["VP_01"], condition=["Control"])
    pd.testing.assert_frame_equal(subset.index, subset.clone().index)
    assert set(subset.index.participant) == {"VP_01"}
    assert set(dataset.index.participant) == {"VP_01", "VP_02"}


@pytest.mark.parametrize(
    ("cls", "column", "subjects", "removed_parameters"),
    [
        (MacroPreStudyDataset, "participant", ["VP_02", "VP_03"], ["opendbm_suffix", "normalize_video_time"]),
        (MicroBaseDataset, "participant", ["VP_001", "VP_002"], ["opendbm_suffix"]),
    ],
)
def test_construct_clone_and_index(cls, column, subjects, removed_parameters, tmp_path):
    for subject in subjects:
        (tmp_path / "data_per_subject" / subject).mkdir(parents=True)

    dataset = cls(tmp_path)
    assert not set(removed_parameters) & set(dataset.get_params())
    assert set(dataset.index[column]) == set(subjects)

    subset = dataset.get_subset(**{column: [subjects[0]]})
    cloned = subset.clone()
    pd.testing.assert_frame_equal(cloned.index, subset.index)
    assert set(cloned.index[column]) == {subjects[0]}


@pytest.mark.parametrize(
    ("cls", "positional", "keyword_only"),
    [
        # old positional order: ..., normalize_mocap_time, normalize_video_time, normalize_openpose_time, use_cache,
        # opendbm_suffix
        (
            MacroPreStudyDataset,
            (None, None, True, False, True, True),
            {"normalize_openpose_time": False, "use_cache": False},
        ),
        # old positional order: ..., phase_fine, opendbm_suffix, only_labeled
        (MicroBaseDataset, (None, None, False, True, False), {"only_labeled": True}),
    ],
)
def test_parameters_after_removed_slots_are_keyword_only(cls, positional, keyword_only, tmp_path):
    (tmp_path / "data_per_subject").mkdir()
    # every additional positional argument would have been bound to a removed or shifted parameter
    for n_extra in range(1, len(keyword_only) + 2):
        with pytest.raises(TypeError, match="positional argument"):
            cls(tmp_path, *positional, *([True] * n_extra))

    dataset = cls(tmp_path, *positional, **keyword_only)
    for copy in (dataset, dataset.clone(), clone(dataset)):
        params = copy.get_params()
        assert {name: params[name] for name in keyword_only} == keyword_only


@pytest.mark.parametrize("cls", [MacroPreStudyDataset, MicroBaseDataset])
def test_opendbm_members_are_removed(cls):
    removed = [
        "sampling_rate_audio",
        "opendbm_facial_data",
        "opendbm_derived_features",
        "opendbm_acoustic_data",
        "opendbm_movement_data",
        "opendbm_acoustic_seg_data",
        "opendbm_audio_seg_data",
        "opendbm_facial_tremor_data",
        "opendbm_pitch_data",
        "opendbm_eyeblink_data",
        "opendbm_eyeblink_ear_data",
        "extract_opendbm_data",
        "compress_opendbm_data",
        "write_file_to_opendbm",
    ]
    assert [name for name in removed if hasattr(cls, name)] == []
    assert [name for name in dir(cls) if "opendbm" in name] == []


def test_macro_prestudy_retained_members_exist():
    helper = importlib.import_module("empkins_io.datasets.d03.macro_prestudy.helper")

    for name in ("speaker_diarization", "openpose_data", "sampling_rate_video", "video_path", "audio_path"):
        assert hasattr(MacroPreStudyDataset, name), name
    for name in (
        "clean_diarization",
        "fix_stop_time",
        "identify_test_subject",
        "get_times_for_video",
        "get_uncleaned_openpose_prestudy_data",
    ):
        assert callable(getattr(helper, name, None)), name


@pytest.mark.parametrize("cls", [Macro1, MacroStudyTsstDataset, MacroStudyTsstDatasetPerPhase])
def test_macro_ap01_openpose_members_are_removed(cls, tmp_path):
    assert [name for name in dir(cls) if "openpose" in name.lower()] == []
    assert "exclude_without_openpose" not in inspect.signature(cls).parameters
    with pytest.raises(TypeError, match="exclude_without_openpose"):
        cls(tmp_path, exclude_without_openpose=True)


@pytest.mark.parametrize("module", ["macro_ap01.helper", "macro_ap03.helper"])
def test_macro_helpers_have_no_openpose_members(module):
    helper = importlib.import_module(f"empkins_io.datasets.d03.{module}")
    assert [name for name in dir(helper) if "openpose" in name.lower()] == []


@pytest.mark.parametrize("cls", [MacroStudyTsstDataset, MacroStudyTsstDatasetPerPhase])
def test_macro_ap01_retained_video_members_exist(cls):
    for name in ("body_video_path", "video_timestamps", "sync_path", "sync_data"):
        assert hasattr(cls, name), name


def test_macro_ap01_video_timestamps_are_loaded(tmp_path):
    video_path = tmp_path / "data_per_subject" / "VP_01" / "tsst" / "video" / "body"
    (video_path / "processed").mkdir(parents=True)
    timestamps = pd.DataFrame({"time": [0.0, 0.5, 1.0]})
    timestamps.to_csv(video_path / "processed" / "timestamps.csv")

    dataset = MacroStudyTsstDataset(tmp_path, exclude_without_mocap=False)
    subset = dataset.get_subset(participant="VP_01", condition="tsst")

    assert subset.body_video_path == video_path
    pd.testing.assert_frame_equal(subset.video_timestamps, timestamps)


def test_vrsr_cached_data_is_a_copy(tmp_path, monkeypatch):
    from empkins_io.datasets.vrsr.tp_01 import _dataset as vrsr_module

    cached = pd.DataFrame({"ecg": [1.0, 2.0, 3.0]})
    monkeypatch.setattr(vrsr_module, "_cached_load_ecg_data", lambda base_path, subject: cached)
    (tmp_path / "data_per_subject" / "001").mkdir(parents=True)

    dataset = vrsr_module.VrsrDataset(tmp_path, use_cache=True)
    subject = dataset.get_subset(participant=dataset.index["participant"].iloc[0])
    first = subject.ecg_data
    first.iloc[0, 0] = -99.0
    assert cached.iloc[0, 0] == 1.0
    assert subject.ecg_data.iloc[0, 0] == 1.0


def test_micro_gapvii_helper_importable():
    importlib.import_module("empkins_io.datasets.d03.micro_gapvii.helper")


def _write_video_labels(base_path, columns):
    labels_path = base_path / "data_tabular" / "_extras" / "raw" / "video_labels.xlsx"
    labels_path.parent.mkdir(parents=True)
    pd.DataFrame(columns).to_excel(labels_path, index=False)


def test_micro_gapvii_timelog_video_reads_labels(tmp_path):
    for participant in ("VP_001", "VP_002"):
        (tmp_path / "data_per_subject" / participant).mkdir(parents=True)
    _write_video_labels(
        tmp_path,
        {
            "subject": ["VP_001", "VP_001", "VP_002", "VP_002"],
            "condition": ["tsst", "ftsst", "tsst", "ftsst"],
            "start": ["01:30", "02:00", "03:00", "04:15"],
            "end": ["09:00", "10:05", "11:00", None],
            "Notes": ["synthetic", None, None, None],
        },
    )

    dataset = MicroBaseDataset(tmp_path)
    result = dataset.get_subset(participant=["VP_002"], condition=["ftsst"]).timelog_video

    expected = pd.Series({"start": 255.0, "end": float("nan")}, name=("VP_002", "ftsst"))
    pd.testing.assert_series_equal(result, expected)
    with pytest.raises(ValueError, match="single participant and a single condition"):
        _ = dataset.timelog_video


def test_micro_gapvii_data_tabular_path_follows_base_path(tmp_path):
    for name, start in (("a", "01:00"), ("b", "02:00")):
        (tmp_path / name / "data_per_subject" / "VP_001").mkdir(parents=True)
        _write_video_labels(
            tmp_path / name, {"subject": ["VP_001"], "condition": ["tsst"], "start": [start], "Notes": [None]}
        )

    dataset = MicroBaseDataset(tmp_path / "a").get_subset(participant=["VP_001"], condition=["tsst"])
    assert dataset.timelog_video["start"] == 60.0

    dataset.set_params(base_path=tmp_path / "b")
    assert dataset.timelog_video["start"] == 120.0
    assert dataset.clone().timelog_video["start"] == 120.0


def test_fix_stop_time_returns_python_float():
    from empkins_io.datasets.d03.macro_prestudy.helper import fix_stop_time

    diarization = pd.DataFrame(
        {
            "speaker": ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01"],
            "start": [0.0, 4.0, 5.0, 9.0],
            "stop": [4.0, 5.0, 8.5, 10.0],
            "length": [4.0, 1.0, 3.5, 1.0],
        }
    )
    result = fix_stop_time(diarization)
    assert isinstance(result, float)
    assert result == 8.5


def test_identify_test_subject_without_warnings():
    from empkins_io.datasets.d03.macro_prestudy.helper import identify_test_subject

    diarization = pd.DataFrame(
        {
            "speaker": ["SPEAKER_00", "SPEAKER_01", "SPEAKER_PANEL_INV", "SPEAKER_01"],
            "length": [3.0, 2.0, 10.0, 2.0],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert identify_test_subject(diarization) == "SPEAKER_01"


def test_load_annotations_clean_appends_final_segment(tmp_path):
    from empkins_io.datasets.d03.micro_prestudy.helper import load_annotations

    annotation_file = tmp_path / "annotations.csv"
    pd.DataFrame(
        {
            "start_time": ["2020-01-01 10:00:10", "2020-01-01 10:00:30"],
            "end_time": ["2020-01-01 10:00:20", "2020-01-01 10:00:40"],
            "description": ["a", "b"],
        }
    ).to_csv(annotation_file, index=False)

    result = load_annotations(annotation_file, artifact="clean")

    assert result.reset_index(drop=True).to_dict("list") == {
        "start_time": ["2020-01-01 00:00:00", "2020-01-01 10:00:20", "2020-01-01 10:00:40"],
        "end_time": ["2020-01-01 10:00:10", "2020-01-01 10:00:30", "2020-01-01 23:59:59.999999"],
    }
