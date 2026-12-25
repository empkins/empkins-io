"""Contract tests: dataset exclusions follow parameters, cached data is not shared, imports work."""

import importlib

import pandas as pd
import pytest
from tpcp import clone

from empkins_io.datasets.d03.macro_ap01 import MacroBaseDataset as Macro1
from empkins_io.datasets.d03.macro_ap03 import MacroBaseDataset as Macro3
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
    # tpcp clones carry the current index as ``subset_index``; a fresh instance rebuilds it from the parameters
    assert len(D07MainStudyDataset(tmp_path, exclude_missing=False)) == n_excluded + 1
    assert len(dataset.clone()) == n_excluded


def test_pilot_subset_and_clone_keep_index_selection(tmp_path):
    participants = tmp_path / "data_per_participant"
    (participants / "VP_01").mkdir(parents=True)
    (participants / "VP_02").mkdir()
    dataset = D07PilotStudyDataset(tmp_path, exclude_missing=False)
    subset = dataset.get_subset(participant=["VP_01"], condition=["Control"])
    pd.testing.assert_frame_equal(subset.index, subset.clone().index)
    assert set(subset.index.participant) == {"VP_01"}
    assert set(dataset.index.participant) == {"VP_01", "VP_02"}


def test_vrsr_cached_data_is_a_copy(tmp_path, monkeypatch):
    from empkins_io.datasets.vrsr.tp_01 import _dataset as vrsr_module

    cached = pd.DataFrame({"ecg": [1.0, 2.0, 3.0]})
    monkeypatch.setattr(vrsr_module, "_cached_load_ecg_data", lambda base_path, subject: cached)
    (tmp_path / "data_per_subject" / "001").mkdir(parents=True)

    dataset = vrsr_module.VrsrDataset(tmp_path, use_cache=True)
    subject = dataset.get_subset(subject=dataset.index["subject"].iloc[0])
    first = subject.ecg_data
    first.iloc[0, 0] = -99.0
    assert cached.iloc[0, 0] == 1.0
    assert subject.ecg_data.iloc[0, 0] == 1.0


def test_micro_gapvii_helper_importable():
    module = importlib.import_module("empkins_io.datasets.d03.micro_gapvii.helper")
    assert callable(module._load_timelog_video)


def test_video_timelog_not_implemented_names_expected_file(tmp_path):
    from empkins_io.datasets.d03.micro_gapvii.helper import _load_timelog_video

    with pytest.raises(NotImplementedError, match=r"timelog/cleaned/001_cond_cleaned_timelog_video\.json") as exc:
        _load_timelog_video(tmp_path, "001", "cond")
    assert "real data" in str(exc.value)


def test_micro_prestudy_helper_uses_concat():
    import inspect

    from empkins_io.datasets.d03.micro_prestudy import helper

    assert ".append(" not in inspect.getsource(helper.load_annotations)
