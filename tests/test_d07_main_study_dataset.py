"""Minimal tests for the D07 main study dataset (no real data required)."""

import pandas as pd
import pytest

from empkins_io.datasets.d07.main_study import D07MainStudyDataset


@pytest.fixture
def base_path(tmp_path):
    """Create a fake base folder with two participant folders and one unrelated folder."""
    for p_id in ["VP_01", "VP_02"]:
        (tmp_path / "data_per_participant" / p_id).mkdir(parents=True)
    # directories that do not match the participant pattern must be ignored
    (tmp_path / "data_per_participant" / "notes").mkdir()
    return tmp_path


def test_construction(tmp_path):
    """Construct the dataset without touching the file system."""
    dataset = D07MainStudyDataset(tmp_path)

    assert dataset.base_path == tmp_path
    assert dataset.use_cache is True
    assert dataset.exclude_missing is True
    assert dataset.data_to_exclude == []


def test_create_index(base_path):
    """Index contains all participant/condition/phase combinations."""
    dataset = D07MainStudyDataset(base_path)
    index = dataset.index

    assert list(index.columns) == ["participant", "condition", "phase"]
    assert sorted(index["participant"].unique()) == ["VP_01", "VP_02"]
    assert set(index["condition"]) == set(D07MainStudyDataset.CONDITIONS)
    assert set(index["phase"]) == set(D07MainStudyDataset.PHASES)
    assert len(dataset) == 2 * len(D07MainStudyDataset.CONDITIONS) * len(D07MainStudyDataset.PHASES)


def test_subset_and_single_access(base_path):
    """A fully specified subset is a single row."""
    dataset = D07MainStudyDataset(base_path)
    subset = dataset.get_subset(participant="VP_01", condition="Gert", phase="sock_test")

    assert len(subset) == 1
    assert subset.is_single(None)
    assert isinstance(subset.index, pd.DataFrame)


def test_mocap_requires_single_row(base_path):
    """Accessing mocap on a multi-row dataset raises."""
    dataset = D07MainStudyDataset(base_path)
    with pytest.raises(ValueError, match="single participant"):
        _ = dataset.mocap


def test_timelog_requires_single_condition(base_path):
    """Accessing the timelog on a multi-condition dataset raises."""
    dataset = D07MainStudyDataset(base_path)
    with pytest.raises(ValueError, match="single participant and condition"):
        _ = dataset.timelog


def test_string_base_path(base_path):
    """A string base_path works for index creation and survives tpcp clone."""
    dataset = D07MainStudyDataset(str(base_path))

    assert sorted(dataset.index["participant"].unique()) == ["VP_01", "VP_02"]
    cloned = dataset.clone()
    assert cloned.base_path == str(base_path)
    assert len(cloned) == len(dataset)
