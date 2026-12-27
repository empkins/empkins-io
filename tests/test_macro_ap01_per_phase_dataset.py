"""Construction, index and motion capture access of ``MacroStudyTsstDatasetPerPhase`` with synthetic data."""

from xml.etree import ElementTree

import pandas as pd
import pytest
from tpcp import clone

from empkins_io.datasets.d03.macro_ap01 import MacroStudyTsstDataset, MacroStudyTsstDatasetPerPhase

START = pd.Timestamp("2022-01-01 10:00:00", tz="Europe/Berlin")
# phase borders in seconds relative to the start of the motion capture recording
PHASES = {"prep": (0, 10), "talk": (10, 20), "math": (22, 30)}


@pytest.fixture
def base_path(tmp_path):
    for i in range(1, 42):
        (tmp_path / "data_per_subject" / f"VP_{i:02d}").mkdir(parents=True)
    return tmp_path


def _write_mvnx(path):
    """Write a minimal MVNX file with one segment, sensor and joint, sampled at 2 Hz for 40 s."""
    # number of values per frame, in the order in which the parser expects the channels
    n_values = [4, 3, 3, 3, 3, 3, 4, 3, 3, 4, 3, 3, 3, 3, 9]
    root = ElementTree.Element("mvnx")
    ElementTree.SubElement(root, "mvn", version="1", build="1")
    ElementTree.SubElement(root, "comment")
    subject = ElementTree.SubElement(
        root,
        "subject",
        label="synthetic",
        frameRate="2",
        segmentCount="1",
        recDateMSecsSinceEpoch=str(int(START.timestamp() * 1000)),
        configuration="",
        userScenario="",
    )
    ElementTree.SubElement(root, "securityCode", code="")
    ElementTree.SubElement(subject, "comment")
    ElementTree.SubElement(ElementTree.SubElement(subject, "segments"), "segment", id="1", label="Pelvis")
    ElementTree.SubElement(ElementTree.SubElement(subject, "sensors"), "sensor", label="Pelvis")
    joint = ElementTree.SubElement(ElementTree.SubElement(subject, "joints"), "joint", label="jL5S1")
    for name in ("connector1", "connector2"):
        ElementTree.SubElement(joint, name).text = "Pelvis"
    for name in ("ergonomicJointAngles", "footContactDefinition"):
        ElementTree.SubElement(subject, name)
    frames = ElementTree.SubElement(subject, "frames")
    for _ in range(3):  # the parser skips the calibration poses
        ElementTree.SubElement(frames, "frame")
    for i in range(80):
        frame = ElementTree.SubElement(frames, "frame", time=str(i * 500), index=str(i), tc="", ms="")
        for n in n_values:
            ElementTree.SubElement(frame, "channel").text = " ".join([str(i)] * n)
    path.parent.mkdir(parents=True)
    ElementTree.ElementTree(root).write(path)


@pytest.fixture
def synthetic_recording(base_path, monkeypatch):
    _write_mvnx(base_path / "data_per_subject/VP_05/tsst/mocap/processed/VP_05_tsst-TEST.mvnx")

    timelog = {
        (phase, name): [START + pd.Timedelta(seconds=border)]
        for phase, borders in PHASES.items()
        for name, border in zip(("start", "end"), borders, strict=True)
    }
    timelog = pd.DataFrame(timelog, index=["time"]).rename_axis(columns=["phase", "start_end"])
    monkeypatch.setattr(MacroStudyTsstDataset, "timelog_test", timelog)


@pytest.mark.parametrize(
    ("params", "n_rows"),
    [
        # 41 participants x 2 conditions x 2 phases, by default without the 2 participants with missing mocap data
        ({}, 39 * 2 * 2),
        ({"include_prep": True}, 39 * 2 * 3),
        ({"exclude_complete_subjects_if_error": False}, (41 * 2 - 2) * 2),
        ({"exclude_without_mocap": False}, 41 * 2 * 2),
        ({"exclude_without_mocap": False, "exclude_without_gait_tests": True}, 39 * 2 * 2),
    ],
)
def test_index(base_path, params, n_rows):
    dataset = MacroStudyTsstDatasetPerPhase(base_path, **params)
    assert dataset.index.columns.tolist() == ["participant", "condition", "phase"]
    assert len(dataset.index) == n_rows
    pd.testing.assert_frame_equal(clone(dataset).index, dataset.index)


def test_tsst_dataset_excludes_without_gait_tests(base_path):
    dataset = MacroStudyTsstDataset(base_path, exclude_without_mocap=False, exclude_without_gait_tests=True)
    assert len(dataset.index) == 39 * 2
    assert not {"VP_01", "VP_02"} & set(dataset.index["participant"])


@pytest.mark.parametrize("phase", list(PHASES))
@pytest.mark.usefixtures("synthetic_recording")
def test_mocap_data_single_phase(base_path, phase):
    dataset = MacroStudyTsstDatasetPerPhase(base_path, include_prep=True, use_cache=False)
    data = dataset.get_subset(participant="VP_05", condition="tsst", phase=phase).mocap_data
    assert (data.index[0], data.index[-1]) == PHASES[phase]


@pytest.mark.usefixtures("synthetic_recording")
def test_mocap_data_all_phases(base_path):
    dataset = MacroStudyTsstDatasetPerPhase(base_path, use_cache=False)
    data = dataset.get_subset(participant="VP_05", condition="tsst").mocap_data
    assert {phase: (df.index[0], df.index[-1]) for phase, df in data.items()} == {
        "talk": PHASES["talk"],
        "math": PHASES["math"],
    }


@pytest.mark.usefixtures("synthetic_recording")
def test_mocap_data_tsst_dataset(base_path):
    """The total phase starts with the talk and ends with the math phase."""
    dataset = MacroStudyTsstDataset(base_path, use_cache=False, verbose=False)
    data = dataset.get_subset(participant="VP_05", condition="tsst").mocap_data
    assert (data.index[0], data.index[-1]) == (PHASES["talk"][0], PHASES["math"][1])
