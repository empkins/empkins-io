"""All datasets identify participants by the index column ``participant``; tabular data on disk may use ``subject``."""

from types import SimpleNamespace

import pandas as pd
import pytest

from empkins_io.datasets.d03.macro_ap01 import (
    MacroBaseDataset,
    MacroStudyGaitDataset,
    MacroStudyTsstDataset,
    MacroStudyTsstDatasetPerPhase,
)
from empkins_io.datasets.d03.macro_prestudy import MacroPreStudyDataset
from empkins_io.datasets.d03.micro_gapvii import MicroBaseDataset
from empkins_io.datasets.d03.micro_prestudy import MicroPreStudyDataset
from empkins_io.datasets.radarcardia.prestudy_H.dataset import RadarCardiaPreStudyHDataset
from empkins_io.datasets.radarcardia.study.dataset import RadarCardiaStudyDataset
from empkins_io.datasets.vadas import VadasDataset
from empkins_io.datasets.vrsr.tp_01 import VrsrDataset
from empkins_io.utils._participant import _rename_subject_to_participant

IDS = ["VP_05", "VP_06"]


@pytest.fixture
def base_path(tmp_path):
    # the datasets exclude individual participants by default, which requires that their folders exist
    for participant in [*(f"VP_{i:02d}" for i in range(1, 42)), "VP_105", "VP_106", "001"]:
        (tmp_path / "data_per_subject" / participant).mkdir(parents=True)
    (tmp_path / "Sensordaten Luca").mkdir()
    (tmp_path / "Sensordaten Luca" / "VP_05_U1_x.bin").touch()
    return tmp_path


def _macro(cls, base_path, **kwargs):
    return cls(base_path, exclude_complete_subjects_if_error=False, exclude_without_mocap=False, **kwargs)


DATASETS = {
    "macro_base": lambda path: _macro(MacroBaseDataset, path),
    "macro_gait": lambda path: MacroStudyGaitDataset(path),
    "macro_tsst": lambda path: _macro(MacroStudyTsstDataset, path),
    "macro_prestudy": MacroPreStudyDataset,
    "micro_prestudy": MicroPreStudyDataset,
    "micro_gapvii": MicroBaseDataset,
    "radarcardia": RadarCardiaStudyDataset,
    "radarcardia_prestudy": RadarCardiaPreStudyHDataset,
    "vadas": VadasDataset,
    "vrsr": VrsrDataset,
}


@pytest.mark.parametrize("name", DATASETS)
def test_index_column(base_path, name):
    dataset = DATASETS[name](base_path)
    assert dataset.index.columns[0] == "participant"
    assert "subject" not in dataset.index.columns
    participant = dataset.index["participant"].iloc[0]
    subset = dataset.get_subset(participant=participant)
    assert subset.is_single("participant")
    assert subset.group_labels[0].participant == participant


@pytest.mark.parametrize("name", ["macro_base", "macro_gait", "macro_tsst", "micro_gapvii", "vadas", "vrsr"])
def test_subject_property_is_deprecated_alias(base_path, name):
    dataset = DATASETS[name](base_path)
    subset = dataset.get_subset(participant=dataset.index["participant"].iloc[0])
    with pytest.warns(DeprecationWarning, match="use `participant` instead"):
        assert subset.subject == subset.participant


def test_index_column_tsst_per_phase(base_path):
    # the constructor currently raises a TypeError (independent of the index column), so only the index is tested
    dataset = SimpleNamespace(
        base_path=base_path, PHASES=["prep", "talk"], include_prep=False, CONDITIONS=["tsst"], data_to_exclude=[]
    )
    index = MacroStudyTsstDatasetPerPhase.create_index(dataset)
    assert index.columns.tolist() == ["participant", "condition", "phase"]


@pytest.mark.parametrize("cls", [RadarCardiaStudyDataset, RadarCardiaPreStudyHDataset])
def test_radarcardia_data_access(base_path, cls, monkeypatch):
    """The prestudy index has always used ``participant``, but the base class expected ``subject`` (KeyError)."""
    monkeypatch.setattr(cls, "_get_biopac_data", lambda self, participant_id, state: (participant_id, state))
    subset = cls(base_path).get_subset(participant="VP_05")
    assert subset.biopac_raw_unsynced[0] == ("VP_05", "raw_unsynced")
    location = subset[0]
    expected = "_".join(location.index.iloc[0].drop("participant"))
    assert location._get_locations_from_index() == [expected]


def _write_csv(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(path, index=False)


@pytest.mark.parametrize("file_col", ["subject", "participant"])
class TestTabularData:
    """The files are read with both column names and always returned with ``participant``."""

    def test_macro_ap01(self, base_path, file_col):
        extras = {file_col: IDS, "condition_order": ["a", "b"], "T1": ["tsst", "ftsst"], "T2": ["ftsst", "tsst"]}
        _write_csv(base_path / "_extras/condition_order.csv", extras)
        samples = {file_col: ["VP_05", "VP_05", "VP_06"], "condition": ["tsst", "ftsst", "tsst"]}
        samples = {**samples, "sample": [0, 0, 0], "cortisol": [1.0, 2.0, 3.0]}
        _write_csv(base_path / "saliva/final/cortisol.csv", samples)
        features = {file_col: IDS, "saliva-cortisol-max_inc-tsst": [1.0, 2.0]}
        _write_csv(base_path / "saliva/final/cortisol_features.csv", features)
        hormones = {file_col: IDS, "progesterone": [1.0, 2.0], "estradiol": [3.0, 4.0]}
        _write_csv(base_path / "saliva/processed/progesterone_estradiol_samples.csv", hormones)

        dataset = DATASETS["macro_base"](base_path).get_subset(participant=["VP_05"])
        assert dataset.condition_order.index.names == ["participant"]
        assert dataset.condition_order.index.tolist() == ["VP_05"]
        assert dataset.day_condition_map.index.names == ["participant", "day"]
        assert dataset.cortisol.index.names == ["participant", "condition", "sample"]
        assert sorted(dataset.cortisol["cortisol"]) == [1.0, 2.0]
        assert dataset.cortisol_features.index.names == ["participant", "condition", "feature"]
        assert dataset.progesterone["progesterone"].to_dict() == {"VP_05": 1.0}

    def test_macro_ap01_tsst(self, base_path, file_col):
        columns = {file_col: IDS, "condition": ["tsst", "tsst"]}
        starts = {**columns, "start_mocap_timestamp": ["2022-01-01 10:00:00", "2022-01-02 10:00:00"]}
        _write_csv(base_path / "data_tabular/_extras/mocap_start_timestamps.csv", starts)
        features = {file_col: IDS, "tsst-static-head-rot-abs-mean-x": [1.0, 2.0]}
        _write_csv(base_path / "data_tabular/movement_features/final/movement_features.csv", features)

        dataset = DATASETS["macro_tsst"](base_path)
        subset = dataset.get_subset(participant="VP_06", condition="tsst")
        assert subset.start_mocap_timestamp == pd.Timestamp("2022-01-02 10:00:00")
        assert dataset.movement_features.index.names[:2] == ["participant", "condition"]

    @pytest.mark.parametrize(
        ("name", "path"),
        [
            ("macro_prestudy", "saliva_total/processed/empkins_macro_cortisol.csv"),
            ("micro_prestudy", "saliva/processed/empkins_micro_cortisol.csv"),
            ("micro_gapvii", "data_tabular/saliva/cortisol/cleaned/cortisol_cleaned.csv"),
        ],
    )
    def test_saliva(self, base_path, file_col, name, path):
        dataset = DATASETS[name](base_path)
        ids = ["VP_105", "VP_106"]
        conditions = dataset.index["condition"].unique()
        rows = [(participant, condition, 0, 1.0) for participant in ids for condition in conditions]
        _write_csv(base_path / path, pd.DataFrame(rows, columns=[file_col, "condition", "sample", "cortisol"]))
        cortisol = dataset.get_subset(participant=ids).cortisol
        assert cortisol.index.names == ["participant", "condition", "sample"]
        assert len(cortisol) == len(rows)

    def test_vadas_time_log(self, base_path, file_col):
        data = {file_col: ["VP_05"], "day": ["U1"], "date": ["01.02., x"], "start_nilspod": ["10:00:00"]}
        _write_csv(base_path / "timelog_cleaned.csv", {**data, "start_cpt": ["10:30:00"]})
        subset = VadasDataset(base_path).get_subset(participant="VP_05", day="U1")
        assert subset.start_time_nilspod == pd.Timestamp("2024-02-01 10:00:00")
        assert subset.start_time_cpt == pd.Timestamp("2024-02-01 10:30:00")


def test_rename_keeps_other_names_and_input():
    data = pd.DataFrame({"a": [1]}, index=pd.MultiIndex.from_tuples([("VP_05", 0)], names=["subject", "sample"]))
    assert _rename_subject_to_participant(data).index.names == ["participant", "sample"]
    assert data.index.names == ["subject", "sample"]
