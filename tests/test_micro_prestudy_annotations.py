import pandas as pd
import pytest
from empkins_io.datasets.d03.micro_prestudy.helper import extract_annotated_data, load_annotations


@pytest.fixture
def annotation_file(tmp_path):
    # unsorted on purpose; the second and third annotation are directly adjacent
    annotations = pd.DataFrame(
        {
            "start_time": ["2021-07-01 10:00:20", "2021-07-01 10:00:05", "2021-07-01 10:00:25"],
            "end_time": ["2021-07-01 10:00:25", "2021-07-01 10:00:10", "2021-07-01 10:00:30"],
            "description": ["Talking", "Silent", "Saliva Sample"],
        }
    )
    path = tmp_path / "annotations_pre.csv"
    annotations.to_csv(path)
    return path


def test_load_annotations_clean_returns_gaps_between_annotations(annotation_file):
    clean = load_annotations(annotation_file, "clean")

    assert list(clean.columns) == ["start_time", "end_time"]
    assert clean.to_numpy().tolist() == [
        ["2021-07-01 00:00:00", "2021-07-01 10:00:05"],
        ["2021-07-01 10:00:10", "2021-07-01 10:00:20"],
        ["2021-07-01 10:00:30", "2021-07-01 23:59:59.999999"],
    ]


def test_clean_annotations_extract_only_unannotated_data(annotation_file):
    index = pd.date_range("2021-07-01 10:00:00", periods=41, freq="s", tz="CET")
    data = pd.DataFrame({"ecg": range(41)}, index=index)

    segments = extract_annotated_data(data, load_annotations(annotation_file, "clean"))

    assert [(s["ecg"].iloc[0], s["ecg"].iloc[-1]) for s in segments] == [(0, 5), (10, 20), (30, 40)]
