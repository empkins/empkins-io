import pandas as pd
import pytest
from empkins_io.datasets.d03.macro_ap03 import MacroBaseDataset

NO_EXCLUSIONS = {
    "exclude_irregular_mocap_data": False,
    "exclude_without_mocap": False,
    "exclude_without_zebris": False,
    "exclude_skipped_numbers": False,
    "exclude_without_body_audio": False,
    "exclude_without_body_video": False,
    "exclude_discontinuous_body_video": False,
    "exclude_truncated_body_video": False,
    "exclude_shorter_phases_body_video": False,
    "exclude_dropped_out_participants": False,
}


@pytest.fixture
def base_path(tmp_path):
    pd.DataFrame({"participant": ["VP_001", "VP_002"]}).to_csv(tmp_path / "overview_dataset.csv", index=False)
    (tmp_path / "timelogs").mkdir()
    rows = []
    for subject in ["VP_001", "VP_002"]:
        for condition in ["ftsst", "tsst"]:
            tag = f"{subject[-1]}{condition[0]}"
            rows.append(
                {
                    "subject": subject,
                    "condition": condition,
                    "start_talk": f"00:0{tag[0]}:10",
                    "end_talk": f"00:0{tag[0]}:20",
                    "start_math": f"00:0{tag[0]}:30",
                    "end_math": f"00:0{tag[0]}:40.5",
                }
            )
    pd.DataFrame(rows).to_excel(tmp_path / "timelogs" / "converted_body_labels_macro2.xlsx", index=False)
    return tmp_path


def _dataset(base_path, **kwargs):
    return MacroBaseDataset(base_path, use_cache=False, verbose=False, **NO_EXCLUSIONS, **kwargs)


def test_cut_times_without_phases(base_path):
    ds = _dataset(base_path, use_phases=False).get_subset(participant="VP_001", condition="tsst")
    # start of "talk" and end of "math", unchanged strings from the timelog
    assert ds.body_video_cut_times == ("00:01:10", "00:01:40.5")
    assert all(isinstance(t, str) for t in ds.body_video_cut_times)


@pytest.mark.parametrize(
    ("phase", "expected"), [("talk", ("00:02:10", "00:02:20")), ("math", ("00:02:30", "00:02:40.5"))]
)
def test_cut_times_with_phases(base_path, phase, expected):
    ds = _dataset(base_path, use_phases=True).get_subset(participant="VP_002", condition="tsst", phase=phase)
    assert ds.body_video_cut_times == expected


def test_cut_times_match_phase_timelog(base_path):
    ds = _dataset(base_path, use_phases=False).get_subset(participant="VP_001", condition="ftsst")
    timelog = ds.phase_timelog_body
    assert ds.body_video_cut_times == (timelog["talk"]["start"].iloc[0], timelog["math"]["end"].iloc[0])


def test_cut_times_multiple_participants_raises(base_path):
    ds = _dataset(base_path, use_phases=False)
    with pytest.raises(ValueError, match="Body video cutting requires a single recording"):
        _ = ds.body_video_cut_times
    ds = ds.get_subset(condition="tsst")
    with pytest.raises(ValueError, match="Body video cutting requires a single recording"):
        _ = ds.body_video_cut_times


def test_cut_times_with_phases_without_phase_filter_raises(base_path):
    ds = _dataset(base_path, use_phases=True).get_subset(participant="VP_001", condition="tsst")
    with pytest.raises(ValueError, match="specific phase"):
        _ = ds.body_video_cut_times
