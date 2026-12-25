"""Tests for quaternion axis labels / order and euler sequence handling in ``processing.utils.rotations``."""

import numpy as np
import pandas as pd
import pytest
from empkins_io.processing.motion_capture._base import _BaseMotionCaptureProcessor
from empkins_io.processing.motion_capture.bvh import BvhProcessor
from empkins_io.processing.motion_capture.calc import CalcProcessor
from empkins_io.processing.utils.rotations import (
    euler_to_quat,
    euler_to_quat_hierarchical,
    quat_to_euler,
    quat_to_euler_hierarchical,
    rotate_quat,
    rotate_quat_hierarchical,
)
from empkins_io.sensors.motion_capture.motion_capture_formats.bvh import BvhData
from empkins_io.sensors.motion_capture.motion_capture_formats.calc import CalcData
from scipy.spatial.transform import Rotation

N = 20


def _angles(seed=0, n=N, scale=0.8):
    return np.random.default_rng(seed).uniform(-scale, scale, size=(n, 3))


def _hier(arr, parts, channel, axes):
    """Hierarchical frame (body_part, channel, axis) with the same values for every body part."""
    cols = pd.MultiIndex.from_product([parts, [channel], list(axes)], names=["body_part", "channel", "axis"])
    return pd.DataFrame(np.tile(arr, (1, len(parts))), columns=cols)


class _Proc(_BaseMotionCaptureProcessor):
    """Minimal concrete processor to access the shared ``_filter_rotation_drift``."""

    def __init__(self, sampling_rate=60.0):
        self.sampling_rate = sampling_rate

    def filter_position_drift(self, key, filter_params=None): ...

    def filter_rotation_drift(self, key, filter_params=None): ...


class TestLabels:
    def test_euler_to_quat_labels_xyzw(self):
        euler = pd.DataFrame(_angles(), columns=list("xyz"))
        quat = euler_to_quat(euler, seq="xyz")
        assert list(quat.columns) == list("xyzw")
        assert quat.columns.name == "axis"
        np.testing.assert_allclose(quat.to_numpy(), Rotation.from_euler("xyz", euler.to_numpy()).as_quat())
        # a known rotation: 90 deg about z -> (0, 0, sin45, cos45)
        q = euler_to_quat(pd.DataFrame([[0.0, 0.0, 90.0]], columns=list("xyz")), seq="xyz", degrees=True)
        np.testing.assert_allclose(q.loc[0, ["x", "y", "z", "w"]], [0, 0, np.sqrt(0.5), np.sqrt(0.5)], atol=1e-12)
        assert q.loc[0, "w"] == pytest.approx(np.sqrt(0.5))

    def test_euler_to_quat_labels_hierarchical(self):
        euler = _hier(_angles(), ["a", "b"], "quat", "xyz")
        quat = euler_to_quat_hierarchical(euler, seq="xyz")
        assert list(quat["a"].columns.get_level_values("axis")) == list("xyzw")
        np.testing.assert_allclose(quat["b"].to_numpy(), quat["a"].to_numpy())

    @pytest.mark.parametrize("order", ["xyzw", "wxyz"])
    def test_quat_to_euler_label_order_independent(self, order):
        rot = Rotation.from_euler("yxz", _angles(1))
        q_xyzw = pd.DataFrame(rot.as_quat(), columns=list("xyzw"))
        quat = q_xyzw[list(order)]  # same quaternions, different column order (labels still correct)
        euler = quat_to_euler(quat, seq="yxz")
        np.testing.assert_allclose(euler.to_numpy(), _angles(1), atol=1e-10)
        # euler columns keep the order of the sequence (not alphabetical)
        assert list(euler.columns) == list("yxz")

    @pytest.mark.parametrize("order", ["xyzw", "wxyz"])
    def test_rotate_quat_label_order_independent(self, order):
        q = Rotation.from_euler("xyz", _angles(2))
        q_rot = Rotation.from_euler("xyz", _angles(3, scale=0.3))
        expected = ((q * q_rot.inv()) * q_rot[0]).as_quat()
        df = pd.DataFrame(q.as_quat(), columns=list("xyzw"))[list(order)]
        df_rot = pd.DataFrame(q_rot.as_quat(), columns=list("xyzw"))[list(order)]
        out = rotate_quat(df, df_rot)
        assert list(out.columns) == list(order)
        np.testing.assert_allclose(
            Rotation.from_quat(out[list("xyzw")]).as_matrix(), Rotation.from_quat(expected).as_matrix(), atol=1e-12
        )


class TestHierarchical:
    @pytest.mark.parametrize("order", ["xyzw", "wxyz"])
    @pytest.mark.parametrize("columns", [None, ["a"]])
    def test_rotate_quat_hierarchical(self, order, columns):
        q = Rotation.from_euler("xyz", _angles(4))
        q_rot = Rotation.from_euler("xyz", _angles(5, scale=0.3))
        expected = ((q * q_rot.inv()) * q_rot[0]).as_quat()  # xyzw
        data = (
            _hier(q.as_quat(), ["a", "b"], "quat", "xyzw")
            .T.groupby(level=[0, 1], sort=False)
            .apply(lambda d: d.droplevel([0, 1]).reindex(list(order)))
            .T
        )
        data_rot = (
            _hier(q_rot.as_quat(), ["a", "b"], "quat", "xyzw")
            .T.groupby(level=[0, 1], sort=False)
            .apply(lambda d: d.droplevel([0, 1]).reindex(list(order)))
            .T
        )
        data.columns = pd.MultiIndex.from_product(
            [["a", "b"], ["quat"], list(order)], names=["body_part", "channel", "axis"]
        )
        data_rot.columns = data.columns
        out = rotate_quat_hierarchical(data, data_rot, columns)
        parts = ["a"] if columns else ["a", "b"]
        assert list(out.columns.get_level_values("body_part").unique()) == parts
        for part in parts:
            assert list(out[part]["quat"].columns) == list(order)
            got = out[part]["quat"][list("xyzw")].to_numpy()
            np.testing.assert_allclose(
                Rotation.from_quat(got).as_matrix(), Rotation.from_quat(expected).as_matrix(), atol=1e-12
            )

    def test_regression_old_hierarchical_scrambled_wxyz(self):
        """Old code re-labeled the xyzw result with the input (w,x,y,z) labels => component values scrambled."""
        q = Rotation.from_euler("xyz", _angles(6))
        q_rot = Rotation.from_euler("xyz", _angles(7, scale=0.3))
        expected_xyzw = ((q * q_rot.inv()) * q_rot[0]).as_quat()
        cols = pd.MultiIndex.from_product([["a"], list("wxyz")], names=["body_part", "axis"])
        wxyz = lambda r: pd.DataFrame(r.as_quat()[:, [3, 0, 1, 2]], columns=cols)  # noqa: E731
        out = rotate_quat_hierarchical(wxyz(q), wxyz(q_rot))
        out_wxyz = out["a"][list("wxyz")].to_numpy()
        # new behaviour: label "w" holds the scalar part
        np.testing.assert_allclose(np.abs(out_wxyz[:, 0]), np.abs(expected_xyzw[:, 3]), atol=1e-12)
        # Old behaviour (main 458adec), for illustration only: the xyzw result was written 1:1 under the (w,x,y,z)
        # labels, i.e., the "w" column held the x component instead of the scalar part.
        np.testing.assert_allclose(
            Rotation.from_quat(out[["a"]].droplevel(0, axis=1)[list("xyzw")]).as_matrix(),
            Rotation.from_quat(expected_xyzw).as_matrix(),
            atol=1e-12,
        )

    def test_columns_none_does_not_crash(self):
        q = Rotation.from_euler("xyz", _angles(8)).as_quat()
        data = _hier(q, ["a", "b"], "quat", "xyzw")
        out = rotate_quat_hierarchical(data, data, columns=None)
        assert out.shape == data.shape


class TestErrors:
    def test_missing_axis_labels_raise(self):
        q = pd.DataFrame(Rotation.from_euler("xyz", _angles(9)).as_quat(), columns=["q0", "q1", "q2", "q3"])
        with pytest.raises(ValueError, match=r"labeled"):
            quat_to_euler(q)
        with pytest.raises(ValueError, match=r"labeled"):
            rotate_quat(q, q)

    def test_missing_axis_labels_hierarchical_raise(self):
        q = _hier(Rotation.from_euler("xyz", _angles(9)).as_quat(), ["a"], "quat", ["q0", "q1", "q2", "q3"])
        with pytest.raises(ValueError, match=r"labeled"):
            quat_to_euler_hierarchical(q)
        with pytest.raises(ValueError, match=r"labeled"):
            rotate_quat_hierarchical(q, q)


class TestRoundTripWithoutFilter:
    @pytest.mark.parametrize("seq", ["yxz", "xyz", "zxy"])
    def test_base_roundtrip_identity(self, seq):
        angles = _angles(10)
        euler = _hier(angles, ["a", "b"], "quat", seq)  # euler columns in sequence order
        out, drift = _Proc()._filter_rotation_drift(euler, [], to_euler=False)
        assert drift is None
        expected = Rotation.from_euler(seq, angles).as_quat()
        got = out["a"]["quat"][list("xyzw")].to_numpy()
        np.testing.assert_allclose(
            Rotation.from_quat(got).as_matrix(), Rotation.from_quat(expected).as_matrix(), atol=1e-12
        )

    def test_bvh_like_roundtrip_degrees(self):
        angles = _angles(11)
        euler = _hier(angles, ["a"], "rot", "yxz")
        out, _ = _Proc()._filter_rotation_drift(euler, [], to_euler=True)
        np.testing.assert_allclose(np.deg2rad(out["a"]["rot"][list("yxz")].to_numpy()), angles, atol=1e-10)

    def test_calc_roundtrip_without_filter(self):

        proc = CalcProcessor.__new__(CalcProcessor)
        proc.sampling_rate = 60.0
        angles = _angles(12)
        quat_xyzw = Rotation.from_euler("yxz", angles).as_quat()
        cols = pd.MultiIndex.from_product([["a", "b"], ["quat"], list("wxyz")], names=["body_part", "channel", "axis"])
        data = pd.DataFrame(np.tile(quat_xyzw[:, [3, 0, 1, 2]], (1, 2)), columns=cols)
        fake = CalcData.__new__(CalcData)
        fake.data = data.copy()
        proc.data_dict = {"raw": fake}
        res = proc.filter_rotation_drift("raw", filter_params=None)
        got = res.data["a"]["quat"][list("xyzw")].to_numpy()
        # identical up to sign (q == -q) and unwrap/euler round trip tolerance
        np.testing.assert_allclose(
            Rotation.from_quat(got).as_matrix(), Rotation.from_euler("yxz", angles).as_matrix(), atol=1e-10
        )
        np.testing.assert_allclose(
            res.data["a"]["quat"].to_numpy(),
            data["a"]["quat"].to_numpy()
            * np.sign(res.data["a"]["quat"]["w"].to_numpy())[:, None]
            * np.sign(data["a"]["quat"]["w"].to_numpy())[:, None],
            atol=1e-10,
        )


def test_calc_filter_rotation_drift_pinned_values_before_after():
    """Pinned example: CalcProcessor.filter_rotation_drift without filter must be the identity on the quaternions.

    Before the fix (main @ 458adec) the first frame of this input (w, x, y, z = 0.956937, -0.132431, 0.119647,
    0.228949) came out as (-0.132431, 0.119647, 0.257859, 0.949555), i.e., wrong euler sequence ("xyz" instead of
    "yxz") and xyzw values written under w,x,y,z labels.
    """

    quat_xyzw = Rotation.from_euler("yxz", [[0.3, -0.2, 0.5], [0.31, -0.19, 0.52]]).as_quat()
    cols = pd.MultiIndex.from_product([["a"], ["quat"], list("wxyz")], names=["body_part", "channel", "axis"])
    data = pd.DataFrame(quat_xyzw[:, [3, 0, 1, 2]], columns=cols)
    proc = CalcProcessor.__new__(CalcProcessor)
    proc.sampling_rate = 60.0
    calc = CalcData.__new__(CalcData)
    calc.data = data.copy()
    proc.data_dict = {"raw": calc}

    res = proc.filter_rotation_drift("raw", filter_params=None).data
    np.testing.assert_allclose(res.iloc[0].to_numpy(), [0.956937, -0.132431, 0.119647, 0.228949], atol=1e-6)
    old_first_frame = np.array([-0.132431, 0.119647, 0.257859, 0.949555])
    assert np.abs(old_first_frame - data.iloc[0].to_numpy()).max() > 0.7
    np.testing.assert_allclose(res.to_numpy(), data.to_numpy(), atol=1e-12)


# generated with main @ 458adec (before the quaternion fix), rows = frames 0, 100, 300, 599
BVH_EXPECTED_WITH_FILTER = [
    [-0.0, 0.0, 0.0, 25.24413, 9.588511, -0.0],
    [-23.669971, 0.056401, -0.631742, -23.819012, 10.627715, 0.296393],
    [6.361278, -2.274586, -1.420752, 32.505027, 7.386582, 0.049303],
    [10.166465, -7.135183, -3.819334, 35.372369, 1.649658, -0.648928],
]


class TestEulerColumnOrder:
    def test_euler_to_quat_permuted_labels_raise(self):
        euler = pd.DataFrame(_angles(13), columns=list("xyz"))
        with pytest.raises(ValueError, match=r"do not match seq 'yxz'"):
            euler_to_quat(euler, seq="yxz")
        # same data labeled in the order of the sequence works and equals scipy
        angles = _angles(13)
        quat = euler_to_quat(pd.DataFrame(angles, columns=list("yxz")), seq="yxz")
        np.testing.assert_allclose(quat.to_numpy(), Rotation.from_euler("yxz", angles).as_quat(), atol=1e-12)

    def test_euler_to_quat_hierarchical_permuted_labels_raise(self):
        angles = _angles(14)
        with pytest.raises(ValueError, match=r"do not match seq 'yxz'"):
            euler_to_quat_hierarchical(_hier(angles, ["a"], "quat", "xyz"), seq="yxz")
        quat = euler_to_quat_hierarchical(_hier(angles, ["a"], "quat", "yxz"), seq="yxz")
        np.testing.assert_allclose(
            quat["a"]["quat"].to_numpy(), Rotation.from_euler("yxz", angles).as_quat(), atol=1e-12
        )

    def test_euler_to_quat_labels_case_insensitive(self):
        angles = _angles(16)
        quat = euler_to_quat(pd.DataFrame(angles, columns=list("YXZ")), seq="yxz")
        np.testing.assert_allclose(quat.to_numpy(), Rotation.from_euler("yxz", angles).as_quat(), atol=1e-12)

    @pytest.mark.parametrize("labels", [["x", "y", "q"], ["x", "y"], ["rx", "ry", "rz"]])
    def test_euler_to_quat_label_mismatch_raises(self, labels):
        euler = pd.DataFrame(_angles(15)[:, : len(labels)], columns=labels)
        with pytest.raises(ValueError, match=r"do not match"):
            euler_to_quat(euler, seq="xyz")

    def test_euler_to_quat_repeated_axis_is_positional(self):
        angles = _angles(17)
        quat = euler_to_quat(pd.DataFrame(angles, columns=["a", "b", "c"]), seq="zxz")
        np.testing.assert_allclose(quat.to_numpy(), Rotation.from_euler("zxz", angles).as_quat(), atol=1e-12)


def _synthetic_drift_data():
    """Static pose x oscillation x slow global yaw drift (90 deg in 100 s) as Calc-style quaternion data."""
    n, fs = 6000, 60.0
    t = np.arange(n) / fs
    pose = Rotation.from_euler("YXZ", [0.7, -0.4, 1.2])
    osc = Rotation.from_euler(
        "YXZ",
        np.c_[
            0.1 * np.sin(2 * np.pi * 0.5 * t), 0.08 * np.sin(2 * np.pi * 0.7 * t), 0.05 * np.sin(2 * np.pi * 1.1 * t)
        ],
    )
    drift = Rotation.from_euler("Y", np.linspace(0, np.deg2rad(90), n)[:, None])
    measured = drift * pose * osc
    target = drift[0] * pose * osc
    cols = pd.MultiIndex.from_product([["Hips"], ["quat"], list("wxyz")], names=["body_part", "channel", "axis"])
    data = pd.DataFrame(measured.as_quat()[:, [3, 0, 1, 2]], columns=cols, index=t)
    return data, measured, target, fs


def _calc_processor(data, fs):
    proc = CalcProcessor.__new__(CalcProcessor)
    proc.sampling_rate = fs
    calc = CalcData.__new__(CalcData)
    calc.data = data.copy()
    proc.data_dict = {"raw": calc}
    return proc


def test_calc_filter_rotation_drift_removes_drift():
    """With an active filter the residual error w.r.t. the drift-free pose must be small (main: median ~99 deg)."""
    data, measured, target, fs = _synthetic_drift_data()
    out = _calc_processor(data, fs).filter_rotation_drift("raw", [{"N": 1, "Wn": 0.01}]).data
    result = Rotation.from_quat(out["Hips"]["quat"][list("xyzw")].to_numpy())
    edge = slice(600, -600)  # ignore filter edge effects
    err_raw = np.rad2deg((measured.inv() * target).magnitude())[edge]
    err_out = np.rad2deg((result.inv() * target).magnitude())[edge]
    assert np.median(err_raw) == pytest.approx(45.0, abs=0.5)  # raw drift
    assert np.median(err_out) < 8
    assert err_out.max() < 15


def test_bvh_filter_rotation_drift_pinned_with_filter():
    """BVH pipeline is unchanged by the quaternion fix: values generated on main 458adec (with active filter)."""
    n, fs = 600, 60.0
    t = np.arange(n) / fs
    parts = ["Hips", "Spine"]
    cols = pd.MultiIndex.from_product([parts, ["rot"], list("yxz")], names=["body_part", "channel", "axis"])
    vals = []
    for i, _ in enumerate(parts):
        vals += [
            30 * np.sin(2 * np.pi * 0.4 * t + i) + t * 3,
            20 * np.sin(2 * np.pi * 0.6 * t + 0.5 * i),
            15 * np.sin(2 * np.pi * 0.9 * t) + 0.5 * t * (i + 1),
        ]
    data = pd.DataFrame(np.array(vals).T, columns=cols, index=t)
    proc = BvhProcessor.__new__(BvhProcessor)
    proc.sampling_rate = fs
    bvh = BvhData.__new__(BvhData)
    bvh.data = data.copy()
    proc.data_dict = {"raw": bvh}
    out = proc.filter_rotation_drift("raw", [{"N": 1, "Wn": 0.01}]).data
    expected = BVH_EXPECTED_WITH_FILTER
    np.testing.assert_allclose(out.iloc[[0, 100, 300, 599]].to_numpy(), expected, atol=1e-5)
