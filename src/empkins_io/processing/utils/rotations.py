from collections.abc import Sequence

import numpy as np
import pandas as pd
from biopsykit.utils._datatype_validation_helper import _assert_has_column_multiindex
from scipy.spatial.transform import Rotation


def euler_to_quat_hierarchical(
    data: pd.DataFrame,
    columns: Sequence[str] | None = None,
    seq: str | None = "xyz",
    degrees: bool | None = False,
) -> pd.DataFrame:
    """Convert rotation data in a hierarchical dataframe from euler angles to quaternions.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        dataframe with rotation data in euler angles. Dataframe must be hierarchical, i.e., must have columns as
        :class:`~pandas.MultiIndex` where the lowest level contains the euler angles.
    columns : list of str, optional
        list of columns if only specific columns should be transformed to quaternions or ``None`` to
        transform all columns.
        Default: ``None``
    seq : str
        Specifies sequence of axes for rotations. Up to 3 characters
        belonging to the set {'X', 'Y', 'Z'} for intrinsic rotations, or
        {'x', 'y', 'z'} for extrinsic rotations. Extrinsic and intrinsic
        rotations cannot be mixed in one function call.
        Default: "xyz"
    degrees : bool, optional
        If ``True``, then the given angles are assumed to be in degrees.
        Default: ``False``.

    Returns
    -------
    :class:`~pd.DataFrame`
        dataframe with rotation data transformed to quaternions. Either all columns of ``data`` or only the columns
        specified by ``columns``.

    """
    _assert_has_column_multiindex(data, nlevels=2, nlevels_atleast=True)
    if columns is None:
        columns = data.columns.get_level_values(level=0).unique()

    rot_quat_total = {}
    for col in columns:
        rot_quat_total[col] = euler_to_quat(data[col], seq=seq, degrees=degrees)
    return pd.concat(rot_quat_total, axis=1, names=[data.columns.names[0]])


def euler_to_quat(data: pd.DataFrame, seq: str | None = "xyz", degrees: bool | None = False):
    """Convert rotation data from euler angles to quaternions.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        dataframe with rotation data in euler angles. The columns (last level) must be labeled exactly like
        ``seq`` (same order, case-insensitive), e.g., ``y``, ``x``, ``z`` for ``seq="yxz"``. Columns are *not*
        reordered. For sequences with a repeated axis (e.g., ``"zxz"``) the labels are not checked and the columns
        are used by position.
    seq : str
        Specifies sequence of axes for rotations. Up to 3 characters
        belonging to the set {'X', 'Y', 'Z'} for intrinsic rotations, or
        {'x', 'y', 'z'} for extrinsic rotations. Extrinsic and intrinsic
        rotations cannot be mixed in one function call.
        Default: "xyz"
    degrees : bool, optional
        If ``True``, then the given angles are assumed to be in degrees.
        Default: ``False``.

    Returns
    -------
    :class:`~pd.DataFrame`
        dataframe with rotation data transformed to quaternions. The columns are labeled in the order returned by
        :meth:`scipy.spatial.transform.Rotation.as_quat`, i.e., ``x``, ``y``, ``z``, ``w``.

    Raises
    ------
    ValueError
        if the column labels of ``data`` do not match ``seq`` (labels outside x/y/z or a different order).

    """
    rot_euler = Rotation.from_euler(seq, _get_euler_in_seq_order(data, seq), degrees=degrees)
    rot_quat = rot_euler.as_quat()
    # scipy returns quaternions in scalar-last order (x, y, z, w) => label the columns accordingly
    columns = _get_cols_multiindex(data, list(_QUAT_AXES))
    return pd.DataFrame(data=rot_quat, columns=columns, index=data.index)


def quat_to_euler_hierarchical(
    data: pd.DataFrame,
    columns: Sequence[str] | None = None,
    seq: str | None = "xyz",
    degrees: bool | None = False,
) -> pd.DataFrame:
    """Convert rotation data from quaternions to euler angles.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        dataframe with rotation data in quaternions. Dataframe must be hierarchical, i.e., must have columns as
        :class:`~pandas.MultiIndex` where the lowest level contains quaternion axes.
    columns : list of str, optional
        list of columns if only specific columns should be transformed to euler angles or ``None`` to
        transform all columns.
        Default: ``None``
    seq : str
        Specifies sequence of axes for rotations. Up to 3 characters
        belonging to the set {'X', 'Y', 'Z'} for intrinsic rotations, or
        {'x', 'y', 'z'} for extrinsic rotations. Extrinsic and intrinsic
        rotations cannot be mixed in one function call.
        Default: "xyz"
    degrees : bool, optional
        Returned angles are in degrees if this flag is ``True``, otherwise they are in radians.
        Default: ``False``.

    Returns
    -------
    :class:`~pd.DataFrame`
        dataframe with rotation data transformed to euler angles. Either all columns of ``data`` or only the columns
        specified by ``columns``.

    """
    if columns is None:
        columns = data.columns.get_level_values(level=0).unique()

    rot_euler_total = {}
    for col in columns:
        rot_euler_total[col] = quat_to_euler(data[col], seq=seq, degrees=degrees)
    return pd.concat(rot_euler_total, axis=1, names=[data.columns.names[0]])


def quat_to_euler(data: pd.DataFrame, seq: str | None = "xyz", degrees: bool | None = False):
    """Convert rotation data from quaternions to euler angles.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        dataframe with rotation data in quaternions.
    seq : str
        Specifies sequence of axes for rotations. Up to 3 characters
        belonging to the set {'X', 'Y', 'Z'} for intrinsic rotations, or
        {'x', 'y', 'z'} for extrinsic rotations. Extrinsic and intrinsic
        rotations cannot be mixed in one function call.
        Default: "xyz"
    degrees : bool, optional
        Returned angles are in degrees if this flag is ``True``, otherwise they are in radians.
        Default: ``False``.

    Returns
    -------
    :class:`~pd.DataFrame`
        dataframe with rotation data transformed to euler angles. The columns are in the order of ``seq``.

    Raises
    ------
    ValueError
        if the quaternion axes ``x``, ``y``, ``z``, ``w`` are not (uniquely) labeled in the last column level.

    """
    rot_quat = Rotation.from_quat(_get_quat_xyzw(data))
    rot_euler = rot_quat.as_euler(seq, degrees=degrees)
    # keep the order of the rotation sequence: the euler angle columns are *not* sorted alphabetically because the
    # column order is the only place where the rotation sequence is encoded
    columns = _get_cols_multiindex(data, list(seq))
    return pd.DataFrame(data=rot_euler, columns=columns, index=data.index)


def rotate_quat_hierarchical(
    data: pd.DataFrame, data_rot: pd.DataFrame, columns: Sequence[str] | None = None
) -> pd.DataFrame:
    """Rotate a series of quaternions with rotation quaternion data in a hierarchical dataframe.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        dataframe with rotation data in quaternions. Dataframe must be hierarchical, i.e., must have columns as
        :class:`~pandas.MultiIndex` where the lowest level contains the quaternions.
    data_rot : :class:`~pandas.DataFrame`
        dataframe with quaternions used to rotate the quaternions in ``data``. Dataframe must be hierarchical, i.e.,
        must have columns as :class:`~pandas.MultiIndex` where the lowest level contains the quaternions.
    columns : list of str, optional
        list of columns if only specific columns should be rotated or ``None`` to rotate all columns.
        Default: ``None``

    Returns
    -------
    :class:`~pd.DataFrame`
        dataframe with rotated quaternion data in the same column layout (labels and order) as ``data``. Either all
        columns of ``data`` or only the columns specified by ``columns``.

    Raises
    ------
    ValueError
        if the quaternion axes ``x``, ``y``, ``z``, ``w`` are not (uniquely) labeled in the last column level.

    """
    if columns is None:
        columns = data.columns.get_level_values(level=0).unique()
    data_out = {}

    for col in columns:
        data_out[col] = rotate_quat(data[col], data_rot[col])
    return pd.concat(data_out, names=[data.columns.names[0]], axis=1)


def rotate_quat(data: pd.DataFrame, data_rot: pd.DataFrame) -> pd.DataFrame:
    """Rotate a series of quaternions with rotation quaternion data.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        dataframe with rotation data in quaternions.
    data_rot : :class:`~pandas.DataFrame`
        dataframe with quaternions used to rotate the quaternions in ``data``.

    Returns
    -------
    :class:`~pd.DataFrame`
        dataframe with rotated quaternion data in the same column layout (labels and order) as ``data``.

    Raises
    ------
    ValueError
        if the quaternion axes ``x``, ``y``, ``z``, ``w`` are not (uniquely) labeled in the last column level.

    """
    # get quaternions of data and rotation quaternions (columns are sorted by label to scalar-last order first)
    data_quat = Rotation.from_quat(_get_quat_xyzw(data))
    rot_quat = Rotation.from_quat(_get_quat_xyzw(data_rot))
    # save the initial quaternion
    start_quat = rot_quat[0]
    # get inverse rotation quaternion
    rot_quat_inv = rot_quat.inv()
    # multiply the original data by the inverse of the rotation quaternion
    corr_quat = data_quat * rot_quat_inv
    # multiply by initial quaternion
    corr_quat_out = corr_quat * start_quat
    # as_quat() is in (x, y, z, w) order => bring it back to the column order of the input
    order = [_QUAT_AXES.index(axis) for axis in _quat_axis_labels(data)]
    return pd.DataFrame(corr_quat_out.as_quat()[:, order], index=data.index, columns=data.columns)


_QUAT_AXES = "xyzw"


def _quat_axis_labels(data: pd.DataFrame) -> list[str]:
    labels = list(data.columns.get_level_values(-1))
    if len(labels) != len(_QUAT_AXES) or sorted(labels) != sorted(_QUAT_AXES):
        raise ValueError(
            f"Quaternion data must have exactly four columns labeled {list(_QUAT_AXES)} in the last column level, "
            f"got {labels}. Rename the columns first (e.g., 'q0'..'q3' to the corresponding axis labels)."
        )
    return labels


def _get_euler_in_seq_order(data: pd.DataFrame, seq: str) -> np.ndarray:
    """Validate that the euler columns are labeled exactly like ``seq`` (same order) and return them as array."""
    axes = list(seq.lower())
    if len(set(axes)) != len(axes):
        # proper euler angles (e.g., "zxz") cannot be validated by label => positional
        return data.to_numpy()
    raw_labels = list(data.columns.get_level_values(-1))
    if [str(label).lower() for label in raw_labels] != axes:
        msg = f"Euler angle columns {raw_labels} do not match seq '{seq}'. "
        if sorted(str(label).lower() for label in raw_labels) == sorted(axes):
            msg += f"Pass seq='{''.join(map(str, raw_labels))}' (if the columns are in the order of the rotation "
            msg += "sequence) or reorder the columns."
        else:
            msg += "The column labels must be x, y, z in the order of the rotation sequence."
        raise ValueError(msg)
    return data.to_numpy()


def _get_quat_xyzw(data: pd.DataFrame) -> np.ndarray:
    """Return the quaternion values as array in scalar-last order (x, y, z, w), sorted by the axis labels."""
    labels = _quat_axis_labels(data)
    return data.to_numpy()[:, [labels.index(axis) for axis in _QUAT_AXES]]


def _get_cols_multiindex(data, axis_cols):
    if data.columns.nlevels > 1:
        col_vals = data.columns.droplevel(-1)
        col_list = [list(col_vals.get_level_values(col).unique()) for col in col_vals.names]
        return pd.MultiIndex.from_product([*col_list, axis_cols], names=[*list(col_vals.names), "axis"])
    return pd.Index(axis_cols, name="axis")
