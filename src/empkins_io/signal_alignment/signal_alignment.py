"""Module providing functions for signal alignment.

This is useful for aligning a target signal to a reference signal.
"""

import math
from collections.abc import Callable

import numpy as np
import pandas as pd
from biopsykit.utils._datatype_validation_helper import _assert_is_dtype
from biopsykit.utils.array_handling import sanitize_input_1d
from empkins_io.utils._types import arr_t
from scipy.interpolate import interp1d
from scipy.ndimage import shift
from scipy.optimize import minimize
from scipy.signal import correlate, correlation_lags

__all__ = ["chisqr_align", "phase_align", "upsample", "signal_align"]


def chisqr_align(
    reference: arr_t,
    target: arr_t,
    roi: tuple[int, int] | None = None,
    order: int | None = 1,
    init: float | None = 0.1,
    bound: int | None = 1,
    **kwargs,  # noqa: ARG001
):
    """Align a target signal to a reference signal by minimizing the chi-squared between the two signals.

    This function aligns a target signal to a reference signal within a region of interest (ROI) by minimizing the
    chi-squared between the two signals.

    .. note::
        Depending on the shape of your signals providing a highly constrained prior is necessary when using a
        gradient based optimization technique in order to avoid local solutions.


    Parameters
    ----------
    reference : array-like
        reference signal that won't be shifted
    target : array-like
        target signal to be shifted to reference
    roi : tuple of int
        region of interest to compute chi-squared
    order : int, optional
        order of spline interpolation for shifting target signal.
        Default: 1
    init: int, optional
        initial guess to offset between the two signals.
        Default: 0.1
    bound: int, optional
        symmetric bounds for constraining the shift search around initial guess.
        Default: 1

    Returns
    -------
    float
        shift (offset) between target and reference signal

    """
    reference = sanitize_input_1d(reference)
    target = sanitize_input_1d(target)

    if len(reference) != len(target):
        raise ValueError(
            f"Both input signals need to have equal length! Got target {len(target)}, reference {len(reference)}"
        )
    if roi is None:
        roi = [0, len(reference) - 1]

    # convert to int to avoid indexing issues
    roi = slice(int(roi[0]), int(roi[1]), 1)

    # normalize ref within ROI
    reference = reference / np.mean(reference[roi])

    # define objective function: returns the array to be minimized
    def fcn2min(x):
        shifted = shift(target, x, order=order)
        shifted = shifted / np.mean(shifted[roi])
        return np.sum(((reference - shifted) ** 2)[roi])

    # set up bounds for pos/neg shifts
    minb = min([(init - bound), (init + bound)])
    maxb = max([(init - bound), (init + bound)])

    # minimize chi-squared between the two signals
    result = minimize(fcn2min, init, method="L-BFGS-B", bounds=[(minb, maxb)])

    return result.x[0]


def _check_upsample_rate(upsample_rate: int | float) -> int:
    """Validate ``upsample_rate`` (integral real number >= 1, no bool) and convert it to ``int``."""
    try:
        valid = (
            not isinstance(upsample_rate, bool | np.bool_)
            and isinstance(upsample_rate, int | float | np.integer | np.floating)
            and math.isfinite(float(upsample_rate))
            and upsample_rate >= 1
            and upsample_rate == int(upsample_rate)
        )
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"upsample_rate must be a whole number >= 1, got {upsample_rate!r}")
    return int(upsample_rate)


def phase_align(
    reference: arr_t,
    target: arr_t,
    roi: tuple[int, int] | None = None,
    upsample_rate: int | None = 100,
    **kwargs,  # noqa: ARG001
) -> float:
    """Align a target signal to a reference signal using cross-correlation.

    Cross-correlation is computed on the signals within a region of interest at a precision of
    ``1 / upsample_rate`` samples.

    .. note::
        The returned offset is given in **samples** of the input signals (not in seconds or index units). Divide it by
        the sampling rate to get seconds. If data is cross-correlated at native resolution (i.e.
        ``upsample_rate`` = 1) this function can only achieve integer precision.

    Parameters
    ----------
    reference : array-like
        reference signal that won't be shifted
    target : array-like
        target signal to be shifted to reference
    roi : tuple of int, optional
        region of interest (start, end sample) used to compute the cross-correlation or ``None`` to use the whole
        signal. Float values are converted to ``int``.
        Default: ``None``
    upsample_rate : int, optional
        factor to increase resolution of data via linear interpolation (per input sample).
        Default: 100

    Returns
    -------
    float
        shift (offset) in samples that has to be applied to ``target`` to match ``reference``. A positive value means
        that ``target`` has to be shifted towards later samples.

    Raises
    ------
    ValueError
        If ``upsample_rate`` is not a whole number >= 1, or if the signals are not one-dimensional, shorter than two
        samples, non-finite, or constant

    """
    upsample_rate = _check_upsample_rate(upsample_rate)
    # convert to int to avoid indexing issues
    selection = slice(int(roi[0]), int(roi[1])) if roi is not None else slice(None)
    ref = np.asarray(reference).squeeze()[selection]
    tar = np.asarray(target).squeeze()[selection]
    if ref.ndim != 1 or tar.ndim != 1 or min(len(ref), len(tar)) < 2:
        raise ValueError("Alignment requires one-dimensional signals with at least two samples")
    if not np.isfinite(ref).all() or not np.isfinite(tar).all() or np.ptp(ref) == 0 or np.ptp(tar) == 0:
        raise ValueError("Alignment requires finite, nonconstant signals")
    factor = upsample_rate
    # interpolate data onto a higher resolution grid (in units of samples)
    r1 = np.interp(np.arange((len(ref) - 1) * factor + 1) / factor, np.arange(len(ref)), ref)
    r2 = np.interp(np.arange((len(tar) - 1) * factor + 1) / factor, np.arange(len(tar)), tar)
    corr = correlate(r1 - r1.mean(), r2 - r2.mean())
    return float(correlation_lags(len(r1), len(r2))[np.argmax(corr)] / factor)


def upsample(
    data: pd.DataFrame | pd.Series,
    upsample_rate: int | None = 10,
    interpol_type: str | None = "cubic",
) -> pd.DataFrame:
    """Upsample input data.

    The new grid starts at the first index value of ``data`` and ends at its last index value. Between every pair of
    consecutive input samples ``upsample_rate - 1`` new samples are inserted, so the output has
    ``(len(data) - 1) * upsample_rate + 1`` samples. The original samples are retained and no extrapolation is done.

    .. note::
        ``data`` needs a finite, strictly increasing index (slight jitter in the timestamps is fine),
        either a :class:`~pandas.DatetimeIndex`, a :class:`~pandas.TimedeltaIndex`,
        or a numeric :class:`~pandas.Index` with time information in seconds.

    .. warning::
        ``upsample_rate`` is now interpreted **per input sample**. Earlier versions interpreted it per *index unit*
        (i.e., per second) and always started the grid at 1 instead of the first index value, with extrapolation.
        For an index with 1 Hz sampling rate both interpretations give the same resolution. For any other
        sampling rate the resolution of the result changes (e.g., for a 10 Hz index, ``upsample_rate=10`` formerly
        returned 1 sample per input interval and now returns 10).

    Parameters
    ----------
    data : :class:`~pandas.DataFrame` or :class:`~pandas.Series`
        data to resample
    upsample_rate : int, optional
        factor to increase resolution of data via interpolation (per input sample interval).
        Default: 10
    interpol_type : str, optional
        interpolation type passed to :func:`~scipy.interpolate.interp1d`.
        Default: "cubic"

    Returns
    -------
    :class:`~pandas.DataFrame`
        dataframe with upsampled data, indexed like the input (same index type, start, and name)

    Raises
    ------
    ValueError
        If ``data`` is not a :class:`~pandas.DataFrame` or :class:`~pandas.Series`, if ``upsample_rate`` is not a
        whole number >= 1, or if the index is not finite and strictly increasing

    """
    _assert_is_dtype(data, (pd.DataFrame, pd.Series))
    upsample_rate = _check_upsample_rate(upsample_rate)
    if len(data) < 2 or not data.index.is_monotonic_increasing or not data.index.is_unique:
        raise ValueError("Upsampling requires at least two samples and a strictly increasing index")
    if isinstance(data.index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
        x = np.asarray((data.index - data.index[0]).total_seconds())
    else:
        x = data.index.to_numpy(dtype=float) - float(data.index[0])
    if not np.isfinite(x).all():
        raise ValueError("Upsampling requires a finite index")
    x_new = np.linspace(x[0], x[-1], (len(data) - 1) * upsample_rate + 1)
    result = interp1d(x, data.to_numpy(), kind=interpol_type, axis=0, bounds_error=True)(x_new)
    if isinstance(data.index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
        index = data.index[0] + pd.to_timedelta(x_new, unit="s")
    else:
        index = pd.Index(x_new + float(data.index[0]))
    index.name = data.index.name
    columns = data.columns if isinstance(data, pd.DataFrame) else [data.name]
    return pd.DataFrame(result, index=index, columns=columns)


def signal_align(
    reference: arr_t, target: arr_t, align_func: Callable | None = None, **kwargs
) -> tuple[arr_t, arr_t, float]:
    """Align a target signal to a reference signal.

    Parameters
    ----------
    reference : array-like
        reference signal that won't be shifted
    target : array-like
        target signal to be shifted to reference
    align_func : function, optional
        function to use for alignment. Choose one of
        {:func:`empkins_io.signal_alignment.phase_align`, :func:`empkins_io.signal_alignment.chisqr_align`}.
        Default: ``None`` (corresponds to default alignment function :func:`empkins_io.signal_alignment.phase_align`)
    kwargs : dict
        additional arguments passed to the alignment function. See the function documentations for more
        information about the required arguments.

    Returns
    -------
    reference : array-like
        reference signal
    target_shift : array-like
        shifted target signal (a :class:`~pandas.Series` for Series input, a :class:`~pandas.DataFrame` for
        DataFrame input; DataFrames are shifted along the time axis only)
    float
        shift (offset) between target and reference signal in the unit returned by ``align_func`` (samples for
        :func:`~empkins_io.signal_alignment.phase_align`)

    """
    if align_func is None:
        align_func = phase_align
    shift_idx = align_func(reference, target, **kwargs)

    # shift only along the time axis (axis 0), never across columns
    target_shift = shift(target, shift=(shift_idx, 0) if np.asarray(target).ndim == 2 else shift_idx, mode="nearest")
    if isinstance(target, pd.DataFrame):
        target_shift = pd.DataFrame(target_shift, columns=target.columns, index=target.index)
    elif isinstance(target, pd.Series):
        target_shift = pd.Series(target_shift, index=target.index, name=target.name)

    return reference, target_shift, shift_idx
