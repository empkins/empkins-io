import pandas as pd
from biopsykit.utils._datatype_validation_helper import _assert_is_dtype

__all__ = ["cut_data_to_overlap"]


def cut_data_to_overlap(
    reference: pd.DataFrame,
    target: pd.DataFrame,
    ignore_date: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cut target data and simultaneously collected reference data to overlapping regions according to their time axis.

    Two modes are available:

    * ``ignore_date=False`` (default): the *absolute* timestamps (date and time of day) of both indices are compared.
      The overlap is ``[max(first timestamps), min(last timestamps)]``. Recordings on different days do not
      overlap, and recordings that span midnight are handled correctly.
    * ``ignore_date=True``: only the *time of day* is compared and the date is ignored. This is meant for devices
      with a wrong date setting. The wall-clock time of day is compared in the timezone of ``reference``; if both
      indices are timezone-aware, ``target`` is converted to that timezone first (both frames need a timezone or none).
      Recordings that span midnight are not supported in this mode. Earlier versions converted tz-aware indices to
      Europe/Berlin first, which gave empty or wrong results for non-Berlin timezones and raised on DST transitions
      for naive indices. For Europe/Berlin/CET data the result is unchanged.

    .. note::
        Both dataframes are expected to have a :class:`~pandas.DatetimeIndex` with absolute time information.
        If the dataframes do not overlap, two empty dataframes will be returned.

    Parameters
    ----------
    reference : :class:`~pandas.DataFrame`
        dataframe with reference data
    target : :class:`~pandas.DataFrame`
        dataframe with target data, typically radar data
    ignore_date : bool, optional
        ``True`` to compare only the time of day and ignore the date, ``False`` to compare absolute timestamps.
        Default: ``False``

    Returns
    -------
    reference : :class:`~pandas.DataFrame`
        reference data cut to overlapping region
    target : :class:`~pandas.DataFrame`
        aligned target cut to overlapping region

    Raises
    ------
    ValueError
        If only one of the two indices is timezone-aware

    """
    _assert_is_dtype(reference.index, pd.DatetimeIndex)
    _assert_is_dtype(target.index, pd.DatetimeIndex)
    if (reference.index.tz is None) != (target.index.tz is None):
        raise ValueError("Both indices must be timezone-aware or both timezone-naive")
    if reference.empty or target.empty:
        return reference.iloc[:0].copy(), target.iloc[:0].copy()

    if ignore_date:
        if reference.index.tz is not None:
            target = target.tz_convert(reference.index.tz)
        # wall-clock time of day in the timezone of the respective index
        start_idx = max(target.index[0].time(), reference.index[0].time())
        end_idx = min(target.index[-1].time(), reference.index[-1].time())
        if start_idx > end_idx:
            return reference.iloc[:0].copy(), target.iloc[:0].copy()
        return reference.between_time(start_idx, end_idx).copy(), target.between_time(start_idx, end_idx).copy()

    start = max(reference.index.min(), target.index.min())
    end = min(reference.index.max(), target.index.max())
    return (
        reference.loc[(reference.index >= start) & (reference.index <= end)].copy(),
        target.loc[(target.index >= start) & (target.index <= end)].copy(),
    )
