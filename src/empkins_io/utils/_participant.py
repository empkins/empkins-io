"""Helpers for the ``participant`` index column of datasets and tabular data."""

import warnings
from collections.abc import Sequence

import pandas as pd

from empkins_io.utils._types import path_t


def _rename_subject_to_participant(data: pd.DataFrame) -> pd.DataFrame:
    """Rename the column or index level ``subject`` of tabular data to ``participant``.

    The tabular data files of several studies use ``subject``, whereas the index column of all datasets is
    ``participant``. Data that already use ``participant`` are returned unchanged.

    Parameters
    ----------
    data : :class:`~pandas.DataFrame`
        data loaded from file

    Returns
    -------
    :class:`~pandas.DataFrame`
        data with participant IDs in the column or index level ``participant``

    """
    if "participant" in data.columns or "participant" in data.index.names:
        return data
    data = data.rename(columns={"subject": "participant"})
    data.index = data.index.set_names(["participant" if name == "subject" else name for name in data.index.names])
    return data


def _load_participant_csv(file_path: path_t, index_cols: Sequence[str] | None = None) -> pd.DataFrame:
    """Load long-format data (as ``biopsykit.io.load_long_format_csv``) with participant IDs named ``participant``."""
    data = _rename_subject_to_participant(pd.read_csv(file_path))
    return data.set_index(list(data.columns[:-1]) if index_cols is None else index_cols)


class _DeprecatedSubjectMixin:
    """Provide the former ``subject`` property of datasets as deprecated alias of ``participant``."""

    @property
    def subject(self) -> str:
        """Deprecated alias of ``participant``."""
        warnings.warn(
            "`subject` is deprecated and will be removed in a future version, use `participant` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.participant
