import numpy as np
import pandas as pd


def find_overlapping_windows(metadata, *, group_by):
    """
    Find overlapping trace windows within groups in waveform metadata.

    Windows are half-open intervals from `trace_start_time` through
    `trace_start_time + trace_npts / trace_sampling_rate_hz`. Adjacent
    windows and traces with zero samples do not overlap. Times without a
    time zone are interpreted as UTC, and durations are rounded to the
    nearest nanosecond.

    :param metadata: Trace metadata, for example a dataset's `metadata` DataFrame.
        Each row must have a start time, a nonnegative integer sample count,
        a positive sampling rate, and values for the grouping columns.
    :param group_by: Column name or sequence of column names identifying
        traces to compare, for example `["station_network_code", "station_code"]`.
        Include a location or channel column to compare those separately.
    :return: Integer array of row-position pairs, with shape `(n, 2)`.
        Use `metadata.iloc` to look up the rows. Within each pair the earlier
        start comes first, with ties resolved by the input row order.
    """
    group_columns = [group_by] if isinstance(group_by, str) else list(group_by)
    if not group_columns:
        raise ValueError("group_by must contain at least one column")
    time_columns = ["trace_start_time", "trace_npts", "trace_sampling_rate_hz"]
    missing = set(group_columns + time_columns).difference(metadata.columns)
    if missing:
        raise ValueError(f"Missing metadata columns: {', '.join(sorted(missing))}")
    if metadata[group_columns].isna().any().any():
        raise ValueError("Grouping columns must not contain missing values")

    starts = [pd.Timestamp(value).value for value in metadata["trace_start_time"]]
    if pd.NaT.value in starts:
        raise ValueError("trace_start_time must not contain missing values")

    samples = metadata["trace_npts"].to_numpy(dtype=float, na_value=np.nan)
    if not np.all(
        np.isfinite(samples) & (samples >= 0) & (samples == np.floor(samples))
    ):
        raise ValueError("trace_npts must be nonnegative integers")
    rates = metadata["trace_sampling_rate_hz"].to_numpy(dtype=float, na_value=np.nan)
    if not np.all(np.isfinite(rates) & (rates > 0)):
        raise ValueError("trace_sampling_rate_hz must be positive and finite")
    with np.errstate(over="ignore"):
        durations = samples / rates * 1e9
    if not np.all(np.isfinite(durations)):
        raise ValueError("Trace durations must be finite")
    ends = [start + round(duration) for start, duration in zip(starts, durations)]

    groups = metadata.groupby(group_columns, sort=False, observed=True).indices.values()
    return np.fromiter(_overlap_indices(starts, ends, groups), dtype=np.intp).reshape(
        -1, 2
    )


def _overlap_indices(starts, ends, groups):
    for group in groups:
        active = []
        for position in sorted(group, key=starts.__getitem__):
            start = starts[position]
            end = ends[position]
            if end == start:
                continue
            active = [(index, stop) for index, stop in active if stop > start]
            for index, _ in active:
                yield index
                yield position
            active.append((position, end))
