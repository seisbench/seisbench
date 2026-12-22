from itertools import combinations

import numpy as np
import pandas as pd
import pytest

import seisbench.data as sbd


def make_metadata(starts, samples, rates=1, stations="AAA", networks="XX"):
    return pd.DataFrame(
        {
            "trace_start_time": pd.Timestamp("2020-01-01")
            + pd.to_timedelta(starts, unit="s"),
            "trace_npts": samples,
            "trace_sampling_rate_hz": rates,
            "station_code": stations,
            "station_network_code": networks,
        }
    )


def test_overlapping_windows_use_positions_and_keep_group_boundaries():
    metadata = make_metadata(
        [4, 0, 4, 6, 3, 4, 5],
        [2, 6, 2, 1, 1, 2, 0],
        networks=["XX", "XX", "XX", "XX", "YY", "YY", "XX"],
    )
    metadata.index = [9, 5, 5, 8, 5, 6, 4]
    original = metadata.copy()

    pairs = sbd.find_overlapping_windows(
        metadata, group_by=["station_network_code", "station_code"]
    )

    np.testing.assert_array_equal(pairs, [[1, 0], [1, 2], [0, 2]])
    pd.testing.assert_frame_equal(metadata, original)


def test_overlap_handles_mixed_time_zones_and_sampling_rates():
    metadata = make_metadata([0, 0, 0], [2, 2, 1], rates=[4, 10, 10])
    metadata["trace_start_time"] = [
        "2020-01-01T00:00:00Z",
        "2019-12-31T19:00:00.400-05:00",
        "2020-01-01T00:00:00.600",
    ]

    np.testing.assert_array_equal(
        sbd.find_overlapping_windows(metadata, group_by="station_code"), [[0, 1]]
    )


def test_overlap_on_waveform_dataset_metadata(tmp_path):
    with sbd.WaveformDataWriter(
        tmp_path / "metadata.csv", tmp_path / "waveforms.hdf5"
    ) as writer:
        writer.data_format = {
            "dimension_order": "CW",
            "component_order": "Z",
            "sampling_rate": 2,
        }
        for start in (0, 1, 3):
            writer.add_trace(
                {
                    "trace_name": str(start),
                    "trace_start_time": f"2020-01-01T00:00:0{start}",
                    "trace_npts": 4,
                    "station_code": "AAA",
                },
                np.zeros((1, 4)),
            )

    dataset = sbd.WaveformDataset(tmp_path)
    pairs = sbd.find_overlapping_windows(dataset.metadata, group_by="station_code")

    np.testing.assert_array_equal(pairs, [[0, 1]])


@pytest.mark.parametrize("starts", [[], [0, 1, 2]])
def test_empty_overlap_result_has_two_columns(starts):
    metadata = make_metadata(starts, 1)
    result = sbd.find_overlapping_windows(metadata, group_by="station_code")
    assert result.shape == (0, 2)
    assert np.issubdtype(result.dtype, np.integer)


@pytest.mark.parametrize(
    "column, value",
    [
        ("trace_start_time", None),
        ("trace_npts", -1),
        ("trace_npts", 1.5),
        ("trace_sampling_rate_hz", 0),
        ("trace_sampling_rate_hz", np.inf),
        ("station_code", None),
    ],
)
def test_invalid_overlap_metadata(column, value):
    metadata = make_metadata([0], 1)
    metadata[column] = value
    with pytest.raises(ValueError):
        sbd.find_overlapping_windows(metadata, group_by="station_code")


def test_overlap_requires_group_and_timing_columns():
    metadata = make_metadata([0], 1)
    with pytest.raises(ValueError, match="at least one"):
        sbd.find_overlapping_windows(metadata, group_by=[])
    with pytest.raises(ValueError, match="trace_npts"):
        sbd.find_overlapping_windows(
            metadata.drop(columns="trace_npts"), group_by="station_code"
        )


def test_overlap_matches_pairwise_comparison():
    rng = np.random.RandomState(73)
    starts = rng.randint(0, 40, size=80)
    samples = rng.randint(0, 14, size=80)
    stations = rng.choice(["AAA", "BBB", "CCC"], size=80)
    metadata = make_metadata(starts, samples, stations=stations)
    ends = starts + samples
    expected = {
        (left, right)
        for left, right in combinations(range(len(metadata)), 2)
        if stations[left] == stations[right]
        and max(starts[left], starts[right]) < min(ends[left], ends[right])
    }

    pairs = sbd.find_overlapping_windows(metadata, group_by="station_code")
    actual = {tuple(sorted(pair)) for pair in pairs}
    assert actual == expected
    assert len(pairs) == len(actual)
