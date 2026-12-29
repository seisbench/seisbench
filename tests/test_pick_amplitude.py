import numpy as np
import pytest
from obspy import Trace, UTCDateTime

import seisbench.util as sbu


@pytest.fixture
def trace():
    return Trace(
        data=np.array([0, 20, -2, 4, -7, 3, 90, 0], dtype=float),
        header={
            "starttime": UTCDateTime(2024, 1, 1),
            "sampling_rate": 10.0,
            "network": "XX",
            "station": "A",
            "location": "00",
            "channel": "HHZ",
        },
    )


def test_pick_amplitude(trace):
    pick = sbu.Pick("XX.A.00", peak_time=trace.stats.starttime + 0.3)
    before = trace.copy()
    assert sbu.pick_amplitude(trace, pick, (-0.1, 0.1)) == 7
    # Off-grid bounds must not admit either of the larger adjacent samples.
    assert sbu.pick_amplitude(trace, pick, (-0.09, 0.09)) == 4
    assert trace == before


def test_integer_minimum(trace):
    trace.data = np.array([0, -32768, 12], dtype=np.int16)
    pick = sbu.Pick(trace.id, peak_time=trace.stats.starttime)
    assert sbu.pick_amplitude(trace, pick, (0, 0.2)) == 32768


@pytest.mark.parametrize("trace_id", ["XX.A.", "XX.B.00", "XX.A.00.HHN"])
def test_wrong_trace(trace, trace_id):
    pick = sbu.Pick(trace_id, peak_time=trace.stats.starttime)
    with pytest.raises(ValueError, match="trace_id"):
        sbu.pick_amplitude(trace, pick, (0, 0.2))


@pytest.mark.parametrize("window", [(-0.4, 0.1), (0, 0.5), (0.1, -0.1), (0, np.nan)])
def test_invalid_window(trace, window):
    pick = sbu.Pick(trace.id, peak_time=trace.stats.starttime + 0.3)
    with pytest.raises(ValueError, match="window"):
        sbu.pick_amplitude(trace, pick, window)


def test_missing_peak_and_empty_window(trace):
    with pytest.raises(ValueError, match="peak_time"):
        sbu.pick_amplitude(trace, sbu.Pick(trace.id), (0, 0.1))
    pick = sbu.Pick(trace.id, peak_time=trace.stats.starttime + 0.05)
    with pytest.raises(ValueError, match="sample"):
        sbu.pick_amplitude(trace, pick, (-0.01, 0.01))


@pytest.mark.parametrize("bad", [np.nan, np.inf, np.ma.masked])
def test_bad_sample(trace, bad):
    pick = sbu.Pick(trace.id, peak_time=trace.stats.starttime + 0.3)
    trace.data = np.ma.array(trace.data)
    trace.data[3] = bad
    with pytest.raises(ValueError, match="sample"):
        sbu.pick_amplitude(trace, pick, (-0.1, 0.1))
    assert sbu.pick_amplitude(trace, pick, (0.1, 0.2)) == 7
