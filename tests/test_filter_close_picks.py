import numpy as np
import pytest
from obspy import UTCDateTime

import seisbench.util as sbu


def _pick(time, score, phase="P", trace_id="XX.A.00"):
    return sbu.Pick(
        trace_id,
        peak_time=UTCDateTime(2025, 1, 1) + time,
        peak_value=score,
        phase=phase,
    )


def test_filter_close_picks():
    low = _pick(0.12, 0.5)
    high = _pick(0.1, 0.9)
    other_phase = _pick(0.11, 0.4, "S")
    other_location = _pick(0.1, 0.3, trace_id="XX.A.10")
    other_station = _pick(0.1, 0.2, trace_id="XX.B.00")
    picks = sbu.PickList([low, other_phase, high, other_location, other_station])
    before = list(picks)
    kept = sbu.filter_close_picks(picks, 0.2)
    assert isinstance(kept, sbu.PickList)
    assert kept == [other_phase, high, other_location, other_station]
    assert picks == before


def test_filter_chain_and_boundary():
    # A suppressed pick must not suppress another pick.
    a, b, c = _pick(0, 0.9), _pick(0.06, 0.7), _pick(0.1, 0.5)
    assert sbu.filter_close_picks([a, b, c], 0.1) == [a, c]
    b.peak_value = 1.0
    assert sbu.filter_close_picks([a, b, c], 0.1) == [b]


def test_filter_ties_and_empty():
    a, b = _pick(0.2, 0.5), _pick(0.1, 0.5)
    assert sbu.filter_close_picks([a, b], 1.0) == [a]
    assert sbu.filter_close_picks([a, a], 0) == [a, a]
    assert sbu.filter_close_picks([], 1) == []


@pytest.mark.parametrize("distance", [-1, np.nan, np.inf])
def test_filter_invalid_separation(distance):
    with pytest.raises(ValueError, match="min_separation"):
        sbu.filter_close_picks([], distance)


@pytest.mark.parametrize("score", [None, np.nan, np.inf])
def test_filter_missing_score(score):
    with pytest.raises(ValueError, match="peak_value"):
        sbu.filter_close_picks([_pick(0, score)], 0.5)


def test_filter_missing_time():
    with pytest.raises(ValueError, match="peak_time"):
        sbu.filter_close_picks([sbu.Pick("XX.A.00", peak_value=0.9)], 0.5)
