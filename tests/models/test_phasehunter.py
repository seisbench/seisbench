import numpy as np
import obspy
import pytest
import torch

import seisbench.models as sbm
import seisbench.util as sbu


@pytest.mark.parametrize("samples", [3000, 2999, 1000])
def test_phasehunter_forward(samples):
    model = sbm.PhaseHunter().eval()
    with torch.no_grad():
        x = torch.randn(2, 3, samples)
        logp = model.onset_log_probabilities(x)
        y = model(x)
    assert logp.shape == (2, 2, samples + 1)
    assert torch.allclose(logp.exp().sum(-1), torch.ones(2, 2), atol=1e-4)
    assert y.shape == (2, 2, samples)
    assert torch.all((0 <= y) & (y <= 1))


def test_phasehunter_characteristic_function_peaks_at_the_onset():
    model = sbm.PhaseHunter().eval()
    logp = torch.full((1, 2, 3001), -30.0)
    logp[0, 0, 1234] = np.log(0.8)  # P: probability 0.8 at one sample
    logp[0, 0, -1] = np.log(0.2)
    logp[0, 1, -1] = 0.0  # S: no onset
    model.onset_log_probabilities = lambda x: logp
    y = model(torch.zeros(1, 3, 3000))
    assert y[0, 0].argmax() == 1234
    assert abs(y[0, 0].max().item() - 0.8) < 1e-3
    assert y[0, 1].max() < 1e-3


def test_phasehunter_annotate_batch_pre():
    model = sbm.PhaseHunter()
    batch = torch.rand(4, 3, 600) * torch.tensor([1.0, 10.0, 100.0])[:, None] + 50
    out = model.annotate_batch_pre(batch, {})
    assert torch.allclose(out.mean(-1), torch.zeros(4, 3), atol=1e-3)
    assert torch.allclose(out.std(-1).amax(-1), torch.ones(4), atol=1e-4)


def test_phasehunter_annotate_classify():
    t0 = obspy.UTCDateTime("2020-01-01")
    stream = obspy.Stream(
        obspy.Trace(
            np.random.default_rng(i).normal(size=9000).astype(np.float32),
            dict(
                network="XX",
                station="STA",
                channel=f"HH{c}",
                sampling_rate=100,
                starttime=t0,
            ),
        )
        for i, c in enumerate("ZNE")
    )
    model = sbm.PhaseHunter()
    annotations = model.annotate(stream)
    assert {t.stats.channel for t in annotations} == {"PhaseHunter_P", "PhaseHunter_S"}
    assert all(abs(t.stats.npts - 9000) <= 1 for t in annotations)
    model.classify(stream)


def test_phasehunter_save_load(tmp_path):
    model = sbm.PhaseHunter(
        widths=(8, 16, 16), attention=1, calibration=CALIBRATION
    ).eval()
    model.save(tmp_path / "model")
    again = sbm.PhaseHunter.load(tmp_path / "model").eval()
    assert again.calibration == CALIBRATION
    x = torch.randn(1, 3, 3000)
    with torch.no_grad():
        assert torch.allclose(model(x), again(x))


T0 = obspy.UTCDateTime("2020-01-01")
CALIBRATION = {
    phase: dict(
        temperature=1.0, sigma=2.0, miss=0.001, reach={"0.68": 0.68, "0.95": 0.95}
    )
    for phase in "PS"
}


def _stream(samples=9000, channels="ZNE", band="HH"):
    rng = np.random.default_rng(0)
    return obspy.Stream(
        obspy.Trace(
            rng.normal(size=samples).astype(np.float32),
            dict(
                network="XX",
                station="STA",
                channel=band + c,
                sampling_rate=100,
                starttime=T0,
            ),
        )
        for c in channels
    )


def _pick(seconds, phase="P"):
    t = T0 + seconds
    return sbu.Pick(
        trace_id="XX.STA.",
        start_time=t,
        end_time=t,
        peak_time=t,
        peak_value=0.9,
        phase=phase,
    )


def _model_with_onsets(*samples):
    """Model that always sees equally likely P onsets at the given samples of the window"""
    model = sbm.PhaseHunter(calibration=CALIBRATION)
    logp = torch.full((1, 2, 3001), -60.0)
    logp[0, 0, list(samples)] = -np.log(len(samples))
    model.onset_log_probabilities = lambda x: logp.clone()
    return model


def test_phasehunter_pick_intervals():
    model = _model_with_onsets(1510)  # 0.1 s after the center of the window
    stream = _stream()
    before = stream.copy()
    out = model.pick_intervals(stream, [_pick(40)])
    assert stream == before
    assert list(out.columns) == [
        "trace_id",
        "phase",
        "peak_time",
        "time",
        "low",
        "high",
    ]
    row = out.iloc[0]
    assert abs(row["time"] - (T0 + 40.1)) < 0.002
    # One standard deviation of the blur is 0.02 s on each side
    assert abs((row["high"] - row["low"]) / 2 - 0.02) < 0.002
    wide = model.pick_intervals(stream, [_pick(40)], level=0.95).iloc[0]
    assert wide["low"] < row["low"] < row["high"] < wide["high"]


def test_phasehunter_pick_intervals_neighbouring_pick():
    # Two separate picks, 2 s apart, must not widen each other's interval
    model = _model_with_onsets(1500, 1700)
    alone = model.pick_intervals(_stream(), [_pick(40)]).iloc[0]
    assert alone["high"] - alone["low"] > 1
    out = model.pick_intervals(_stream(), [_pick(40), _pick(42)]).iloc[0]
    assert out["high"] - out["low"] < 0.1


def test_phasehunter_pick_intervals_at_the_edge_and_with_missing_channel():
    model = sbm.PhaseHunter(calibration=CALIBRATION)
    out = model.pick_intervals(_stream(channels="Z"), [_pick(0.5), _pick(89.5, "S")])
    assert len(out) == 2
    assert all(out["low"] <= out["time"]) and all(out["time"] <= out["high"])
    assert len(model.pick_intervals(_stream(), [])) == 0


def test_phasehunter_pick_intervals_errors():
    with pytest.raises(ValueError, match="calibration"):
        sbm.PhaseHunter().pick_intervals(_stream(), [_pick(40)])
    model = sbm.PhaseHunter(calibration=CALIBRATION)
    with pytest.raises(ValueError, match="Level"):
        model.pick_intervals(_stream(), [_pick(40)], level=0.5)
    with pytest.raises(ValueError, match="several instruments"):
        model.pick_intervals(_stream() + _stream(band="HN"), [_pick(40)])
