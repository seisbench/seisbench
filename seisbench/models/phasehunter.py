from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import seisbench.util as sbu

from .base import WaveformModel


class PhaseHunter(WaveformModel):
    """
    PhaseHunter 1.0, a picker for P and S arrivals that returns a probability distribution over the onset time.

    The first version of PhaseHunter estimated the uncertainty from the spread of a mask ensemble (Williams, Beroza,
    Pace & Novoselov, 2023, Deep learning probabilistic regression for onset time determination, DTIC technical report
    AD1211554). Version 1.0 predicts the full distribution in one pass.

    The network is a U-Net with self-attention (rotary positions) at the bottleneck. For every phase it scores each
    sample of the window plus one extra class, "no onset in this window". A softmax over these scores is a
    distribution over the onset time, available from :py:func:`onset_log_probabilities`.

    The forward pass returns characteristic functions in the usual SeisBench convention. The distribution is summed
    with a Gaussian of `kernel_width` samples (peak height one) around every sample. The curve peaks at the onset,
    and its height is close to the probability that an onset lies there. If a window holds several onsets of one
    phase, they share the probability, so consider lower thresholds for dense sequences.

    Weights can carry a calibration fitted on held-out analyst picks. With it, :py:func:`pick_intervals` adds a
    calibrated onset time and an uncertainty interval to each pick:

    .. code-block:: python

        picks = model.classify(stream).picks
        intervals = model.pick_intervals(stream, picks, level=0.68)

    .. document_args:: seisbench.models PhaseHunter

    :param in_samples: Number of input samples per channel, by default 3000.
    :param sampling_rate: Sampling rate of the model, by default 100 Hz.
    :param widths: Number of channels on each level of the U-Net.
    :param depth: Number of convolution blocks per level.
    :param attention: Number of attention blocks at the bottleneck.
    :param dropout: Dropout rate.
    :param kernel_width: Standard deviation in samples of the Gaussian used for the characteristic functions.
    :param calibration: For each phase a dict with the entries `temperature`, `sigma`, `miss` and `reach`.
                        `reach` maps a nominal level, e.g., "0.68", to the central share of the calibrated
                        distribution that held this fraction of the analyst picks.
    :param kwargs: Keyword arguments passed to the constructor of :py:class:`WaveformModel`.
    """

    # Calibrations are fitted on windows of this length, so they are applied to the same
    _calibration_window_s = 10.0

    _annotate_args = WaveformModel._annotate_args.copy()
    _annotate_args["*_threshold"] = ("Detection threshold for the provided phase", 0.3)
    _annotate_args["blinding"] = (
        "Number of prediction samples to discard on each side of each window prediction",
        (0, 0),
    )
    _annotate_args["stacking"] = (
        "Stacking method for overlapping windows (only for window prediction models). "
        "Options are 'max' and 'avg'. ",
        "max",
    )
    _annotate_args["overlap"] = (_annotate_args["overlap"][0], 2000)

    def __init__(
        self,
        in_samples: int = 3000,
        sampling_rate: float = 100,
        widths: tuple[int, ...] = (32, 48, 64, 96, 160),
        depth: int = 2,
        attention: int = 4,
        dropout: float = 0.1,
        kernel_width: float = 10.0,
        calibration: Optional[dict[str, dict]] = None,
        **kwargs,
    ):
        super().__init__(
            citation="Novoselov, A. (2026). PhaseHunter 1.0. https://github.com/crimeacs/PhaseHunter",
            output_type="array",
            in_samples=in_samples,
            pred_sample=(0, in_samples),
            labels=["P", "S"],
            sampling_rate=sampling_rate,
            **kwargs,
        )
        self.widths = tuple(widths)
        self.depth = depth
        self.attention = attention
        self.dropout = dropout
        self.kernel_width = kernel_width
        self.calibration = calibration
        self.stride = 4 ** (len(widths) - 2) * 2  # first step 2, the others 4

        self.stem = nn.Conv1d(3, widths[0], 7, padding=3)
        steps = [2] + [4] * (len(widths) - 2)
        self.encoder, self.down = nn.ModuleList(), nn.ModuleList()
        self.up, self.fuse = nn.ModuleList(), nn.ModuleList()
        self.decoder = nn.ModuleList()
        for a, b, step in zip(widths[:-1], widths[1:], steps):
            self.encoder.append(
                nn.Sequential(*[_ConvBlock(a, dropout=dropout) for _ in range(depth)])
            )
            self.down.append(nn.Conv1d(a, b, 2 * step + 1, stride=step, padding=step))
            self.up.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=step, mode="linear"),
                    nn.Conv1d(b, a, 3, padding=1),
                )
            )
            self.fuse.append(nn.Conv1d(2 * a, a, 1))
            self.decoder.append(
                nn.Sequential(*[_ConvBlock(a, dropout=dropout) for _ in range(depth)])
            )
        self.middle = nn.ModuleList(
            [_AttentionBlock(widths[-1], dropout=dropout) for _ in range(attention)]
        )
        self.sample_head = nn.Sequential(
            nn.GroupNorm(1, widths[0]), nn.GELU(), nn.Conv1d(widths[0], 2, 7, padding=3)
        )
        self.none_head = nn.Sequential(
            nn.LayerNorm(widths[-1]), nn.Linear(widths[-1], 2)
        )

    def onset_log_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: Normalized waveforms of shape (batch, 3, samples)
        :return: Log-probabilities of shape (batch, 2, samples + 1) for P and S. The last entry is "no onset".
        """
        samples = x.shape[-1]
        x = self.stem(F.pad(x, (0, -samples % self.stride)))
        skips = []
        for encoder, down in zip(self.encoder, self.down):
            x = encoder(x)
            skips.append(x)
            x = down(x)[..., : -(-x.shape[-1] // down.stride[0])]
        x = x.transpose(1, 2)
        for block in self.middle:
            x = block(x)
        # log(samples) keeps the prior odds of "no onset" independent of the window length
        none = self.none_head(x.mean(1)) + np.log(samples)
        x = x.transpose(1, 2)
        levels = list(zip(self.up, self.fuse, self.decoder, skips))
        for up, fuse, decoder, skip in reversed(levels):
            x = decoder(fuse(torch.cat((up(x), skip), dim=1)))
        logits = torch.cat(
            (self.sample_head(x)[..., :samples], none[..., None]), dim=-1
        )
        return logits.float().log_softmax(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: Normalized waveforms of shape (batch, 3, samples)
        :return: Characteristic functions for P and S of shape (batch, 2, samples), between 0 and 1
        """
        probability = self.onset_log_probabilities(x)[..., :-1].exp()
        reach = int(4 * self.kernel_width)
        t = torch.arange(-reach, reach + 1, device=x.device, dtype=probability.dtype)
        kernel = torch.exp(-0.5 * (t / self.kernel_width) ** 2)
        batch, phases, samples = probability.shape
        y = F.conv1d(
            probability.reshape(batch * phases, 1, samples),
            kernel[None, None],
            padding=reach,
        )
        return y.reshape(batch, phases, samples).clamp(0, 1)

    def annotate_batch_pre(
        self, batch: torch.Tensor, argdict: dict[str, Any]
    ) -> torch.Tensor:
        batch = batch - batch.mean(dim=-1, keepdim=True)
        std = batch.std(dim=-1, keepdim=True).amax(dim=-2, keepdim=True)
        return batch / std.clamp_min(1e-10)

    def annotate_batch_post(
        self, batch: torch.Tensor, piggyback: Any, argdict: dict[str, Any]
    ) -> torch.Tensor:
        # Transpose predictions to (batch, samples, channels)
        batch = torch.transpose(batch, -1, -2)
        prenan, postnan = argdict.get(
            "blinding", self._annotate_args.get("blinding")[1]
        )
        if prenan > 0:
            batch[:, :prenan] = np.nan
        if postnan > 0:
            batch[:, -postnan:] = np.nan
        return batch

    def classify_aggregate(self, annotations, argdict):
        """
        Converts the annotations to discrete picks using
        :py:func:`~seisbench.models.base.WaveformModel.picks_from_annotations`.
        """
        picks = sbu.PickList()
        for phase in self.labels:
            picks += self.picks_from_annotations(
                annotations.select(channel=f"{self.__class__.__name__}_{phase}"),
                argdict.get(
                    f"{phase}_threshold", self._annotate_args.get("*_threshold")[1]
                ),
                phase,
            )
        return sbu.ClassifyOutput(self.name, picks=sbu.PickList(sorted(picks)))

    def pick_intervals(self, stream, picks, level: float = 0.68) -> pd.DataFrame:
        """
        Calibrated onset times and uncertainty intervals for picks from :py:func:`classify`.

        For each pick, the model is applied to one window centered on the pick. The onset time is the median of the
        calibrated distribution. It can differ slightly from the peak time of the pick. How well the intervals hold
        depends on how similar the data are to the data used for the calibration.

        :param stream: The stream that was passed to :py:func:`classify`. It is not modified.
        :param picks: List of picks
        :param level: Nominal level of the interval. It needs to be available in the calibration.
        :return: Data frame with one row per pick, in the order of the picks, and the columns
                 `trace_id`, `phase`, `peak_time`, `time`, `low` and `high`.
        """
        if self.calibration is None:
            raise ValueError("These weights do not contain a calibration.")
        for phase, values in self.calibration.items():
            if str(level) not in values["reach"]:
                raise ValueError(
                    f"Level {level} is not available. Options are {list(values['reach'])}."
                )

        stream = self.annotate_stream_pre(stream.copy(), {})
        rate = self.sampling_rate
        half = self.in_samples // 2
        reach = int(self._calibration_window_s * rate / 2)
        near = int(0.5 * rate)

        rows = []
        for pick in picks:
            start = pick.peak_time - half / rate
            x = self._window(stream, pick.trace_id, start)
            x = self.annotate_batch_pre(x.to(self.device), {})
            was_training = self.training
            self.eval()
            with torch.no_grad():
                log_p = self.onset_log_probabilities(x)[
                    0, self.labels.index(pick.phase), :-1
                ].cpu()
            self.train(was_training)
            # Another pick of the same phase is not uncertainty about this one
            for other in picks:
                if other.trace_id == pick.trace_id and other.phase == pick.phase:
                    at = half + int(round((other.peak_time - pick.peak_time) * rate))
                    if abs(at - half) > near and -near <= at < self.in_samples + near:
                        log_p[max(at - near, 0) : at + near + 1] = -1e4
            log_p = log_p[half - reach : half + reach]
            p = self._calibrate(log_p, pick.phase)
            central = self.calibration[pick.phase]["reach"][str(level)]
            median, low, high = [
                start + (half - reach + self._quantile(p, q)) / rate
                for q in (0.5, (1 - central) / 2, (1 + central) / 2)
            ]
            rows.append(
                {
                    "trace_id": pick.trace_id,
                    "phase": pick.phase,
                    "peak_time": pick.peak_time,
                    "time": median,
                    "low": low,
                    "high": high,
                }
            )
        columns = ["trace_id", "phase", "peak_time", "time", "low", "high"]
        return pd.DataFrame(rows, columns=columns)

    def _window(self, stream, trace_id, start) -> torch.Tensor:
        """
        One input window of shape (1, 3, in_samples). Samples without data are zero.
        """
        x = np.zeros((1, len(self.component_order), self.in_samples), dtype=np.float32)
        network, station, location = trace_id.split(".")
        end = start + (self.in_samples - 1) / self.sampling_rate
        alternatives = {"N": "N1", "E": "E2"}
        found = stream.select(network=network, station=station, location=location)
        if len({trace.stats.channel[:-1] for trace in found}) > 1:
            raise ValueError(
                f"The stream contains several instruments for {trace_id}. Select one of them first."
            )
        for trace in found.slice(start, end).split():
            component = trace.stats.channel[-1:]
            for row, name in enumerate(self.component_order):
                if component and component in alternatives.get(name, name):
                    at = int(
                        round((trace.stats.starttime - start) * self.sampling_rate)
                    )
                    at = max(at, 0)
                    data = trace.data[: self.in_samples - at]
                    x[0, row, at : at + len(data)] = data - data.mean()
        return torch.from_numpy(x)

    def _calibrate(self, log_p: torch.Tensor, phase: str) -> torch.Tensor:
        """
        Calibrated distribution over the samples of `log_p`
        """
        c = self.calibration[phase]
        log_p = (log_p - log_p.max()).double().clamp_min(-60.0)
        p = torch.softmax(c["temperature"] * log_p, dim=-1)
        p = _blur(p, c["sigma"])
        return (1 - c["miss"]) * p + c["miss"] / len(p)

    @staticmethod
    def _quantile(p: torch.Tensor, q: float) -> float:
        """
        Position in samples below which a share q of the probability lies, interpolated within a sample
        """
        cdf = p.cumsum(-1)
        i = min(int((cdf < q).sum()), len(p) - 1)
        return i + 0.5 - float((cdf[i] - q) / p[i].clamp_min(1e-12))

    def get_model_args(self):
        model_args = super().get_model_args()
        for key in ["citation", "output_type", "pred_sample", "labels"]:
            model_args.pop(key, None)
        for key in ["in_samples", "sampling_rate", "depth", "attention", "dropout"]:
            model_args[key] = getattr(self, key)
        model_args["widths"] = list(self.widths)
        model_args["kernel_width"] = self.kernel_width
        model_args["calibration"] = self.calibration
        return model_args


def _blur(p: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    Gaussian blur. What would leave the window is put back by renormalizing.
    """
    size = 2 * len(p)  # Zero padding, so nothing wraps around
    frequency = torch.fft.rfftfreq(size, dtype=p.dtype)
    response = torch.exp(-2 * (torch.pi * frequency * sigma) ** 2)
    out = torch.fft.irfft(torch.fft.rfft(p, size) * response, size)
    out = out[: len(p)].clamp_min(0)
    return out / out.sum().clamp_min(1e-12)


class _ConvBlock(nn.Module):
    def __init__(self, channels, kernel=7, expansion=2, dropout=0.0):
        super().__init__()
        hidden = channels * expansion
        self.net = nn.Sequential(
            nn.GroupNorm(1, channels),
            nn.Conv1d(channels, hidden, kernel, padding=kernel // 2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2, groups=hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, channels, 1),
        )

    def forward(self, x):
        return x + self.net(x)


class _AttentionBlock(nn.Module):
    """Pre-norm self-attention with rotary positions"""

    def __init__(self, dim, heads=4, dropout=0.0):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
        )

    @staticmethod
    def _rotate(x):
        length, dim = x.shape[-2:]
        index = torch.arange(0, dim, 2, device=x.device, dtype=torch.float32)
        position = torch.arange(length, device=x.device, dtype=torch.float32)
        angle = position[:, None] * 1000.0 ** (-index / dim)
        cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack(
            (even * cos - odd * sin, even * sin + odd * cos), dim=-1
        ).flatten(-2)

    def forward(self, x):
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(
            self._rotate(q),
            self._rotate(k),
            v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        x = x + self.proj(y.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.norm2(x))
