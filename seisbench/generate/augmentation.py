from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import numpy as np
import scipy.signal

from .generator import GenericGenerator
from seisbench.util.dkpn_shared import (
    _DKPN_FEATURE_DEFAULTS,
    _dkpn_stabilization_samples,
    _DKPNFeatureExtractor,
    _raw_component_dict,
    _raw_component_order,
)

if TYPE_CHECKING:
    import seisbench.data.base


class DKPNPreProcessor:
    """
    Converts raw three-component waveforms into DKPN feature channels.

    The augmentation maps a raw waveform matrix with three components to the
    five DKPN feature channels ``ZNEIM``: three characteristic functions,
    incidence, and modulus. It does not apply DKPN's final batch/window
    normalization; use :py:meth:`seisbench.models.dkpn.DKPN.annotate_batch_pre`
    for that step.
    If ``output_samples`` is set, the returned features start after the
    DKPN stabilization interval. If ``output_samples`` is ``None``, the
    full untrimmed feature sequence is returned.

    :param output_samples: If provided, crop the feature matrix to this length
                           after removing the DKPN stabilization interval.
    :type output_samples: int, None
    :param component_order: Component order of the input. If ``None``, read from
                            ``trace_component_order`` metadata and fall back to
                            ``ZNE``.
    :type component_order: str, None
    :param flexible_horizontal_components: If true, accepts ``Z12`` as ``ZNE``.
    :type flexible_horizontal_components: bool
    :param key: The keys for reading from and writing to the state dict.
                If key is a single string, the corresponding entry in state dict
                is modified. Otherwise, a 2-tuple is expected.
    :type key: str, tuple[str, str]
    :param kwargs: DKPN feature-generation parameters for training pipelines.
    """

    def __init__(
        self,
        output_samples=None,
        component_order=None,
        flexible_horizontal_components=True,
        key="X",
        **kwargs,
    ):
        unknown = set(kwargs) - set(_DKPN_FEATURE_DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown DKPN preprocessing arguments: {sorted(unknown)}")

        if isinstance(key, str):
            self.key = (key, key)
        else:
            self.key = key

        self.output_samples = output_samples
        self.component_order = component_order
        self.flexible_horizontal_components = flexible_horizontal_components
        self.feature_kwargs = {
            **_DKPN_FEATURE_DEFAULTS,
            **kwargs,
        }

    def __call__(self, state_dict):
        x, metadata = state_dict[self.key[0]]
        if self.key[0] != self.key[1]:
            metadata = copy.deepcopy(metadata)

        sampling_rate = self._sampling_rate(metadata)
        component_order = self._component_order(x, metadata)
        waveforms = self._ordered_waveforms(x, component_order)

        extractor = _DKPNFeatureExtractor(**self.feature_kwargs)
        features = extractor.matrix_cfs(waveforms, sampling_rate=sampling_rate)

        if self.output_samples is not None:
            crop_start = _dkpn_stabilization_samples(
                self.feature_kwargs["fp_stabilization"], sampling_rate
            )
            crop_end = crop_start + self.output_samples
            if features.shape[-1] < crop_end:
                raise ValueError(
                    "DKPNPreProcessor received too few samples for the requested "
                    f"output length. Need at least {crop_end}, got "
                    f"{features.shape[-1]}."
                )
            features = features[:, crop_start:crop_end]
            self._shift_sample_metadata(metadata, crop_start)

        metadata["trace_component_order"] = "ZNEIM"
        state_dict[self.key[1]] = (features, metadata)

    @staticmethod
    def _sampling_rate(metadata):
        sampling_rate = metadata["trace_sampling_rate_hz"]
        if isinstance(sampling_rate, (list, tuple, np.ndarray)):
            if not np.allclose(sampling_rate, sampling_rate[0]):
                raise ValueError("DKPNPreProcessor requires one sampling rate.")
            sampling_rate = sampling_rate[0]
        return float(sampling_rate)

    def _component_order(self, x, metadata):
        component_order = self.component_order
        if component_order is None:
            component_order = metadata.get("trace_component_order", "ZNE")

        if not isinstance(component_order, str):
            component_order = "".join(component_order)

        if x.ndim != 2:
            raise ValueError(
                "DKPNPreProcessor expects a 2D waveform array with shape "
                "(components, samples)."
            )

        if x.shape[0] != len(component_order):
            if x.shape[-1] == len(component_order):
                x = x.T
            else:
                raise ValueError(
                    "DKPNPreProcessor input shape does not match "
                    f"component_order='{component_order}'."
                )

        return component_order

    def _ordered_waveforms(self, x, component_order):
        if x.shape[0] != len(component_order):
            x = x.T

        raw_comp_dict = _raw_component_dict(self.flexible_horizontal_components)
        out = np.zeros((3, x.shape[-1]), dtype=np.float64)
        seen = set()

        for input_idx, component in enumerate(component_order):
            if component not in raw_comp_dict:
                continue

            output_idx = raw_comp_dict[component]
            if output_idx in seen:
                raise ValueError(
                    "DKPNPreProcessor received multiple components mapping to "
                    f"'{_raw_component_order[output_idx]}'."
                )

            out[output_idx] = x[input_idx]
            seen.add(output_idx)

        missing = [_raw_component_order[idx] for idx in range(3) if idx not in seen]
        if missing:
            raise ValueError(
                "DKPNPreProcessor requires complete ZNE input components. "
                f"Missing: {missing}."
            )

        return out

    @staticmethod
    def _shift_sample_metadata(metadata, shift):
        for key in metadata.keys():
            if key.endswith("_sample"):
                try:
                    metadata[key] = metadata[key] - shift
                except TypeError:
                    pass

    def __str__(self):
        return (
            f"DKPNPreProcessor (output_samples={self.output_samples}, key={self.key})"
        )


class Normalize:
    """
    A normalization augmentation that allows demeaning, detrending and amplitude normalization (in this order).

    The normalization can also be applied to unaligned groups, i.e., lists of numpy arrays. The list is not taken into
    account for the enumeration of the axis, i.e., `demean_axis=0` will refer to the first axis in every array within
    the list.

    :param demean_axis: The axis (single axis or tuple) which should be jointly demeaned.
                        None indicates no demeaning.
    :type demean_axis: int, None
    :param detrend_axis: The axis along with detrending should be applied.
                         None indicates no normalization.
    :type detrend_axis: int, None
    :param amp_norm_axis: The axis (single axis or tuple) which should be jointly amplitude normalized.
                     None indicates no normalization.
    :type amp_norm_axis: int, None
    :param amp_norm_type: Type of amplitude normalization. Supported types:
        - "peak": division by the absolute peak of the trace
        - "std": division by the standard deviation of the trace
    :type amp_norm_type: str
    :param eps: Epsilon value added in amplitude normalization to avoid division by zero
    :type eps: float
    :param key: The keys for reading from and writing to the state dict.
                If key is a single string, the corresponding entry in state dict is modified.
                Otherwise, a 2-tuple is expected, with the first string indicating the key to
                read from and the second one the key to write to.
    :type key: str, tuple[str, str]
    """

    def __init__(
        self,
        demean_axis=None,
        detrend_axis=None,
        amp_norm_axis=None,
        amp_norm_type="peak",
        eps=1e-10,
        key="X",
    ):
        self.demean_axis = demean_axis
        self.detrend_axis = detrend_axis
        self.amp_norm_axis = amp_norm_axis
        self.amp_norm_type = amp_norm_type
        self.eps = eps
        if isinstance(key, str):
            self.key = (key, key)
        else:
            self.key = key

        if self.amp_norm_type not in ["peak", "std"]:
            raise ValueError(
                f"Unrecognized amp_norm_type '{self.amp_norm_type}'. Available types are: 'peak', 'std'."
            )

    def __call__(self, state_dict):
        x, metadata = state_dict[self.key[0]]

        if isinstance(x, list):
            x = [self._demean(y) for y in x]
            x = [self._detrend(y) for y in x]
            x = [self._amp_norm(y) for y in x]
        else:
            x = self._demean(x)
            x = self._detrend(x)
            x = self._amp_norm(x)

        state_dict[self.key[1]] = (x, metadata)

    def _demean(self, x):
        if self.demean_axis is not None:
            x = x - np.mean(x, axis=self.demean_axis, keepdims=True)
        return x

    def _detrend(self, x):
        if self.detrend_axis is not None:
            x = scipy.signal.detrend(x, axis=self.detrend_axis)
        return x

    def _amp_norm(self, x):
        if self.amp_norm_axis is not None:
            if self.amp_norm_type == "peak":
                x = x / (
                    np.max(np.abs(x), axis=self.amp_norm_axis, keepdims=True) + self.eps
                )
            elif self.amp_norm_type == "std":
                x = x / (np.std(x, axis=self.amp_norm_axis, keepdims=True) + self.eps)
        return x

    def __str__(self):
        desc = []
        if self.demean_axis is not None:
            desc.append(f"Demean (axis={self.demean_axis})")
        if self.detrend_axis is not None:
            desc.append(f"Detrend (axis={self.detrend_axis})")
        if self.amp_norm_axis is not None:
            desc.append(
                f"Amplitude normalization (type={self.amp_norm_type}, axis={self.amp_norm_axis})"
            )

        if desc:
            desc = ", ".join(desc)
        else:
            desc = "no normalizations"

        return f"Normalize ({desc})"


class Copy:
    """
    A copy augmentation. Maps data from a given key in the state_dict to a new key.

    :param key: The keys for reading from and writing to the state dict.
                A a 2-tuple is expected, with the first string indicating the key to
                read from and the second one the key to write to.
    :type key: str, tuple[str, str]

    """

    def __init__(self, key=("X", "Xc")):
        self.key = key

    def __call__(self, state_dict):
        x, metadata = state_dict[self.key[0]]
        state_dict[self.key[1]] = (x.copy(), copy.deepcopy(metadata))

    def __str__(self):
        return f"Copy (prev_key={self.key[0]}, new_key={self.key[1]})"


class Filter:
    """
    Implements a filter augmentation, closely based on scipy.signal.butter.
    Please refer to the scipy documentation for more detailed description of the parameters.

    The filter can also be applied to unaligned groups, i.e., lists of numpy arrays. The list is not taken into
    account for the enumeration of the axis, i.e., `axis=0` will refer to the first axis in every array within
    the list.

    :param N: Filter order
    :type N: int
    :param Wn: The critical frequency or frequencies
    :type Wn: list/array of float
    :param btype: The filter type: ‘lowpass’, ‘highpass’, ‘bandpass’, ‘bandstop’
    :type btype: str
    :param analog: When True, return an analog filter, otherwise a digital filter is returned.
    :type analog: bool
    :param forward_backward: If true, filters once forward and once backward.
                             This doubles the order of the filter and makes the filter zero-phase.
    :type forward_backward: bool
    :param axis: Axis along which the filter is applied.
    :type axis: int
    :param key: The keys for reading from and writing to the state dict.
                If key is a single string, the corresponding entry in state dict is modified.
                Otherwise, a 2-tuple is expected, with the first string indicating the key to
                read from and the second one the key to write to.
    :type key: str, tuple[str, str]

    """

    def __init__(
        self, N, Wn, btype="low", analog=False, forward_backward=False, axis=-1, key="X"
    ):
        self.forward_backward = forward_backward
        self.axis = axis
        if isinstance(key, str):
            self.key = (key, key)
        else:
            self.key = key
        self._filt_args = (N, Wn, btype, analog)

    def __call__(self, state_dict):
        x, metadata = state_dict[self.key[0]]

        sampling_rate = metadata["trace_sampling_rate_hz"]
        if isinstance(x, list):
            x = [self._filter_trace(y, sr) for y, sr in zip(x, sampling_rate)]
        else:
            if isinstance(sampling_rate, (list, tuple, np.ndarray)):
                if not np.allclose(sampling_rate, sampling_rate[0]):
                    raise NotImplementedError(
                        "Found mixed sampling rates in filter. "
                        "Filter currently only works on consistent sampling rates or for unaligned groups of traces."
                    )
                else:
                    sampling_rate = sampling_rate[0]

            x = self._filter_trace(x, sampling_rate)

        state_dict[self.key[1]] = (x, metadata)

    def _filter_trace(self, x, sampling_rate):
        sos = scipy.signal.butter(*self._filt_args, output="sos", fs=sampling_rate)

        if self.forward_backward:
            # Copy is required, because otherwise the stride of x is negative.T
            # This can break the pytorch collate function.
            x = scipy.signal.sosfiltfilt(sos, x, axis=self.axis).copy()
        else:
            x = scipy.signal.sosfilt(sos, x, axis=self.axis)
        return x

    def __str__(self):
        N, Wn, btype, analog = self._filt_args
        return (
            f"Filter ({btype}, order={N}, frequencies={Wn}, analog={analog}, "
            f"forward_backward={self.forward_backward}, axis={self.axis})"
        )


class FilterKeys:
    """
    Filters keys in the state dict.
    Can be used to remove keys from the output that can not be collated by pytorch or are not required anymore.
    Either included or excluded keys can be defined.

    :param include: Only these keys will be present in the output.
    :type include: list[str] or None
    :param exclude: All keys except these keys will be present in the output.
    :type exclude: list[str] or None

    """

    def __init__(self, include=None, exclude=None):
        self.include = include
        self.exclude = exclude

        if (self.include is None and self.exclude is None) or (
            self.include is not None and self.exclude is not None
        ):
            raise ValueError("Exactly one of include or exclude must be specified.")

    def __call__(self, state_dict):
        if self.exclude is not None:
            for key in self.exclude:
                del state_dict[key]

        elif self.include is not None:
            for key in set(state_dict.keys()) - set(self.include):
                del state_dict[key]

    def __str__(self):
        if self.exclude is not None:
            return f"Filter keys (excludes {', '.join(self.exclude)})"
        if self.include is not None:
            return f"Filter keys (includes {', '.join(self.include)})"


class ChangeDtype:
    """
    Copies the data while changing the data type to the provided one

    :param dtype: Target data type
    :type dtype: numpy.dtype
    :param key: The keys for reading from and writing to the state dict.
                If key is a single string, the corresponding entry in state dict is modified.
                Otherwise, a 2-tuple is expected, with the first string indicating the key to
                read from and the second one the key to write to.
    :type key: str, tuple[str, str]
    """

    def __init__(self, dtype, key="X"):
        if isinstance(key, str):
            self.key = (key, key)
        else:
            self.key = key
        self.dtype = dtype

    def __call__(self, state_dict):
        x, metadata = state_dict[self.key[0]]

        if self.key[0] != self.key[1]:
            metadata = copy.deepcopy(metadata)

        x = x.astype(self.dtype)
        state_dict[self.key[1]] = (x, metadata)

    def __str__(self):
        return f"ChangeDtype (dtype={self.dtype}, key={self.key})"


class OneOf:
    """
    Runs one of the augmentations provided, choosing randomly each time called.

    :param augmentations: A list of augmentations
    :type augmentations: callable
    :param probabilities: Probability for each augmentation to be used.
                          Probabilities will automatically be normed to sum to 1.
                          If None, equal probability is assigned to each augmentation.
    :type probabilities: list/array/tuple of scalar
    """

    def __init__(self, augmentations, probabilities=None):
        self.augmentations = augmentations
        self.probabilities = probabilities

    @property
    def probabilities(self):
        return self._probabilities

    @probabilities.setter
    def probabilities(self, value):
        if value is None:
            self._probabilities = np.array(
                [1 / len(self.augmentations)] * len(self.augmentations)
            )
        else:
            if len(value) != len(self.augmentations):
                raise ValueError(
                    f"Number of augmentations and probabilities need to be identical, "
                    f"but got {len(self.augmentations)} and {len(value)}."
                )
            self._probabilities = np.array(value) / np.sum(value)

    def __call__(self, state_dict):
        augmentation = np.random.choice(self.augmentations, p=self.probabilities)
        augmentation(state_dict)


class NullAugmentation:
    """
    This augmentation does not perform any modification on the state dict.
    It is primarily intended to be used as a no-op for :py:class:`OneOf`.
    """

    def __call__(self, state_dict):
        pass

    def __str__(self):
        return "NullAugmentation"


class ChannelDropout:
    """
    Similar to Dropout, zeros out between 0 and the c - 1 channels randomly.
    Outputs are multiplied by the inverse of the fraction of remaining channels.
    As for regular Dropout, this ensures that the output "energy" is unchanged.

    :param axis: Channel dimension, defaults to -2.
    :type axis: int
    :param key: The keys for reading from and writing to the state dict.
                If key is a single string, the corresponding entry in state dict is modified.
                Otherwise, a 2-tuple is expected, with the first string indicating the key to
                read from and the second one the key to write to.
    :type key: str, tuple[str, str]
    :param check_meta_picks_in_gap: If true, check whether all channels are zero after channel
                                    dropping and if so, set phase arrivals to NaN.
    :type check_meta_picks_in_gap: bool
    :param label_keys: Specify the labels to which the gap is applied
    :type label_keys: str, tuple[str,str], None
    :param noise_id: {key of labels containing noise --> index of the noise column}. For example,
                     `noise_id={"y", -1}` indicate that `state_dict["y"][0][..., -1, ...]` is the
                     noise label.
    :type noise_id: dict
    """

    def __init__(
        self,
        axis=-2,
        key="X",
        check_meta_picks_in_gap=False,
        label_keys=None,
        noise_id={"y": -1},
    ):
        if isinstance(key, str):
            self.key = (key, key)
        else:
            self.key = key

        if not isinstance(label_keys, list):
            if label_keys is None:
                label_keys = []
            else:
                label_keys = [label_keys]

        self.label_keys = []
        for key in label_keys:
            if isinstance(key, tuple):
                self.label_keys.append(key)
            else:
                self.label_keys.append((key, key))
        self.noise_id = noise_id

        self.axis = axis
        self.check_meta_picks_in_gap = check_meta_picks_in_gap

    def __call__(self, state_dict):
        x, metadata = state_dict[self.key[0]]

        if self.key[0] != self.key[1]:
            # Ensure data and metadata are not modified inplace unless input and output key are anyhow identical
            metadata = copy.deepcopy(metadata)
            x = x.copy()

        axis = self.axis
        if axis < 0:
            axis += x.ndim

        n_channels = x.shape[axis]
        n_drop = np.random.randint(n_channels)  # Number of channels to drop

        if n_drop > 0:
            drop_channels = np.arange(n_channels)
            np.random.shuffle(drop_channels)
            drop_channels = drop_channels[:n_drop]

            for i in range(x.ndim):
                if i < axis:
                    drop_channels = np.expand_dims(drop_channels, 0)
                elif i > axis:
                    drop_channels = np.expand_dims(drop_channels, -1)

            np.put_along_axis(x, drop_channels, 0, axis=axis)
            if self.check_meta_picks_in_gap:
                if np.allclose(x, 0):
                    # if all channels are zeros, ignore original phase arrivals
                    for key in metadata.keys():
                        if key.endswith("_arrival_sample"):
                            if isinstance(metadata[key], (int, np.integer, float)):
                                # single window case
                                metadata[key] = np.nan
                            else:
                                # multi-window case
                                metadata[key] = [np.nan] * len(metadata[key])
            if self.label_keys:
                if np.allclose(x, 0):
                    for label_key in self.label_keys:
                        y, _ = state_dict[label_key[0]]
                        if label_key[0] != label_key[1]:
                            y = y.copy()
                        y[...] = 0
                        if label_key[0] in self.noise_id:
                            y[..., self.noise_id[label_key[0]], :] = 1
                        state_dict[label_key[1]] = (y, copy.deepcopy(metadata))

        state_dict[self.key[1]] = (x, metadata)


class AddGap:
    """
    Adds a gap into the data by zeroing out entries.

    :param axis: Sample dimension, defaults to -1.
    :type axis: int
    :param key: The keys for reading from and writing to the state dict.
                If key is a single string, the corresponding entry in state dict is modified.
                Otherwise, a 2-tuple is expected, with the first string indicating the key to
                read from and the second one the key to write to.
    :type key: str, tuple[str, str]
    :param metadata_picks_in_gap_threshold: If it is not None, check whether the picks in the metadata
                                   is within the gap. If a pick is within the gap and the
                                   distance from the pick to the gap border is larger than
                                   `metadata_picks_in_gap_threshold` (unit: sample), the corresponding
                                   arrival sample in the metadata will be set to NaN.
                                   If it is None, the metadata will not be modified
    :type metadata_picks_in_gap_threshold: int, None
    :param label_keys: Specify the labels to which the gap is applied
    :type label_keys: str, tuple[str,str], None
    :param noise_id: {key of labels containing noise --> index of the noise column}. For example,
                     `noise_id={"y", -1}` indicate that `state_dict["y"][0][..., -1, ...]` is the
                     noise label.
    :type noise_id: dict
    """

    def __init__(
        self,
        axis=-1,
        key="X",
        metadata_picks_in_gap_threshold=None,
        label_keys=None,
        noise_id={"y": -1},
    ):
        if isinstance(key, str):
            self.key = (key, key)
        else:
            self.key = key

        self.axis = axis

        if not isinstance(label_keys, list):
            if label_keys is None:
                label_keys = []
            else:
                label_keys = [label_keys]

        self.label_keys = []
        for key in label_keys:
            if isinstance(key, tuple):
                self.label_keys.append(key)
            else:
                self.label_keys.append((key, key))
        self.noise_id = noise_id

        if isinstance(metadata_picks_in_gap_threshold, int):
            self.metadata_picks_in_gap_threshold = metadata_picks_in_gap_threshold
        else:
            self.metadata_picks_in_gap_threshold = None

    def __call__(self, state_dict):
        x, metadata = state_dict[self.key[0]]

        if self.key[0] != self.key[1]:
            # Ensure data and metadata are not modified inplace unless input and output key are anyhow identical
            metadata = copy.deepcopy(metadata)
            x = x.copy()

        axis = self.axis
        if axis < 0:
            axis += x.ndim

        n_samples = x.shape[axis]

        gap_start = np.random.randint(n_samples - 1)
        gap_end = np.random.randint(gap_start, n_samples)
        gap = np.arange(gap_start, gap_end, dtype=int)

        for i in range(x.ndim):
            if i < axis:
                gap = np.expand_dims(gap, 0)
            elif i > axis:
                gap = np.expand_dims(gap, -1)

        np.put_along_axis(x, gap, 0, axis=axis)

        if self.metadata_picks_in_gap_threshold is not None:
            for key in metadata.keys():
                if key.endswith("_arrival_sample"):
                    if isinstance(metadata[key], (int, np.integer, float)):
                        # Handle single window case
                        if (
                            min(metadata[key] - gap_start, gap_end - 1 - metadata[key])
                            >= self.metadata_picks_in_gap_threshold
                        ):
                            metadata[key] = np.nan
                    else:
                        # Handle multi-window case
                        for j in range(len(metadata[key])):
                            if (
                                min(
                                    metadata[key][j] - gap_start,
                                    gap_end - 1 - metadata[key][j],
                                )
                                >= self.metadata_picks_in_gap_threshold
                            ):
                                try:
                                    metadata[key][j] = np.nan
                                except ValueError:
                                    metadata[key] = metadata[key].astype(np.float64)
                                    metadata[key][j] = np.nan
        state_dict[self.key[1]] = (x, metadata)

        for label_key in self.label_keys:
            y, _ = state_dict[label_key[0]]
            if label_key[0] != label_key[1]:
                y = y.copy()
            np.put_along_axis(y, gap, 0, axis=axis)
            if label_key[0] in self.noise_id:
                y[..., self.noise_id[label_key[0]], gap] = 1

            state_dict[label_key[1]] = (y, copy.deepcopy(metadata))


class RandomArrayRotation:
    """
    Randomly rotates a set of arrays, i.e., shifts samples along an axis and puts the end samples to the start.
    The same rotation will be applied to each array.
    All arrays need to have the same length along the target axis.

    .. warning::
        This augmentation does **not** modify the metadata, as positional entries anyhow become non-unique
        after rotation. Workflows should therefore always first generate labels from metadata and then jointly
        rotate data and labels.

    :param keys: Single key specification or list of key specifications.
                 Each key specification is either a string, for identical input and output keys,
                 or as a tuple of two strings, input and output keys.
                 Defaults to "X".
    :type keys: Union[list[Union[str, tuple[str, str]]], str, tuple[str,str]]
    :param axis: Sample axis. Either a single integer or a list of integers for multiple keys.
                 If a single integer but multiple keys are provided, the same axis will be used for each key.
                 Defaults to -1.
    :type axis: Union[int, list[int]]
    """

    def __init__(self, keys="X", axis=-1):
        # Single key
        if not isinstance(keys, list):
            keys = [keys]

        # Resolve identical input and output keys
        self.keys = []
        for key in keys:
            if isinstance(key, tuple):
                self.keys.append(key)
            else:
                self.keys.append((key, key))

        if isinstance(axis, list):
            self.axis = axis
        else:
            self.axis = [axis] * len(self.keys)

    def __call__(self, state_dict):
        rotation = None
        n_samples = None

        for key, axis in zip(self.keys, self.axis):
            x, metadata = state_dict[key[0]]

            if key[0] != key[1]:
                # Ensure metadata is not modified inplace unless input and output key are anyhow identical
                metadata = copy.deepcopy(metadata)

            if n_samples is None:
                n_samples = x.shape[axis]
                rotation = np.random.randint(n_samples)
            else:
                if n_samples != x.shape[axis]:
                    raise ValueError(
                        "RandomArrayRotation requires all inputs to be of identical length along "
                        "the provided axis."
                    )

            x = np.roll(x, rotation, axis=axis)

            state_dict[key[1]] = (x, metadata)


class GaussianNoise:
    """
    Adds point-wise independent Gaussian noise to an array.

    :param scale: Tuple of minimum and maximum relative amplitude of the noise.
                  Relative amplitude is defined as the quotient of the standard deviation of the noise and
                  the absolute maximum of the input array.
    :type scale: tuple[float, float]
    :param key: The keys for reading from and writing to the state dict.
                If key is a single string, the corresponding entry in state dict is modified.
                Otherwise, a 2-tuple is expected, with the first string indicating the key to
                read from and the second one the key to write to.
    :type key: str, tuple[str, str]
    """

    def __init__(self, scale=(0, 0.15), key="X"):
        if isinstance(key, str):
            self.key = (key, key)
        else:
            self.key = key

        self.scale = scale

    def __call__(self, state_dict):
        x, metadata = state_dict[self.key[0]]

        if self.key[0] != self.key[1]:
            # Ensure metadata is not modified inplace unless input and output key are anyhow identical
            metadata = copy.deepcopy(metadata)

        scale = np.random.uniform(*self.scale) * np.max(np.abs(x))
        noise = np.random.randn(*x.shape).astype(x.dtype) * scale
        x = x + noise

        state_dict[self.key[1]] = (x, metadata)

    def __str__(self):
        return f"GaussianNoise (Scale (mu={self.scale[0]}, sigma={self.scale[1]}))"


class RotateHorizontalComponents:
    """
    Rotates horizontal components either by a given value alpha in rad or by an arbitrary angle between -pi and +pi.

    :param alpha: Angle in rad for rotation of horizontal components.
                  If alpha is None, a random angle is selected each time the method is called, otherwise the angle is
                  constant.
                  Default value is None, i.e. the angle changes with every call.
    :param components: Defines which components are rotated.
                       Default components are N and E.
    :param key: The keys for reading from and writing to the state dict.
                If key is a single string, the corresponding entry in state dict is modified.
                Otherwise, a 2-tuple is expected, with the first string indicating the key to
                read from and the second one the key to write to.
    """

    def __init__(
        self, alpha: (None, float, int) = None, components: str = "NE", key: str = "X"
    ):
        if isinstance(key, str):
            self.key = (key, key)
        else:
            self.key = key

        self.components = components
        self.alpha = alpha

        if len(self.components) != 2:
            msg = f"Only two components can be rotated and not {len(self.components)}."
            raise ValueError(msg)

    def __call__(self, state_dict) -> np.array:
        x, metadata = state_dict[self.key[0]]

        if self.key[0] != self.key[1]:
            # Ensure metadata is not modified inplace unless input and output key are anyhow identical
            metadata = copy.deepcopy(metadata)
            x = x.copy()

        # Create random angle alpha if alpha is not given in init
        if self.alpha is None:
            alpha = np.random.uniform(-np.pi, np.pi)
        else:
            alpha = self.alpha

        trace_components = metadata.get("trace_component_order")
        if not trace_components:
            msg = "Keyword 'trace_component_order' is missing in metadata, therefore rotation is not possible."
            raise ValueError(msg)

        # Check whether required trace components are in metadata trace components
        for component in self.components:
            if component not in trace_components:
                msg = f"Component {component} is not in given trace components ({trace_components})."
                raise ValueError(msg)

        data_comp1 = copy.copy(x[trace_components.index(self.components[0]), :])
        data_comp2 = copy.copy(x[trace_components.index(self.components[1]), :])

        # Rotate by angle alpha
        x[trace_components.index(self.components[0]), :] = data_comp1 * np.cos(
            alpha
        ) - data_comp2 * np.sin(alpha)
        x[trace_components.index(self.components[1]), :] = data_comp1 * np.sin(
            alpha
        ) + data_comp2 * np.cos(alpha)

        state_dict[self.key[1]] = (x, metadata)

    def __str__(self):
        if not self.alpha:
            return f"Rotation of {self.components} components by arbitrary angle"
        else:
            return f"Rotation of {self.components} components by {self.alpha:.2f} rad"


class RealNoise:
    """
    Adds recorded noise from an extra noise data set to the data.
    If noise should only be added to e.g. 50% of the samples, you can wrap this augmentation using :py:class:`OneOf`
    like this:
    ``sbg.OneOf(augmentations=[sbg.RealNoise(...), sbg.NullAugmentation()], probabilities=[0.5, 0.5])``

    This method was inspired by the following publication:

    .. admonition:: Citation

        Jun Zhu, Lihua Fang, Fajun Miao, Liping Fan, Ji Zhang,
        Zefeng Li (2024).
        Deep learning and transfer learning of earthquake and
        quarry-blast discrimination: applications to southern
        California and eastern Kentucky
        Geophysical Journal International (236)

        https://doi.org/10.1093/gji/ggad463

    :param noise_dataset: WaveformDataset that only contains noise traces
    :param scale: Tuple of minimum and maximum relative amplitude of the noise.
                  Relative amplitude is defined either by the absolute maximum or the root-mean-square of input array
                  (see scaling_type). Default value is 0.5
    :param key: The keys for reading from and writing to the state dict.
                If key is a single string, the corresponding entry in state dict is modified.
                Otherwise, a 2-tuple is expected, with the first string indicating the key to
                read from and the second one the key to write to.
    :param scaling_type: Method how to find the relative amplitude of the input array. Either from the absolute maximum
                         (peak) or from the standard deviation (std). Default is peak.
    :param metadata_thresholds: Dictionary containing keys from metadata and threshold values as items to avoid
                                adding noise samples, if e.g. the signal-to-noise ratio is below a certain threshold:
                                ``metadata_thresholds={"trace_Z_snr_db": 10}``
                                In the example above, noise is only added when SNR of signal of the Z-component is equal
                                or greater than 10.
                                Default is None
    """

    def __init__(
        self,
        noise_dataset: seisbench.data.base.WaveformDataset,
        scale: tuple = (0, 1),
        scaling_type: str = "peak",
        metadata_thresholds: (dict, None) = None,
        key: str = "X",
    ):
        if isinstance(key, str):
            self.key = (key, key)
        else:
            self.key = key

        if scaling_type.lower() not in ["std", "peak"]:
            msg = "Argument scaling_type must be either 'std' or 'peak'."
            raise ValueError(msg)

        self.noise_dataset = noise_dataset
        self.scale = scale
        self.scaling_type = scaling_type.lower()
        self.noise_generator = GenericGenerator(noise_dataset)
        self.metadata_thresholds = metadata_thresholds
        self.noise_samples = len(noise_dataset)

    def __call__(self, state_dict):
        x, metadata = state_dict[self.key[0]]

        if self.key[0] != self.key[1]:
            # Ensure data and metadata is not modified inplace unless input and output key are anyhow identical
            metadata = copy.deepcopy(metadata)
            x = x.copy()

        # Check all requirements from metadata thresholds
        # If value from metadata is below given threshold value, then x is returned without added noise
        if self.metadata_thresholds:
            for threshold_key, item in self.metadata_thresholds.items():
                if metadata[threshold_key] < item:
                    state_dict[self.key[1]] = (x, metadata)
                    return

        # Defining scale for noise amplitude
        scale = np.random.uniform(*self.scale)

        if self.scaling_type == "peak":
            scale = scale * np.max(np.abs(x - np.mean(x, axis=-1, keepdims=True)))
        elif self.scaling_type == "std":
            scale = scale * np.std(x)

        # Draw random noise sample from the dataset and cut to same length as x
        n = self.noise_generator[np.random.randint(low=0, high=self.noise_samples)]["X"]

        # Removing mean from noise samples
        n -= np.mean(n, axis=-1, keepdims=True)

        # Normalize noise samples
        if self.scaling_type == "peak":
            n = n / np.max(np.abs(n))
        elif self.scaling_type == "std":
            n = n / np.std(n)
        n = n * scale

        # Cutting noise to same length as x
        if n.shape[1] - x.shape[1] < 0:
            msg = (
                f"The shape of the data ({x.shape}) and the noise ({n.shape}) must either be the same or the "
                f"shape of the noise must be larger than the shape of the data."
            )
            raise ValueError(msg)

        if n.shape[1] - x.shape[1] > 0:
            spoint = np.random.randint(low=0, high=n.shape[1] - x.shape[1])
        else:
            spoint = 0
        n = n[:, spoint : spoint + x.shape[1]]

        # Add noise and signal to create noisy signal
        x = x + n

        state_dict[self.key[1]] = (x, metadata)

    def __str__(self):
        return (
            f"RealNoise (dataset={self.noise_dataset}, probability={self.probability}, scale={self.scale}, "
            f"scaling_type={self.scaling_type})"
        )
