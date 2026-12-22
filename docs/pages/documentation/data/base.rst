Base classes
============

General and WaveformDataset
---------------------------

.. automodule:: seisbench.data.base
    :members:
    :undoc-members:
    :show-inheritance:

Overlapping waveform windows
----------------------------

Use :func:`seisbench.data.find_overlapping_windows` to find traces that cover
some of the same time within a station or instrument group. This uses metadata
only, so it works without reading the waveforms.

.. code-block:: python

    import seisbench.data as sbd

    pairs = sbd.find_overlapping_windows(
        dataset.metadata, group_by=["station_network_code", "station_code"]
    )
    if len(pairs):
        overlapping_rows = dataset.metadata.iloc[pairs[0]]

Choose grouping columns that identify the instrument if the distinction
matters for your dataset. The metadata needs a start time, sample count,
sampling rate and the selected grouping values for each trace.

.. autofunction:: seisbench.data.find_overlapping_windows

SpectrumDataset
---------------
.. automodule:: seisbench.data.spectra_base
    :members:
    :undoc-members:
    :show-inheritance:


DASDataset
----------

.. automodule:: seisbench.data.das_base
    :members:
    :undoc-members:
    :show-inheritance:
