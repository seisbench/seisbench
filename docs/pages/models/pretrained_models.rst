.. _pretrained_models:

Loading pretrained models
=========================

For annotating waveforms in a meaningful way, trained model weights are required.
SeisBench offers a range of pretrained model weights through a common interface.
Model weights are downloaded on the first use and cached locally afterwards.
For some model weights, multiple versions are available.
For details on accessing these, check the documentation at :py:class:`~seisbench.models.base.SeisBenchModel.from_pretrained`.

.. code-block:: python

    import seisbench.models as sbm

    sbm.PhaseNet.list_pretrained()                  # Get available models
    model = sbm.PhaseNet.from_pretrained("geofon")  # Load the model trained on GEOFON

Pretrained models can not only be used for annotating data, but also offer a great starting point for transfer learning.

.. _choosing_a_picker:

How to choose a phase picker
----------------------------

Start with the instrument and the distance from the station to the earthquakes you expect.
The `SeisBench picker benchmark <https://doi.org/10.1029/2021JB023499>`_ found that
models trained on regional data transferred poorly to teleseismic records.

For three-component land stations, choose weights based on the events of interest:

* **Local earthquakes:** Compare ``PhaseNet`` and ``EQTransformer`` with weights trained
  on ``"stead"``. If you also need event detections, ``EQTransformer`` provides a detection
  curve alongside the P and S curves.
* **Teleseismic arrivals:** Try ``PhaseNet.from_pretrained("geofon")`` for P arrivals.
  The :ref:`GEOFON <benchmark_datasets>` dataset contains very few S labels at
  teleseismic distances. Check S picks separately before using them.
* **Volcanic earthquakes:** The ``"volpick"`` weights for both models were trained
  on `volcano-tectonic and long-period earthquakes <https://doi.org/10.1029/2024GL108438>`_.
  Evaluate the two event types separately, as long-period onsets can be gradual.

For **ocean-bottom stations**, :py:func:`~seisbench.models.pickblue.PickBlue` loads
``"obs"`` weights trained on three seismic components and a hydrophone
(``Z12H``). If your station lacks a hydrophone, test the picker on records without that
channel before using it on continuous data. See the
`PickBlue study <https://doi.org/10.1029/2023EA003332>`_ for the role of the hydrophone.

For **distributed acoustic sensing**, see :ref:`das_models`.

To inspect the training data before downloading a model, request the weight descriptions:

.. code-block:: python

    import seisbench.models as sbm

    descriptions = sbm.PhaseNet.list_pretrained(details=True)
    print(descriptions["geofon"])

Check the component order and sampling rate against your recordings. If you have only a
vertical channel, look for weights trained on that input. With ``strict=False``,
:py:meth:`~seisbench.models.base.WaveformModel.annotate` fills missing components with
zeros. This can change the picks.

Compare P and S picks separately against manual arrivals at representative stations.
Check how many arrivals you recover and how early or late you pick them. Include
continuous noise windows to count spurious picks per hour. If you adjust thresholds,
evaluate them on separate recordings.
