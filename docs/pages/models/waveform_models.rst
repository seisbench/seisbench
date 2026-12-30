.. _waveform_models:

SeisBench Waveform Models
=========================

Overview
-------------------------

SeisBench offers the abstract class :py:class:`~seisbench.models.base.WaveformModel` that every SeisBench model working
on classical waveforms should inherit from. This class offers two core functions, ``annotate`` and ``classify``.
Both of the functions are automatically generated based on configurations and submethods implemented in the specific model.
The :py:class:`~seisbench.models.base.WaveformModel` bridges the gap between the pytorch interface of the models and the obspy interface common in seismology.
It automatically assembles obspy streams into pytorch tensors and reassembles the results into streams.
It also takes care of batch processing.
Computations can be run on GPU by simply moving the model to GPU.

The ``annotate`` function takes an obspy stream object as input and returns annotations as stream again.
For example, for picking models the output would be the characteristic functions, i.e., the pick probabilities over time.

.. code-block:: python

    stream = obspy.read("my_waveforms.mseed")
    annotations = model.annotate(stream)  # Returns obspy stream object with annotations

The ``classify`` function also takes an obspy stream as input, but in contrast to the ``annotate`` function returns discrete results.
The structure of these results might be model dependent.
For example, a pure picking model will return a list of picks, while a picking and detection model might return a list of picks and a list of detections.

.. code-block:: python

    stream = obspy.read("my_waveforms.mseed")
    outputs = model.classify(stream)  # Returns a list of picks
    print(outputs)

Both ``annotate`` and ``classify`` can be supplied with waveforms from multiple stations at once and will automatically handle the correct grouping of the traces.
For details on how to build your own model with SeisBench, check the documentation of :py:class:`~seisbench.models.base.WaveformModel`.
For details on how to apply models, check out the :ref:`examples`.

Models integrated into SeisBench
--------------------------------

You don't have to build models from scratch if you don't want to. SeisBench integrates the following notable models from the literature
for you to use. Again, as they inherit from the common SeisBench model interface, all these deep learning models are constructed through
PyTorch. Where possible, the original trained weights are imported and made available. These can be accessed via the ``from_pretrained``
method. For a more in-depth explanation, see the :ref:`examples`.

+--------------------------------------------------------------+-------------------------------------------+
| Integrated models                                            | Task                                      |
+==============================================================+===========================================+
| :py:class:`~seisbench.models.aepicker.BasicPhaseAE`          | Phase Picking                             |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.cred.CRED`                      | Earthquake Detection                      |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.dpp.DPP`                        | Phase Picking                             |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.dkpn.DKPN`                      | Phase Picking                             |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.depthphase.DepthPhaseNet`       | Depth estimation from depth phases        |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.depthphase.DepthPhaseTEAM`      | Depth estimation from depth phases        |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.deepdenoiser.DeepDenoiser`      | Denoising                                 |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.seisdae.SeisDAE`                | Denoising                                 |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.eqtransformer.EQTransformer`    | Earthquake Detection/Phase Picking        |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.eqtp.EQTP`                      | Phase Picking/Polarity Picking            |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.eqcct.EQCCTP`                   | Phase Picking                             |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.eqcct.EQCCTS`                   | Phase Picking                             |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.equipol.EquiPol`                | Polarity Picking                          |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.gpd.GPD`                        | Phase Picking                             |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.lfe_detect.LFEDetect`           | Phase Picking (Low-frequency earthquakes) |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.obstransformer.OBSTransformer`  | Earthquake Detection/Phase Picking        |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.phasehunter.PhaseHunter`        | Phase Picking                             |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.phasenet.PhaseNet`              | Phase Picking                             |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.phasenet.PhaseNetLight`         | Phase Picking                             |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.pickblue.PickBlue`              | Earthquake Detection/Phase Picking        |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.rpnet.RPNet`                    | Polarity Picking                          |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.seist.SeisT`                    | Earthquake Detection/Phase Picking        |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.skynet.Skynet`                  | Phase Picking                             |
+--------------------------------------------------------------+-------------------------------------------+
| :py:class:`~seisbench.models.phasenet.VariableLengthPhaseNet`| Phase Picking                             |
+--------------------------------------------------------------+-------------------------------------------+

Currently integrated models are capable of earthquake detection and phase picking, waveform denoising,
depth estimation, and low-frequency earthquake phase picking.
Furthermore, with SeisBench you can build ML models to perform general seismic tasks such as magnitude and
source parameter estimation, hypocentre determination etc.
