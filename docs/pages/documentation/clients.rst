.. _clients:

seisbench.clients
=================

``seisbench.clients`` provides a client for querying precomputed seismic phase picks
from S3-hosted catalogs, without downloading raw waveforms or running a picker.
Install the optional dependencies with::

    pip install seisbench[clients]

PickClient
----------

.. autoclass:: seisbench.clients.PickClient
   :members:
   :undoc-members:
   :show-inheritance:

Exceptions
----------

.. automodule:: seisbench.clients.exceptions
   :members:
   :undoc-members:
   :show-inheritance:
