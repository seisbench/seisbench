"""
seisbench.clients
=================

Client for querying precomputed seismic phase picks from S3-hosted catalogs.

Install optional dependencies with::

    pip install seisbench[clients]

Example::

    from seisbench.clients import PickClient
    from obspy import UTCDateTime

    client = PickClient("quakescope-obs")
    picks = client.get_picks(
        "OO", "AXAS1", "", UTCDateTime("2021-01-01"), UTCDateTime("2021-01-07")
    )
"""

from .pick_client import PickClient

__all__ = ["PickClient"]
