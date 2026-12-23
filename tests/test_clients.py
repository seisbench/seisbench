"""
Unit tests for seisbench.clients.PickClient.

All tests use a mock S3 backend — no live network connections required.
The tests are skipped automatically when the optional client dependencies
(s3fs, pyarrow) are not installed.
"""
from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd
import pytest
from obspy import UTCDateTime

# Skip the entire module if optional dependencies are absent
pytest.importorskip("s3fs", reason="seisbench[clients] not installed")
pytest.importorskip("pyarrow", reason="seisbench[clients] not installed")

from seisbench.clients import PickClient
from seisbench.clients.exceptions import (
    PickClientNotFoundError,
)
from seisbench.clients.pick_client import (
    _filter_tid,
    _parse_url,
    _to_utc,
    _year_months,
)


# ---------------------------------------------------------------------------
# Fixtures: in-memory parquet bytes
# ---------------------------------------------------------------------------
def _make_picks_parquet(rows: list[dict]) -> bytes:
    """Serialise *rows* to Parquet bytes, mimicking the catalog pick schema."""
    df = pd.DataFrame(rows)
    for col in ("start", "peak", "end"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True)
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def _make_stations_parquet(rows: list[dict]) -> bytes:
    df = pd.DataFrame(rows)
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def _make_availability_parquet(rows: list[dict]) -> bytes:
    df = pd.DataFrame(rows)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


# Shared test picks
_PICK_ROWS = [
    {
        "tid": "OO.AXAS1.",
        "cha": "HH",
        "pha": "P",
        "start": "2021-01-02T10:00:00Z",
        "peak": "2021-01-02T10:00:01Z",
        "end": "2021-01-02T10:00:02Z",
        "conf": 0.9,
        "amp": float("nan"),
        "amp_vel": 1e-6,
        "rid": "run-001",
    },
    {
        "tid": "OO.AXAS1.",
        "cha": "HH",
        "pha": "S",
        "start": "2021-01-02T10:00:03Z",
        "peak": "2021-01-02T10:00:04Z",
        "end": "2021-01-02T10:00:05Z",
        "conf": 0.8,
        "amp": float("nan"),
        "amp_vel": 2e-6,
        "rid": "run-001",
    },
    {
        "tid": "OO.AXAS2.",
        "cha": "HH",
        "pha": "P",
        "start": "2021-01-02T11:00:00Z",
        "peak": "2021-01-02T11:00:01Z",
        "end": "2021-01-02T11:00:02Z",
        "conf": 0.3,
        "amp": float("nan"),
        "amp_vel": float("nan"),
        "rid": "run-001",
    },
]

_STATION_ROWS = [
    {
        "id": "OO.AXAS1.",
        "latitude": 45.9,
        "longitude": -130.0,
        "elevation": -1500.0,
    },
    {
        "id": "OO.AXAS2.",
        "latitude": 44.0,
        "longitude": -128.0,
        "elevation": -2000.0,
    },
]

_AVAILABILITY_ROWS = [
    {"tid": "OO.AXAS1.", "date": "2021-01-02", "status": "loaded", "cha": "HH", "npks": 2, "detail": None},
    {"tid": "OO.AXAS1.", "date": "2021-01-03", "status": "no_data", "cha": None, "npks": None, "detail": None},
]

_RUN_INFO = {
    "run_id": "run-001",
    "model": "PhaseNet",
    "weight": "obs",
    "p_threshold": "0.2",
    "s_threshold": "0.2",
    "seisbench_version": "0.12.5",
    "weight_version": "1",
}


# ---------------------------------------------------------------------------
# MockFS: simulates s3fs.S3FileSystem
# ---------------------------------------------------------------------------
class MockFS:
    """
    Minimal mock of s3fs.S3FileSystem backed by an in-memory dict of
    path → bytes.  Supports exists(), ls(), cat(), and open().
    """

    def __init__(self, files: dict[str, bytes]):
        self._files = files

    def exists(self, path: str) -> bool:
        return path in self._files

    def ls(self, prefix: str, detail: bool = False) -> list[str]:
        """Return immediate children of *prefix* (like S3 ListObjects)."""
        prefix = prefix.rstrip("/") + "/"
        seen, children = set(), []
        for key in self._files:
            if key.startswith(prefix):
                rest = key[len(prefix):]
                # Return first path component (file or sub-prefix)
                child = rest.split("/")[0]
                full = f"{prefix.rstrip('/')}/{child}"
                if full not in seen:
                    seen.add(full)
                    children.append(full)
        return children

    def cat(self, path: str) -> bytes:
        if path not in self._files:
            raise FileNotFoundError(path)
        return self._files[path]

    def open(self, path: str, mode: str = "rb"):
        data = self.cat(path)
        return io.BytesIO(data)


def _build_mock_fs(
    picks_rows=None, station_rows=None, availability_rows=None, run_info=None
) -> MockFS:
    """Build a MockFS with the catalog layout of quakescope-picks-2026/obs."""
    files = {}
    bucket_prefix = "quakescope-picks-2026/obs"

    # stations.parquet
    srows = station_rows if station_rows is not None else _STATION_ROWS
    files[f"{bucket_prefix}/stations.parquet"] = _make_stations_parquet(srows)

    # picks for OO, 2021-01
    prows = picks_rows if picks_rows is not None else _PICK_ROWS
    picks_bytes = _make_picks_parquet(prows)
    files[f"{bucket_prefix}/picks/network=OO/year=2021/month=01/shard-0001.parquet"] = picks_bytes

    # availability
    arows = availability_rows if availability_rows is not None else _AVAILABILITY_ROWS
    files[f"{bucket_prefix}/availability/network=OO/availability.parquet"] = (
        _make_availability_parquet(arows)
    )

    # run record
    rinfo = run_info if run_info is not None else _RUN_INFO
    files[f"{bucket_prefix}/runs/run-001.json"] = json.dumps(rinfo).encode()

    return MockFS(files)


def _make_client(fs: MockFS) -> PickClient:
    """
    Create a PickClient backed by *fs*, bypassing actual S3 and network checks.
    """
    with patch("seisbench.clients.pick_client._make_fs", return_value=fs):
        client = PickClient.__new__(PickClient)
        client._url = "https://quakescope-picks-2026.s3.us-east-2.amazonaws.com/obs"
        client._anon = True
        client._bucket = "quakescope-picks-2026"
        client._prefix = "obs"
        client._region = "us-east-2"
        client._endpoint = None
        client._fs = fs
        client._stations_cache = None
        client._runs_cache = {}
        # Skip network check
        return client


# ===========================================================================
# Tests: URL parsing
# ===========================================================================
class TestParseUrl:
    def test_s3_uri(self):
        b, p, r, e = _parse_url("s3://my-bucket/catalog/obs")
        assert b == "my-bucket"
        assert p == "catalog/obs"
        assert r is None
        assert e is None

    def test_aws_https(self):
        url = "https://quakescope-picks-2026.s3.us-east-2.amazonaws.com/obs"
        b, p, r, e = _parse_url(url)
        assert b == "quakescope-picks-2026"
        assert p == "obs"
        assert r == "us-east-2"
        assert e is None

    def test_custom_endpoint(self):
        url = "https://ncedc-storage.example.com/picks-bucket/western"
        b, p, r, e = _parse_url(url)
        assert b == "picks-bucket"
        assert p == "western"
        assert r is None
        assert e == "https://ncedc-storage.example.com"

    def test_trailing_slash_stripped(self):
        _, p, _, _ = _parse_url("s3://bucket/prefix/")
        assert not p.endswith("/")


# ===========================================================================
# Tests: helper functions
# ===========================================================================
class TestHelpers:
    def test_to_utc_utcdatetime(self):
        t = UTCDateTime("2021-01-02T10:00:00")
        dt = _to_utc(t)
        assert dt.tzinfo is not None
        assert dt.year == 2021

    def test_to_utc_naive_datetime(self):
        t = datetime(2021, 1, 2, 10, 0, 0)  # noqa: DTZ001  intentionally naive
        dt = _to_utc(t)
        assert dt.tzinfo == timezone.utc

    def test_to_utc_aware_datetime(self):
        t = datetime(2021, 1, 2, 10, 0, 0, tzinfo=timezone.utc)
        assert _to_utc(t) == t

    def test_year_months_single(self):
        s = datetime(2021, 1, 15, tzinfo=timezone.utc)
        e = datetime(2021, 1, 20, tzinfo=timezone.utc)
        assert _year_months(s, e) == [(2021, 1)]

    def test_year_months_multi(self):
        s = datetime(2020, 11, 1, tzinfo=timezone.utc)
        e = datetime(2021, 2, 1, tzinfo=timezone.utc)
        assert _year_months(s, e) == [(2020, 11), (2020, 12), (2021, 1), (2021, 2)]

    def test_filter_tid_exact(self):
        df = pd.DataFrame({"tid": ["OO.AXAS1.", "OO.AXAS2.", "CI.BKS.00"]})
        result = _filter_tid(df, "OO", "AXAS1", "")
        assert list(result["tid"]) == ["OO.AXAS1."]

    def test_filter_tid_wildcard_star(self):
        df = pd.DataFrame({"tid": ["OO.AXAS1.", "OO.AXAS2.", "CI.BKS.00"]})
        result = _filter_tid(df, "OO", "*", None)
        assert len(result) == 2

    def test_filter_tid_wildcard_question(self):
        df = pd.DataFrame({"tid": ["PB.B001.", "PB.B010.", "PB.B100.", "CI.ABC."]})
        result = _filter_tid(df, "PB", "B0??", None)
        assert set(result["tid"]) == {"PB.B001.", "PB.B010."}

    def test_filter_tid_all_wildcard(self):
        df = pd.DataFrame({"tid": ["OO.AXAS1.", "CI.BKS.00"]})
        result = _filter_tid(df, "*", "*", None)
        assert len(result) == 2


# ===========================================================================
# Tests: PickClient
# ===========================================================================
class TestPickClient:
    @pytest.fixture
    def client(self):
        fs = _build_mock_fs()
        return _make_client(fs)

    def test_repr(self, client):
        assert "PickClient" in repr(client)

    def test_get_picks_basic(self, client):
        picks = client.get_picks(
            "OO", "AXAS1", "", UTCDateTime("2021-01-01"), UTCDateTime("2021-01-31")
        )
        assert isinstance(picks, pd.DataFrame)
        assert len(picks) == 2
        assert set(picks["pha"]) == {"P", "S"}
        # Sorted by peak time
        assert picks["peak"].is_monotonic_increasing

    def test_get_picks_phase_filter(self, client):
        picks = client.get_picks(
            "OO", "AXAS1", "", UTCDateTime("2021-01-01"), UTCDateTime("2021-01-31"),
            phase="P",
        )
        assert len(picks) == 1
        assert picks.iloc[0]["pha"] == "P"

    def test_get_picks_phase_list(self, client):
        picks = client.get_picks(
            "OO", "*", "", UTCDateTime("2021-01-01"), UTCDateTime("2021-01-31"),
            phase=["P"],
        )
        assert all(picks["pha"] == "P")

    def test_get_picks_wildcard_station(self, client):
        picks = client.get_picks(
            "OO", "AXAS*", "", UTCDateTime("2021-01-01"), UTCDateTime("2021-01-31")
        )
        assert len(picks) == 3
        assert set(picks["tid"]) == {"OO.AXAS1.", "OO.AXAS2."}

    def test_get_picks_no_match(self, client):
        picks = client.get_picks(
            "OO", "ZZZZ", "", UTCDateTime("2021-01-01"), UTCDateTime("2021-01-31")
        )
        assert picks.empty
        # Empty result still has the right columns
        assert "peak" in picks.columns
        assert "conf" in picks.columns

    def test_get_picks_time_filter(self, client):
        # Window before the picks
        picks = client.get_picks(
            "OO", "*", "", UTCDateTime("2020-01-01"), UTCDateTime("2020-12-31")
        )
        assert picks.empty

    def test_get_picks_timestamps_utc(self, client):
        picks = client.get_picks(
            "OO", "AXAS1", "", UTCDateTime("2021-01-01"), UTCDateTime("2021-01-31")
        )
        assert picks["peak"].dt.tz is not None

    def test_get_picks_deduplication(self):
        """Duplicate rows (from shard restarts) are removed."""
        dup_rows = _PICK_ROWS + [_PICK_ROWS[0]]  # Duplicate first row
        fs = _build_mock_fs(picks_rows=dup_rows)
        client = _make_client(fs)
        picks = client.get_picks(
            "OO", "AXAS1", "", UTCDateTime("2021-01-01"), UTCDateTime("2021-01-31")
        )
        assert len(picks) == 2  # Duplicate removed

    def test_get_availability_basic(self, client):
        avail = client.get_availability(
            "OO", "AXAS1", "", UTCDateTime("2021-01-01"), UTCDateTime("2021-01-31")
        )
        assert isinstance(avail, pd.DataFrame)
        assert len(avail) == 2
        assert set(avail["status"]) == {"loaded", "no_data"}

    def test_get_availability_time_filter(self, client):
        avail = client.get_availability(
            "OO", "AXAS1", "", UTCDateTime("2021-01-02"), UTCDateTime("2021-01-02")
        )
        assert len(avail) == 1
        assert avail.iloc[0]["status"] == "loaded"

    def test_get_availability_empty(self, client):
        avail = client.get_availability(
            "OO", "AXAS1", "", UTCDateTime("2020-01-01"), UTCDateTime("2020-12-31")
        )
        assert avail.empty

    def test_get_stations_all(self, client):
        stations = client.get_stations()
        assert isinstance(stations, pd.DataFrame)
        assert len(stations) == 2

    def test_get_stations_network_filter(self, client):
        stations = client.get_stations(network="OO")
        assert len(stations) == 2

    def test_get_stations_station_filter(self, client):
        stations = client.get_stations(station="AXAS1")
        assert len(stations) == 1
        assert stations.iloc[0]["id"] == "OO.AXAS1."

    def test_get_stations_bbox(self, client):
        # Only AXAS1 is at lat 45.9
        stations = client.get_stations(minlatitude=45.0)
        assert len(stations) == 1
        assert stations.iloc[0]["id"] == "OO.AXAS1."

    def test_get_stations_circular(self, client):
        # Both stations are within 5 degrees of (45.0, -129.0)
        stations = client.get_stations(latitude=45.0, longitude=-129.0, maxradius=5.0)
        assert len(stations) == 2

    def test_get_stations_circular_minradius(self, client):
        # Neither station is more than 5 degrees away from (45.0, -129.0)
        stations = client.get_stations(
            latitude=45.0, longitude=-129.0, minradius=5.0, maxradius=20.0
        )
        assert len(stations) == 0

    def test_get_stations_caches(self, client):
        """Stations parquet is read only once."""
        _ = client.get_stations()
        original_cache = client._stations_cache
        _ = client.get_stations()
        assert client._stations_cache is original_cache

    def test_get_picks_by_area(self, client):
        picks = client.get_picks_by_area(
            UTCDateTime("2021-01-01"), UTCDateTime("2021-01-31"),
            minlatitude=45.0,
        )
        # Only AXAS1 (lat 45.9) matches; it has 2 picks
        assert len(picks) == 2
        assert all(picks["tid"] == "OO.AXAS1.")

    def test_get_picks_by_area_empty(self, client):
        picks = client.get_picks_by_area(
            UTCDateTime("2021-01-01"), UTCDateTime("2021-01-31"),
            minlatitude=90.0,  # No stations here
        )
        assert picks.empty

    def test_get_run_info(self, client):
        info = client.get_run_info("run-001")
        assert info["model"] == "PhaseNet"
        assert info["weight"] == "obs"

    def test_get_run_info_caches(self, client):
        info1 = client.get_run_info("run-001")
        info2 = client.get_run_info("run-001")
        assert info1 is info2

    def test_get_run_info_missing(self, client):
        with pytest.raises(PickClientNotFoundError):
            client.get_run_info("does-not-exist")

    def test_connection_error_on_missing_catalog(self):
        empty_fs = MockFS({})
        with pytest.raises(PickClientNotFoundError):
            _make_client(empty_fs)._check_reachable()


# ===========================================================================
# Tests: async interface
# ===========================================================================
class TestPickClientAsync:
    @pytest.fixture
    def client(self):
        return _make_client(_build_mock_fs())

    @pytest.mark.asyncio
    async def test_get_picks_async(self, client):
        picks = await client.get_picks_async(
            "OO", "AXAS1", "", UTCDateTime("2021-01-01"), UTCDateTime("2021-01-31")
        )
        assert len(picks) == 2

    @pytest.mark.asyncio
    async def test_get_availability_async(self, client):
        avail = await client.get_availability_async(
            "OO", "*", "", UTCDateTime("2021-01-01"), UTCDateTime("2021-01-31")
        )
        assert not avail.empty

    @pytest.mark.asyncio
    async def test_get_picks_by_area_async(self, client):
        picks = await client.get_picks_by_area_async(
            UTCDateTime("2021-01-01"), UTCDateTime("2021-01-31"),
            minlatitude=45.0,
        )
        assert len(picks) == 2


# ===========================================================================
# Tests: alias resolution
# ===========================================================================
class TestAliases:
    def test_known_aliases_resolve(self):
        from seisbench.clients.pick_client import _KNOWN_ALIASES, _parse_url
        for url in _KNOWN_ALIASES.values():
            bucket, _prefix, region, _endpoint = _parse_url(url)
            assert bucket == "quakescope-picks-2026"
            assert region == "us-east-2"
