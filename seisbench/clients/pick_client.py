"""PickClient: query precomputed phase picks from an S3 catalog."""
from __future__ import annotations

import asyncio
import fnmatch
import json
import logging
from datetime import datetime, timezone
from typing import List, Optional, Union
from urllib.parse import urlparse

import nest_asyncio
import pandas as pd
from obspy import UTCDateTime

import seisbench.util as sbu
from .exceptions import (
    PickClientConnectionError,
    PickClientException,
    PickClientNotFoundError,
)

# Optional dependencies — raise helpful errors if missing
try:
    import s3fs as _s3fs
    import pyarrow.parquet as _pq
except ImportError:
    _s3fs = sbu.MissingOptionalDependency("s3fs", "seisbench[clients]")
    _pq = sbu.MissingOptionalDependency("pyarrow", "seisbench[clients]")

# Allow run_until_complete inside Jupyter's already-running event loop
nest_asyncio.apply()

logger = logging.getLogger("seisbench.clients")

# ---------------------------------------------------------------------------
# Known catalog aliases
# ---------------------------------------------------------------------------
_KNOWN_ALIASES = {
    "quakescope-western": (
        "https://quakescope-picks-2026.s3.us-east-2.amazonaws.com/western"
    ),
    "quakescope-obs": (
        "https://quakescope-picks-2026.s3.us-east-2.amazonaws.com/obs"
    ),
    "quakescope-2025": (
        "https://quakescope-picks-2026.s3.us-east-2.amazonaws.com/quakescope-2025"
    ),
}

# ---------------------------------------------------------------------------
# Empty DataFrame schemas
# ---------------------------------------------------------------------------
_PICKS_DTYPES = {
    "tid": "str",
    "cha": "str",
    "pha": "str",
    "conf": "float32",
    "amp": "float32",
    "amp_vel": "float32",
    "rid": "str",
}

_AVAILABILITY_DTYPES = {
    "tid": "str",
    "status": "str",
    "cha": "str",
    "npks": "float64",
    "detail": "str",
}


def _empty_picks() -> pd.DataFrame:
    df = pd.DataFrame({k: pd.Series(dtype=v) for k, v in _PICKS_DTYPES.items()})
    for col in ("start", "peak", "end"):
        df[col] = pd.Series(dtype="datetime64[ns, UTC]")
    return df


def _empty_availability() -> pd.DataFrame:
    df = pd.DataFrame({k: pd.Series(dtype=v) for k, v in _AVAILABILITY_DTYPES.items()})
    df["date"] = pd.Series(dtype="datetime64[ns]")
    return df


# ---------------------------------------------------------------------------
# URL parsing
# ---------------------------------------------------------------------------
def _parse_url(url: str) -> tuple[str, str, Optional[str], Optional[str]]:
    """
    Parse a catalog URL into ``(bucket, prefix, region, endpoint_url)``.

    Supported URL forms:

    - ``s3://bucket/prefix``
    - ``https://bucket.s3.region.amazonaws.com/prefix``  (AWS virtual-hosted)
    - ``https://host/bucket/prefix``  (custom S3-compatible endpoint)
    """
    if url.startswith("s3://"):
        rest = url[5:]
        bucket, _, prefix = rest.partition("/")
        return bucket, prefix.rstrip("/"), None, None

    parsed = urlparse(url)
    host = parsed.netloc
    path = parsed.path.lstrip("/")

    # AWS virtual-hosted style: bucket.s3.region.amazonaws.com
    if host.endswith(".amazonaws.com") and ".s3." in host:
        parts = host.split(".")
        bucket = parts[0]
        # parts: [bucket, 's3', region, 'amazonaws', 'com']
        region = parts[2] if len(parts) >= 5 else "us-east-1"
        return bucket, path.rstrip("/"), region, None

    # Custom / path-style endpoint: https://host/bucket/prefix
    bucket, _, prefix = path.partition("/")
    endpoint = f"{parsed.scheme}://{host}"
    return bucket, prefix.rstrip("/"), None, endpoint


def _make_fs(
    region: Optional[str],
    endpoint: Optional[str],
    anon: bool = True,
) -> "_s3fs.S3FileSystem":
    client_kwargs: dict = {}
    if region:
        client_kwargs["region_name"] = region
    if endpoint:
        client_kwargs["endpoint_url"] = endpoint
    return _s3fs.S3FileSystem(anon=anon, client_kwargs=client_kwargs or None)


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------
def _to_utc(t: Union[UTCDateTime, datetime]) -> datetime:
    """Normalize *t* to a UTC-aware :class:`datetime.datetime`."""
    if isinstance(t, UTCDateTime):
        return t.datetime.replace(tzinfo=timezone.utc)
    if isinstance(t, datetime):
        return t if t.tzinfo is not None else t.replace(tzinfo=timezone.utc)
    raise TypeError(f"Expected UTCDateTime or datetime, got {type(t).__name__}")


def _year_months(start: datetime, end: datetime) -> List[tuple[int, int]]:
    """Return ``[(year, month), ...]`` spanning *start* to *end* inclusive."""
    result, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        result.append((y, m))
        m += 1
        if m > 12:
            m, y = 1, y + 1
    return result


# ---------------------------------------------------------------------------
# Wildcard / TID filtering
# ---------------------------------------------------------------------------
def _filter_tid(
    df: pd.DataFrame, network: str, station: str, location: Optional[str]
) -> pd.DataFrame:
    """
    Filter *df* (must have column ``tid`` = ``NET.STA.LOC``) by wildcard patterns.
    """
    if network == "*" and station == "*" and (location is None or location == "*"):
        return df

    def _match(tid: str) -> bool:
        parts = tid.split(".", 2)
        net = parts[0] if len(parts) > 0 else ""
        sta = parts[1] if len(parts) > 1 else ""
        loc = parts[2] if len(parts) > 2 else ""
        if not fnmatch.fnmatch(net, network):
            return False
        if not fnmatch.fnmatch(sta, station):
            return False
        if location is not None and location != "*":
            if not fnmatch.fnmatch(loc, location):
                return False
        return True

    return df[df["tid"].map(_match)]


# ---------------------------------------------------------------------------
# PickClient
# ---------------------------------------------------------------------------
class PickClient:
    """
    Client for querying precomputed seismic phase picks from an S3 catalog.

    The client is modelled after ObsPy's :class:`~obspy.clients.fdsn.client.Client`
    and supports both AWS S3 and S3-compatible custom endpoints.  All logic runs
    client-side; no server component is required beyond plain S3 read access.

    :param url: Catalog URL or alias.  Aliases:

        * ``"quakescope-western"`` — PhaseNet *original*, western U.S., 1986–2026
        * ``"quakescope-obs"``     — PickBlue *obs*, ocean-bottom stations, 1993–2026
        * ``"quakescope-2025"``    — PhaseNet *instance*, global, 2002–2025

        URL formats accepted:

        * ``https://bucket.s3.region.amazonaws.com/prefix``  (AWS S3 HTTPS)
        * ``s3://bucket/prefix``
        * ``https://host/bucket/prefix``  (custom S3-compatible endpoint)

    :param anon: Use anonymous (unsigned) S3 access.  Set to *False* and
        configure AWS credentials in the usual way for authenticated access.
    :type url: str
    :type anon: bool

    Example::

        from seisbench.clients import PickClient
        from obspy import UTCDateTime

        client = PickClient("quakescope-obs")
        picks = client.get_picks(
            "OO", "AXAS1", "", UTCDateTime("2021-01-01"), UTCDateTime("2021-01-07")
        )
        print(picks.head())
    """

    def __init__(self, url: str, anon: bool = True):
        url = _KNOWN_ALIASES.get(url, url)
        self._url = url
        self._anon = anon
        self._bucket, self._prefix, self._region, self._endpoint = _parse_url(url)
        self._fs = _make_fs(self._region, self._endpoint, anon=anon)
        self._stations_cache: Optional[pd.DataFrame] = None
        self._runs_cache: dict[str, dict] = {}

        self._check_reachable()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _s3(self, *parts: str) -> str:
        """Build an s3fs path (bucket/prefix/...) from *parts*."""
        return "/".join([self._bucket, self._prefix, *parts])

    def _check_reachable(self) -> None:
        path = self._s3("stations.parquet")
        try:
            exists = self._fs.exists(path)
        except Exception as exc:
            raise PickClientConnectionError(
                f"Cannot reach catalog at {self._url!r}: {exc}"
            ) from exc
        if not exists:
            raise PickClientNotFoundError(
                f"No catalog found at {self._url!r} "
                f"(stations.parquet missing at s3://{path})"
            )

    def _list_networks(self) -> List[str]:
        """Return every network code present in the catalog."""
        picks_root = self._s3("picks") + "/"
        try:
            entries = self._fs.ls(picks_root, detail=False)
        except Exception as exc:
            raise PickClientConnectionError(
                f"Cannot list networks at {picks_root!r}: {exc}"
            ) from exc
        nets = []
        for entry in entries:
            part = entry.rstrip("/").rsplit("/", 1)[-1]
            if part.startswith("network="):
                nets.append(part[len("network="):])
        return nets

    def _picks_prefix(self, network: str, year: int, month: int) -> str:
        return self._s3(f"picks/network={network}/year={year}/month={month:02d}/")

    def _availability_path(self, network: str) -> str:
        return self._s3(f"availability/network={network}/availability.parquet")

    def _list_pick_files(
        self, networks: List[str], ym_list: List[tuple[int, int]]
    ) -> List[str]:
        """Return S3 paths of every parquet file covering *networks* × *ym_list*."""
        paths = []
        for net in networks:
            for year, month in ym_list:
                prefix = self._picks_prefix(net, year, month)
                try:
                    paths.extend(self._fs.ls(prefix, detail=False))
                except Exception:
                    pass  # Partition absent — normal for sparse catalogs
        return paths

    @staticmethod
    def _coerce_timestamps(df: pd.DataFrame) -> pd.DataFrame:
        for col in ("start", "peak", "end"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], utc=True)
        return df

    @staticmethod
    def _filter_time(
        df: pd.DataFrame, start: datetime, end: datetime
    ) -> pd.DataFrame:
        if df.empty:
            return df
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        return df[(df["peak"] >= s) & (df["peak"] <= e)]

    @staticmethod
    def _filter_phase(
        df: pd.DataFrame, phase: Optional[Union[str, List[str]]]
    ) -> pd.DataFrame:
        if phase is None or df.empty:
            return df
        if isinstance(phase, str):
            phase = [phase]
        return df[df["pha"].isin(phase)]

    # ------------------------------------------------------------------
    # Async file reading — concurrent per file for network-bound tasks
    # ------------------------------------------------------------------
    async def _read_files_async(self, paths: List[str]) -> pd.DataFrame:
        """Read *paths* concurrently and return the concatenated DataFrame."""
        if not paths:
            return _empty_picks()

        async def _one(path: str) -> Optional[pd.DataFrame]:
            try:
                data = await asyncio.to_thread(self._fs.cat, path)
                import io
                return _pq.read_table(io.BytesIO(data)).to_pandas()
            except Exception as exc:
                logger.warning("Could not read %s: %s", path, exc)
                return None

        results = await asyncio.gather(*[_one(p) for p in paths])
        dfs = [r for r in results if r is not None and not r.empty]
        return pd.concat(dfs, ignore_index=True) if dfs else _empty_picks()

    # ------------------------------------------------------------------
    # get_picks
    # ------------------------------------------------------------------
    def get_picks(
        self,
        network: str,
        station: str,
        location: str,
        starttime: Union[UTCDateTime, datetime],
        endtime: Union[UTCDateTime, datetime],
        phase: Optional[Union[str, List[str]]] = None,
    ) -> pd.DataFrame:
        """
        Query phase picks from the catalog.

        :param network: Network code.  Wildcards ``*`` and ``?`` are supported.
        :param station: Station code.  Wildcards ``*`` and ``?`` are supported.
        :param location: Location code.  Wildcards ``*`` and ``?`` are supported.
        :param starttime: Start of the query window.
        :param endtime: End of the query window.
        :param phase: Phase filter.  ``None`` returns all phases.  ``"P"`` or
            ``"S"`` (case-sensitive), or a list of phase codes.
        :return: :class:`~pandas.DataFrame` of picks sorted by peak time, with
            columns ``tid``, ``cha``, ``pha``, ``start``, ``peak``, ``end``,
            ``conf``, ``amp``, ``amp_vel``, ``rid``.  Timestamp columns are
            UTC-aware :class:`~pandas.Timestamp` values.
        :rtype: pandas.DataFrame
        """
        return asyncio.get_event_loop().run_until_complete(
            self.get_picks_async(network, station, location, starttime, endtime, phase)
        )

    async def get_picks_async(
        self,
        network: str,
        station: str,
        location: str,
        starttime: Union[UTCDateTime, datetime],
        endtime: Union[UTCDateTime, datetime],
        phase: Optional[Union[str, List[str]]] = None,
    ) -> pd.DataFrame:
        """Async version of :py:func:`get_picks`."""
        start, end = _to_utc(starttime), _to_utc(endtime)
        ym_list = _year_months(start, end)

        # Resolve wildcard networks
        if "*" in network or "?" in network:
            all_nets = await asyncio.to_thread(self._list_networks)
            networks = [n for n in all_nets if fnmatch.fnmatch(n, network)]
        else:
            networks = [network]

        if not networks:
            return _empty_picks()

        files = await asyncio.to_thread(self._list_pick_files, networks, ym_list)
        df = await self._read_files_async(files)

        if df.empty:
            return _empty_picks()

        df = self._coerce_timestamps(df)
        df = self._filter_time(df, start, end)
        df = _filter_tid(df, network, station, location)
        df = self._filter_phase(df, phase)
        # De-duplicate rows from overlapping shard restarts
        df = df.drop_duplicates(subset=["tid", "cha", "pha", "peak"])
        return df.sort_values("peak").reset_index(drop=True)

    # ------------------------------------------------------------------
    # get_availability
    # ------------------------------------------------------------------
    def get_availability(
        self,
        network: str,
        station: str,
        location: str,
        starttime: Union[UTCDateTime, datetime],
        endtime: Union[UTCDateTime, datetime],
        phase: Optional[Union[str, List[str]]] = None,
    ) -> pd.DataFrame:
        """
        Query station-day availability from the catalog.

        Returns one row per station-day matching the query, allowing callers
        to distinguish *no picks* from *not picked*.

        :param network: Network code.  Wildcards supported.
        :param station: Station code.  Wildcards supported.
        :param location: Location code.  Wildcards supported.
        :param starttime: Start of the query window.
        :param endtime: End of the query window.
        :param phase: Unused; retained for signature symmetry with
            :py:func:`get_picks`.
        :return: :class:`~pandas.DataFrame` with columns ``tid``, ``date``,
            ``status``, ``cha``, ``npks``, ``detail``.
        :rtype: pandas.DataFrame
        """
        return asyncio.get_event_loop().run_until_complete(
            self.get_availability_async(
                network, station, location, starttime, endtime, phase
            )
        )

    async def get_availability_async(
        self,
        network: str,
        station: str,
        location: str,
        starttime: Union[UTCDateTime, datetime],
        endtime: Union[UTCDateTime, datetime],
        phase: Optional[Union[str, List[str]]] = None,
    ) -> pd.DataFrame:
        """Async version of :py:func:`get_availability`."""
        start, end = _to_utc(starttime), _to_utc(endtime)

        if "*" in network or "?" in network:
            all_nets = await asyncio.to_thread(self._list_networks)
            networks = [n for n in all_nets if fnmatch.fnmatch(n, network)]
        else:
            networks = [network]

        async def _read_avail(net: str) -> Optional[pd.DataFrame]:
            path = self._availability_path(net)
            try:
                data = await asyncio.to_thread(self._fs.cat, path)
                import io
                return pd.read_parquet(io.BytesIO(data))
            except Exception:
                return None

        results = await asyncio.gather(*[_read_avail(n) for n in networks])
        dfs = [r for r in results if r is not None]
        if not dfs:
            return _empty_availability()

        df = pd.concat(dfs, ignore_index=True)
        df["date"] = pd.to_datetime(df["date"])
        start_d, end_d = pd.Timestamp(start.date()), pd.Timestamp(end.date())
        df = df[(df["date"] >= start_d) & (df["date"] <= end_d)]
        df = _filter_tid(df, network, station, location)
        return df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # get_stations
    # ------------------------------------------------------------------
    def get_stations(
        self,
        network: Optional[str] = None,
        station: Optional[str] = None,
        location: Optional[str] = None,
        minlatitude: Optional[float] = None,
        maxlatitude: Optional[float] = None,
        minlongitude: Optional[float] = None,
        maxlongitude: Optional[float] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        minradius: Optional[float] = None,
        maxradius: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Return station metadata from the catalog.

        Station filtering follows the parameter conventions of
        :class:`obspy.clients.fdsn.Client`.  Rectangular and circular area
        filters may be combined with name filters.

        :param network: Network code filter.  Wildcards supported.
        :param station: Station code filter.  Wildcards supported.
        :param location: Location code filter.  Wildcards supported.
        :param minlatitude: Southern boundary of rectangular area filter.
        :param maxlatitude: Northern boundary of rectangular area filter.
        :param minlongitude: Western boundary of rectangular area filter.
        :param maxlongitude: Eastern boundary of rectangular area filter.
        :param latitude: Center latitude for circular area filter (degrees).
        :param longitude: Center longitude for circular area filter (degrees).
        :param minradius: Minimum angular distance for circular filter (degrees).
        :param maxradius: Maximum angular distance for circular filter (degrees).
        :return: :class:`~pandas.DataFrame` of station metadata.
        :rtype: pandas.DataFrame
        """
        # Stations are small enough to cache for the client lifetime
        if self._stations_cache is None:
            path = self._s3("stations.parquet")
            try:
                data = self._fs.cat(path)
                import io
                self._stations_cache = pd.read_parquet(io.BytesIO(data))
            except Exception as exc:
                raise PickClientConnectionError(
                    f"Could not read stations.parquet: {exc}"
                ) from exc

        df = self._stations_cache.copy()

        # Name filter — station table uses 'id' column (= tid = NET.STA.LOC)
        net_pat = network or "*"
        sta_pat = station or "*"
        loc_pat = location  # None → no filter
        df = df.rename(columns={"id": "tid"})
        df = _filter_tid(df, net_pat, sta_pat, loc_pat)
        df = df.rename(columns={"tid": "id"})

        # Rectangular area filter
        if minlatitude is not None:
            df = df[df["latitude"] >= minlatitude]
        if maxlatitude is not None:
            df = df[df["latitude"] <= maxlatitude]
        if minlongitude is not None:
            df = df[df["longitude"] >= minlongitude]
        if maxlongitude is not None:
            df = df[df["longitude"] <= maxlongitude]

        # Circular area filter
        if latitude is not None and longitude is not None:
            from obspy.geodetics import locations2degrees

            df = df.copy()
            df["_dist"] = df.apply(
                lambda r: locations2degrees(
                    latitude, longitude, r["latitude"], r["longitude"]
                ),
                axis=1,
            )
            if minradius is not None:
                df = df[df["_dist"] >= minradius]
            if maxradius is not None:
                df = df[df["_dist"] <= maxradius]
            df = df.drop(columns=["_dist"])

        return df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # get_picks_by_area
    # ------------------------------------------------------------------
    def get_picks_by_area(
        self,
        starttime: Union[UTCDateTime, datetime],
        endtime: Union[UTCDateTime, datetime],
        phase: Optional[Union[str, List[str]]] = None,
        **station_kwargs,
    ) -> pd.DataFrame:
        """
        Query picks for all stations within a geographic area.

        Accepts the same geographic filtering keyword arguments as
        :py:func:`get_stations` (``minlatitude``, ``maxlatitude``,
        ``minlongitude``, ``maxlongitude``, ``latitude``, ``longitude``,
        ``minradius``, ``maxradius``) together with a time window and optional
        phase filter.

        :param starttime: Start of the query window.
        :param endtime: End of the query window.
        :param phase: Phase filter (see :py:func:`get_picks`).
        :return: :class:`~pandas.DataFrame` of picks sorted by peak time.
        :rtype: pandas.DataFrame
        """
        return asyncio.get_event_loop().run_until_complete(
            self.get_picks_by_area_async(starttime, endtime, phase, **station_kwargs)
        )

    async def get_picks_by_area_async(
        self,
        starttime: Union[UTCDateTime, datetime],
        endtime: Union[UTCDateTime, datetime],
        phase: Optional[Union[str, List[str]]] = None,
        **station_kwargs,
    ) -> pd.DataFrame:
        """Async version of :py:func:`get_picks_by_area`."""
        stations = await asyncio.to_thread(self.get_stations, **station_kwargs)
        if stations.empty:
            return _empty_picks()

        # Derive unique networks and station IDs from the filtered station table
        tids = set(stations["id"])
        networks = stations["id"].str.split(".").str[0].unique().tolist()

        start, end = _to_utc(starttime), _to_utc(endtime)
        ym_list = _year_months(start, end)

        files = await asyncio.to_thread(self._list_pick_files, networks, ym_list)
        df = await self._read_files_async(files)

        if df.empty:
            return _empty_picks()

        df = self._coerce_timestamps(df)
        df = self._filter_time(df, start, end)
        df = df[df["tid"].isin(tids)]
        df = self._filter_phase(df, phase)
        df = df.drop_duplicates(subset=["tid", "cha", "pha", "peak"])
        return df.sort_values("peak").reset_index(drop=True)

    # ------------------------------------------------------------------
    # get_run_info
    # ------------------------------------------------------------------
    def get_run_info(self, run_id: str) -> dict:
        """
        Return the run configuration for a given run ID.

        :param run_id: Run ID string from the ``rid`` column of a picks DataFrame.
        :return: Dictionary with keys ``model``, ``weight``, ``p_threshold``,
            ``s_threshold``, ``seisbench_version``, and ``weight_version``.
        :rtype: dict
        :raises PickClientNotFoundError: If *run_id* is not found in the catalog.
        """
        if run_id in self._runs_cache:
            return self._runs_cache[run_id]
        path = self._s3(f"runs/{run_id}.json")
        try:
            with self._fs.open(path, "r") as fh:
                info = json.load(fh)
        except Exception as exc:
            raise PickClientNotFoundError(
                f"Run {run_id!r} not found in catalog: {exc}"
            ) from exc
        self._runs_cache[run_id] = info
        return info

    def __repr__(self) -> str:
        return f"PickClient(url={self._url!r})"
