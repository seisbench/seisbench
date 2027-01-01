"""PickClient: query precomputed phase picks from an S3 catalog."""
from __future__ import annotations

import asyncio
import fnmatch
import json
import logging
from datetime import datetime, timezone
from urllib.parse import urlparse

import nest_asyncio
import pandas as pd
from obspy import UTCDateTime

import seisbench.util as sbu

from .exceptions import (
    PickClientConnectionError,
    PickClientNotFoundError,
)

# Optional dependencies — raise helpful errors if missing
try:
    import pyarrow as _pa
    import pyarrow.fs as _pafs
    import pyarrow.parquet as _pq
except ImportError:
    _pa = sbu.MissingOptionalDependency("pyarrow", "seisbench[clients]")
    _pafs = sbu.MissingOptionalDependency("pyarrow", "seisbench[clients]")
    _pq = sbu.MissingOptionalDependency("pyarrow", "seisbench[clients]")

# Allow run_until_complete inside Jupyter's already-running event loop
nest_asyncio.apply()

logger = logging.getLogger("seisbench.clients")

# ---------------------------------------------------------------------------
# Known catalog aliases  →  NCEDC-hosted compacted export
# ---------------------------------------------------------------------------
_KNOWN_ALIASES = {
    "quakescope-western": (
        "https://quakescope-picks-2026.s3.us-east-2.amazonaws.com/_export/ncedc/westernUS"
    ),
    "quakescope-obs": (
        "https://quakescope-picks-2026.s3.us-east-2.amazonaws.com/_export/ncedc/obs"
    ),
    "quakescope-pacnw": (
        "https://quakescope-picks-2026.s3.us-east-2.amazonaws.com/_export/ncedc/pacNW"
    ),
    "quakescope-2025": (
        "https://quakescope-picks-2026.s3.us-east-2.amazonaws.com/_export/ncedc/quakescope-2025"
    ),
    "quakescope-global": (
        "https://quakescope-picks-2026.s3.us-east-2.amazonaws.com/_export/ncedc/global"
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
def _parse_url(url: str) -> tuple[str, str, str | None, str | None]:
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
        region = parts[2] if len(parts) >= 5 else "us-east-1"
        return bucket, path.rstrip("/"), region, None

    # Custom / path-style endpoint: https://host/bucket/prefix
    bucket, _, prefix = path.partition("/")
    endpoint = f"{parsed.scheme}://{host}"
    return bucket, prefix.rstrip("/"), None, endpoint


def _make_fs(
    region: str | None,
    endpoint: str | None,
    anon: bool = True,
) -> _pafs.S3FileSystem:
    """Create a pyarrow S3FileSystem with the given configuration."""
    kwargs: dict = {"anonymous": anon}
    if region:
        kwargs["region"] = region
    if endpoint:
        kwargs["endpoint_override"] = endpoint
    return _pafs.S3FileSystem(**kwargs)


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------
def _to_utc(t: UTCDateTime | datetime) -> datetime:
    """Normalize *t* to a UTC-aware :class:`datetime.datetime`."""
    if isinstance(t, UTCDateTime):
        return t.datetime.replace(tzinfo=timezone.utc)
    if isinstance(t, datetime):
        return t if t.tzinfo is not None else t.replace(tzinfo=timezone.utc)
    raise TypeError(f"Expected UTCDateTime or datetime, got {type(t).__name__}")


def _year_range(start: datetime, end: datetime) -> list[int]:
    """Return list of years spanning *start* to *end* inclusive."""
    return list(range(start.year, end.year + 1))


def _ts_ms(t: pd.Timestamp) -> _pa.Scalar:
    """Convert a UTC Timestamp to a pyarrow timestamp[ms] scalar for filter pushdown."""
    return _pa.scalar(t.value // 10**6, type=_pa.timestamp("ms"))


# ---------------------------------------------------------------------------
# Wildcard / TID filtering
# ---------------------------------------------------------------------------
def _filter_tid(
    df: pd.DataFrame, network: str, station: str, location: str | None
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
        return not (
            location is not None
            and location != "*"
            and not fnmatch.fnmatch(loc, location)
        )

    return df[df["tid"].map(_match)]


# ---------------------------------------------------------------------------
# PickClient
# ---------------------------------------------------------------------------
class PickClient:
    """
    Client for querying precomputed seismic phase picks from an S3 catalog.

    The client is modelled after ObsPy's :class:`~obspy.clients.fdsn.Client`
    and supports both AWS S3 and S3-compatible custom endpoints.  All logic runs
    client-side; no server component is required beyond plain S3 read access.

    The client uses :class:`pyarrow.fs.S3FileSystem` to read Parquet files
    and takes advantage of row-group statistics in the compacted catalog layout
    (sorted by station then time, ~64 MB files) for efficient filter pushdown.
    A station-year query on the compacted catalog typically completes in 1–3 s
    over a broadband connection.

    :param url: Catalog URL or alias.  Aliases:

        * ``"quakescope-western"`` — PhaseNet *original*, western U.S., 1986–2026
        * ``"quakescope-obs"``     — PickBlue *obs*, ocean-bottom stations, 1993–2026
        * ``"quakescope-pacnw"``   — EQTransformer *pnw*, Pacific Northwest, 2002–2026
        * ``"quakescope-2025"``    — PhaseNet *instance*, global, 2002–2025
        * ``"quakescope-global"``  — PhaseNet *jma_wc*, global (ongoing)

        URL formats accepted:

        * ``https://bucket.s3.region.amazonaws.com/prefix``  (AWS S3 HTTPS)
        * ``s3://bucket/prefix``
        * ``https://host/bucket/prefix``  (custom S3-compatible endpoint)

    :param anon: Use anonymous (unsigned) S3 access.  Set to *False* and
        configure AWS credentials in the usual way for authenticated access.
    :type url: str
    :type anon: bool

    .. note::

        **Performance.** The compacted catalog layout (~64 MB files, sorted by
        station then time) enables pyarrow to push ``tid`` and time filters
        down to row-group level.  A typical station-year query reads only the
        relevant row groups and completes in 1–3 s.  For queries spanning many
        stations or years, pre-downloading the partitions with
        ``aws s3 sync --no-sign-request`` and reading locally is substantially
        faster.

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
        self._stations_cache: pd.DataFrame | None = None
        self._runs_cache: dict[str, dict] = {}

        self._check_reachable()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _s3(self, *parts: str) -> str:
        """Build an S3 path (bucket/prefix/...) from *parts*."""
        return "/".join([self._bucket, self._prefix, *parts])

    def _check_reachable(self) -> None:
        path = self._s3("stations.parquet")
        try:
            info = self._fs.get_file_info(path)
            exists = info.type != _pafs.FileType.NotFound
        except Exception as exc:
            raise PickClientConnectionError(
                f"Cannot reach catalog at {self._url!r}: {exc}"
            ) from exc
        if not exists:
            raise PickClientNotFoundError(
                f"No catalog found at {self._url!r} "
                f"(stations.parquet missing at s3://{path})"
            )

    def _list_networks(self) -> list[str]:
        """Return every network code present in the catalog."""
        picks_path = self._s3("picks")
        try:
            selector = _pafs.FileSelector(picks_path, recursive=False)
            infos = self._fs.get_file_info(selector)
        except Exception as exc:
            raise PickClientConnectionError(
                f"Cannot list networks at {picks_path!r}: {exc}"
            ) from exc
        nets = []
        for info in infos:
            name = info.base_name
            if name.startswith("network="):
                nets.append(name[len("network="):])
        return nets

    def _picks_year_path(self, network: str, year: int) -> str:
        return self._s3(f"picks/network={network}/year={year}/")

    def _availability_path(self, network: str) -> str:
        return self._s3(f"availability/network={network}/availability.parquet")

    def _read_parquet(self, path: str, filters=None) -> pd.DataFrame:
        """Read a Parquet dataset from S3 with optional filter pushdown."""
        try:
            table = _pq.read_table(path, filesystem=self._fs, filters=filters)
            return table.to_pandas()
        except FileNotFoundError:
            return _empty_picks()
        except OSError as exc:
            logger.warning("Could not read %s: %s", path, exc)
            return _empty_picks()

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
        df: pd.DataFrame, phase: str | list[str] | None
    ) -> pd.DataFrame:
        if phase is None or df.empty:
            return df
        if isinstance(phase, str):
            phase = [phase]
        return df[df["pha"].isin(phase)]

    def _build_filters(
        self,
        station: str,
        location: str | None,
        start: datetime,
        end: datetime,
        phase: str | list[str] | None,
    ) -> list:
        """
        Build pyarrow filter expressions for pushdown.
        Only tid and time are pushed down; phase and location are applied post-read.
        """
        filters = []
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        filters.append(("peak", ">=", _ts_ms(start_ts)))
        filters.append(("peak", "<=", _ts_ms(end_ts)))
        # Push tid only for exact station (no wildcards)
        if "*" not in station and "?" not in station:
            loc = location or ""
            # Only push tid if location is also exact
            if location is None or ("*" not in loc and "?" not in loc):
                # We can't know the network here so tid pushdown happens at caller level
                pass
        return filters

    # ------------------------------------------------------------------
    # get_picks
    # ------------------------------------------------------------------
    def get_picks(
        self,
        network: str,
        station: str,
        location: str,
        starttime: UTCDateTime | datetime,
        endtime: UTCDateTime | datetime,
        phase: str | list[str] | None = None,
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
            ``conf``, ``amp``, ``amp_vel``, ``rid``.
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
        starttime: UTCDateTime | datetime,
        endtime: UTCDateTime | datetime,
        phase: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """Async version of :py:func:`get_picks`."""
        start, end = _to_utc(starttime), _to_utc(endtime)
        years = _year_range(start, end)

        # Resolve wildcard networks
        if "*" in network or "?" in network:
            all_nets = await asyncio.to_thread(self._list_networks)
            networks = [n for n in all_nets if fnmatch.fnmatch(n, network)]
        else:
            networks = [network]

        if not networks:
            return _empty_picks()

        # Build pushdown filters (time + exact tid when possible)
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        pa_filters: list = [
            ("peak", ">=", _ts_ms(start_ts)),
            ("peak", "<=", _ts_ms(end_ts)),
        ]
        # Push tid filter down when network and station are exact
        exact_net = len(networks) == 1 and "*" not in network and "?" not in network
        exact_sta = "*" not in station and "?" not in station
        exact_loc = location is None or ("*" not in location and "?" not in location)
        if exact_net and exact_sta and exact_loc:
            loc = location or ""
            tid = f"{networks[0]}.{station}.{loc}"
            pa_filters.append(("tid", "=", tid))

        async def _read_one(net: str, year: int) -> pd.DataFrame:
            path = self._picks_year_path(net, year)
            return await asyncio.to_thread(self._read_parquet, path, pa_filters)

        tasks = [_read_one(net, yr) for net in networks for yr in years]
        results = await asyncio.gather(*tasks)
        dfs = [r for r in results if not r.empty]

        if not dfs:
            return _empty_picks()

        df = pd.concat(dfs, ignore_index=True)
        df = self._coerce_timestamps(df)

        # Post-read filters for wildcards and phase
        if not (exact_net and exact_sta and exact_loc):
            df = _filter_tid(df, network, station, location)
        df = self._filter_phase(df, phase)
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
        starttime: UTCDateTime | datetime,
        endtime: UTCDateTime | datetime,
        phase: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Query station-day availability from the catalog.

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
        starttime: UTCDateTime | datetime,
        endtime: UTCDateTime | datetime,
        phase: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """Async version of :py:func:`get_availability`."""
        start, end = _to_utc(starttime), _to_utc(endtime)

        if "*" in network or "?" in network:
            all_nets = await asyncio.to_thread(self._list_networks)
            networks = [n for n in all_nets if fnmatch.fnmatch(n, network)]
        else:
            networks = [network]

        async def _read_avail(net: str) -> pd.DataFrame | None:
            path = self._availability_path(net)
            try:
                return await asyncio.to_thread(self._read_parquet, path, None)
            except OSError:
                return None

        results = await asyncio.gather(*[_read_avail(n) for n in networks])
        dfs = [r for r in results if r is not None and not r.empty]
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
        network: str | None = None,
        station: str | None = None,
        location: str | None = None,
        minlatitude: float | None = None,
        maxlatitude: float | None = None,
        minlongitude: float | None = None,
        maxlongitude: float | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        minradius: float | None = None,
        maxradius: float | None = None,
    ) -> pd.DataFrame:
        """
        Return station metadata from the catalog.

        Station filtering follows the parameter conventions of
        :class:`obspy.clients.fdsn.Client`.

        :return: :class:`~pandas.DataFrame` of station metadata.
        :rtype: pandas.DataFrame
        """
        if self._stations_cache is None:
            path = self._s3("stations.parquet")
            try:
                self._stations_cache = self._read_parquet(path)
            except Exception as exc:
                raise PickClientConnectionError(
                    f"Could not read stations.parquet: {exc}"
                ) from exc

        df = self._stations_cache.copy()

        net_pat = network or "*"
        sta_pat = station or "*"
        loc_pat = location
        df = df.rename(columns={"id": "tid"})
        df = _filter_tid(df, net_pat, sta_pat, loc_pat)
        df = df.rename(columns={"tid": "id"})

        if minlatitude is not None:
            df = df[df["latitude"] >= minlatitude]
        if maxlatitude is not None:
            df = df[df["latitude"] <= maxlatitude]
        if minlongitude is not None:
            df = df[df["longitude"] >= minlongitude]
        if maxlongitude is not None:
            df = df[df["longitude"] <= maxlongitude]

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
        starttime: UTCDateTime | datetime,
        endtime: UTCDateTime | datetime,
        phase: str | list[str] | None = None,
        **station_kwargs,
    ) -> pd.DataFrame:
        """
        Query picks for all stations within a geographic area.

        Accepts the same geographic filtering keyword arguments as
        :py:func:`get_stations`.

        :return: :class:`~pandas.DataFrame` of picks sorted by peak time.
        :rtype: pandas.DataFrame
        """
        return asyncio.get_event_loop().run_until_complete(
            self.get_picks_by_area_async(starttime, endtime, phase, **station_kwargs)
        )

    async def get_picks_by_area_async(
        self,
        starttime: UTCDateTime | datetime,
        endtime: UTCDateTime | datetime,
        phase: str | list[str] | None = None,
        **station_kwargs,
    ) -> pd.DataFrame:
        """Async version of :py:func:`get_picks_by_area`."""
        stations = await asyncio.to_thread(self.get_stations, **station_kwargs)
        if stations.empty:
            return _empty_picks()

        tids = set(stations["id"])
        networks = stations["id"].str.split(".").str[0].unique().tolist()
        start, end = _to_utc(starttime), _to_utc(endtime)
        years = _year_range(start, end)

        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        pa_filters = [
            ("peak", ">=", _ts_ms(start_ts)),
            ("peak", "<=", _ts_ms(end_ts)),
        ]

        async def _read_one(net: str, year: int) -> pd.DataFrame:
            path = self._picks_year_path(net, year)
            return await asyncio.to_thread(self._read_parquet, path, pa_filters)

        tasks = [_read_one(net, yr) for net in networks for yr in years]
        results = await asyncio.gather(*tasks)
        dfs = [r for r in results if not r.empty]

        if not dfs:
            return _empty_picks()

        df = pd.concat(dfs, ignore_index=True)
        df = self._coerce_timestamps(df)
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
            with self._fs.open_input_file(path) as fh:
                info = json.load(fh)
        except Exception as exc:
            raise PickClientNotFoundError(
                f"Run {run_id!r} not found in catalog: {exc}"
            ) from exc
        self._runs_cache[run_id] = info
        return info

    def __repr__(self) -> str:
        return f"PickClient(url={self._url!r})"
