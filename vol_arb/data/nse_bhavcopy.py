"""
NSE end-of-day futures and options data.

Downloads the exchange's daily F&O "bhavcopy" (its official end-of-day price
file), keeps only the index symbols asked for, and caches them locally so a long
history is downloaded once.

NSE changed the file layout on 8 July 2024. Both layouts are read into the same
columns, one row per contract per day:

    date, symbol, kind ('FUT' or 'OPT'), expiry, strike, option_type ('CE',
    'PE' or ''), open, high, low, close, settle, contracts, open_interest,
    change_in_oi, underlying, lot_size

Three things about these files that are easy to get wrong:

- A contract that did not trade still has a row, with a stale or theoretical
  `close`. One that last traded early in the day also has a stale `close`, and its
  `settle` then differs. Only `contracts > 0` with `close == settle` is a live price.
- On expiry day, `settle` of an expiring option is the index level it settled at in
  recent files, and 0 in older ones.
- `underlying`, the index close, exists only in the newer layout. For older expiry
  days without a printed settlement level it is filled in here from NSE's daily
  index file. Since 2026 the settlement level can differ from the index close.
"""

import io
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

DateLike = Union[str, date, pd.Timestamp]

ARCHIVE = "https://nsearchives.nseindia.com/content"
NEW_LAYOUT_FROM = pd.Timestamp("2024-07-08")

COLUMNS = [
    "date", "symbol", "kind", "expiry", "strike", "option_type",
    "open", "high", "low", "close", "settle",
    "contracts", "open_interest", "change_in_oi", "underlying", "lot_size",
]

# Weekend sessions: Budget days, Diwali "Muhurat" sessions and exchange
# disaster-recovery drills with live trading. OptionHistory.missing_sessions()
# reports any that this list lacks.
WEEKEND_SESSIONS = [pd.Timestamp(d) for d in (
    "2009-10-17", "2010-02-06", "2012-01-07", "2012-03-03", "2012-04-28",
    "2012-09-08", "2012-11-11", "2013-05-11", "2013-11-03", "2014-03-22", "2015-02-28",
    "2016-10-30", "2019-10-27", "2020-02-01", "2020-11-14", "2023-11-12",
    "2024-01-20", "2024-03-02", "2024-05-18", "2025-02-01", "2026-02-01",
    "2026-11-08",
)]

_OLD_LAYOUT = {
    "TIMESTAMP": "date", "SYMBOL": "symbol", "INSTRUMENT": "kind",
    "EXPIRY_DT": "expiry", "STRIKE_PR": "strike", "OPTION_TYP": "option_type",
    "OPEN": "open", "HIGH": "high", "LOW": "low", "CLOSE": "close",
    "SETTLE_PR": "settle", "CONTRACTS": "contracts", "OPEN_INT": "open_interest",
    "CHG_IN_OI": "change_in_oi",
}

_MISSPELT = {"OPTIONTYPE": "OPTION_TYP"}  # in the file of 5 February 2008

_NEW_LAYOUT = {
    "TradDt": "date", "TckrSymb": "symbol", "FinInstrmTp": "kind",
    "XpryDt": "expiry", "StrkPric": "strike", "OptnTp": "option_type",
    "OpnPric": "open", "HghPric": "high", "LwPric": "low", "ClsPric": "close",
    "SttlmPric": "settle", "TtlTradgVol": "contracts", "OpnIntrst": "open_interest",
    "ChngInOpnIntrst": "change_in_oi", "UndrlygPric": "underlying",
    "NewBrdLotQty": "lot_size",
}

# How the daily index file names each index. The Nifty was renamed twice.
_INDEX_NAMES = {
    "NIFTY": ("nifty 50", "cnx nifty", "s&p cnx nifty"),
    "BANKNIFTY": ("nifty bank", "cnx bank", "bank nifty"),
}

_KINDS = {
    "FUTIDX": "FUT", "OPTIDX": "OPT", "FUTSTK": "FUT", "OPTSTK": "OPT",
    "FUTIVX": "FUT", "IDF": "FUT", "IDO": "OPT", "STF": "FUT", "STO": "OPT",
}


class BhavcopyAccessError(RuntimeError):
    """The archive refused the request, as opposed to having no file for the day."""


def bhavcopy_url(day: DateLike, new_layout: Optional[bool] = None) -> str:
    """
    Build the archive URL of one day's F&O bhavcopy.

    Args:
        day: Trading day
        new_layout: Force a layout. By default it follows the 8 July 2024 change

    Returns:
        URL of the zipped CSV
    """
    day = pd.Timestamp(day)
    if new_layout is None:
        new_layout = day >= NEW_LAYOUT_FROM
    if new_layout:
        return f"{ARCHIVE}/fo/BhavCopy_NSE_FO_0_0_0_{day:%Y%m%d}_F_0000.csv.zip"
    month = f"{day:%b}".upper()
    return (f"{ARCHIVE}/historical/DERIVATIVES/{day:%Y}/{month}/"
            f"fo{day:%d}{month}{day:%Y}bhav.csv.zip")


def index_file_url(day: DateLike) -> str:
    """Archive URL of one day's index closes. Available from 2012."""
    return f"{ARCHIVE}/indices/ind_close_all_{pd.Timestamp(day):%d%m%Y}.csv"


def parse_index_close(content: bytes, symbol: str) -> float:
    """Read one index's official close from the daily index file, NaN if absent."""
    table = pd.read_csv(io.BytesIO(content))
    table.columns = [str(c).strip() for c in table.columns]
    names = table["Index Name"].astype(str).str.strip().str.lower()
    row = table[names.isin(_INDEX_NAMES.get(symbol, ()))]
    closes = pd.to_numeric(row["Closing Index Value"], errors="coerce")
    return float(closes.iloc[0]) if len(closes) else float("nan")


def parse_bhavcopy(zipped: bytes, symbols: Sequence[str] = ("NIFTY",)) -> pd.DataFrame:
    """
    Read one zipped bhavcopy, in either layout, into the common columns.

    Args:
        zipped: Content of the downloaded .zip file
        symbols: Index symbols to keep

    Returns:
        DataFrame with COLUMNS, sorted by symbol, kind, expiry, strike and type
    """
    with zipfile.ZipFile(io.BytesIO(zipped)) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        header, *lines = archive.read(name).splitlines()

    # The file lists every stock option too. Filtering raw lines first is about
    # ten times faster than parsing them all.
    wanted = [f",{symbol},".encode() for symbol in symbols]
    kept = [line for line in lines if any(w in line for w in wanted)]
    raw = pd.read_csv(io.BytesIO(b"\n".join([header, *kept])), skipinitialspace=True)
    raw.columns = [_MISSPELT.get(str(c).strip(), str(c).strip()) for c in raw.columns]

    layout = _NEW_LAYOUT if "TckrSymb" in raw.columns else _OLD_LAYOUT
    missing = [c for c in layout if c not in raw.columns]
    if missing:
        raise ValueError(f"unrecognised bhavcopy layout, missing columns {missing}")
    frame = raw[list(layout)].rename(columns=layout)
    frame = frame[frame["symbol"].isin(symbols)].copy()

    frame["kind"] = frame["kind"].str.strip().map(_KINDS)
    option_type = frame["option_type"].fillna("").astype(str).str.strip()
    # Until 2010 the exchange wrote CA/PA for American and CE/PE for European.
    option_type = option_type.replace({"CA": "CE", "PA": "PE", "XX": ""})
    frame["option_type"] = option_type.where(frame["kind"] == "OPT", "")
    for column in ("date", "expiry"):
        frame[column] = _to_day(frame[column])
    for column in ("underlying", "lot_size"):
        if column not in frame:
            frame[column] = np.nan
    numeric = ["strike", "open", "high", "low", "close", "settle", "contracts",
               "open_interest", "change_in_oi", "underlying", "lot_size"]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce").astype("float64")
    frame.loc[frame["kind"] == "FUT", "strike"] = 0.0
    return (frame[COLUMNS]
            .sort_values(["symbol", "kind", "expiry", "strike", "option_type"])
            .reset_index(drop=True))


def _to_day(values: pd.Series) -> pd.Series:
    """Parse '2024-07-08', '26-Mar-2020' or, on 14 May 2012 only, '14-May-12'."""
    text = values.astype(str).str.strip()
    if text.empty:
        return pd.to_datetime(text)
    if text.iloc[0][:4].isdigit():
        style = "%Y-%m-%d"
    else:
        style = "%d-%b-%Y" if len(text.iloc[0].split("-")[-1]) == 4 else "%d-%b-%y"
    return pd.to_datetime(text, format=style)


class _RateLimiter:
    """Spaces requests evenly across threads."""

    def __init__(self, per_second: float):
        self._gap = 1.0 / per_second
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next)
            self._next = slot + self._gap
        time.sleep(max(0.0, slot - now))


@dataclass
class DownloadReport:
    """What a download run did."""
    downloaded: int = 0
    already_cached: int = 0
    no_file: List[pd.Timestamp] = field(default_factory=list)
    failed: List[Tuple[pd.Timestamp, str]] = field(default_factory=list)


class NSEBhavcopy:
    """
    Local cache of NSE's end-of-day F&O files.

    Example:
        >>> nse = NSEBhavcopy()
        >>> nse.download("2019-02-01", "2024-12-31")
        >>> data = nse.load("2019-02-01", "2024-12-31")
    """

    def __init__(
        self,
        cache_dir: Union[str, Path] = "data_cache/nse_fo",
        symbols: Sequence[str] = ("NIFTY",),
        requests_per_second: float = 4.0,
        workers: int = 4,
        max_attempts: int = 5,
        timeout: float = 40.0,
    ):
        """
        Args:
            cache_dir: Folder for the cached files. Keep it out of version control
            symbols: Index symbols to keep from each file
            requests_per_second: Ceiling across all threads. Keep it low: this is a
                free public archive
            workers: Download threads
            max_attempts: Tries per file on timeouts, 429s and server errors
            timeout: Seconds before a request is abandoned
        """
        self.cache_dir = Path(cache_dir)
        self.symbols = tuple(symbols)
        self.workers = workers
        self.max_attempts = max_attempts
        self.timeout = timeout
        self._limiter = _RateLimiter(requests_per_second)
        self._local = threading.local()

    # ------------------------------------------------------------------ paths
    def _path(self, day: pd.Timestamp, symbol: str) -> Path:
        return self.cache_dir / symbol / f"{day:%Y}" / f"{day:%Y-%m-%d}.parquet"

    def _no_file_marker(self, day: pd.Timestamp) -> Path:
        return self.cache_dir / "no_file" / f"{day:%Y-%m-%d}"

    @staticmethod
    def candidate_days(start: DateLike, end: DateLike) -> List[pd.Timestamp]:
        """Weekdays plus known weekend sessions. Holidays simply have no file."""
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        weekend = [d for d in WEEKEND_SESSIONS if start <= d <= end]
        return sorted(set(pd.bdate_range(start, end)) | set(weekend))

    # --------------------------------------------------------------- download
    def _session(self):
        import requests
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
            self._local.session.headers["User-Agent"] = "vol-arb-research/0.1"
        return self._local.session

    def _get(self, url: str) -> Optional[bytes]:
        """Return the file, None if the archive has no such file, or raise."""
        expected = b"PK" if url.endswith(".zip") else b"Index Name"
        import requests
        problem = ""
        for attempt in range(self.max_attempts):
            if attempt:
                time.sleep(2.0 ** attempt)
            self._limiter.wait()
            try:
                reply = self._session().get(url, timeout=self.timeout)
            except requests.exceptions.ProxyError as error:
                raise BhavcopyAccessError(f"proxy refused {url}: {error}") from error
            except requests.exceptions.RequestException as error:
                problem = type(error).__name__
                continue
            if reply.status_code == 200 and reply.content.startswith(expected):
                return reply.content
            if reply.status_code == 404:
                return None
            if reply.status_code in (401, 403):
                raise BhavcopyAccessError(f"HTTP {reply.status_code} for {url}")
            problem = f"HTTP {reply.status_code}, {len(reply.content)} bytes of something else"
        raise RuntimeError(f"{problem} after {self.max_attempts} attempts")

    def fetch_day(self, day: DateLike) -> str:
        """
        Download and cache one day.

        Returns:
            'cached', 'no_file' or 'downloaded'
        """
        day = pd.Timestamp(day)
        if all(self._path(day, s).exists() for s in self.symbols):
            return "cached"
        if self._no_file_marker(day).exists():
            return "no_file"

        content = self._get(bhavcopy_url(day))
        if content is None:  # the change-over left some days in the other layout
            content = self._get(bhavcopy_url(day, new_layout=day < NEW_LAYOUT_FROM)) \
                if abs((day - NEW_LAYOUT_FROM).days) < 200 else None
        if content is None:
            # A recent file may simply not be published yet, so don't remember it.
            if day < pd.Timestamp.today().normalize() - timedelta(days=5):
                marker = self._no_file_marker(day)
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.touch()
            return "no_file"

        frame = parse_bhavcopy(content, self.symbols)
        dates = frame["date"].unique()
        if len(dates) != 1 or pd.Timestamp(dates[0]) != day:
            raise ValueError(f"file for {day:%Y-%m-%d} holds dates {list(dates)}")
        self._add_index_close(frame, day)
        for symbol in self.symbols:
            path = self._path(day, symbol)
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".partial")
            frame[frame["symbol"] == symbol].reset_index(drop=True).to_parquet(partial)
            partial.rename(path)
        return "downloaded"

    def _add_index_close(self, frame: pd.DataFrame, day: pd.Timestamp) -> None:
        """Fill `underlying` on expiry days whose file gives no settlement level."""
        content = None
        for symbol in self.symbols:
            options = frame[(frame["symbol"] == symbol) & (frame["kind"] == "OPT")]
            # Recognised by its settlement prices being 0, not by the date on the
            # label, which can be a holiday (see OptionHistory).
            expiring = options[options["expiry"] == options["expiry"].min()]
            if expiring.empty or expiring["underlying"].notna().any() \
                    or (expiring["settle"] > 0).any():
                continue
            if content is None:
                content = self._get(index_file_url(day)) or b""
            if content:
                frame.loc[expiring.index, "underlying"] = parse_index_close(content, symbol)

    def download(
        self,
        start: DateLike,
        end: DateLike,
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> DownloadReport:
        """
        Download every missing day in a range. Safe to stop and rerun.

        Args:
            start: First day
            end: Last day
            progress: Called as progress(done, total)

        Returns:
            Counts, days without a file, and days that failed with the reason
        """
        report = DownloadReport()
        days = self.candidate_days(start, end)
        refused = threading.Event()

        def job(day: pd.Timestamp) -> Tuple[pd.Timestamp, str]:
            if refused.is_set():
                return day, "skipped: archive refused access"
            try:
                return day, self.fetch_day(day)
            except BhavcopyAccessError as error:
                refused.set()
                return day, str(error)
            except Exception as error:  # recorded per day and reported
                return day, f"{type(error).__name__}: {error}"

        with ThreadPoolExecutor(self.workers) as pool:
            for done, (day, outcome) in enumerate(pool.map(job, days), start=1):
                if outcome == "downloaded":
                    report.downloaded += 1
                elif outcome == "cached":
                    report.already_cached += 1
                elif outcome == "no_file":
                    report.no_file.append(day)
                else:
                    report.failed.append((day, outcome))
                if progress:
                    progress(done, len(days))
        return report

    # ------------------------------------------------------------------- load
    def cached_days(self, symbol: str = "NIFTY") -> List[pd.Timestamp]:
        """Days in the cache for a symbol."""
        return sorted(pd.Timestamp(p.stem) for p in (self.cache_dir / symbol).glob("*/*.parquet"))

    def load(
        self,
        start: DateLike,
        end: DateLike,
        symbol: str = "NIFTY",
        columns: Optional[Iterable[str]] = None,
    ) -> pd.DataFrame:
        """
        Load cached days into one DataFrame. Does not touch the network.

        Args:
            start: First day
            end: Last day
            symbol: Index symbol
            columns: Subset of COLUMNS, or None for all

        Returns:
            Rows for every cached day in the range, in date order
        """
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        days = [d for d in self.cached_days(symbol) if start <= d <= end]
        if not days:
            raise FileNotFoundError(
                f"no cached {symbol} files between {start:%Y-%m-%d} and {end:%Y-%m-%d}; "
                "run download() first")
        columns = list(columns) if columns else None
        with ThreadPoolExecutor(8) as pool:
            frames = list(pool.map(
                lambda d: pd.read_parquet(self._path(d, symbol), columns=columns), days))
        return pd.concat(frames, ignore_index=True)
