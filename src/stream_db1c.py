"""Pull Hawaiian inter-island rows out of a DB1C zip (Coupon or Market) without downloading it all.

BTS's DB1C zips contain a .parquet file (plus nested .csv.zip/.asc.zip copies). Parquet stores each
column separately, so we fetch only the columns we need, over HTTP byte ranges, batch by batch,
and keep only rows between the 5 Hawaiian airports on Hawaiian (HA/AS).

Usage:
    python -m src.stream_db1c "<URL copied from the BTS Coupon or Market page>" data/raw/db1c_coupon_HI_202509.csv
    python -m src.stream_db1c path/to/local.zip out.csv        # also works on a local zip

Needs only pandas + pyarrow (both in environment.yml).
"""
import io
import shutil
import struct
import sys
import time
import urllib.request
import zipfile

import pandas as pd
import pyarrow.parquet as pq

ISLANDS = {"HNL", "OGG", "LIH", "KOA", "ITO"}
CARRIERS = {"HA", "AS"}  # Hawaiian may appear under either code in Sep 2025; check the summary
# Columns worth keeping if present (case-insensitive). Anything else is skipped to save download.
WANTED = [
    "ItinID", "MktID", "SegmentID", "SeqNum", "Coupons", "MktCoupons",
    "RpYear", "RpMonth", "SchFlYr", "SchFlMo",
    "Origin", "Dest", "MktOrigin", "MktDest",
    "OPCarrier", "MktCarrier", "RPCarrier", "IssuingCarrier", "TkCarrier",
    "Passengers", "Break", "TripBreak", "Trip_Break", "Trip_Break_Provisional", "DwellTime",
    "SchFlMonth", "CouponType", "ViaPoint", "Via_Point",
    "FareClass", "Seg_Distance", "Distance", "MktDistance",
]


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file, fetched with explicit byte ranges.

    BTS's Azure storage rejects suffix ranges ("last N bytes"), so every request asks for
    an explicit start-end range.
    """

    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self.fetched = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, min(base + offset, self.size))
        return self.pos

    def _fetch(self, start, end):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    data = r.read()
                self.fetched += len(data)
                return data
            except Exception as e:  # network hiccup: wait and retry
                if attempt == 4:
                    raise
                print(f"\n  retrying after error: {e}")
                time.sleep(2 ** attempt)

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        data = self._fetch(self.pos, end)
        n = len(data)
        b[:n] = data
        self.pos += n
        return n


class SubFile(io.RawIOBase):
    """A window [start, start+size) of another seekable raw file: one zip member stored uncompressed."""

    def __init__(self, raw, start, size):
        self.raw, self.start, self.size, self.pos = raw, start, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, min(base + offset, self.size))
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        self.raw.seek(self.start + self.pos)
        got = self.raw.readinto(memoryview(b)[:n])
        self.pos += got
        return got


def open_raw(src):
    if src.startswith("http"):
        raw = HttpRangeFile(src)
        print(f"Remote zip size: {raw.size / 1e9:.2f} GB")
        return raw
    return open(src, "rb")


def member_data_offset(raw, info):
    """Byte offset where a zip member's data begins (after its local header)."""
    raw.seek(info.header_offset)
    hdr = raw.read(30)
    name_len, extra_len = struct.unpack("<HH", hdr[26:30])
    return info.header_offset + 30 + name_len + extra_len


def open_parquet(raw, z, info, out):
    if info.compress_type == zipfile.ZIP_STORED:
        start = member_data_offset(raw, info)
        print("Parquet is stored uncompressed in the zip: reading only the needed columns remotely.")
        return pq.ParquetFile(SubFile(raw, start, info.file_size))
    # Compressed member: stream it to a temporary local file in small pieces, then read that.
    tmp = out + ".tmp.parquet"
    print(f"Parquet is compressed in the zip: copying it to {tmp} ({info.file_size / 1e9:.2f} GB) first.")
    with z.open(info) as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
    return pq.ParquetFile(tmp)


def find_col(cols, *names):
    low = {c.lower().strip(): c for c in cols}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


def main(src, out):
    if src.lower().endswith(".parquet"):  # an already-extracted local parquet: no zip, no download
        pf = pq.ParquetFile(src)
        raw = None
        return filter_parquet(pf, raw, out)
    raw = open_raw(src)
    z = zipfile.ZipFile(io.BufferedReader(raw, buffer_size=1024 * 1024))
    infos = [i for i in z.infolist() if not i.filename.endswith("/")]
    print("Files in zip:", [(i.filename, i.file_size) for i in infos])
    pqs = [i for i in infos if i.filename.lower().endswith(".parquet")]
    if not pqs:
        sys.exit("No .parquet file in this zip; send the 'Files in zip' line to Claude.")
    info = pqs[0]
    print(f"Using {info.filename}")

    pf = open_parquet(raw, z, info, out)
    filter_parquet(pf, raw, out)


def filter_parquet(pf, raw, out):
    cols = pf.schema_arrow.names
    print("All columns:", cols)
    o = find_col(cols, "Origin", "MktOrigin")
    d = find_col(cols, "Dest", "MktDest")
    car = find_col(cols, "OPCarrier", "OpCarrier", "MktCarrier", "RPCarrier")
    if not (o and d):
        sys.exit("Could not find origin/dest columns; send the 'All columns' line to Claude.")
    keep = [c for c in cols if c.lower() in {w.lower() for w in WANTED}]
    print(f"Filtering on origin={o}, dest={d}, carrier={car}")
    print("Keeping columns:", keep)
    print(f"{pf.metadata.num_rows:,} rows in {pf.num_row_groups} row groups")

    first, kept, total = True, 0, 0
    for batch in pf.iter_batches(columns=keep, batch_size=1_000_000):
        chunk = batch.to_pandas().astype("string")
        mask = chunk[o].str.strip().isin(ISLANDS) & chunk[d].str.strip().isin(ISLANDS)
        if car:
            mask &= chunk[car].str.strip().isin(CARRIERS)
        part = chunk[mask.fillna(False)]
        part.to_csv(out, mode="w" if first else "a", header=first, index=False)
        first = False
        kept += len(part)
        total += len(chunk)
        got = getattr(raw, "fetched", 0) / 1e6
        print(f"  scanned {total:>12,} rows, kept {kept:>9,}, downloaded {got:,.0f} MB", end="\r")
    print(f"\nDone: kept {kept:,} of {total:,} rows -> {out}")
    if car and kept:
        print("Carrier codes kept:", pd.read_csv(out, dtype=str, usecols=[car])[car].value_counts().to_dict())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
