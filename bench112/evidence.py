"""Fetch only the required pages from the official indexed SQLite snapshot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import threading
import time

from bench10.check import ROOT, METHODS, verify, source, digest, read
from bench10.facts import DATA, WIKI
from bench10.pilot_articles import URL, SIZE

BASE = ROOT / "outputs/task11_2"
SUBSET = BASE / (WIKI + ".db")
PILOT = DATA / "pilot-2" / SUBSET.name
PAGES = BASE / "ranges"
MAX_BYTES = 24 * 1024**2
GiB = 1024**3


def need(ok, why):
    if not ok:
        raise ValueError(why)


def titles():
    frozen = read(ROOT / "bench10/inputs.json")
    expected = None
    for method in METHODS:
        path = source("factscore", method)
        for f in (path, path.with_suffix(".jsonl")):
            need(digest(f) == frozen[f.name], "Generation changed")
        names = [r["entity"] for r in verify("factscore", method)]
        need(
            len(names) == len(set(names)) == 500 and expected in (None, names),
            "Title alignment",
        )
        expected = names
    return expected


def inspect(path, names):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        need(
            db.execute("PRAGMA integrity_check").fetchall() == [("ok",)],
            "Damaged SQLite database",
        )
        records = {}
        for title in names:
            hits = db.execute(
                "SELECT text FROM documents WHERE title=?", (title,)
            ).fetchall()
            need(
                len(hits) == 1 and isinstance(hits[0][0], str) and hits[0][0].strip(),
                f"Missing/duplicate: {title}",
            )
            records[title] = hits[0][0]
        return records


def coverage(path, names):
    records = inspect(path, names)
    need(
        inspect(PILOT, names[:2]) == {t: records[t] for t in names[:2]},
        "Pilot texts differ",
    )
    counts = [len(s.split("####SPECIAL####SEPARATOR####")) for s in records.values()]
    print(
        f"{len(records)} complete records, {sum(counts)} passages, {sum(c>=5 for c in counts)} titles with at least 5 passages"
    )
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


URROZ = "Francisco Urroz"
EXCLUDED = {"idx": 271, "entity": URROZ, "reason": "ambiguous_exact_title"}


def eligible(names):
    need(
        len(names) == 500 and names[271] == URROZ and len(set(names)) == 500,
        "Unexpected topic list",
    )
    return [t for t in names if t != URROZ]


class NotCached(Exception):
    pass


def ranges(names, online=False):
    import apsw
    import requests
    from bench10.checkpoint import publish

    PAGES.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    stripes = [threading.Lock() for _ in range(128)]
    used = sum(p.stat().st_size for p in PAGES.glob("*.page"))

    class Remote(apsw.VFSFile):
        def __init__(self):
            super().__init__("", "/dev/null", [apsw.SQLITE_OPEN_READONLY, 0])
            self.session = requests.Session()

        def xFileSize(self):
            return SIZE

        def xRead(self, n, off):
            nonlocal used
            need(0 < n <= 65536 and 0 <= off <= SIZE - n, "Range outside snapshot")
            dest = PAGES / f"{off}-{n}.page"
            with stripes[hash((n, off)) % len(stripes)]:
                if dest.exists():
                    b = dest.read_bytes()
                    need(len(b) == n, "Partial local page")
                    return b
                if not online:
                    raise NotCached
                span = f"{off}-{off+n-1}"
                for attempt in range(3):
                    with lock:
                        used += n
                        need(used <= MAX_BYTES, "Small transfer limit reached")
                    try:
                        with self.session.get(
                            URL,
                            headers={
                                "Range": "bytes=" + span,
                                "Accept-Encoding": "identity",
                            },
                            stream=True,
                            timeout=25,
                        ) as r:
                            r.raise_for_status()
                            need(
                                r.status_code == 206
                                and r.headers.get("Content-Range")
                                == f"bytes {span}/{SIZE}",
                                "Server did not honor range",
                            )
                            b = r.raw.read(n + 1)
                            need(len(b) == n, "Bad SQLite page size")
                        with tempfile.NamedTemporaryFile(dir=PAGES) as tmp:
                            tmp.write(b)
                            tmp.flush()
                            os.link(tmp.name, dest)
                        return b
                    except requests.RequestException:
                        if attempt == 2:
                            raise RuntimeError("Official range unavailable") from None
                        time.sleep(2**attempt)

    class Reader(apsw.VFS):
        def xOpen(self, name, flags):
            return Remote()

    vfs = Reader("wiki-http", "")

    def fetch(group):
        result = {}
        with closing(
            apsw.Connection(
                "file:wiki.db?immutable=1",
                flags=apsw.SQLITE_OPEN_READONLY | apsw.SQLITE_OPEN_URI,
                vfs="wiki-http",
            )
        ) as db:
            for t in group:
                lookup = t
                try:
                    hits = list(
                        db.execute(
                            "SELECT title,text FROM documents WHERE title=?", (lookup,)
                        )
                    )
                except NotCached:
                    result[t] = ("uncached", None)
                    continue
                if len(hits) != 1 or not hits[0][1].strip():
                    result[t] = ("missing", None)
                    try:
                        nearby = list(
                            db.execute(
                                "SELECT title FROM documents WHERE title>=? AND title<? ORDER BY title LIMIT 12",
                                (lookup, lookup + "\uffff"),
                            )
                        )
                        print("No exact match:", lookup, "indexed variants:", nearby)
                    except NotCached:
                        pass
                    continue
                result[t] = ("available", hits[0][1])
        return result

    with ThreadPoolExecutor(max_workers=8) as pool:
        found = {
            t: v
            for batch in pool.map(fetch, [names[i::8] for i in range(8)])
            for t, v in batch.items()
        }
    records = {t: found[t][1] for t in names if found[t][0] == "available"}
    print(len(records), "article texts verified.", used, "bytes cached or reserved.")
    for kind in ["missing", "uncached"]:
        print(kind, [(i, t) for i, t in enumerate(names) if found[t][0] == kind])
    need(
        list(records) == eligible(names) and found[URROZ][0] == "missing",
        "Incomplete coverage. No scoring database published.",
    )
    names = eligible(names)
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        target = Path(tmp) / SUBSET.name
        with closing(sqlite3.connect(target)) as db, db:
            db.execute(
                "CREATE TABLE documents(title TEXT PRIMARY KEY, text TEXT NOT NULL)"
            )
            db.executemany(
                "INSERT INTO documents VALUES (?,?)", [(t, records[t]) for t in names]
            )
        checksum = coverage(target, names)
        receipt = BASE / "evidence.json"
        body = json.dumps(
            dict(
                url=URL,
                excluded=EXCLUDED,
                size=SIZE,
                content_sha256=checksum,
                db_sha256=digest(target),
                titles={
                    t: hashlib.sha256(records[t].encode()).hexdigest() for t in names
                },
            ),
            indent=2,
        )
        if receipt.exists():
            need(read(receipt) == json.loads(body), "Receipt changed")
        else:
            publish(receipt, body)
        os.link(target, SUBSET)
    print("Verified", checksum, "range budget bytes", used)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--ranges", action="store_true")
    args = parser.parse_args()
    names = titles()
    free = shutil.disk_usage(ROOT).free
    print(
        "500 aligned titles x 4 methods. Free GiB",
        round(free / GiB, 2),
        "full snapshot GiB",
        round(SIZE / GiB, 2),
        flush=True,
    )
    need(free > 2 * GiB, "Insufficient local workspace")
    print("Unresolved for all methods:", EXCLUDED)
    if SUBSET.exists():
        need(
            coverage(SUBSET, eligible(names))
            == read(BASE / "evidence.json")["content_sha256"],
            "Changed evidence",
        )
        need(
            read(BASE / "evidence.json")["excluded"] == EXCLUDED,
            "Unexpected exclusions",
        )
    else:
        ranges(names, args.ranges)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
