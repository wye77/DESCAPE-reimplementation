"""Read just the pilot articles from the official SQLite snapshot using HTTP ranges."""
import functools
import sqlite3
from pathlib import Path

import apsw
import requests

from .check import METHODS, verify, digest
from .facts import DATA, WIKI

URL = "https://drive.usercontent.google.com/download?id=1Qu4JHWjpUKhGPaAW5UHhS5RJ545CVy4I&export=download&confirm=t"
SIZE = 21924696064


class Remote(apsw.VFSFile):
    def __init__(self):
        super().__init__("", "/dev/null", [apsw.SQLITE_OPEN_READONLY, 0])
        self.session = requests.Session()
        self.requests = 0

    def xFileSize(self):
        return SIZE

    @functools.lru_cache(maxsize=128)
    def xRead(self, amount, offset):
        self.requests += 1
        if self.requests > 128 or amount > 65536:
            raise ValueError("Unexpected scan")
        span = f"{offset}-{offset + amount - 1}"
        with self.session.get(URL, headers={"Range": "bytes=" + span}, stream=True, timeout=30) as r:
            if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {span}/{SIZE}":
                raise ValueError((r.status_code, r.headers.get("Content-Range"), span))
            return r.content


class Reader(apsw.VFS):
    def xOpen(self, name, flags):
        return Remote()


def main():
    titles = [row["entity"] for row in verify("factscore", "greedy")[:2]]
    for method in METHODS:
        if [r["entity"] for r in verify("factscore", method)[:2]] != titles:
            raise ValueError("Mismatched pilot titles")
    vfs = Reader("pilot-http", "")
    db = apsw.Connection("file:wiki.db?immutable=1", flags=apsw.SQLITE_OPEN_READONLY | apsw.SQLITE_OPEN_URI,
                         vfs="pilot-http")
    rows = []
    for title in titles:
        found = list(db.execute("SELECT title,text FROM documents WHERE title=?", (title,)))
        if len(found) != 1 or not found[0][1]:
            raise ValueError(title)
        rows.extend(found)
    db.close()
    folder = DATA / "pilot-2"
    folder.mkdir(exist_ok=True)
    path = folder / (WIKI + ".db")
    path.touch(exist_ok=False)
    with sqlite3.connect(path) as out:
        out.execute("CREATE TABLE documents(title PRIMARY KEY, text)")
        out.executemany("INSERT INTO documents VALUES (?,?)", rows)
    print([(t,len(s)) for t,s in rows], digest(path))


if __name__ == "__main__":
    main()
