"""Интерфейс к поиску кандидатов на C++."""

import ctypes as ct
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dataset import DAY, ROOT

THREADS = max(1, int(os.environ.get("AVITO_THREADS", 3)))
LIMIT = 200
BATCH_SIZE = 512
SOURCE = ROOT / "search.cpp"
# Берём имена из Search::features, чтобы не поддерживать два списка признаков.
FEATURES = re.findall(r"x\[F::(\w+)\]\s*=", SOURCE.read_text())


def compile_search():
    with TemporaryDirectory() as tmp:
        header = "namespace F {enum { " + ",".join(FEATURES) + ", N }; }"
        Path(tmp, "columns.hpp").write_text(header)
        lib = Path(tmp, "search.so")
        subprocess.run([
            "g++", "-std=c++17", "-O3", "-Wall", "-fopenmp", "-ffp-contract=off",
            "-fPIC", "-shared", str(SOURCE), "-I", tmp, "-o", str(lib),
        ], check=True)
        native = ct.CDLL(str(lib))
    ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    floats = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    native.build.argtypes = [ct.c_int] * 7 + [ints] * 6
    native.build.restype = ct.c_void_p
    native.generate.argtypes = [ct.c_void_p, ct.c_int, ints, ints, ct.c_int, ints, ints, floats]
    native.generate.restype = None
    native.release.argtypes = [ct.c_void_p]
    native.release.restype = None
    return native


def batches(native, region, queries, rows, day):
    """Построить индекс один раз на регион и день, затем считать признаки пакетами."""
    r = region
    handle = native.build(
        len(r.ids), r.n_items, *r.shape, len(r.users), -day * DAY, THREADS,
        r.category, r.location, r.offset, r.item, r.time, r.action,
    )
    try:
        for start in range(0, len(rows), BATCH_SIZE):
            ix = rows[start:start + BATCH_SIZE]
            users, anchors = r.queries(queries, ix)
            sizes = np.zeros(len(ix), dtype=np.int32)
            indices = np.zeros((len(ix), LIMIT), dtype=np.int32)
            x = np.empty((len(ix), LIMIT, len(FEATURES)), dtype=np.float32)
            native.generate(handle, len(ix), users, anchors, LIMIT, sizes, indices, x)
            valid = np.arange(LIMIT) < sizes[:, None]
            yield ix, np.where(valid, r.ids[indices], 0), x, valid
    finally:
        native.release(handle)
