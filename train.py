"""Обучение CatBoost на шести днях перед валидацией."""

import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from catboost import CatBoostClassifier, Pool

from dataset import ROOT, Region, connection, historical_requests, prepare, regions
from engine import FEATURES, LIMIT, THREADS, batches, compile_search
from metrics import ideal_dcg

TRAIN_DAYS = (9, 8, 7, 6, 5, 4)
SEED = 42
NEGATIVE_WEIGHT = 0.06


def sample(ids, x, valid, targets, rng):
    y = np.stack([np.isin(row, truth) for row, truth in zip(ids, targets, strict=True)])
    # Оставляем все контакты. Из остальных пар чаще берём верхние позиции.
    position = np.arange(LIMIT)
    probability = np.select([position < 10, position < 50], [0.55, 0.12], default=0.035)
    keep = valid & (y | (rng.random(y.shape) < probability))
    ideal = np.array([ideal_dcg(len(truth)) for truth in targets])
    # Деление на вероятность отбора компенсирует разную частоту выборки.
    weights = np.where(y, 1.0, NEGATIVE_WEIGHT / probability) / ideal[:, None]
    return x[keep], y[keep], weights[keep].astype(np.float32)


def collect(folder):
    native = compile_search()
    start = time.monotonic()
    rng = np.random.default_rng(SEED)
    with TemporaryDirectory() as tmp, connection(tmp) as db:
        for region_id in regions():
            queries = historical_requests(db, region_id, max(TRAIN_DAYS))
            if not np.isin(queries["d"], TRAIN_DAYS).any():
                continue
            region = Region(db, region_id)
            samples = []
            for day in TRAIN_DAYS:
                rows = np.flatnonzero(queries["d"] == day)
                if not len(rows):
                    continue
                for ix, ids, x, valid in batches(native, region, queries, rows, day):
                    samples.append(sample(ids, x, valid, queries["targets"][ix], rng))
            del region
            x, y, weights = map(np.concatenate, zip(*samples))
            np.savez_compressed(folder / f"{region_id}.npz", x=x, y=y, w=weights)
            elapsed = time.monotonic() - start
            print(f"{region_id:12}  {len(y):7} пар  {y.sum():5} целей  {elapsed:.1f} с", flush=True)
            del samples, x, y, weights


def fit(folder):
    blocks = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as a:
            blocks.append((a["x"], a["y"], a["w"]))
    x, y, weights = map(np.concatenate, zip(*blocks))
    del blocks
    print(f"Обучение на {len(y)} парах, {y.sum()} положительных", flush=True)
    data = Pool(
        np.asfortranarray(x), y.astype(np.int32), weight=weights,
        feature_names=FEATURES, thread_count=THREADS,
    )
    del x
    model = CatBoostClassifier(
        loss_function="Logloss",
        iterations=380,
        learning_rate=0.085,
        depth=7,
        l2_leaf_reg=6,
        random_seed=SEED,
        thread_count=THREADS,
        verbose=60,
        allow_writing_files=False,
    )
    model.fit(data)
    model.save_model(str(ROOT / "trained.cbm"))


if __name__ == "__main__":
    prepare()
    with TemporaryDirectory(dir=ROOT) as folder:
        collect(Path(folder))
        fit(Path(folder))
