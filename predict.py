"""Рекомендации для публичных запросов и оценка на исторических данных."""

import argparse
import csv
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from catboost import CatBoostClassifier

from dataset import ROOT, Region, connection, historical_requests, prepare, public_requests, regions
from engine import FEATURES, THREADS, batches, compile_search
from metrics import evaluate, summary

VALIDATION_DAYS = (3, 2, 1)


def rank(model, ids, features, valid):
    # При равных баллах сохраняем порядок, который дал генератор.
    scores = np.full(valid.shape, -np.inf)
    if valid.any():
        scores[valid] = model.predict(
            features[valid], prediction_type="RawFormulaVal", thread_count=THREADS
        )
    order = np.argsort(-scores, axis=1, kind="stable")[:, :100]
    return np.take_along_axis(ids, order, axis=1)


def write_csv(path, request_ids, predictions):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["request_id", "item_ids"])
        for request_id, items in zip(request_ids, predictions, strict=True):
            writer.writerow([request_id, " ".join(str(item) for item in items if item)])


def write_answers(output, requests, predictions, stepik_only):
    keys = requests["request_id"]
    stepik = requests["stepik"]
    # Сохраняем предыдущие ответы до окончания записи обоих файлов.
    with TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp)
        write_csv(folder / "answer.csv", keys[stepik], predictions[stepik])
        if not stepik_only:
            write_csv(folder / "answer_extra.csv", keys, predictions)
        for path in folder.iterdir():
            path.replace(output / path.name)


def region_jobs(db, region_id, public, validate):
    """День 0 соответствует публичным запросам. Остальные дни нужны для валидации."""
    jobs = []
    if validate:
        history = historical_requests(db, region_id, max(VALIDATION_DAYS))
        for day in VALIDATION_DAYS:
            rows = np.flatnonzero(history["d"] == day)
            if rows.size:
                jobs.append((day, history, rows))
    if public is not None:
        rows = np.flatnonzero(public["region_id"] == region_id)
        if rows.size:
            jobs.append((0, public, rows))
    return jobs


def run(mode, output, model_path):
    started = time.monotonic()
    validate = mode in ("validate", "both")
    stepik_only = mode == "stepik"
    model = CatBoostClassifier().load_model(str(model_path))
    if model.feature_names_ != FEATURES:
        raise ValueError("Набор признаков отличается от обученной модели")

    output.mkdir(parents=True, exist_ok=True)
    prepare()
    native = compile_search()
    metrics = {day: [] for day in VALIDATION_DAYS}
    done = 0
    with TemporaryDirectory() as tmp, connection(tmp) as db:
        public = None if mode == "validate" else public_requests(db, stepik_only)
        if public is not None:
            result = np.zeros((len(public["request_id"]), 10), dtype=np.int32)
            processed = np.zeros(len(result), dtype=bool)

        for region_id in regions():
            jobs = region_jobs(db, region_id, public, validate)
            if not jobs:
                continue
            region = Region(db, region_id)
            for day, queries, rows in jobs:
                for ix, ids, features, valid in batches(native, region, queries, rows, day):
                    top = rank(model, ids, features, valid)
                    if day == 0:
                        result[ix] = top[:, :10]
                        processed[ix] = True
                    else:
                        targets = queries["targets"][ix]
                        metrics[day].extend(map(evaluate, ids, top, targets))
                done += len(rows)
            del region
            print(f"{region_id:12}  {done:7} запросов   {time.monotonic() - started:.1f} с", flush=True)

    if public is not None:
        if not processed.all():
            raise ValueError("Часть запросов не сопоставилась с каталогом")
        write_answers(output, public, result, stepik_only)
    if validate:
        report = {f"T-{day}": summary(rows) for day, rows in metrics.items()}
        report["all"] = summary([row for rows in metrics.values() for row in rows])
        (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        print(report["all"])
    print(f"Завершено за {time.monotonic() - started:.1f} с")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["predict", "stepik", "validate", "both"], default="predict")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--model", type=Path, default=ROOT / "ranker.cbm")
    args = parser.parse_args()
    run(args.mode, args.output, args.model)
