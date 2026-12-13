"""Проверка обоих CSV по исходным запросам, каталогу и истории контактов."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dataset import DATA, ROOT, connection


def load_answers(db, path, requests):
    with path.open(encoding="utf-8", newline="") as file:
        if next(csv.reader(file), None) != ["request_id", "item_ids"]:
            raise ValueError(f"Неверный заголовок {path.name}")

    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE req AS
        SELECT r.request_id, r.user_id, r.anchor_item_id, c.microcat_id, c.region_id
        FROM '{DATA / requests}' r
        LEFT JOIN catalog c ON r.anchor_item_id = c.item_id
    """)
    db.read_csv(str(path), header=True, all_varchar=True).create_view("raw_csv", replace=True)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE pred AS
        SELECT request_id,
               CASE WHEN coalesce(item_ids, '') = '' THEN []::INT[]
                    ELSE string_split(item_ids, ' ')::INT[] END AS ids
        FROM raw_csv
    """)


def verify(db, path, requests):
    load_answers(db, path, requests)
    rows, repeated, wrong, short = db.execute("""
        SELECT count(*), count(*) - count(DISTINCT request_id),
               count(*) FILTER (len(ids) > 10 OR len(ids) <> list_unique(ids)),
               count(*) FILTER (len(ids) < 10)
        FROM pred
    """).fetchone()
    missing, = db.execute("""
        SELECT count(*) FROM req FULL JOIN pred USING (request_id)
        WHERE req.request_id IS NULL OR pred.request_id IS NULL OR req.region_id IS NULL
    """).fetchone()
    if repeated or wrong or missing:
        raise ValueError(f"{path.name}: {repeated=} {wrong=} {missing=}")

    invalid, = db.execute("""
        WITH offered AS (
            SELECT req.*, unnest(ids) AS item_id FROM req JOIN pred USING (request_id)
        )
        SELECT count(*) FROM offered p
        LEFT JOIN catalog c USING (item_id)
        LEFT JOIN contacts f USING (user_id, item_id)
        WHERE c.item_id IS NULL OR p.item_id = p.anchor_item_id OR f.item_id IS NOT NULL
           OR c.microcat_id IS DISTINCT FROM p.microcat_id
           OR c.region_id IS DISTINCT FROM p.region_id
    """).fetchone()

    # Короткий список допустим, если больше показать нечего.
    incomplete, = db.execute("""
        WITH brief AS (
            SELECT req.*, len(ids) AS n FROM req JOIN pred USING (request_id) WHERE len(ids) < 10
        ), available AS (
            SELECT request_id, count(*) AS total
            FROM brief JOIN catalog USING (microcat_id, region_id)
            ANTI JOIN contacts USING (user_id, item_id)
            WHERE item_id <> anchor_item_id
            GROUP BY request_id
        )
        SELECT count(*) FROM brief LEFT JOIN available USING (request_id)
        WHERE n <> least(10, coalesce(total, 0))
    """).fetchone()
    if invalid or incomplete:
        raise ValueError(f"{path.name}: {invalid=} {incomplete=}")

    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return dict(rows=rows, short=short, bytes=path.stat().st_size,
                invalid=invalid, incomplete=incomplete, sha256=digest)


def check(folder):
    main_path = folder / "answer.csv"
    if main_path.stat().st_size > 5_000_000:
        raise ValueError("answer.csv превышает 5 МБ")

    with TemporaryDirectory() as tmp, connection(tmp, memory="1400MB") as db:
        missing, = db.execute(f"""
            SELECT count(*) FROM '{DATA}/requests.parquet'
            ANTI JOIN '{DATA}/requests_extra.parquet'
            USING (request_id, user_id, anchor_item_id, anchor_view_offset_us)
        """).fetchone()
        if missing:
            raise ValueError("Основные запросы не совпадают с расширенной выборкой")

        db.execute("""
            CREATE TEMP TABLE contacts AS
            SELECT DISTINCT user_id, item_id FROM history
            WHERE event_type = 'first_text_message' AND event_time_offset_us < 0
        """)
        main = verify(db, main_path, "requests.parquet")
        db.execute("CREATE TEMP TABLE subset AS SELECT * FROM pred")
        extra = verify(db, folder / "answer_extra.csv", "requests_extra.parquet")
        different, = db.execute("""
            SELECT count(*) FROM subset s LEFT JOIN pred e USING (request_id)
            WHERE s.ids IS DISTINCT FROM e.ids
        """).fetchone()
        if different:
            raise ValueError(f"Различается выдача для {different} общих запросов")
    return {"answer.csv": main, "answer_extra.csv": extra, "different": different}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    folder = parser.parse_args().output
    report = json.dumps(check(folder), indent=2)
    print(report)
    (folder / "checks.json").write_text(report + "\n")
