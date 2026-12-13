"""Региональные индексы и запросы для обучения и прогноза."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("AVITO_DATA", ROOT / "public_dataset")).resolve()
if "AVITO_DATA" not in os.environ and not DATA.exists():
    DATA = ROOT.parent / "public_dataset"
CACHE = Path(os.environ.get("AVITO_CACHE", ROOT / ".cache")).resolve()
HOUR = 3600
DAY = 24 * HOUR


def connection(scratch, memory="850MB"):
    db = duckdb.connect(config={
        "threads": 2,
        "memory_limit": memory,
        "preserve_insertion_order": False,
        "temp_directory": str(scratch),
    })
    db.execute("SET enable_progress_bar=false")
    for name in ("catalog", "history"):
        db.read_parquet(str(DATA / f"{name}.parquet")).create_view(name)
    return db


def prepare():
    """Разбить каталог и историю по регионам при первом запуске."""
    CACHE.mkdir(exist_ok=True, parents=True)
    inputs = [DATA / f"{name}.parquet" for name in ("catalog", "history")]
    signature = repr([(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in inputs])
    done = CACHE / "ready"
    if done.exists() and done.read_text() == signature:
        return
    if (CACHE / "events").exists():
        raise ValueError("Для другого снимка или незавершённого индекса задайте новый AVITO_CACHE")
    with TemporaryDirectory() as tmp, connection(tmp, memory="2100MB") as db:
        db.execute("SET threads=1")
        db.execute("SET partitioned_write_flush_threshold=32768")
        # У объявления мог смениться регион. Прошлые сообщения нужно учесть в новом регионе.
        db.execute(f"""
            COPY (
                SELECT h.user_id, h.item_id,
                       (h.event_time_offset_us // 1000000)::INT AS ts,
                       CASE h.event_type WHEN 'view' THEN 1 WHEN 'favorite' THEN 2
                            WHEN 'first_text_message' THEN 3 END::TINYINT AS action,
                       coalesce(c.region_id, h.region_id) AS region
                FROM history h LEFT JOIN catalog c USING (item_id)
                WHERE coalesce(c.region_id, h.region_id) IS NOT NULL
            ) TO '{CACHE}/events' (FORMAT PARQUET, PARTITION_BY (region), COMPRESSION ZSTD)
        """)
        db.execute(f"""
            COPY (
                SELECT item_id, microcat_id, location_id, region_id AS region
                FROM catalog WHERE region_id IS NOT NULL
            ) TO '{CACHE}/items' (FORMAT PARQUET, PARTITION_BY (region), COMPRESSION ZSTD)
        """)
    done.write_text(signature)


def regions():
    folders = (CACHE / "items").glob("region=*")
    return sorted(int(p.name.split("=")[1]) for p in folders)


def source(name, region):
    path = CACHE / name / f"region={region}"
    return f"read_parquet('{path}/*.parquet', hive_partitioning=false)"


def public_requests(db, stepik_only=False):
    path = DATA / ("requests.parquet" if stepik_only else "requests_extra.parquet")
    # Запросы Stepik входят в расширенную выборку. Прогноз для них считаем один раз.
    return db.execute(f"""
        SELECT r.request_id, r.user_id, r.anchor_item_id, c.region_id,
               r.request_id IN (SELECT request_id FROM '{DATA}/requests.parquet') AS stepik
        FROM '{path}' r
        LEFT JOIN catalog c ON r.anchor_item_id = c.item_id
        ORDER BY r.request_id
    """).fetchnumpy()


def historical_requests(db, region, last_day):
    """Опора по последнему просмотру за 6 часов, цели по первым сообщениям за следующие сутки."""
    # Сутки d = 1 включают событие ровно в -86400 секунд, поэтому вычитаем секунду до деления.
    return db.execute(f"""
        WITH first_messages AS (
            SELECT user_id, item_id, min(ts) AS first_ts
            FROM {source('events', region)}
            WHERE action = 3
            GROUP BY user_id, item_id
        ), targets AS (
            SELECT user_id, item_id, microcat_id, ((-first_ts - 1) // {DAY} + 1)::INT AS d
            FROM first_messages JOIN {source('items', region)} USING (item_id)
            WHERE first_ts >= -{last_day * DAY} AND first_ts < 0
        ), last_views AS (
            SELECT v.user_id, i.microcat_id, t.d,
                   first(v.item_id ORDER BY v.ts DESC, v.item_id) AS anchor_item_id
            FROM {source('events', region)} v
            JOIN (SELECT DISTINCT user_id, d FROM targets) t USING (user_id)
            JOIN {source('items', region)} i USING (item_id)
            WHERE v.action = 1
              AND v.ts < -t.d * {DAY}
              AND v.ts >= -t.d * {DAY} - {6 * HOUR}
            GROUP BY v.user_id, i.microcat_id, t.d
        )
        SELECT d, user_id, anchor_item_id, list(item_id ORDER BY item_id) AS targets
        FROM last_views JOIN targets USING (user_id, microcat_id, d)
        WHERE item_id <> anchor_item_id
        GROUP BY d, user_id, anchor_item_id
        ORDER BY d, user_id, anchor_item_id
    """).fetchnumpy()


def encode(values):
    keys, codes = np.unique(values, return_inverse=True)
    return keys, codes.astype(np.int32)


class Region:
    """Объявления каталога получают индексы 0..n-1, архивные идут за ними."""

    def __init__(self, db, region):
        cat = db.execute(f"""
            SELECT item_id, microcat_id, location_id
            FROM {source('items', region)} ORDER BY item_id
        """).fetchnumpy()
        self.ids = cat['item_id']
        if not len(self.ids) or np.any(self.ids == 0) or np.any(self.ids[1:] <= self.ids[:-1]):
            raise ValueError("Нужны уникальные ненулевые ID активных объявлений")
        categories, self.category = encode(cat['microcat_id'])
        locations, self.location = encode(cat['location_id'])
        self.shape = len(categories), len(locations)

        data = db.execute(f"""
            SELECT user_id, item_id, ts, action::INT AS kind
            FROM {source('events', region)} ORDER BY user_id, ts, action, item_id
        """).fetchnumpy()
        users = data.pop('user_id')
        # События покупателя u лежат в срезе offset[u]:offset[u + 1].
        self.offset = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1, len(users)].astype('i')
        self.users = users[self.offset[:-1]]
        del users
        self.time = data['ts']
        self.action = data['kind']
        items = data['item_id']
        keys = np.union1d(self.ids, np.unique(items))
        self.n_items = len(keys)
        dense = np.full(len(keys), -1, 'i')
        dense[np.searchsorted(keys, self.ids)] = np.arange(len(self.ids))
        dense[dense == -1] = np.arange(len(self.ids), len(keys))
        self.item = np.empty_like(items)
        # Для крупных регионов временный массив индексов не помещается в память.
        for start in range(0, len(items), 1_000_000):
            chunk = slice(start, start + 1_000_000)
            self.item[chunk] = dense[np.searchsorted(keys, items[chunk])]

    def queries(self, queries, rows):
        # В C++ передаём позиции в массивах, а не исходные ID.
        def lookup(keys, column):
            ids = queries[column][rows]
            positions = np.searchsorted(keys, ids)
            if np.any(positions == len(keys)) or not np.array_equal(keys[positions], ids):
                raise ValueError(f"В индексе региона отсутствует {column}")
            return positions.astype(np.int32)

        return lookup(self.users, "user_id"), lookup(self.ids, "anchor_item_id")


if __name__ == "__main__":
    prepare()
