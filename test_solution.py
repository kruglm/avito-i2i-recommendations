"""Тесты поиска, разметки и метрик."""

import copy
import os
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb
import numpy as np

from dataset import DAY, Region, connection, historical_requests, prepare
from engine import FEATURES, batches, compile_search
from metrics import evaluate, score


def example(with_future):
    region = Region.__new__(Region)
    # Карточка 60 из другой микрокатегории. Индекс 6 принадлежит архивной карточке.
    region.ids = np.array([10, 20, 30, 40, 50, 60], 'i')
    region.users = np.array([101, 102, 103], 'i')
    region.shape = (2, 2)
    region.category = np.array([0, 0, 0, 0, 0, 1], 'i')
    region.location = np.array([0, 0, 0, 1, 0, 0], 'i')
    region.n_items = 7
    # Покупатель смотрел 20, писал по 30 и открыл опору 10.
    # Другой покупатель видел 10 и 40. У карточки 50 до среза нет событий.
    events = [
        [(1, -30, 1), (2, -25, 3), (0, -20, 1)],
        [(0, -25, 1), (3, -15, 1), (5, -12, 1), (6, -8, 1)],
        [(5, -11, 1)],
    ]
    if with_future:
        events[0].append((1, 0, 3))
        events[1].append((4, 10, 1))
    region.offset = np.cumsum([0] + list(map(len, events)), dtype='i')
    values = np.array([e for user in events for e in user], 'i')
    region.item, region.time, region.action = np.ascontiguousarray(values.T)
    region.time -= DAY
    return region


class RecommendationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = compile_search()

    def generate(self, future):
        q = {"user_id": np.array([101]), "anchor_item_id": np.array([10])}
        [(_, ids, x, valid)] = list(batches(self.native, example(future), q, np.array([0]), 1))
        return ids[valid], x[valid]

    def test_allowed_and_cold(self):
        ids, x = self.generate(True)
        self.assertEqual(sorted(ids), [20, 40, 50])
        self.assertEqual(x[ids == 50, FEATURES.index("cold")].item(), 1)
        self.assertEqual(x[ids == 40, FEATURES.index("peers")].item(), 1)

    def test_no_future(self):
        before = self.generate(False)
        after = self.generate(True)
        for a, b in zip(before, after):
            np.testing.assert_array_equal(a, b)

    @unittest.skipUnless(os.environ.get("AVITO_TEST_DATA") == "1", "требуется публичный датасет")
    def test_real_cutoff(self):
        """Удаление событий с момента прогноза не должно менять кандидатов и признаки."""
        prepare()
        day = 3
        with TemporaryDirectory() as tmp, connection(tmp) as db:
            for region_id in (-2110667222, -381919712, 1034733545):
                q = historical_requests(db, region_id, day)
                rows = np.flatnonzero(q["d"] == day)[:256]
                self.assertGreater(len(rows), 0)
                full = Region(db, region_id)
                keep = full.time < -day * DAY
                self.assertFalse(keep.all())
                prefix = np.r_[0, np.cumsum(keep, dtype="i")]
                past = copy.copy(full)
                past.offset = prefix[full.offset].astype("i")
                past.item, past.time, past.action = full.item[keep], full.time[keep], full.action[keep]
                [(_, ids, x, valid)] = list(batches(self.native, full, q, rows, day))
                [(_, ids2, x2, valid2)] = list(batches(self.native, past, q, rows, day))
                np.testing.assert_array_equal(ids, ids2)
                np.testing.assert_array_equal(valid, valid2)
                np.testing.assert_array_equal(x[valid], x2[valid2])
                del full, past

    def test_metrics_use_all_targets(self):
        ndcg, r10, r100 = score([20, 40, 0], [40, 50])
        self.assertAlmostEqual(ndcg, (1 / np.log2(3)) / (1 + 1 / np.log2(3)))
        self.assertEqual((r10, r100), (.5, .5))
        self.assertEqual(score([], [20]), (0, 0, 0))
        with self.assertRaises(ValueError):
            score([20, 20], [20])

    def test_candidate_coverage(self):
        result = evaluate(range(1, 201), [150, 5], [150, 250])
        ndcg, recall10, recall100, before, first_hundred, pool = result
        self.assertGreater(ndcg, before)
        self.assertEqual((recall10, recall100, first_hundred, pool), (.5, .5, 0, .5))

    def test_first_message_window(self):
        # Первый контакт по 20 ровно на границе входит в разметку.
        # По 30 уже писали, 40 в другой категории, 50 за пределами окна. Опора имеет ID 10.
        with duckdb.connect() as db, patch("dataset.source", lambda name, region: name):
            db.execute("""
                CREATE TABLE items AS SELECT * FROM (VALUES
                    (10, 1), (20, 1), (30, 1), (40, 2), (50, 1)
                ) AS t(item_id, microcat_id)
            """)
            db.execute("""
                CREATE TABLE events AS SELECT 101 AS user_id, * FROM (VALUES
                    (30, -86410, 3), (20, -86403, 1), (10, -86401, 1),
                    (20, -86400, 3), (10, -100, 3), (30, -90, 3),
                    (40, -50, 3), (50, 0, 3)
                ) AS t(item_id, ts, action)
            """)
            q = historical_requests(db, region=1, last_day=1)
            self.assertEqual(q["anchor_item_id"].tolist(), [10])
            self.assertEqual(q["targets"][0].tolist(), [20])


if __name__ == "__main__":
    unittest.main()
