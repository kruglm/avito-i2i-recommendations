"""NDCG и Recall до и после ранжирования."""

import numpy as np

DISCOUNTS = 1 / np.log2(np.arange(2, 12))
NAMES = ("ndcg10", "recall10", "recall100", "initial_ndcg10", "initial_recall100", "pool_recall")


def ideal_dcg(count):
    # В знаменатель входят и цели, которые генератор пропустил.
    return sum(DISCOUNTS[:count])


def score(items, targets):
    if not len(targets):
        raise ValueError("Для пустого множества целей метрики не определены")
    shown = [int(j) for j in items if j]
    if len(set(shown)) != len(shown):
        raise ValueError("В списке есть повторы")
    relevant = set(targets)
    matches = np.array([j in relevant for j in shown], dtype=float)
    count = len(relevant)
    dcg = matches[:10] @ DISCOUNTS[:len(matches)]
    ideal = ideal_dcg(count)
    return dcg / ideal, matches[:10].sum() / count, matches[:100].sum() / count


def evaluate(candidates, ranked, targets):
    initial_ndcg, _, initial_recall = score(candidates, targets)
    relevant = set(targets)
    pool_recall = len(relevant.intersection(candidates)) / len(relevant)
    return (*score(ranked, targets), initial_ndcg, initial_recall, pool_recall)


def summary(rows):
    values = np.mean(rows, axis=0).round(8).tolist()
    return {"queries": len(rows), **dict(zip(NAMES, values, strict=True))}
