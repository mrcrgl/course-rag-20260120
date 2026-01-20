from typing import Iterable, List

from qdrant_client import models


def deduplicate_by_key(
    points: Iterable[models.ScoredPoint], key: str = "story"
) -> List[models.ScoredPoint]:
    cache = {}

    for point in points:
        val = point.payload.get(key) if point.payload else None

        if val is None:
            continue

        if val in cache:
            if point.score > cache[val].score:
                cache[val] = point
        else:
            cache[val] = point

    dedup_points = []

    for key in cache:
        dedup_points.append(cache[key])

    return dedup_points


def cutoff_top(
    points: List[models.ScoredPoint], max_diff_pct: float = 0.1
) -> List[models.ScoredPoint]:
    max_score = points[0].score if len(points) > 0 else 0.0
    cutoff_score = max_score - (max_score * max_diff_pct)

    cutoff_points = []
    for point in points:
        if point.score >= cutoff_score:
            cutoff_points.append(point)

    return cutoff_points
