import math
from typing import List, Iterable
from skia import Point  # Equivalent to SKPoint

class DouglasPeuckerInterpolation:
    MIN_POINTS = 3

    class Segment:
        def __init__(self, start: int = 0, end: int = 0, perpendicular: int = -1, distance: float = 0.0):
            self.start = start
            self.end = end
            self.perpendicular = perpendicular
            self.distance = distance

    @staticmethod
    def interpolate(points: List[Point], max_points: int, tolerance: float = 0.0) -> Iterable[Point]:
        if max_points < DouglasPeuckerInterpolation.MIN_POINTS or len(points) < max_points:
            return points

        segments = list(DouglasPeuckerInterpolation._get_segments(points))
        DouglasPeuckerInterpolation._reduce(segments, points, max_points, tolerance)

        sorted_segments = sorted(segments, key=lambda s: s.start)
        result = []
        for i, s in enumerate(sorted_segments):
            result.extend(DouglasPeuckerInterpolation._get_points(s, len(sorted_segments), i, points))
        return result

    @staticmethod
    def _get_distance(start: Point, end: Point, point: Point) -> float:
        x = end.x - start.x
        y = end.y - start.y
        m = x * x + y * y
        if m == 0:
            return 0.0
        u = ((point.x - start.x) * x + (point.y - start.y) * y) / m

        if u < 0:
            px, py = start.x, start.y
        elif u > 1:
            px, py = end.x, end.y
        else:
            px = start.x + u * x
            py = start.y + u * y

        dx = point.x - px
        dy = point.y - py
        return math.sqrt(dx * dx + dy * dy)

    @staticmethod
    def _create_segment(start: int, end: int, points: List[Point]) -> 'DouglasPeuckerInterpolation.Segment':
        count = end - start
        if count >= DouglasPeuckerInterpolation.MIN_POINTS - 1:
            first = points[start]
            last = points[end]
            max_item = max(
                ((start + 1 + idx, DouglasPeuckerInterpolation._get_distance(first, last, pt)) for idx, pt in enumerate(points[start + 1 : end])),
                key=lambda item: item[1]
            )
            return DouglasPeuckerInterpolation.Segment(start, end, max_item[0], max_item[1])
        return DouglasPeuckerInterpolation.Segment(start, end, -1, 0.0)

    @staticmethod
    def _split_segment(segment: 'DouglasPeuckerInterpolation.Segment', points: List[Point]) -> Iterable['DouglasPeuckerInterpolation.Segment']:
        yield DouglasPeuckerInterpolation._create_segment(segment.start, segment.perpendicular, points)
        yield DouglasPeuckerInterpolation._create_segment(segment.perpendicular, segment.end, points)

    @staticmethod
    def _is_valid(point: Point) -> bool:
        return not (math.isnan(point.x) or math.isnan(point.y))

    @staticmethod
    def _get_points(segment: 'DouglasPeuckerInterpolation.Segment', count: int, index: int, points: List[Point]) -> Iterable[Point]:
        yield points[segment.start]
        next_idx = segment.end + 1
        is_gap = next_idx < len(points) and not DouglasPeuckerInterpolation._is_valid(points[next_idx])
        if index == count - 1 or is_gap:
            yield points[segment.end]
            if is_gap:
                yield points[next_idx]

    @staticmethod
    def _get_segments(points: List[Point]) -> Iterable['DouglasPeuckerInterpolation.Segment']:
        previous = 0
        for idx, p in enumerate(points):
            if not DouglasPeuckerInterpolation._is_valid(p):
                yield DouglasPeuckerInterpolation._create_segment(previous, idx - 1, points)
                previous = idx + 1
        yield DouglasPeuckerInterpolation._create_segment(previous, len(points) - 1, points)

    @staticmethod
    def _reduce(segments: List['DouglasPeuckerInterpolation.Segment'], points: List[Point], max_points: int, tolerance: float):
        gaps = sum(1 for p in points if not DouglasPeuckerInterpolation._is_valid(p))
        while len(segments) + gaps < max_points - 1:
            current = max(segments, key=lambda s: s.distance)
            if current.distance <= tolerance:
                break
            segments.remove(current)
            segments.extend(DouglasPeuckerInterpolation._split_segment(current, points))