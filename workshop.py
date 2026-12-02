"""Вычисления, которые используются в учебных ноутбуках."""

import cv2
import numpy as np

VEHICLES = {2, 3, 5, 7}


def bottom_center(box):
    """Вернуть нижнюю центральную точку рамки (x1, y1, x2, y2)."""
    x1, _, x2, y2 = box
    return (x1 + x2) / 2, y2


def speed_kmh(distance_m, seconds):
    """Перевести среднюю скорость из метров в секунду в километры в час."""
    return distance_m / seconds * 3.6


def measure_speed(track, lines, lane_x, distance_m, fps):
    """Измерить проезд через A, затем B в координатах плоскости дороги."""
    first_crossing = None
    for (frame_a, x_a, y_a), (frame_b, x_b, y_b) in zip(track, track[1:]):
        if frame_b != frame_a + 1:
            first_crossing = None
            continue
        for index, line in enumerate(lines):
            if not y_a > line >= y_b:
                continue
            fraction = (y_a - line) / (y_a - y_b)
            x = x_a + fraction * (x_b - x_a)
            if not lane_x[0] <= x <= lane_x[1]:
                continue
            crossing = frame_a + fraction
            if index == 0:
                first_crossing = crossing
            elif first_crossing is not None:
                seconds = (crossing - first_crossing) / fps
                return first_crossing, crossing, speed_kmh(distance_m, seconds)
    return None


def warning_active(detections, crosswalk, approach):
    """Проверить присутствие пешехода и машины внутри заданных зон."""
    crossing = np.asarray(crosswalk, dtype="int32")
    car_zone = np.asarray(approach, dtype="int32")
    person_inside = car_inside = False
    for class_id, (x1, _, x2, y2) in detections:
        point = (float((x1 + x2) / 2), float(y2))
        if class_id == 0:
            person_inside |= cv2.pointPolygonTest(crossing, point, False) >= 0
        elif class_id in VEHICLES:
            car_inside |= cv2.pointPolygonTest(car_zone, point, False) >= 0
    return person_inside and car_inside


def detection_counts(predictions, labels, iou_threshold=0.5):
    """Сопоставить рамки одного класса. Передайте прогнозы по убыванию confidence."""
    unmatched = set(range(len(labels)))
    for category, box in predictions:
        candidates = [
            (_box_iou(box, labels[index][1]), index)
            for index in unmatched
            if category == labels[index][0]
        ]
        if candidates:
            overlap, index = max(candidates)
            if overlap >= iou_threshold:
                unmatched.remove(index)
    true_positives = len(labels) - len(unmatched)
    return true_positives, len(predictions) - true_positives, len(unmatched)


def _box_iou(first, second):
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    width = max(0, min(ax2, bx2) - max(ax1, bx1))
    height = max(0, min(ay2, by2) - max(ay1, by1))
    intersection = width * height
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union if union > 0 else 0.0
