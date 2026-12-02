import unittest

import workshop
from workshop import detection_counts, measure_speed, warning_active


class WorkshopTests(unittest.TestCase):
    def test_bottom_center_uses_box_bottom_and_average_x(self):
        self.assertTrue(hasattr(workshop, "bottom_center"), "Упражнению нужна опорная точка рамки")
        self.assertEqual(workshop.bottom_center((10, 20, 31, 80)), (20.5, 80))

    def test_speed_formula_converts_mps_to_kmh(self):
        self.assertTrue(hasattr(workshop, "speed_kmh"), "Упражнению нужен расчёт в км/ч")
        self.assertAlmostEqual(workshop.speed_kmh(8, 0.6), 48)
        self.assertAlmostEqual(workshop.speed_kmh(10, 2), 18)

    def test_speed_interpolates_crossings_and_uses_seconds(self):
        track = [(0, 3, 10), (1, 3, 8), (2, 3, 6), (3, 3, 4)]
        first, second, speed = measure_speed(track, (9, 5), (0, 5), 8, 10)
        self.assertEqual((first, second, speed), (0.5, 2.5, 144.0))

    def test_speed_ignores_wrong_lane_and_missing_frames(self):
        self.assertIsNone(measure_speed([(0, 7, 10), (1, 7, 4)], (9, 5), (0, 5), 8, 10))
        self.assertIsNone(measure_speed([(0, 3, 10), (4, 3, 4)], (9, 5), (0, 5), 8, 10))

    def test_warning_requires_both_classes_in_their_zones(self):
        crossing = [(0, 0), (10, 0), (10, 10), (0, 10)]
        approach = [(20, 0), (30, 0), (30, 10), (20, 10)]
        person = (0, (1, 1, 3, 5))
        car = (2, (21, 1, 23, 5))
        self.assertTrue(warning_active([person, car], crossing, approach))
        self.assertFalse(warning_active([car], crossing, approach))
        self.assertFalse(warning_active([person, (2, (11, 1, 13, 5))], crossing, approach))

    def test_duplicate_detection_and_wrong_class_do_not_count_as_matches(self):
        car = (2, (0, 0, 10, 10))
        person = (0, (20, 0, 30, 10))
        wrong_class = (2, person[1])
        self.assertEqual(detection_counts([car, car, wrong_class], [car, person]), (1, 2, 1))


if __name__ == "__main__":
    unittest.main()
