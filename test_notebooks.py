"""Проверка ученических копий без внешних файлов, сети и весов модели."""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import matplotlib


matplotlib.use('Agg')
ROOT = Path(__file__).resolve().parent


def run_cells(filename, experiment):
    cells = json.loads((ROOT / filename).read_text(encoding="utf-8"))["cells"]
    env = {}

    def execute(index, **changes):
        code = "".join(cells[index]["source"])
        for old, new in changes.items():
            assert old in code, old
            code = code.replace(old, new, 1)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            exec(compile(code, f"{filename} [{index + 1}]", "exec"), env)
        return output.getvalue()

    with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder):
        shutil.copyfile(ROOT / filename, "Моя копия.ipynb")
        with patch("IPython.display.display"), patch("matplotlib.pyplot.show"), contextlib.redirect_stdout(io.StringIO()):
            for index, cell in enumerate(cells):
                if cell["cell_type"] == "code":
                    execute(index)
            experiment(env, execute)


class NotebookTests(unittest.TestCase):
    def test_visible_cells(self):
        for path in ROOT.glob("lesson_*.ipynb"):
            with self.subTest(path=path.name):
                notebook = json.loads(path.read_text(encoding="utf-8"))
                for cell in notebook["cells"]:
                    source = "".join(cell["source"])
                    self.assertFalse(cell.get("outputs"))
                    self.assertLess(len(source), 20_000)
                    self.assertNotRegex(source, r"\S{256,}|workshop_data\.zip|files\.upload|drive\.mount")

    def test_colab_without_files(self):
        """Colab передаёт открытый документ. В файловой системе нет даже ipynb."""
        if "google.colab" in sys.modules:
            self.addCleanup(sys.modules.__setitem__, "google.colab", sys.modules["google.colab"])
        else:
            self.addCleanup(sys.modules.pop, "google.colab", None)

        def get_notebook(request, timeout_sec):
            self.assertEqual(request, "get_ipynb")
            self.assertGreater(timeout_sec, 0)
            return {"ipynb": notebook}

        message = SimpleNamespace(blocking_request=get_notebook)
        sys.modules["google.colab"] = SimpleNamespace(_message=message)
        for path in ROOT.glob("lesson_*.ipynb"):
            notebook = json.loads(path.read_text(encoding="utf-8"))
            with self.subTest(path=path.name), tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder):
                self.assertEqual(list(Path.cwd().iterdir()), [])
                env = {}
                with patch("IPython.display.display"), patch("matplotlib.pyplot.show"), contextlib.redirect_stdout(io.StringIO()):
                    for cell in notebook["cells"]:
                        if cell["cell_type"] == "code":
                            exec("".join(cell["source"]), env)
                    env["plt"].close("all")
                self.assertTrue(any(env["DATA"].iterdir()))

    def test_speed(self):
        def check(ns, run):
            self.assertAlmostEqual(ns["results"][7][0], 0.491515, places=5)
            self.assertAlmostEqual(ns["results"][40][1], 50.06519, places=4)
            cells = json.loads((ROOT / "lesson_01_speed.ipynb").read_text(encoding="utf-8"))["cells"]
            answer = "".join(cells[36]["source"])
            self.assertNotIn("<details>", answer)
            self.assertNotIn("34 и 40", answer)
            self.assertIn("Проверь формулу", run(26, **{"return None": "return 48"}))
            formula = {"return None": "return distance_m / time_s * 3.6"}
            self.assertIn("трёх поездок", run(26, **formula))
            self.assertAlmostEqual(ns["my_speed"], 48)
            run(26, **formula, **{"time_s = 0.6": "time_s = 0.8"})
            self.assertAlmostEqual(ns["my_speed"], 36)
            self.assertAlmostEqual(ns["my_speed_kmh"](10, 0.8), 45)
            for track in (7, 15, 34, 40):
                run(22, **{"track_id = 7": f"track_id = {track}"})
                self.assertEqual(ns["sample_numbers"], sorted(ns["sample_numbers"]))
            run(19, **{'scene = "crosswalk"': 'scene = "road"'})
            run(24, **{"return None": "return (x1 + x2) / 2"})
            self.assertEqual(ns["answers"], (20, 5.5))
            run(33, **{"return None": "return speed > limit"})
            self.assertEqual(ns["answers"], [False, False, True, False, True])
            for limit, camera, sensor in [(50, [7, 15, 34, 40], [7, 15]), (55, [7], [7])]:
                run(31, **{"limit_kmh = 50": f"limit_kmh = {limit}"})
                self.assertEqual([k for k, (_, v, _) in ns["results"].items() if v > limit], camera)
                self.assertEqual([k for k, (_, _, v) in ns["results"].items() if v > limit], sensor)

        run_cells("lesson_01_speed.ipynb", check)

    def test_events(self):
        def check(ns, run):
            self.assertEqual(sum(ns["original"]), 90)
            self.assertEqual(ns["starts"](ns["original"]), 4)
            self.assertNotIn("Сигнал?", run(17))
            self.assertEqual(run(19, **{"return None": "return person and car"}).count("✓"), 4)
            run(21, **{"shift_px = 0": "shift_px = 55"})
            self.assertEqual((sum(ns["changed"]), ns["starts"](ns["changed"])), (40, 7))
            for i, original, changed in [(20, False, False), (50, True, True),
                                         (80, True, False), (110, True, False)]:
                self.assertEqual((ns["original"][i], ns["changed"][i]), (original, changed))
            with self.assertRaises(ValueError):
                ns["get_frame"](-1)
            run(25, **{"required_frames = 1": "required_frames = 3"})
            self.assertEqual(sum(ns["confirmed"]), 30)
            video = ns["DATA"] / "my-warning.mp4"
            if video.exists():
                cap = cv2.VideoCapture(str(video))
                try:
                    self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), 150)
                finally:
                    cap.release()
            with patch.dict(ns, which=lambda name: None), patch.dict(ns, display=lambda obj: self.assertEqual(obj.format, "gif")):
                ns["movie"](ns["new_road"], ns["changed"])
            run(19, **{"return None": "return person or car"})
            self.assertTrue(ns["signals"](ns["road_zone"])[20])

        run_cells("lesson_02_events.ipynb", check)

    def test_robustness(self):
        def check(ns, run):
            count = ns["count"]
            self.assertIsNone(ns["check_threshold"])
            self.assertNotIn("tp", ns)
            self.assertIn("через точку", run(4, **{"threshold = 0.50": "threshold = 0,40"}))
            self.assertIn("True", run(4, **{"threshold = 0.50": "threshold = 0.42"}))
            self.assertIn("0.737406", run(16, **{"chosen_threshold = 0.80": "chosen_threshold = 0.74"}))
            self.assertFalse(ns["selected"](79, "Темнее", 0.74))
            self.assertTrue(ns["selected"](79, "Темнее", 0.737))
            confirm = {"ready_to_check = False": "ready_to_check = True"}
            self.assertIn("через точку", run(16, **{"chosen_threshold = 0.80": "chosen_threshold = 0,25"}))
            self.assertIn("через точку", run(18, **confirm))
            self.assertIsNone(ns["check_threshold"])
            run(16)
            run(18, **confirm)
            self.assertIn("36 %", run(20))
            run(16, **{"chosen_threshold = 0.80": "chosen_threshold = 0.25"})
            message = run(20)
            self.assertIn("шаг 6", message)
            self.assertNotIn("36 %", message)
            run(18, **confirm)
            self.assertIn("19 из 22 машин (86 %)", run(20))
            self.assertEqual([count("practice", m, 0.5)[2] for m in ns["modes"]], [0, 1, 6])
            self.assertEqual(count("practice", "Темнее", 0.80), (2, 0, 4))
            self.assertEqual(count("check", "Темнее", 0.80), (8, 0, 14))
            self.assertTrue(ns["labels"]["check"].keys().isdisjoint(ns["labels"]["practice"]))
            for t, expected in [(0.50, (17, 0, 5)), (0.35, (18, 0, 4)),
                                (0.25, (19, 0, 3)), (0.10, (19, 1, 3))]:
                run(16, **{"chosen_threshold = 0.80": f"chosen_threshold = {t}"})
                run(18, **confirm)
                run(20)
                self.assertEqual((ns["tp"], ns["fp"], ns["fn"]), expected)

        run_cells("lesson_03_robustness.ipynb", check)


if __name__ == "__main__":
    unittest.main()
