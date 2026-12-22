import unittest
from types import SimpleNamespace
from unittest.mock import patch

from setup import main
from tracker import PinTracker


class PinEvents(unittest.TestCase):
    def test_requires_eight_missing_frames(self):
        tracker = PinTracker()
        detection = SimpleNamespace(box=[20, 20, 40, 80])
        for frame in range(10):
            tracker.update([detection], False, frame / 30)
        for frame in range(10, 17):
            tracker.update([], False, frame / 30)
        self.assertEqual(tracker.total_fallen, 0)
        tracker.update([], False, 17 / 30)
        self.assertEqual(tracker.total_fallen, 1)
        tracker.update([], False, 18 / 30)
        self.assertEqual(tracker.total_fallen, 1)

    def test_short_tracks_do_not_count(self):
        tracker = PinTracker()
        tracker.update([SimpleNamespace(box=[10, 10, 20, 20])], False, 0)
        for frame in range(1, 15):
            tracker.update([], False, frame / 30)
        self.assertEqual(tracker.total_fallen, 0)

    @patch.dict("os.environ", {}, clear=True)
    def test_download_requires_explicit_configuration(self):
        with self.assertRaisesRegex(SystemExit, "ROBOFLOW_API_KEY"):
            main()
