"""Headless dashboard checks with synthetic images and injected model doubles."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from src.application.display import ApplicationDisplay
from src.application.main import analyze


def sample(i):
    return SimpleNamespace(track_id=i, box=(50*i,40,85,110),
                           is_confident=True, class_index=3,
                           display_label="Happy", confidence_percentage=85,
                           probability_map={"happy": .85, "neutral": .15})


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.ui = ApplicationDisplay()
        self.frame = np.zeros((480, 640, 3), np.uint8)

    def test_empty(self):
        result = self.ui.render(self.frame, [])
        self.assertEqual(result.shape, (720,1280,3))
        self.assertEqual(result.dtype, np.uint8)

    def test_no_stale_output(self):
        self.ui.render(self.frame, [sample(1)])
        self.assertTrue(np.array_equal(self.ui.render(self.frame, []),
                                       ApplicationDisplay().render(self.frame, [])))

    def test_camera_off(self):
        self.ui.render(None, [sample(1)])
        self.assertIsNone(self.ui.selected)

    def test_cycle_and_reorder(self):
        a, b = sample(1), sample(2)
        self.ui.render(self.frame, [a,b], cycle=True)
        self.ui.render(self.frame, [b,a])
        self.assertEqual(self.ui.selected, 2)
        self.ui.render(self.frame, [a])
        self.assertEqual(self.ui.selected, 1)

    def test_uncertain(self):
        face = sample(1)
        face.display_label = "Uncertain"
        face.is_confident = False
        self.ui.render(self.frame, [face])
        self.assertFalse(self.frame.any())

    def test_clicks(self):
        self.assertEqual(self.ui.action(1020, 40), "camera")
        self.assertEqual(self.ui.action(1210, 40), "exit")
        self.assertEqual(self.ui.action(920, 130), "next")
        self.assertIsNone(self.ui.action(360, 200))

    def test_skip_cnn(self):
        d, p, t = Mock(), Mock(), Mock()
        d.detect.return_value = []
        self.assertEqual(analyze(self.frame, d, p, t)[0], [])
        p.predict_batch.assert_not_called()
        t.update.assert_called_once_with([], [])

    def test_batch(self):
        d, p, t = Mock(), Mock(), Mock()
        d.detect.return_value = [1,2]
        d.crop_face.side_effect = ["a","b"]
        analyze(self.frame, d, p, t)
        p.predict_batch.assert_called_once_with(["a","b"])
        t.update.assert_called_once_with([1,2], p.predict_batch.return_value)
