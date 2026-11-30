import time
import unittest
from threading import Event

import numpy as np

from modules.live_audio import LiveAudio


class LiveAudioTest(unittest.TestCase):
    def wait_for(self, condition):
        deadline = time.monotonic() + 2
        while not condition() and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertTrue(condition())

    def test_playback_is_in_order_with_one_block_of_buffering(self):
        discontinuities = []

        def render(audio, out, discontinuity):
            discontinuities.append(discontinuity)
            out[:] = audio

        live = LiveAudio(render, 16, 1, 8000)
        live.start()
        self.addCleanup(live.close)
        out = np.empty((16, 1), dtype=np.float32)
        for number in range(4):
            live.exchange(np.full_like(out, number + 1), out, input_overflow=number == 2)
            self.assertEqual(out[-1, 0], number)
            self.wait_for(lambda: bool(live.playback))
        self.assertEqual(discontinuities, [False, False, True, False])
        self.assertEqual(live.missed_blocks, 0)

    def test_late_block_is_discarded_and_capture_recovers_at_newest_block(self):
        started, release = Event(), Event()
        rendered = []

        def render(audio, out, discontinuity):
            value = audio[0, 0]
            rendered.append((value, discontinuity))
            if value == 1:
                started.set()
                release.wait(2)
            out[:] = audio

        live = LiveAudio(render, 16, 1, 8000)
        live.start()
        self.addCleanup(live.close)
        self.addCleanup(release.set)
        out = np.empty((16, 1), dtype=np.float32)
        live.exchange(np.full_like(out, 1), out)
        self.assertTrue(started.wait(2))
        for value in (2, 3):
            live.exchange(np.full_like(out, value), out)
            self.assertFalse(out.any())
        release.set()
        self.wait_for(lambda: bool(live.playback))
        live.exchange(np.full_like(out, 4), out)
        self.assertEqual(out[-1, 0], 3)
        self.assertEqual(out[0, 0], 0)
        self.assertEqual(rendered[:2], [(1, False), (3, True)])
        self.assertEqual(live.missed_blocks, 2)


if __name__ == "__main__":
    unittest.main()
