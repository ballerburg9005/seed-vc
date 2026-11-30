import time
import unittest
from threading import Event

import numpy as np

from modules.live_audio import (
    AudioPeriods, LiveAudio, block_units_for_realtime, input_peak_label, select_mono_input,
)


class BlockBudgetTest(unittest.TestCase):
    def test_block_size_includes_headroom_and_rounds_up_to_audio_grid(self):
        for measured_ms, expected_ms in ((100, 160), (251, 340), (1070, 1360), (2000, 2520)):
            self.assertEqual(block_units_for_realtime(measured_ms) * 20, expected_ms)


class InputChannelTest(unittest.TestCase):
    def test_individual_channels_remain_audible_when_mix_cancels(self):
        left = np.array([0.5, -0.5], dtype=np.float32)
        stereo = np.column_stack((left, -left))
        mixed = select_mono_input(stereo, "Mix")
        np.testing.assert_array_equal(select_mono_input(stereo, "Left"), left)
        np.testing.assert_array_equal(select_mono_input(stereo, "Right"), -left)
        np.testing.assert_array_equal(mixed, [0, 0])
        self.assertEqual(input_peak_label(stereo, mixed), "-6 / -6 → −∞ dBFS")

    def test_mono_device_uses_its_only_channel_for_each_selection(self):
        mono = np.array([[0.2], [0.4]], dtype=np.float32)
        for choice in ("Mix", "Left", "Right"):
            np.testing.assert_array_equal(select_mono_input(mono, choice), mono[:, 0])


class AudioPeriodsTest(unittest.TestCase):
    def test_device_periods_collect_and_play_complete_inference_blocks(self):
        class FakeLive:
            output_shape = (6, 2)

            def __init__(self):
                self.captures = []

            def exchange(self, audio, out, overflow):
                self.captures.append((audio.copy(), overflow))
                out[:] = audio * 2

        live = FakeLive()
        periods = AudioPeriods(live, period=2, input_channels=1)
        output = np.empty((2, 2), dtype=np.float32)
        mic = np.arange(12, dtype=np.float32)[:, None]
        for offset in range(0, 12, 2):
            periods.exchange(mic[offset:offset + 2], output, input_overflow=offset == 2)
            expected = np.zeros((2, 1)) if offset < 6 else 2 * mic[offset - 6:offset - 4]
            np.testing.assert_array_equal(output, np.repeat(expected, 2, axis=1))

        self.assertEqual(len(live.captures), 2)
        for number, (captured, overflow) in enumerate(live.captures):
            np.testing.assert_array_equal(captured, mic[number * 6:(number + 1) * 6])
            self.assertEqual(overflow, number == 0)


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
