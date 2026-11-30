"""Hand captured blocks to inference and play each result in its original slot."""

from collections import deque
from math import ceil
from threading import Event, Thread

import numpy as np


INPUT_CHANNELS = ("Mix", "Left", "Right")


def select_mono_input(audio, channel):
    """Select the mono waveform shared by input monitoring and conversion."""
    if audio.shape[1] == 1 or channel == "Left":
        return audio[:, 0]
    if channel == "Right":
        return audio[:, 1]
    return audio.mean(axis=1)


def input_peak_label(audio, mono):
    def format_peak(peak):
        return f"{20 * np.log10(peak):.0f}" if peak > 1e-5 else "−∞"

    channels = " / ".join(format_peak(peak) for peak in np.max(np.abs(audio), axis=0))
    return f"{channels} → {format_peak(np.max(np.abs(mono)))} dBFS"


def block_units_for_realtime(duration_ms):
    """Return 20 ms block units with headroom for inference and scheduling."""
    return ceil((duration_ms * 1.25 + 20) / 20)


class LiveAudio:
    delay_blocks = 1

    def __init__(self, render, frames, channels, samplerate):
        self.render = render
        self.output_shape = (frames, channels)
        self.sequence = 0
        self.missed_blocks = 0
        self.error = None
        self.capture = deque(maxlen=1)
        self.playback = deque()
        self.ready = Event()
        self.stopped = Event()
        self.thread = Thread(target=self.run, name="seed-vc-inference", daemon=True)
        self.future = None
        self.played_audio = False
        fade_frames = min(frames, max(1, samplerate // 200))
        self.recovery_fade = np.linspace(0, 1, fade_frames, dtype=np.float32)[:, None]

    def start(self):
        self.thread.start()

    def close(self):
        self.stopped.set()
        self.ready.set()
        self.thread.join()

    def exchange(self, indata, outdata, input_overflow=False):
        number = self.sequence
        target = number - self.delay_blocks
        result = self.future
        while result is None or result[0] < target:
            try:
                result = self.playback.popleft()
            except IndexError:
                result = None
                break

        if result is not None and result[0] == target:
            outdata[:] = result[1]
            if not self.played_audio:
                outdata[:len(self.recovery_fade)] *= self.recovery_fade
            self.played_audio = True
            self.future = None
        else:
            self.future = result
            self.played_audio = False
            outdata.fill(0)
            if target >= 0:
                self.missed_blocks += 1

        self.sequence += 1
        self.capture.append((number, indata.copy(), input_overflow))
        self.ready.set()

    def run(self):
        previous = -1
        while not self.stopped.is_set():
            self.ready.wait()
            self.ready.clear()
            if self.stopped.is_set():
                return
            try:
                number, audio, input_overflow = self.capture.popleft()
            except IndexError:
                continue

            try:
                out = np.empty(self.output_shape, dtype=np.float32)
                self.render(audio, out, input_overflow or number != previous + 1)
            except Exception as exc:
                self.error = exc
                return
            previous = number
            # Late results can no longer play. The callback also checks the
            # sequence, covering results that arrive while it is filling a slot.
            if number + self.delay_blocks >= self.sequence:
                self.playback.append((number, out))


class AudioPeriods:
    """Bridge short device callbacks to the model's larger inference blocks."""

    def __init__(self, live, period, input_channels):
        frames, output_channels = live.output_shape
        if frames % period:
            raise ValueError("The inference block must contain a whole number of device periods.")
        self.live = live
        self.input = np.empty((frames, input_channels), dtype=np.float32)
        self.output = np.zeros((frames, output_channels), dtype=np.float32)
        self.offset = 0
        self.input_overflow = False

    def exchange(self, indata, outdata, input_overflow=False):
        end = self.offset + len(indata)
        self.input[self.offset:end] = indata
        outdata[:] = self.output[self.offset:end]
        self.input_overflow |= input_overflow
        if end == len(self.input):
            self.live.exchange(self.input, self.output, self.input_overflow)
            self.offset = 0
            self.input_overflow = False
        else:
            self.offset = end
