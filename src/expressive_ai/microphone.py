"""Optional host input using the same GStreamer installation as Reachy."""

import sys
import time

import numpy as np


class LocalMicrophone:
    def __init__(self):
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        self.gst = Gst
        source = "osxaudiosrc" if sys.platform == "darwin" else "autoaudiosrc"
        self.pipeline = Gst.parse_launch(
            f"{source} ! audioconvert ! audioresample ! "
            "audio/x-raw,format=F32LE,rate=16000,channels=1,layout=interleaved ! "
            "appsink name=mic sync=false max-buffers=50 drop=true"
        )
        self.sink = self.pipeline.get_by_name("mic")
        self.bus = self.pipeline.get_bus()
        self._last_sample = None

    def __enter__(self):
        gst = self.gst
        try:
            result = self.pipeline.set_state(gst.State.PLAYING)
            if (
                result == gst.StateChangeReturn.FAILURE
                or self._read(5 * gst.SECOND) is None
            ):
                raise RuntimeError(
                    "No local audio. Check the default input and microphone permission."
                )
        except BaseException:
            self.pipeline.set_state(gst.State.NULL)
            raise
        return self

    def __exit__(self, *args):
        self.pipeline.set_state(self.gst.State.NULL)

    def restart(self):
        """Reopen a failed source after its reader has exited."""
        self.pipeline.set_state(self.gst.State.NULL)
        self._last_sample = time.monotonic()
        if (
            self.pipeline.set_state(self.gst.State.PLAYING)
            == self.gst.StateChangeReturn.FAILURE
        ):
            raise RuntimeError("Could not restart the local microphone")

    def _read(self, timeout):
        sample = self.sink.emit("try-pull-sample", timeout)
        if sample is None:
            event = self.bus.pop_filtered(
                self.gst.MessageType.ERROR | self.gst.MessageType.EOS
            )
            if event:
                if event.type == self.gst.MessageType.EOS:
                    raise RuntimeError("Local microphone stream ended")
                raise RuntimeError(f"Local microphone failed: {event.parse_error()[0]}")
            return None
        buffer = sample.get_buffer()
        return np.frombuffer(buffer.extract_dup(0, buffer.get_size()), dtype="<f4")

    def get_audio_sample(self):
        data = self._read(100 * self.gst.MSECOND)
        now = time.monotonic()
        # An unplugged local source may produce neither PCM nor a bus error.
        # Digital silence still supplies buffers and must never trigger a restart.
        if self._last_sample is None or (data is not None and len(data)):
            self._last_sample = now
        elif now - self._last_sample >= 5:
            raise TimeoutError("Local microphone stopped delivering audio")
        return data

    def get_input_audio_samplerate(self):
        return 16000

    def get_input_channels(self):
        return 1
