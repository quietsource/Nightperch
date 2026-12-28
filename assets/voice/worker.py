"""Nightperch live voice: microphone, echo cancelling, speech detection, turn taking,
speech-to-text and text-to-speech, all on this PC.

Speaks JSON lines: commands arrive on stdin, events leave on stdout. Nothing listens on the network.
"""
import collections
import ctypes
import json
import msvcrt
import os
import queue
import re
import sys
import threading
import time

ROOT = sys.argv[1]
sys.path.insert(0, os.path.join(ROOT, "site"))
MODELS = os.path.join(ROOT, "models")

_out_lock = threading.Lock()


def emit(ev, **kw):
    kw["ev"] = ev
    with _out_lock:
        sys.stdout.write(json.dumps(kw) + "\n")
        sys.stdout.flush()


try:
    # every native library loads before stdin is touched
    import numpy as np
    import onnxruntime as ort
    import sherpa_onnx
    import sounddevice as sd
    from livekit import rtc
except Exception as e:  # noqa: BLE001
    emit("fatal", message=f"a voice component could not be loaded: {e}")
    sys.exit(1)

RATE = 48000          # sound card and echo canceller
FRAME = RATE // 100   # 10 ms
ASR_RATE = 16000
WINDOW = 512          # speech detector step (32 ms)
THREADS = max(2, min(8, (os.cpu_count() or 8) // 2))


def path(*p):
    return os.path.join(MODELS, *p)


# ------------------------------------------------------------ is the sentence finished?
def mel_filters():
    def to_mel(f):
        return np.where(f < 1000.0, f * 3.0 / 200.0, 15.0 + np.log(np.maximum(f, 1.0) / 1000.0) * 27.0 / np.log(6.4))

    def to_hz(m):
        return np.where(m < 15.0, m * 200.0 / 3.0, 1000.0 * np.exp((m - 15.0) * np.log(6.4) / 27.0))

    freqs = np.linspace(0, ASR_RATE / 2, 201)
    edges = to_hz(np.linspace(0.0, float(to_mel(np.float64(ASR_RATE / 2))), 82))
    out = np.zeros((80, 201), dtype=np.float32)
    for i in range(80):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        up = (freqs - lo) / (mid - lo)
        down = (hi - freqs) / (hi - mid)
        out[i] = np.maximum(0.0, np.minimum(up, down)) * (2.0 / (hi - lo))
    return out


class Turn:
    def __init__(self):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.net = ort.InferenceSession(path("smart-turn.onnx"), so, providers=["CPUExecutionProvider"])
        self.name = self.net.get_inputs()[0].name
        self.filters = mel_filters()
        self.window = np.hanning(401)[:-1].astype(np.float32)

    def finished(self, audio):
        n = 8 * ASR_RATE
        a = audio[-n:]
        if len(a) < n:
            a = np.concatenate([np.zeros(n - len(a), np.float32), a])
        a = (a - a.mean()) / np.sqrt(a.var() + 1e-7)
        a = np.pad(a, 200, mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(a, 400)[::160][:800]
        power = np.abs(np.fft.rfft(frames * self.window, axis=1)) ** 2
        mel = np.log10(np.maximum(self.filters @ power.T, 1e-10))
        mel = (np.maximum(mel, mel.max() - 8.0) + 4.0) / 4.0
        out = self.net.run(None, {self.name: mel[None].astype(np.float32)})[0]
        return float(np.ravel(out)[0])


# ------------------------------------------------------------ speaking
class Speaker:
    def __init__(self):
        self.tts = None
        self.stream = None
        self.lock = threading.Lock()
        self.pending = collections.deque()   # (samples, text)
        self.played = queue.Queue()          # what went to the speakers, for the echo canceller
        self.text = queue.Queue()
        self.epoch = 0
        self.busy = 0
        self.spoken = []
        self.voice, self.speed = 3, 1.0
        self.was_speaking = False
        self.quiet_since = 0.0
        self.level = 0.0      # loudness of what is playing, for the bird on screen
        self.device = ""      # the speakers asked for; empty picks for itself
        threading.Thread(target=self._synth, daemon=True).start()

    def load(self):
        if self.tts is None:
            k = "kokoro-multi-lang-v1_0"
            cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                        model=path(k, "model.onnx"), voices=path(k, "voices.bin"), tokens=path(k, "tokens.txt"),
                        data_dir=path(k, "espeak-ng-data"), lexicon=path(k, "lexicon-us-en.txt"),
                        lang="en-us"),
                    num_threads=THREADS, provider="cpu"),
                max_num_sentences=1)
            self.tts = sherpa_onnx.OfflineTts(cfg)

    def open(self):
        if self.stream is None:
            self.stream = open_stream(sd.OutputStream, self._callback, self.device)

    def use(self, name):
        if name != self.device:
            self.device = name
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()
                self.stream = None
                self.open()

    def _callback(self, out, frames, _time, _status):
        out.fill(0)
        with self.lock:
            done = 0
            while done < frames and self.pending:
                samples, text = self.pending[0]
                n = min(frames - done, len(samples))
                out[done:done + n, 0] = samples[:n]
                done += n
                if n == len(samples):
                    self.pending.popleft()
                    if text:
                        self.spoken.append(text)
                else:
                    self.pending[0] = (samples[n:], text)
        self.level = float(np.sqrt(np.mean(out[:, 0] ** 2)))
        self.played.put(out[:, 0].copy())
        while self.played.qsize() > 200:
            self.played.get_nowait()

    def speaking(self):
        with self.lock:
            return bool(self.pending) or self.busy > 0 or not self.text.empty()

    def say(self, text):
        self.text.put((self.epoch, text))

    def stop(self):
        with self.lock:
            self.epoch += 1
            self.pending.clear()
            heard, self.spoken = " ".join(self.spoken), []
        while not self.text.empty():
            self.text.get_nowait()
        return heard

    def _synth(self):
        while True:
            epoch, text = self.text.get()
            if epoch != self.epoch:
                continue
            with self.lock:
                self.busy += 1
            try:
                self.load()
                self.open()
                audio = self.tts.generate(text, sid=self.voice, speed=self.speed)
                s = np.asarray(audio.samples, dtype=np.float32)
                if len(s):
                    n = int(len(s) * RATE / audio.sample_rate)
                    s = np.interp(np.linspace(0, len(s) - 1, n), np.arange(len(s)), s).astype(np.float32)
                    with self.lock:
                        if epoch == self.epoch:
                            self.pending.append((s, text))
            except Exception as e:  # noqa: BLE001
                emit("error", message=f"could not speak: {e}")
            finally:
                with self.lock:
                    self.busy -= 1


# virtual headsets and streaming cables: Windows often makes one the default, and nothing is on it
VIRTUAL = re.compile(r"oculus|virtual desktop|steam streaming|virtual audio|vad wave|vdvad|mrvad", re.I)


def devices(want):
    """(names, automatic choice, {name: index}) for "input" or "output" devices."""
    for api in sd.query_hostapis():
        if "WASAPI" not in api["name"]:
            continue
        found = {}
        for i in api["devices"]:
            d = sd.query_devices(i)
            if d[f"max_{want}_channels"] > 0:
                found.setdefault(d["name"], i)
        if not found:
            break
        default = api.get(f"default_{want}_device", -1)
        default = next((n for n, i in found.items() if i == default), next(iter(found)))
        if VIRTUAL.search(default):
            default = next((n for n in found if not VIRTUAL.search(n)), default)
        return list(found), default, found
    return [], "", {}


def open_stream(kind, callback, name):
    """The named device, else the automatic one, else whatever Windows offers."""
    want = "input" if kind is sd.InputStream else "output"
    _, auto, found = devices(want)
    tries = [(n, {"device": found[n], "extra_settings": sd.WasapiSettings(auto_convert=True)}) for n in (name, auto) if n in found]
    tries.append(("the default device", {}))
    err = None
    for label, extra in tries:
        try:
            s = kind(samplerate=RATE, blocksize=FRAME, channels=1, dtype="float32", callback=callback, **extra)
            s.start()
            emit("using", kind=want, name=label)
            return s
        except Exception as e:  # noqa: BLE001
            err = e
    raise RuntimeError(f"no {want} audio device could be opened: {err}")


# ------------------------------------------------------------ listening
def words(s):
    return re.findall(r"[a-z0-9']+", s.lower())


def is_echo(heard, said):
    """True when what the microphone picked up is just our own words coming back."""
    h, s = words(heard), " ".join(words(said))
    return len(h) >= 2 and " ".join(h) in s


class Listener:
    def __init__(self, speaker):
        self.speaker = speaker
        self.frames = queue.Queue()
        self.stream = None
        self.device = ""
        self.peak, self.since, self.warned = 0.0, 0.0, False
        self.asr = None
        self.muted = False
        self.on = False
        self.recent_speech = ""
        self.engaged = False  # the assistant is answering, so talking over it interrupts
        self.asr_lock = threading.Lock()
        self.turn_no = 0      # which sentence is being heard, so a late guess is not shown for the next
        self.guessing = False

    def load(self):
        if self.asr is not None:
            return
        p = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
        self.asr = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=path(p, "encoder.int8.onnx"), decoder=path(p, "decoder.int8.onnx"),
            joiner=path(p, "joiner.int8.onnx"), tokens=path(p, "tokens.txt"),
            num_threads=THREADS, model_type="nemo_transducer")
        v = sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=path("silero_vad.onnx"), threshold=0.5, min_silence_duration=0.15, min_speech_duration=0.1),
            sample_rate=ASR_RATE)
        self.vad = sherpa_onnx.VoiceActivityDetector(v, buffer_size_in_seconds=30)
        self.turn = Turn()
        self.apm = rtc.AudioProcessingModule(echo_cancellation=True, noise_suppression=True,
                                             high_pass_filter=True, auto_gain_control=True)

    def start(self, device):
        self.load()
        if device != self.device:
            self.close()
            self.device = device
        if self.stream is None:
            self.speaker.open()
            self.stream = open_stream(sd.InputStream, lambda i, *_: self.frames.put(i[:, 0].copy()), device)
            self.peak, self.since, self.warned = 0.0, time.time(), False
            try:
                delay = int((self.stream.latency + self.speaker.stream.latency) * 1000)
                self.apm.set_stream_delay_ms(max(0, min(500, delay)))
            except Exception:  # noqa: BLE001
                pass
        if not self.on:
            self.on = True
            threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self.on = False
        self.close()

    def close(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def _frame(self, f):
        pcm = (np.clip(f, -1, 1) * 32767).astype(np.int16)
        return rtc.AudioFrame(bytearray(pcm.tobytes()), RATE, 1, FRAME)

    def transcribe(self, audio):
        with self.asr_lock:
            s = self.asr.create_stream()
            s.accept_waveform(ASR_RATE, audio)
            self.asr.decode_stream(s)
            return s.result.text.strip()

    def guess(self, turn_no, audio):
        """The words so far, worked out beside the audio loop so listening never waits for it."""
        try:
            text = self.transcribe(audio)
            if text and turn_no == self.turn_no and not (self.speaker.speaking() and is_echo(text, self.recent_speech)):
                emit("partial", text=text)
        except Exception as e:  # noqa: BLE001
            emit("error", message=f"could not transcribe: {e}")
        finally:
            self.guessing = False

    def _run(self):
        pre = collections.deque(maxlen=14)    # 450 ms from before the detector noticed
        buf, rest = [], np.zeros(0, np.float32)
        talking = checked = barged = False
        speech = silence = 0
        guessed = 0.0
        level_at = 0.0
        while self.on:
            try:
                f = self.frames.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                while not self.speaker.played.empty():
                    self.apm.process_reverse_stream(self._frame(self.speaker.played.get_nowait()))
                frame = self._frame(f)
                self.apm.process_stream(frame)
                clean = np.frombuffer(bytes(frame.data), dtype=np.int16).astype(np.float32) / 32768.0
            except Exception as e:  # noqa: BLE001
                emit("error", message=f"audio processing failed: {e}")
                clean = f
            # a microphone that delivers pure silence is the wrong one, or switched off
            self.peak = max(self.peak, float(np.abs(f).max()))
            if not self.warned and self.since and time.time() - self.since > 4.0:
                self.warned = True
                emit("silent", on=self.peak < 1e-4)
            elif self.warned and self.peak >= 1e-4 and self.since:
                self.since = 0.0
                emit("silent", on=False)
            if self.muted:
                clean = np.zeros_like(clean)
            now = time.time()
            if now - level_at > 0.08:
                level_at = now
                emit("level", v=round(float(np.sqrt(np.mean(clean ** 2))), 4))
            rest = np.concatenate([rest, clean.reshape(-1, 3).mean(axis=1)])
            while len(rest) >= WINDOW:
                w, rest = rest[:WINDOW], rest[WINDOW:]
                self.vad.accept_waveform(w)
                voiced = self.vad.is_speech_detected()
                while not self.vad.empty():
                    self.vad.pop()
                if not talking:
                    pre.append(w)
                    if voiced:
                        talking, checked, barged, speech, silence = True, False, False, 0, 0
                        buf = list(pre)
                        guessed = 0.0
                        self.turn_no += 1
                    continue
                buf.append(w)
                if voiced:
                    speech, silence, checked = speech + 32, 0, False
                    # show the words as they are said
                    if speech >= 300 and not self.guessing and time.time() - guessed > 0.45:
                        guessed, self.guessing = time.time(), True
                        threading.Thread(target=self.guess, args=(self.turn_no, np.concatenate(buf)), daemon=True).start()
                else:
                    silence += 32
                speaking = self.speaker.speaking()
                # talking over the assistant: longer than a cough, and not our own voice
                if not barged and speech >= (380 if speaking else 250) and (speaking or self.engaged):
                    early = self.transcribe(np.concatenate(buf))
                    if early and not is_echo(early, self.recent_speech):
                        barged = True
                        emit("barge_in", heard=self.speaker.stop())
                    elif speaking:
                        speech = 0
                done = False
                if silence >= 256 and not checked:
                    checked = True
                    done = self.turn.finished(np.concatenate(buf)) > 0.5
                if silence >= 1500 or len(buf) * WINDOW > 30 * ASR_RATE:
                    done = True
                if done:
                    self.turn_no += 1
                    if speech >= 150:
                        t0 = time.time()
                        text = self.transcribe(np.concatenate(buf))
                        if text and not (self.speaker.speaking() and is_echo(text, self.recent_speech)):
                            emit("utterance", text=text, ms=int((time.time() - t0) * 1000))
                    talking, buf = False, []
                    pre.clear()
                    emit("idle")
                elif voiced and speech == 160:
                    emit("hearing")


# ------------------------------------------------------------ dictation
class Dictation:
    """Records one piece of speech for typing into another app. Borrows the recogniser and the
    speech detector; the wake word is paused while it records."""

    def __init__(self, ears, wake):
        self.ears, self.wake = ears, wake
        self.on = False
        self.thread = None
        self.stop_now = threading.Event()
        self.cancelled = False
        self.hold = False

    def start(self, device, pause):
        if self.on:
            return
        self.ears.load()
        again = (self.wake.name, self.wake.device) if self.wake.on else None
        self.wake.stop()
        self.stop_now.clear()
        self.cancelled, self.hold, self.on = False, False, True
        self.thread = threading.Thread(target=self._run, args=(device, pause, again), daemon=True)
        self.thread.start()

    def finish(self, cancel=False):
        self.cancelled = cancel
        self.stop_now.set()

    def _run(self, device, pause, again):
        frames = queue.Queue()
        stream = None
        parts, chunk = [], []
        try:
            stream = open_stream(sd.InputStream, lambda i, *_: frames.put(i[:, 0].copy()), device)
            vad = self.ears.vad
            vad.reset()
            rest = np.zeros(0, np.float32)
            heard, silence, level_at, guessed = 0, 0.0, 0.0, time.time()
            started = time.time()
            while not self.stop_now.is_set():
                try:
                    f = frames.get(timeout=0.1)
                except queue.Empty:
                    continue
                now = time.time()
                if now - level_at > 0.08:
                    level_at = now
                    emit("level", v=round(float(np.sqrt(np.mean(f ** 2))), 4))
                rest = np.concatenate([rest, f[:len(f) // 3 * 3].reshape(-1, 3).mean(axis=1)])
                while len(rest) >= WINDOW:
                    w, rest = rest[:WINDOW], rest[WINDOW:]
                    chunk.append(w)
                    vad.accept_waveform(w)
                    voiced = vad.is_speech_detected()
                    while not vad.empty():
                        vad.pop()
                    heard, silence = (heard + 32, 0.0) if voiced else (heard, silence + 0.032)
                # long speech is written down in pieces, cut where the speaker drew breath
                length = len(chunk) * WINDOW / ASR_RATE
                if (length > 18 and silence > 0.25) or length > 28:
                    parts.append(self.ears.transcribe(np.concatenate(chunk)))
                    chunk = []
                elif length > 1 and now - guessed > 1.2 and heard:
                    guessed = now
                    emit("partial", text=" ".join(parts + [self.ears.transcribe(np.concatenate(chunk))]).strip())
                # a tap ends at a pause; a held key waits to be told
                if not self.hold and heard >= 200 and silence >= pause:
                    break
                if (not self.hold and not heard and now - started > 8) or now - started > 600:
                    break
            if not self.cancelled:
                emit("finishing")
                # what arrived while the last pass was being written down
                while not frames.empty():
                    f = frames.get_nowait()
                    rest = np.concatenate([rest, f[:len(f) // 3 * 3].reshape(-1, 3).mean(axis=1)])
                if len(rest):
                    chunk.append(rest)
                if chunk:
                    parts.append(self.ears.transcribe(np.concatenate(chunk)))
                emit("dictated", text=" ".join(p for p in parts if p).strip())
        except Exception as e:  # noqa: BLE001
            emit("error", message=f"dictation failed: {e}")
        finally:
            if stream is not None:
                stream.stop()
                stream.close()
            self.on = False
            if again:
                self.wake.start(*again)


# ------------------------------------------------------------ waiting to be called
KWS = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"


class Wake:
    """Listens for "Hey <name>" and nothing else, with a model of a few megabytes. The speech
    recogniser is not loaded and no words are written down."""

    def __init__(self):
        self.frames = queue.Queue()
        self.stream = None
        self.spotter = None
        self.name, self.device = "", ""
        self.on = False
        self.thread = None

    def build(self, name):
        import sentencepiece
        pieces = sentencepiece.SentencePieceProcessor(model_file=path(KWS, "bpe.model")).encode("HEY " + name.upper(), out_type=str)
        keywords = os.path.join(ROOT, "wake.txt")
        with open(keywords, "w", encoding="utf-8") as f:
            f.write(" ".join(pieces) + " @WAKE\n")
        part = "-epoch-12-avg-2-chunk-16-left-64.onnx"
        self.spotter = sherpa_onnx.KeywordSpotter(
            tokens=path(KWS, "tokens.txt"), encoder=path(KWS, "encoder" + part), decoder=path(KWS, "decoder" + part),
            joiner=path(KWS, "joiner" + part), keywords_file=keywords, num_threads=1,
            keywords_score=1.0, keywords_threshold=0.25)
        self.name = name

    def heard(self, stream, audio):
        """Feed sound in; true when the words went by."""
        stream.accept_waveform(ASR_RATE, audio)
        hit = False
        while self.spotter.is_ready(stream):
            self.spotter.decode_stream(stream)
            if self.spotter.get_result(stream):
                self.spotter.reset_stream(stream)
                hit = True
        return hit

    def start(self, name, device):
        if self.on and (name, device) == (self.name, self.device):
            return
        self.stop()
        if name != self.name or self.spotter is None:
            self.build(name)
        self.device, self.on = device, True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.on = False
        if self.thread is not None:
            self.thread.join(timeout=2)
            self.thread = None

    def _open(self):
        self.stream = open_stream(sd.InputStream, lambda i, *_: self.frames.put(i[:, 0].copy()), self.device)

    def _close(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:  # noqa: BLE001
                pass
            self.stream = None

    def _run(self):
        ears, last, quiet_until, told = None, time.time(), 0.0, False
        while self.on:
            try:
                if self.stream is None:
                    self._open()
                    ears, last, told = self.spotter.create_stream(), time.time(), False
                try:
                    f = self.frames.get(timeout=0.2)
                except queue.Empty:
                    # unplugged, or the PC slept: look for the microphone again
                    if time.time() - last > 5.0:
                        self._close()
                        sd._terminate()
                        sd._initialize()
                    continue
                last = time.time()
                if self.heard(ears, f[:len(f) // 3 * 3].reshape(-1, 3).mean(axis=1)) and last > quiet_until:
                    quiet_until = last + 2.0
                    emit("wake")
            except Exception as e:  # noqa: BLE001
                if not told:
                    emit("error", message=f"listening for the wake word failed: {e}")
                    told = True
                self._close()
                time.sleep(3.0)
        self._close()
        while not self.frames.empty():
            self.frames.get_nowait()


# ------------------------------------------------------------ commands
def commands():
    """Lines from stdin, read only when some are waiting: a blocked read can stall library loading."""
    peek = ctypes.windll.kernel32.PeekNamedPipe
    handle = msvcrt.get_osfhandle(0)
    data = b""
    while True:
        avail = ctypes.c_ulong(0)
        if not peek(ctypes.c_void_p(handle), None, 0, None, ctypes.byref(avail), None):
            return  # Nightperch went away
        if avail.value:
            chunk = os.read(0, avail.value)
            if not chunk:
                return
            data += chunk
            while b"\n" in data:
                line, data = data.split(b"\n", 1)
                yield line
        else:
            yield None
            time.sleep(0.03)


def main():
    speaker = Speaker()
    ears = Listener(speaker)
    wake = Wake()
    dictation = Dictation(ears, wake)
    emit("ready")
    shown = 0.0
    for line in commands():
        if speaker.was_speaking and time.time() - shown > 0.05:
            shown = time.time()
            emit("out", v=round(speaker.level, 4))
        now = speaker.speaking()
        if now != speaker.was_speaking:
            speaker.was_speaking = now
            emit("speaking", on=now)
        if line is None:
            continue
        try:
            c = json.loads(line)
            cmd = c.get("cmd")
            if "voice" in c:
                speaker.voice = int(c["voice"])
            if "speed" in c:
                speaker.speed = float(c["speed"])
            if "speaker" in c:
                speaker.use(c["speaker"])
            if cmd == "devices":
                if ears.stream is None and speaker.stream is None and wake.stream is None:
                    sd._terminate()  # pick up anything plugged in since the last look
                    sd._initialize()
                i, o = devices("input"), devices("output")
                emit("devices", inputs=i[0], outputs=o[0], input=i[1], output=o[1])
            elif cmd == "record":
                dictation.start(c.get("mic", ""), float(c.get("pause", 1.6)))
            elif cmd == "record_hold":
                dictation.hold = True
            elif cmd == "record_stop":
                dictation.finish()
            elif cmd == "record_cancel":
                dictation.finish(cancel=True)
            elif cmd == "wake":
                if dictation.on:
                    continue
                if c.get("name"):
                    ears.stop()
                    wake.start(c["name"], c.get("mic", ""))
                else:
                    wake.stop()
            elif cmd == "spot":  # look for the wake word in a sound file (used to check the install)
                import wave
                if c["name"] != wake.name or wake.spotter is None:
                    wake.build(c["name"])
                with wave.open(c["file"]) as wf:
                    pcm = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32768.0
                    rate = wf.getframerate()
                n = int(len(pcm) * ASR_RATE / rate)
                pcm = np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm).astype(np.float32)
                pcm = np.concatenate([np.zeros(ASR_RATE // 2, np.float32), pcm, np.zeros(ASR_RATE, np.float32)])
                s = wake.spotter.create_stream()
                hit = False
                for i in range(0, len(pcm), 160):
                    hit = wake.heard(s, pcm[i:i + 160]) or hit
                emit("spotted", file=c["file"], hit=hit)
            elif cmd == "listen":
                wake.stop()
                speaker.load()
                ears.start(c.get("mic", ""))
                emit("listening")
            elif cmd == "deafen":
                wake.stop()
                ears.stop()
                speaker.stop()
            elif cmd == "say":
                ears.recent_speech = (ears.recent_speech + " " + c["text"])[-1500:]
                speaker.say(c["text"])
            elif cmd == "hush":
                speaker.stop()
            elif cmd == "engaged":
                ears.engaged = bool(c.get("on"))
            elif cmd == "mute":
                ears.muted = bool(c.get("on"))
            elif cmd == "hear":  # transcribe a sound file (used to check the install)
                import wave
                ears.load()
                with wave.open(c["file"]) as wf:
                    pcm = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32768.0
                    rate = wf.getframerate()
                n = int(len(pcm) * ASR_RATE / rate)
                pcm = np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm).astype(np.float32)
                emit("utterance", text=ears.transcribe(pcm), finished=ears.turn.finished(pcm))
            elif cmd == "render":  # speak into a file instead of the speakers
                import wave
                speaker.load()
                a = speaker.tts.generate(c["text"], sid=speaker.voice, speed=speaker.speed)
                with wave.open(c["file"], "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(a.sample_rate)
                    wf.writeframes((np.clip(np.asarray(a.samples), -1, 1) * 32767).astype(np.int16).tobytes())
                emit("rendered", file=c["file"])
            elif cmd == "quit":
                break
        except Exception as e:  # noqa: BLE001
            emit("error", message=str(e))
    wake.stop()
    ears.stop()
    os._exit(0)


if __name__ == "__main__":
    main()
