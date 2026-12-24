"""Installs Nightperch's voice engine: pinned packages and models, each checked against a known hash.

Run by the bundled Python as: install.py <voice folder> <uv.exe> <requirements.lock>
Progress goes to stdout as JSON lines.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request

ROOT, UV, LOCK = sys.argv[1], sys.argv[2], sys.argv[3]
MODELS = os.path.join(ROOT, "models")
SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"

# name, address, bytes, sha-256, what it unpacks to (None: the file itself), what it is for
FILES = [
    ("silero_vad.onnx", SHERPA + "asr-models/silero_vad.onnx", 643854,
     "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6", None, "speech detection"),
    ("smart-turn.onnx", "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx",
     8679182, "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f", None, "turn taking"),
    ("kws.tar.bz2", SHERPA + "kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2", 17626723,
     "f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a", "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01", "the wake word"),
    ("parakeet.tar.bz2", SHERPA + "asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2", 488251891,
     "a2bc508667e1016024d4a335627c1f3d866a0b9e70a2279fed299b18e756e3d1", "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8", "speech recognition"),
    ("kokoro.tar.bz2", SHERPA + "tts-models/kokoro-multi-lang-v1_0.tar.bz2", 349886476,
     "60703707bc05ccd48d60e1eb723f38b07d6e474795a0b6a588d7220400e0f7a4", "kokoro-multi-lang-v1_0", "voices"),
]
PACKAGES = 60_000_000  # rough size, for the progress bar


def say(frac, text):
    print(json.dumps({"progress": round(frac, 4), "text": text}), flush=True)


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    os.makedirs(MODELS, exist_ok=True)
    total = PACKAGES + sum(f[2] for f in FILES)
    done = 0

    say(0.01, "installing the voice engine")
    stamp = os.path.join(ROOT, "site.sha256")
    want = digest(LOCK)
    have = open(stamp).read() if os.path.exists(stamp) else ""
    if have != want:
        site = os.path.join(ROOT, "site")
        shutil.rmtree(site, ignore_errors=True)
        env = dict(os.environ, UV_CACHE_DIR=os.path.join(ROOT, "cache"))
        r = subprocess.run([UV, "pip", "install", "--no-config", "--target", site, "--python", sys.executable,
                            "--require-hashes", "--only-binary", ":all:", "-r", LOCK],
                           env=env, capture_output=True, text=True, creationflags=0x08000000)
        if r.returncode:
            raise RuntimeError("the voice engine could not be installed: " + r.stderr[-600:])
        with open(stamp, "w") as f:
            f.write(want)
        shutil.rmtree(os.path.join(ROOT, "cache"), ignore_errors=True)
    done += PACKAGES

    for name, url, size, sha, folder, what in FILES:
        target = os.path.join(MODELS, folder or name)
        mark = os.path.join(MODELS, name + ".ok")
        if os.path.exists(mark) and os.path.exists(target):
            done += size
            continue
        part = os.path.join(MODELS, name + ".part")
        got = os.path.getsize(part) if os.path.exists(part) else 0
        if got < size:
            req = urllib.request.Request(url, headers={"User-Agent": "Nightperch"})
            if got:
                req.add_header("Range", f"bytes={got}-")
            with urllib.request.urlopen(req, timeout=60) as resp:
                if got and resp.status != 206:
                    got = 0
                with open(part, "ab" if got else "wb") as f:
                    last = 0
                    while True:
                        b = resp.read(1 << 18)
                        if not b:
                            break
                        f.write(b)
                        got += len(b)
                        if got - last > 4_000_000:
                            last = got
                            say((done + got) / total * 0.97, f"downloading {what}")
        if digest(part) != sha:
            os.remove(part)
            raise RuntimeError(f"the download for {what} was damaged; try again")
        if folder:
            say((done + size) / total * 0.97, f"unpacking {what}")
            shutil.rmtree(target, ignore_errors=True)
            with tarfile.open(part, "r:bz2") as t:
                t.extractall(MODELS, filter="data")
            os.remove(part)
        else:
            os.replace(part, target)
        with open(mark, "w") as f:
            f.write(sha)
        done += size

    with open(os.path.join(ROOT, "installed"), "w") as f:
        f.write(want)
    say(1.0, "ready")


try:
    main()
except Exception as e:  # noqa: BLE001
    print(json.dumps({"error": str(e)}), flush=True)
    sys.exit(1)
