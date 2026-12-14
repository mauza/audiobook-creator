"""Join rendered chunks the way audiobook-creator does, for listening.

    .venv/bin/python bench/tts-compare/assemble.py RENDER_DIR OUT.mp3

Trims each chunk's leading/trailing silence, inserts the plan's gaps, then
loudness-normalizes to the book's -19 LUFS with ffmpeg.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from audiobook_creator.tts import TTSConverter, _trim_silence

render, out = Path(sys.argv[1]), sys.argv[2]
plan = json.load(open(Path.home() / "tts-lab/out/chunks.json"))
pieces, sr = [], None
for i, chunk in enumerate(plan):
    audio, sr = sf.read(render / f"chunk_{i:04d}.wav", dtype="float32")
    pieces += [_trim_silence(audio, sr), np.zeros(int(chunk["gap"] * sr), np.float32)]

with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
    sf.write(tmp.name, np.concatenate(pieces), sr)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", tmp.name, "-af",
                    f"loudnorm=I={TTSConverter.LOUDNESS_LUFS}:TP=-1.5:LRA=11",
                    "-ar", str(sr), "-b:a", "192k", out], check=True)
print(out)
