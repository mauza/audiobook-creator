"""Render chunks.json with Ming-3.0-tts-0.5B in-process, timed.

Run from a Ming-3.0-tts checkout with its venv:
    cd ~/tts-lab/ming && .venv/bin/python render_ming.py OUT_DIR [--ip US_Emma] [--limit N]

Ming has no streaming: it returns a chunk once every fragment of it is done,
so first audio is the whole first chunk's time. Writes chunk_NNNN.wav and
timings.json like render_http.py.
"""

import argparse
import json
import time
from pathlib import Path

import soundfile as sf
import torch

from ming_tts import MingTTS

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--chunks", default=str(Path.home() / "tts-lab/out/chunks.json"))
ap.add_argument("--ip", default="US_Emma")
ap.add_argument("--max-length", type=int, default=24)
ap.add_argument("--limit", type=int)
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
chunks = json.load(open(args.chunks))[: args.limit]

t0 = time.perf_counter()
model = MingTTS("inclusionAI/Ming-3.0-tts-0.5B", text_normalization=False)
print(f"load {time.perf_counter() - t0:.1f}s", flush=True)


def speak(text):
    return model.synthesize(task="IP", text=text, controls={"ip": args.ip},
                            use_zero_spk_emb=True, max_length=args.max_length)


speak("This sentence warms up the kernels before anything is timed.")
torch.cuda.synchronize()

timings = []
for i, chunk in enumerate(chunks):
    start = time.perf_counter()
    wav = speak(chunk["text"])
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    audio = wav.squeeze(0).float().cpu().numpy()
    sr = model.sample_rate
    sf.write(out / f"chunk_{i:04d}.wav", audio, sr)
    dur = len(audio) / sr
    timings.append({"i": i, "chars": len(chunk["text"]), "ttfa_s": wall,
                    "wall_s": wall, "audio_s": dur, "sr": sr})
    print(f"{i:3d} {len(chunk['text']):4d}ch wall {wall:6.2f}s audio {dur:6.2f}s "
          f"rtf {wall/max(dur, 1e-9):.3f}", flush=True)

json.dump(timings, open(out / "timings.json", "w"), indent=1)
wall = sum(t["wall_s"] for t in timings)
audio = sum(t["audio_s"] for t in timings)
print(f"TOTAL {len(timings)} chunks, {audio:.1f}s audio in {wall:.1f}s = {audio/wall:.1f}x realtime")
print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
