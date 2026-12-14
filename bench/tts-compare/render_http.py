"""Render chunks.json through an OpenAI-style /v1/audio/speech server, timed.

    render_http.py URL OUT_DIR --voice Hadley [--extra '{"references": [...]}']
                   [--pcm-rate 44100] [--limit N]

Requests go one at a time, as audiobook-creator sends them. Per chunk it
records time to the first audio bytes (after the WAV header) and to the last,
and writes chunk_NNNN.wav plus timings.json in OUT_DIR.
"""

import argparse
import io
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("out")
ap.add_argument("--chunks", default=str(Path.home() / "tts-lab/out/chunks.json"))
ap.add_argument("--voice", default="default")
ap.add_argument("--extra", default="{}", help="JSON merged into the request body")
ap.add_argument("--pcm-rate", type=int, help="ask for streamed s16le PCM at this rate")
ap.add_argument("--limit", type=int)
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
chunks = json.load(open(args.chunks))[: args.limit]
url = args.url.rstrip("/") + "/v1/audio/speech"
header = 0 if args.pcm_rate else 44

timings = []
for i, chunk in enumerate(chunks):
    body = {"input": chunk["text"], "voice": args.voice, "response_format": "wav"}
    if args.pcm_rate:
        body.update(response_format="pcm", stream=True)
    body.update(json.loads(args.extra))
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first, data = None, bytearray()
    with urllib.request.urlopen(req, timeout=600) as resp:
        while block := resp.read1(65536):
            data += block
            if first is None and len(data) > header:
                first = time.perf_counter() - start
    wall = time.perf_counter() - start
    if args.pcm_rate:
        audio, sr = np.frombuffer(bytes(data), "<i2").astype(np.float32) / 32768, args.pcm_rate
    else:
        audio, sr = sf.read(io.BytesIO(bytes(data)), dtype="float32")
    sf.write(out / f"chunk_{i:04d}.wav", audio, sr)
    dur = len(audio) / sr
    timings.append({"i": i, "chars": len(chunk["text"]), "ttfa_s": first,
                    "wall_s": wall, "audio_s": dur, "sr": sr})
    print(f"{i:3d} {len(chunk['text']):4d}ch ttfa {first*1000:7.0f}ms wall {wall:6.2f}s "
          f"audio {dur:6.2f}s rtf {wall/max(dur, 1e-9):.3f}", flush=True)

json.dump(timings, open(out / "timings.json", "w"), indent=1)
wall = sum(t["wall_s"] for t in timings)
audio = sum(t["audio_s"] for t in timings)
print(f"TOTAL {len(timings)} chunks, {audio:.1f}s audio in {wall:.1f}s = {audio/wall:.1f}x realtime")
