"""Score rendered chunks: Parakeet word error rate and UTMOS22 naturalness.

    score.py STT_URL RENDER_DIR [RENDER_DIR ...]

WER catches skipped, repeated or invented words, the usual long-form failure.
UTMOS22 (SpeechMOS utmos22_strong) predicts a 1-5 naturalness score per chunk;
the total is weighted by duration. Writes score.json in each RENDER_DIR.
"""

import json
import re
import sys
from pathlib import Path

import jiwer
import librosa
import requests
import torch

stt = sys.argv[1].rstrip("/") + "/v1/audio/transcriptions"
plan = json.load(open(Path.home() / "tts-lab/out/chunks.json"))
utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()


def norm(text):
    text = text.lower().replace("’", "'").replace("—", " ").replace("-", " ")
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", text).split())


for render in map(Path, sys.argv[2:]):
    rows, refs, hyps = [], [], []
    for i, chunk in enumerate(plan):
        path = render / f"chunk_{i:04d}.wav"
        with open(path, "rb") as f:
            r = requests.post(stt, files={"file": f}, data={"model": "default", "response_format": "json"}, timeout=120)
        r.raise_for_status()
        heard = r.json()["text"]
        wav, _ = librosa.load(path, sr=16000)
        with torch.no_grad():
            mos = utmos(torch.from_numpy(wav).unsqueeze(0), 16000).item()
        ref, hyp = norm(chunk["text"]), norm(heard)
        refs.append(ref)
        hyps.append(hyp)
        rows.append({"i": i, "mos": mos, "dur": len(wav) / 16000,
                     "wer": jiwer.wer(ref, hyp) if ref else 0.0, "heard": heard})
    total_dur = sum(r["dur"] for r in rows)
    result = {
        "wer": jiwer.wer(refs, hyps),
        "utmos": sum(r["mos"] * r["dur"] for r in rows) / total_dur,
        "utmos_min": min(r["mos"] for r in rows),
        "audio_s": total_dur,
        "worst": sorted(rows, key=lambda r: -r["wer"])[:5],
        "chunks": rows,
    }
    json.dump(result, open(render / "score.json", "w"), indent=1)
    print(f"{render.name}: WER {result['wer']*100:.1f}%  UTMOS {result['utmos']:.2f} "
          f"(min {result['utmos_min']:.2f})  {total_dur:.0f}s")
    for w in result["worst"][:3]:
        if w["wer"] > 0:
            print(f"   chunk {w['i']} WER {w['wer']*100:.0f}%: {w['heard'][:140]}")
