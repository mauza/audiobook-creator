"""Word error rate per chapter of a finished .m4b against its EPUB.

    book_wer.py STT_URL BOOK.epub BOOK.m4b [RUNS.json]

With RUNS.json, also writes every run of 3+ inserted or deleted words with
its context, which is where a model invented or skipped speech.

Cuts each chapter out of the m4b, has Parakeet transcribe it in 60 s pieces,
and compares that with the chapter's text. Insertions are the number to
watch: a model running on into invented words adds them without dropping
any of the book's.
"""

import io
import json
import re
import subprocess
import sys
from pathlib import Path

import jiwer
import requests

from audiobook_creator.file_handlers import extract_text_from_epub

stt, epub, m4b = sys.argv[1].rstrip("/") + "/v1/audio/transcriptions", Path(sys.argv[2]), sys.argv[3]


def norm(text):
    text = text.lower().replace("’", "'").replace("—", " ").replace("-", " ")
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", text).split())


probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_chapters", "-of", "json", m4b],
                                  check=True, capture_output=True, text=True).stdout)
marks = {c["tags"]["title"]: (float(c["start_time"]), float(c["end_time"])) for c in probe["chapters"]}
totals = {"ref": 0, "ins": 0, "del": 0, "sub": 0}
runs = []
for title, body in extract_text_from_epub(epub, chapter_aware=True):
    start, end = marks[title]
    heard = []
    for t in range(int(start), int(end), 60):
        wav = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-t", str(min(60, end - t)), "-i", m4b,
                              "-ac", "1", "-ar", "16000", "-f", "wav", "-"], check=True, capture_output=True).stdout
        r = requests.post(stt, files={"file": ("a.wav", io.BytesIO(wav))}, data={"model": "default"}, timeout=300)
        r.raise_for_status()
        heard.append(r.json()["text"])
    # The spoken title comes first; compare it too.
    ref, hyp = norm(title + " " + body), norm(" ".join(heard))
    o = jiwer.process_words(ref, hyp)
    n = len(ref.split())
    r_words, h_words = ref.split(), hyp.split()
    for c in o.alignments[0]:
        if c.type in ("insert", "delete") and max(c.ref_end_idx - c.ref_start_idx, c.hyp_end_idx - c.hyp_start_idx) >= 3:
            runs.append({"chapter": title, "type": c.type,
                         "said": " ".join(h_words[c.hyp_start_idx:c.hyp_end_idx]),
                         "book": " ".join(r_words[c.ref_start_idx:c.ref_end_idx]),
                         "context": " ".join(r_words[max(0, c.ref_start_idx - 8):c.ref_end_idx + 8])})
    for k, v in (("ref", n), ("ins", o.insertions), ("del", o.deletions), ("sub", o.substitutions)):
        totals[k] += v
    print(f"{o.wer*100:5.1f}%  ins {o.insertions:4d} del {o.deletions:4d} sub {o.substitutions:4d}  {n:6d} words  {title[:50]}", flush=True)
t = totals
if len(sys.argv) > 4:
    json.dump(runs, open(sys.argv[4], "w"), indent=1)
print(f"TOTAL WER {(t['ins']+t['del']+t['sub'])/t['ref']*100:.2f}%  ins {t['ins']} del {t['del']} sub {t['sub']} of {t['ref']} words")
