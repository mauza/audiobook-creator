"""Cut an excerpt and split it exactly as audiobook-creator would.

    .venv/bin/python bench/tts-compare/make_chunks.py ch1.txt 1200 out/chunks.json

Writes [{"text": ..., "gap": seconds}, ...] so every engine renders the same
chunks and gets the same pauses between them.
"""

import json
import sys

from audiobook_creator.tts import TTSConverter

source, words, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]

paragraphs, count = [], 0
for paragraph in open(source).read().split("\n\n"):
    paragraph = paragraph.strip()
    if not paragraph:
        continue
    paragraphs.append(paragraph)
    count += len(paragraph.split())
    if count >= words:
        break

# The plan needs only these attributes; skip __init__, which loads an engine.
converter = object.__new__(TTSConverter)
converter.tts_engine, converter.clean_language, converter.chunk_size = "phonon", False, 500
text = converter._normalize("\n\n".join(paragraphs))
plan = [{"text": t, "gap": g} for t, g in converter._chunk_plan(text)]
json.dump(plan, open(out, "w"), indent=1, ensure_ascii=False)
print(f"{count} words, {len(plan)} chunks, longest {max(len(c['text']) for c in plan)} chars")
