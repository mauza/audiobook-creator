# Audiobook Creator

Turns an EPUB, PDF, Markdown or text file into an audiobook. The default
engine is [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) on
this desktop's RTX 5090, reached over HTTP. [Phonon](https://github.com/gradium-ai/xn-ptts)
in the home cluster is the fast alternative; Kokoro and Qwen3-TTS can also run
in-process.

The best output is `--format m4b` from an EPUB: one file with a chapter marker
per TOC entry, the book's title, author, year and cover, and spoken chapter
titles and opening and closing credits. Audiobookshelf reads all of it.

## Usage

```bash
uv venv && uv pip install -e ".[dev]"
scripts/drama3-server install   # once: venv, pinned sglang-omni, ~21 GB of weights

# Drama 3 (default): frees the 5090, serves, converts, then gives the 5090 back.
scripts/drama3-server run -- \
  .venv/bin/audiobook-creator convert-file book.epub -f m4b -o audiobooks

# Phonon in the home cluster (phonon-tts.phonon-tts:8880), through a port-forward:
kpf -n phonon-tts svc/phonon-tts 8880 -- \
  'PHONON_URL=$URL .venv/bin/audiobook-creator convert-file book.epub --tts-engine phonon -f m4b -o audiobooks'
```

`scripts/drama3-server up` / `down` / `status` manage the server by hand. It
runs as the user unit `drama3-server` on 127.0.0.1:8000 with its log in
`~/.local/share/drama3/server.log`, and needs the 5090 to itself: `up` scales
the LLM there to 0 (`gpu off`) and `down` brings it back. `DRAMA3_URL` and
`PHONON_URL` override the server addresses; any server with OpenAI's
`/v1/audio/speech` API works for phonon.

### Options

- `--tts-engine`: `drama3` (default), `phonon`, `kokoro` or `qwen3`. The last
  two need `uv pip install -e ".[local]"` (torch, a GPU helps).
- `--voice`, `-v`: defaults to `Hadley` for Drama 3 and Phonon, `af_heart` for
  Kokoro and `Ryan` for Qwen3. Drama 3 voices are clips in
  `src/audiobook_creator/voices/` (`<name>.wav` plus its transcript in
  `<name>.txt`); Drama 3's Hadley is cloned from Phonon's. A wrong voice name
  fails with the list of voices.
- `--format`, `-f`: `wav`, `mp3` (both split into files of about 100 MB) or
  `m4b`.
- `--chapters`: one set of files per chapter (wav/mp3 only; m4b always uses
  chapters).
- `--include-front-matter`: also read the cover, copyright and contents
  pages, and TOC entries such as Notes, Index and Bibliography.
- `--clean-language`: read swear words as milder ones (shit as crap, ass as
  butt, hell as heck). Whole words only, so "class" and "hello" stay as they
  are. The list is `CLEAN_WORDS` in `file_handlers.py`.
- `--voice-sample`, `--voice-text`: clone a voice from a clip (drama3, qwen3).
  Drama 3 needs the transcript. Use 10-30 s of clean speech by one person, and
  only a voice you may use.

## How a book becomes audio

- **EPUB chapters** follow the table of contents. A spine document without a
  TOC entry continues the chapter before it. Headings that repeat the chapter
  title are dropped, because the title is spoken from the TOC label
  ("1: Thoughts Pass" is read as "Chapter 1. Thoughts Pass.").
- **Paragraphs** are kept. A chunk of text sent to the engine never crosses a
  paragraph, and each chunk is trimmed of silence, so pauses come from one
  plan: 0.35 s between sentences, 0.75 s between paragraphs, 1.2 s after a
  chapter title and 2 s between chapters.
- **Text** is straightened (curly quotes, soft hyphens, odd spaces), and an em
  dash becomes a comma pause. Roman numerals after "Part" or "Chapter" and
  slashes between words are read as words. For Kokoro and Qwen3, numbers,
  money and percentages are spelled out. Drama 3 and Phonon read digits
  correctly, so they get them as they are, except a paragraph that is only a
  number ("1."), which becomes "One.": alone, Drama 3 read it as "One" and then
  seconds of invented words in 2 of 4 tries.

## Choosing Drama 3 (2026-12-13)

Fish Audio Drama 3 is the best open-weights model on the Artificial Analysis
speech arena (Elo 1280, #10 of 110; Phonon 31M is 1104). On 1,365 words of
*Detox Your Thoughts* it was preferred by ear over Phonon, with the same Hadley
voice cloned, and matched Phonon on Parakeet WER (1.2% vs 1.3%) and UTMOS
(4.53 vs 4.52). Details and the harness: `bench/tts-compare/`.

- It is a 35B MoE (3B active); the int4 build needs ~26 GiB, so only the 5090
  holds it, and its LLM is off while a book renders.
- One request at a time it runs at 9.5x realtime; the converter sends a batch
  of 4 at once, which the server runs together at 24x on a steady stream; a
  whole book, with the batches waiting on their slowest chunk, ran at 15.6x:
  *Detox Your Thoughts* (5.2 h) took 20 minutes. Phonon is 42x on the speech
  3090 and needs no GPU swap.
- License: Fish Audio Community License (free under $500k revenue, no hosted
  service, no imitating a real person without consent).

## Choosing Phonon and the Hadley voice (2026-11-20)

- On the Artificial Analysis open-weights speech arena, Phonon 31M ranks above
  Kokoro (Elo 1108 against 1060). The only open models ranked higher (Fish
  Audio Drama 3, Breeze TTS 2, Ming-3.0) are 0.5B to 35B parameters and run
  at about 3x realtime or less. Phonon runs at about 42x realtime on the
  speech 3090.
- Run requests one at a time. The pod is CPU-bound at its 2-core limit:
  1 stream gave 42x realtime, 2 gave 31x and 4 gave 28x.
- Hadley was the US voice with the best UTMOS (4.47) and the calmest pace
  (182 words per minute) on a 450-word passage. Parakeet transcribed every
  candidate at 1.1% WER. Phonon accepts only `speed=1.0`. Slowing it by 10%
  with ffmpeg `atempo` kept UTMOS the same, but players have a speed control,
  so the book keeps the natural pace.

## Tests

```bash
.venv/bin/python -m pytest tests
```

The M4B test needs `ffmpeg` and `ffprobe`.
