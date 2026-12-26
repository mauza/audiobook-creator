# Audiobook Creator

Python CLI that turns an EPUB, PDF, Markdown or text file into a chaptered `.m4b`. The default engine is Drama 3 on the desktop 5090; Phonon in the cluster is the fast alternative (Jarvis stays on Phonon).

- Setup: `uv venv && uv pip install -e ".[dev]"`. Tests: `.venv/bin/python -m pytest tests` (M4B tests need `ffmpeg` and `ffprobe`).
- Drama 3, under `systemd-run --user` for a long book:
  ```bash
  scripts/drama3-server run -- .venv/bin/audiobook-creator convert-file book.epub -f m4b -o audiobooks
  ```
  `run` takes the 5090 from the home LLM and gives it back afterwards. Never leave the server up any other way.
- Phonon:
  ```bash
  kpf -n phonon-tts svc/phonon-tts 8880 -- \
    'PHONON_URL=$URL .venv/bin/audiobook-creator convert-file book.epub --tts-engine phonon -f m4b -o audiobooks'
  ```
- Deliver a finished `.m4b` to Audiobookshelf: `unraid`, under `/mnt/user/Media/Audio Books/<Author - Title>/` (quote the spaces).
