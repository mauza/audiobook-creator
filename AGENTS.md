# Audiobook Creator

Python CLI (`uv`, `src/`, `tests/`) that turns an EPUB, PDF, Markdown, or text file into a chaptered `.m4b` (or `wav`/`mp3`) audiobook. Default TTS engine is Fish Audio Drama 3 on the desktop 5090 over HTTP (`Hadley`, cloned from `src/audiobook_creator/voices/hadley.wav`); Phonon in the cluster is the fast alternative (Jarvis stays on Phonon), with optional local Kokoro/Qwen3-TTS.

## Usage & checks
- Setup: `uv venv && uv pip install -e ".[dev]"`
- Tests: `.venv/bin/python -m pytest tests` (M4B tests require `ffmpeg` and `ffprobe`).
- A book with Drama 3 (default). `run` frees the 5090 (`gpu off`), starts the server, and always stops it and runs `gpu on` afterwards; run long books under `systemd-run --user`:
  ```bash
  scripts/drama3-server run -- .venv/bin/audiobook-creator convert-file book.epub -f m4b -o audiobooks
  ```
  Server: user unit `drama3-server`, 127.0.0.1:8000, install and log in `~/.local/share/drama3` (`scripts/drama3-server install` rebuilds it, pinned).
- Against home cluster Phonon (`phonon-tts.phonon-tts:8880`):
  ```bash
  kpf -n phonon-tts svc/phonon-tts 8880 -- \
    'PHONON_URL=$URL .venv/bin/audiobook-creator convert-file book.epub --tts-engine phonon -f m4b -o audiobooks'
  ```

## Operational rules
- **Drama 3 takes 4 requests at once** (a whole book at 15.6x realtime vs 9.5x serial); its server caps running requests at 4, matching `--batch-size 4`. Never leave it up: the 5090's LLM is down while it runs.
- **Run Phonon requests serially** (1 stream ~42x realtime vs 2 streams ~31x; the pod is CPU-bound at 2 cores). Phonon accepts only `speed=1.0`.
- **Audiobookshelf delivery:** copy finished `.m4b` to `unraid` under `/mnt/user/Media/Audio Books/<Author - Title>/` (watch spaces in `scp`/remote paths; quote properly).
- Never commit generated files under `audiobooks/` or `stories/`.
