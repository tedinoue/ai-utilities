# Spark Music Studio: Zero-Idle-VRAM Local Web Studio for ACE Music v1 Flash

## 1. Architecture & Design Goals

Local music generation models such as **ACE Music v1 Flash** produce 48 kHz stereo songs faster than real time, but their GPU weights (~10 GB VRAM for INT4 LM + DiT + decoder) compete directly with local LLMs, image generators, and desktop workloads if kept resident in memory.

**Spark Music Studio** separates the always-on web interface from the GPU inference engine:

- **Always-on control plane (Go, stdlib only):** A single static binary (~5 MB, ~2–3 MB RSS, 0 GB VRAM) serves an embedded 3-pane HTML/JS/CSS workspace (`//go:embed index.html`), manages a serialized job queue, streams real-time generation stage logs, and serves audio/video files directly from disk.
- **On-demand inference plane (ACE Music v1 Flash subprocess):** Clicking **Create** enqueues a job onto a single-worker channel so concurrent requests never OOM the GPU. The worker invokes `acemusic.generate`, parses stdout/stderr progress lines into human-readable stages (`Planning` → `ABC score` → `Music tokens` → `48 kHz DiT` → `WAV`), and exits when finished — returning 100% of VRAM to the system.
- **Self-contained track directories:** Every song lives in `<music-dir>/<track_id>/` with flat, inspectable artifacts:
  - `song.wav` — 48 kHz stereo master audio
  - `meta.json` — title, style prompt, lyrics, engine, seed, duration
  - `score.abc` — extracted ABC musical notation (enables melody-preserving remixes)
  - `sync.json` — optional WhisperX word-aligned lyric timestamps
  - `video.mp4` + `captions.srt` — optional 720p 30fps 3D spectrum video with closed captions

Because the library is just a folder of self-describing directories, there is no database to migrate, corrupt, or back up separately.

---

## 2. Melody-Preserving ABC Score Remix

When ACE Music v1 Flash generates a song with `--abc`, it plans an intermediate symbolic score in **ABC notation** and records streaming score events (`"event": "abc"`) inside `events.jsonl`.

1. **Extraction:** Immediately after generation, `extractABCScore()` streams `events.jsonl` and writes the final complete `abc` event to `<track_dir>/score.abc`.
2. **Remix invocation:** Clicking **Remix** on any track with `has_score: true` pre-fills the Create pane and enables a **`Keep original melody`** toggle (`score_from: "<track_id>"`).
3. **Re-orchestration:** When checked, the worker passes `--score <music-dir>/<score_from>/score.abc` to `acemusic.generate` instead of `--abc`, holding the melody and harmonic progression fixed while rendering it under the new style prompt, instrumentation, or vocal delivery. The new track copies `score.abc` so remixes can be remixed iteratively.

---

## 3. Global Lyric Alignment (`sync_lyrics.py`)

Synchronizing known song lyrics to sung audio is harder than ordinary speech transcription: vocals sit behind instruments, choruses repeat verbatim, and quiet outros can fall below aggressive voice-activity thresholds.

Two common failure modes and how `sync_lyrics.py` eliminates them:

1. **Chorus-hijacking freeze:** Greedy sequence matchers (such as `difflib.SequenceMatcher`, which matches the longest contiguous block first) frequently align Chorus 1's lyrics to Chorus 2's audio timestamps, freezing the highlight for a minute or more. `sync_lyrics.py` replaces greedy matching with **global Needleman-Wunsch dynamic programming** (`+3` exact word, `+1` 4-char prefix/suffix fuzzy match, `-2` mismatch, `-1` gap, free leading/trailing ASR gaps), maximizing total matched words monotonically across the entire song.
2. **Short-stopword false anchors & clipped outros:** WhisperX runs with lowered VAD thresholds (`vad_onset=0.35`, `vad_offset=0.25`) to retain soft/whispered endings, and a lyric line is only anchored to ASR timestamps if it matches **at least 2 words** or **at least one word of ≥5 characters**. Unmatched lines are interpolated monotonically between neighboring anchors, and trailing outro lines are distributed cleanly across the remaining vocal tail.

If `sync_lyrics.py` is not configured, the UI automatically falls back to duration-weighted line pacing with a 3-line highlight window.

---

## 4. 3D Perspective Spectrum Video Export (`export_video.py`)

`export_video.py` renders a shareable 720p 30fps H.264/AAC MP4 directly via an `ffmpeg` raw-RGB pipe (no intermediate frame files on disk):

- **Audio analysis:** Computes 64 log-spaced FFT bands (40 Hz – 14 kHz) per video frame with `log1p` dynamic range compression, 98.5th-percentile normalization, and exponential temporal smoothing (`0.62 / 0.38`).
- **3D receding terrain:** Renders 22 historical time slices back-to-front with perspective foreshortening, translucent depth-occlusion polygons, radial color gradient (magenta → amber → indigo), and perspective guide ribs.
- **Dual closed captions:** Burns the active lyric line (plus an upcoming preview line) into a lower-third pill **and** muxes `captions.srt` as a native `mov_text` subtitle stream so players can toggle native CC.
- **Encoder selection:** Probes `h264_nvenc` at startup and falls back seamlessly to `libx264` on CPU-only or non-NVIDIA hosts.

---

## 5. Security & Operational Boundaries

- **Path-traversal isolation:** `/audio/`, `/video/`, `/api/export-video`, and `score_from` reject `..`, path separators, and non-matching extensions (`.wav` only for `/audio/`, `.mp4` only for `/video/`).
- **Single-writer GPU serialization:** Generation requests funnel through a single worker goroutine; video export tracks in-flight renders per track ID to prevent duplicate `ffmpeg` processes.
- **Readiness introspection:** `GET /api/health` reports exact binary/model/optional-tool readiness (`ace_python_ok`, `ace_models_ok`, `whisperx_ok`, `video_ok`) so humans and AI setup agents can verify installation deterministically.
