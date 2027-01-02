# `spark-music-studio`

A lightweight local web studio for **[ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash)** — compiled into a single zero-dependency Go binary with an embedded 3-pane UI, zero idle VRAM usage, melody-preserving ABC-score remixing, optional live-synced lyrics, and 720p 3D waveform MP4 video export.

See [WHITEPAPER.md](WHITEPAPER.md) for the complete architecture, on-demand VRAM model, Needleman-Wunsch lyric alignment algorithm, and security boundaries.

## Features

- **Single static Go binary (~5 MB, ~2–3 MB RAM, 0 GB idle VRAM):** Spawns `acemusic.generate` on demand and releases GPU memory as soon as each track finishes.
- **3-pane web studio UI:** Create form (title, style prompt + quick genre presets, lyrics, ABC planning toggle, seed, duration) · Library with live job progress & persistent player · Live-highlighting Lyrics panel (click any line to seek).
- **Melody-preserving ABC Remix:** Every ACE Flash track automatically saves its `score.abc`. Click **Remix** on any `🎼 ABC` track and keep **`🎼 Keep original melody`** checked to re-orchestrate the exact melody and chords in a brand-new genre or instrumentation.
- **Ultra-fast automatic lyric sync & outro fade cap (`sync_lyrics.py`):** Auto-detects sibling **[`parakeet-turbo`](../parakeet-turbo/)** (pure C++/CUDA Parakeet-TDT-0.6B-v3 running at **~550–700× real-time** — `<0.5 s` warm per 4-minute song!) with automatic WhisperX fallback, paired with global Needleman-Wunsch DP alignment and a configurable **Max Outro Fade** cap (default `10 s` smooth fade-out).
- **Optional shareable MP4 video export (`export_video.py`):** Renders a 720p 30fps MP4 with a 3D perspective receding spectrum terrain, burned-in closed captions, and an embedded `mov_text` subtitle track (NVENC hardware encoding with automatic `libx264` fallback).

---

## Drop-In AI Agent Setup

Have a coding agent (Claude Code, Gemini CLI, Codex, Antigravity, etc.)? Drop this folder on your machine and paste this prompt:

> Set up `spark-music-studio` on this machine:
> 1. Install [ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash) into a Python venv (`.venv`) and download the `lm-int4` (or `lm-int8`), `dit`, and `decoder` weights from `ACE-Music/ACE-Music-V1-Flash` on Hugging Face into `./models/ace-music-flash/`.
> 2. Run `bash build.sh` in `spark-music-studio/` to test and compile `./spark-music-studio`.
> 3. Optionally install `numpy`, `pillow`, and `ffmpeg` (for MP4 video export) and/or `whisperx` in a separate venv (for automatic lyric sync).
> 4. Start `./spark-music-studio` pointing at the venv and models, verify `curl -s http://127.0.0.1:8360/api/health` returns `"ok": true`, and give me the local URL.

---

## Manual Quick Start

### 1. Install ACE Music v1 Flash

Follow the upstream [ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash) install instructions in a dedicated Python virtual environment (requires an NVIDIA GPU with ~10–12 GB VRAM for `lm-int4` streaming mode):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install git+https://github.com/ACE-Music/ACE-Music-V1-Flash.git
```

Download the weights (`lm-int4`, `dit`, and `decoder`) from Hugging Face [`ACE-Music/ACE-Music-V1-Flash`](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) into `./models/ace-music-flash/`:

```text
models/ace-music-flash/
├── lm-int4/     # (or lm-int8 / lm-fp8 depending on your --lm-backend)
├── dit/
└── decoder/
```

### 2. Build & Run

Requires Go 1.22+.

```bash
bash build.sh
./spark-music-studio \
  --ace-python ./.venv/bin/python \
  --ace-models ./models/ace-music-flash \
  --music-dir ./library \
  --port 8360
```

Open **http://localhost:8360/** in your browser and check readiness at:

```bash
curl -s http://127.0.0.1:8360/api/health
```

### 3. Optional Extras

**3D Waveform + CC MP4 Video Export** (requires `ffmpeg`, `numpy`, `pillow`):
```bash
pip install numpy pillow
# ensure `ffmpeg` is on PATH; click "Export Video" on any track in the UI
```

**Automatic WhisperX Lyric Sync** (optional separate venv to avoid PyTorch version conflicts):
```bash
python3 -m venv .venv-whisperx
./.venv-whisperx/bin/pip install whisperx
./spark-music-studio --whisperx-python ./.venv-whisperx/bin/python ...
```
You can also batch-sync existing tracks anytime:
```bash
./.venv-whisperx/bin/python sync_lyrics.py --all ./library
```

---

## Configuration (CLI Flags & Environment Variables)

| Flag | Environment Variable | Default | Purpose |
|---|---|---|---|
| `--host` | `MUSIC_STUDIO_HOST` | `0.0.0.0` | Listen address |
| `--port` | `MUSIC_STUDIO_PORT` | `8360` | Listen port |
| `--music-dir` | `MUSIC_STUDIO_DIR` | `./library` | Directory where generated tracks (`song.wav`, `meta.json`, `score.abc`, `sync.json`, `video.mp4`) are stored |
| `--engine` | `MUSIC_STUDIO_ENGINE` | `ace` | Default music backend (`ace` or `groova`) |
| `--ace-python` | `ACE_PYTHON` | auto (`.venv/bin/python` or `python3`) | Python executable with `acemusic` installed |
| `--ace-models` | `ACE_MODELS_DIR` | `./models/ace-music-flash` | Parent directory containing `dit/`, `decoder/`, and the LM weights subdir |
| `--lm-backend` | `ACE_LM_BACKEND` | `nanovllm` | ACE LM backend (`nanovllm`, `vllm`, or `pytorch`) |
| `--bits` | `ACE_BITS` | `4` | Quantization bits (`4`, `8`, or `0` to omit `--bits`) |
| `--lm-subdir` | `ACE_LM_SUBDIR` | `lm-int4` | LM weights folder name inside `--ace-models` |
| `--groova-python` | `GROOVA_PYTHON` | *(unset)* | Optional Python executable with `groova` + `torch` for the lower-VRAM [`groova-dit-fp8`](../groova-dit-fp8/) backend |
| `--groova-models` | `GROOVA_MODELS_DIR` | *(unset)* | Optional local `inclusionAI/GroovaMusic` weights directory |
| `--groova-repo` | `GROOVA_REPO` | *(unset)* | Optional path to local `GroovaMusic` source checkout |
| `--groova-script` | `GROOVA_SCRIPT` | auto (`../groova-dit-fp8/run_groova_fp8.py`) | Path to `run_groova_fp8.py` |
| `--whisperx-python` | `WHISPERX_PYTHON` | *(unset)* | Optional Python executable with `whisperx` for automatic lyric sync |

### Optional Lower-VRAM Backend: GroovaMusic FP8 (`--engine groova`)

On **8–12 GB Ada/Hopper/Blackwell GPUs** (RTX 4060/4070/5060/5070) where ACE Music v1 Flash streaming (~9.5–10.5 GiB co-resident) is tight, you can enable the optional [`../groova-dit-fp8/`](../groova-dit-fp8/) backend (~6.3 GiB loaded / ~7.5–8.0 GiB peak):

```bash
make -C ../groova-dit-fp8
./spark-music-studio \
  --engine groova \
  --groova-python ./.venv-groova/bin/python \
  --groova-models ./models/groova-music \
  --groova-repo ./groova-music
```

When both ACE and GroovaMusic are configured, an **Engine** dropdown appears automatically in the Create panel. *(Note: `groova-dit-fp8` is MIT licensed, while upstream `inclusionAI/GroovaMusic` weights are non-commercial research-only; ACE Music v1 Flash is Apache 2.0.)*
| `--video-python` | `VIDEO_PYTHON` | `python3` | Python executable with `numpy` and `Pillow` for MP4 export |
| `--scripts-dir` | `MUSIC_STUDIO_SCRIPTS_DIR` | *(binary dir / CWD)* | Optional directory containing `sync_lyrics.py` and `export_video.py` |
