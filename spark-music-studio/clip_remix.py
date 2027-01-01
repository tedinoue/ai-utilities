#!/usr/bin/env python3
"""Extend or re-render an uploaded audio clip using ACE Music v1 Flash's audio encoder.

Modes:
  - extend   : keeps the uploaded clip up to --at seconds (default: full clip) and continues
               generating the rest of the song in the requested style/lyrics.
  - rerender : encodes the clip's melody/harmony/timing into Flash music tokens and re-renders
               the entire track in the requested style/vocals/instrumentation.
"""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

from acemusic.audio_output import committed_pcm, write_wav
from acemusic.backend import add_model_arguments, worker_commands
from acemusic.cover.encoded import describe, encoded_state
from acemusic.host.encoding import utf8_streams
from acemusic.host.logging_setup import configure, get_logger
from acemusic.options import validate_options
from acemusic.pipeline import Pipeline
from acemusic.session import Session
from acemusic.timeline import FRAME_RATE, SAMPLE_RATE, SAMPLES_PER_FRAME

log = get_logger("clip_remix")


def decode_to_f32(audio_path: Path, dst_f32: Path) -> int:
    """Decode any audio file to 48 kHz stereo little-endian float32 PCM. Returns sample count."""
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(audio_path),
        "-ac", "2", "-ar", str(SAMPLE_RATE),
        "-f", "f32le", str(dst_f32),
    ]
    subprocess.run(cmd, check=True)
    n_bytes = dst_f32.stat().st_size
    if n_bytes < 8:
        raise ValueError("Uploaded audio clip is empty or unreadable")
    return n_bytes // 8


def encode_clip(audio_f32: Path, cache_npz: Path, models_dir: Path, caption: str, lyrics: str, work_dir: Path):
    """Run acemusic.backend.song_encoder (or reuse cached encoded.npz for this clip+text)."""
    if cache_npz.is_file():
        print("Reusing cached audio encoding...", flush=True)
        return np.load(cache_npz)

    print("Encoding audio clip into Flash latent & music tokens...", flush=True)
    text_json = work_dir / "encode_text.json"
    text_json.write_text(json.dumps({"caption": caption, "lyrics": lyrics}, ensure_ascii=False), encoding="utf-8")

    cmd = [
        sys.executable, "-m", "acemusic.backend.song_encoder",
        "--backend", "pytorch",
        "--audio", str(audio_f32),
        "--encoder", str(models_dir / "audio-encoder"),
        "--decoder", str(models_dir / "decoder"),
        "--lm", str(models_dir / "lm"),
        "--text", str(text_json),
        "--out", str(cache_npz),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"song_encoder failed (rc={proc.returncode}): {msg[-600:]}")
    return np.load(cache_npz)


def main():
    utf8_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--audio", type=Path, required=True, help="Source audio clip (WAV/MP3/FLAC/M4A)")
    parser.add_argument("--mode", choices=("extend", "rerender"), default="extend")
    parser.add_argument("--at", type=float, default=None, help="Cut point in seconds for extend (default: full clip)")
    parser.add_argument("--strength", type=float, default=None, help="Variation strength (0..1) for rerender")
    parser.add_argument("--caption", required=True)
    parser.add_argument("--lyrics", default="")
    parser.add_argument("--duration", type=float, default=None, help="Target total duration in seconds")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--whole-song", action="store_true")
    args = parser.parse_args()

    configure("clip_remix")
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = (args.models or args.dit.parent).resolve()

    seed = args.seed if args.seed and args.seed > 0 else random.randint(1, 2_000_000_000)

    # 1. Decode source clip to 48 kHz stereo float32
    src_f32 = out_dir / "source_clip.f32"
    n_samples = decode_to_f32(args.audio, src_f32)
    clip_sec = n_samples / float(SAMPLE_RATE)
    print(f"Loaded audio clip ({clip_sec:.1f}s) for {args.mode}...", flush=True)

    # Trim PCM to an even frame boundary so Session.fork/rerender invariants hold cleanly
    even_frames = (n_samples // SAMPLES_PER_FRAME) // 2 * 2
    if even_frames < 2:
        raise ValueError("Audio clip is too short (minimum ~1 second)")
    usable_samples = even_frames * SAMPLES_PER_FRAME
    if usable_samples < n_samples:
        with src_f32.open("r+b") as f:
            f.truncate(usable_samples * 8)
        n_samples = usable_samples
        clip_sec = n_samples / float(SAMPLE_RATE)

    # 2. Encode audio clip (cached per audio content hash + caption/lyrics)
    h = hashlib.sha256()
    h.update(args.audio.read_bytes())
    h.update(args.caption.encode("utf-8"))
    h.update(args.lyrics.encode("utf-8"))
    cache_dir = args.audio.parent / ".encoded_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_npz = cache_dir / f"{h.hexdigest()[:16]}.npz"

    enc = encode_clip(src_f32, cache_npz, models_dir, args.caption, args.lyrics, out_dir)
    latent = enc["latent"]
    tokens = enc["tokens"]
    first = int(enc["first"])

    # Align PCM samples and token/latent frame count
    n_frames = min(len(tokens), len(latent), n_samples // SAMPLES_PER_FRAME)
    n_frames = (n_frames // 2) * 2
    tokens = tokens[:n_frames]
    latent = latent[:n_frames]
    aligned_samples = n_frames * SAMPLES_PER_FRAME
    if aligned_samples < n_samples:
        with src_f32.open("r+b") as f:
            f.truncate(aligned_samples * 8)
        n_samples = aligned_samples
        clip_sec = n_samples / float(SAMPLE_RATE)

    # 3. Build source Session representing the encoded clip
    src_root = out_dir / "_source"
    src_root.mkdir(parents=True, exist_ok=True)
    base_opts = validate_options(
        dict(
            caption=args.caption,
            lyrics=args.lyrics,
            seed=seed,
            duration=None,
            abc=False,
            music=True,
            cfg_scale=1,
            fixed_window=True,
            streaming=not args.whole_song,
        )
    )
    source = Session(src_root, base_opts)
    pcm_data = np.fromfile(src_f32, dtype="<f4").reshape(-1, 2)
    source.append(0, pcm_data, retained=True)
    source.timeline.committed = len(pcm_data)
    source.timeline.latent = latent.copy()
    state = encoded_state(tokens, first)
    source.state = describe(state, base_opts)
    source.status = "complete"
    source.save()

    # 4. Fork (extend) or rerender (audio-to-audio remix)
    if args.mode == "extend":
        cut_sec = clip_sec if args.at is None or args.at <= 0 or args.at > clip_sec else float(args.at)
        if args.duration and args.duration > cut_sec + 5.0:
            target_dur = min(600.0, float(args.duration))
        else:
            # Default: extend by at least +60s past the cut point so Auto actually extends the song!
            target_dur = min(600.0, max(cut_sec + 60.0, 90.0))
        overrides = {"duration": target_dur}
        print(f"Extending song from {cut_sec:.1f}s to ~{target_dur:.0f}s...", flush=True)
        branch = source.fork(out_dir, seed, cut_sec, overrides=overrides)
    else:
        print("Re-rendering audio from clip tokens...", flush=True)
        branch = source.rerender(out_dir, seed, strength=args.strength)

    # 5. Run ACE Flash pipeline on the forked/rerendered branch
    pipeline = Pipeline(worker_commands(args), branch.directory / "logs", staged=args.staged, quiet=args.quiet)
    try:
        pipeline.run(branch)
    finally:
        pipeline.close()

    if branch.status != "complete":
        error = next((e["message"] for e in reversed(branch.events) if e["event"] == "error"), "")
        raise RuntimeError(f"clip {args.mode} {branch.status}: {error} (logs: {branch.directory})")

    audio = committed_pcm(branch.pcm)
    if not len(audio):
        raise ValueError("empty generated audio")
    write_wav(audio, branch.directory / "music.wav")
    write_wav(audio, out_dir / "song.wav")
    print(f"saved {out_dir / 'song.wav'} ({len(audio) / SAMPLE_RATE:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
