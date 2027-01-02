#!/usr/bin/env python3
"""Persistent resident ACE Music v1 Flash worker for Spark Music Studio.

Keeps the LM (nanovllm INT4 CUDA Graph) + DiT + 48 kHz decoder resident in GPU memory
across songs so each subsequent track starts in <1s instead of ~65s cold-load.
Reads one JSON job per line on stdin, streams progress logs on stderr, writes one
JSON result line per job on stdout, and exits cleanly (freeing 100% VRAM) when stdin closes.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Auto-enable sibling ../ace-turbo (or ACE_TURBO_DIR) if libace_turbo.so is built.
_has_turbo = False
if os.environ.get("ACE_TURBO", "").lower() not in ("0", "false", "off"):
    _turbo_dir = Path(
        os.environ.get("ACE_TURBO_DIR")
        or (Path(__file__).resolve().parent.parent / "ace-turbo")
    )
    if (_turbo_dir / "libace_turbo.so").is_file():
        _has_turbo = True
        os.environ.setdefault("ACE_TURBO", "1")
        _td = str(_turbo_dir)
        _pp = os.environ.get("PYTHONPATH", "")
        if _td not in _pp.split(os.pathsep):
            os.environ["PYTHONPATH"] = f"{_td}{os.pathsep}{_pp}" if _pp else _td

# Single-GPU NVIDIA anti-thrash & residency policy:
# On high-VRAM GPUs (>=16 GiB), keep DiT + Decoder GPU-resident (avoiding 28x/song
# weight parking & 4 GiB allocator caps and enabling DiT CUDA Graphs) while still
# parking the one-shot 2.8 GiB text encoders and pausing the LM during DiT windows.
if "ACEMUSIC_LOW_VRAM" not in os.environ:
    _high_vram = False
    try:
        import torch as _torch
        if _torch.cuda.is_available():
            _high_vram = _torch.cuda.get_device_properties(0).total_memory >= 16 * (1024 ** 3)
    except Exception:
        pass
    if _high_vram and _has_turbo:
        os.environ["ACEMUSIC_LOW_VRAM"] = "0"
        os.environ.setdefault("ACEMUSIC_PARK_ENCODERS", "1")
        os.environ.setdefault("ACE_TURBO_PAUSE_LM", "1")
    else:
        os.environ["ACEMUSIC_LOW_VRAM"] = "1"

import numpy as np

from acemusic import reference
from acemusic.audio_output import committed_pcm, write_wav
from acemusic.backend import add_model_arguments, worker_commands
from acemusic.host.encoding import utf8_streams
from acemusic.host.logging_setup import configure, get_logger
from acemusic.options import validate_options
from acemusic.pipeline import Pipeline
from acemusic.session import Session
from acemusic.timeline import SAMPLE_RATE

log = get_logger("ace_worker")


def prepare_style_reference(ref_wav: Path, models_dir: Path, out_dir: Path) -> str:
    """Prepare (or reuse cached) 20s reference-style.npz from a library track and copy into out_dir."""
    cache_npz = ref_wav.parent / reference.file_name("style")
    if not cache_npz.is_file():
        print("Preparing 20s style reference clip (song_encoder)...", file=sys.stderr, flush=True)
        with tempfile.TemporaryDirectory(prefix="ace_styleref_") as tmp:
            tmp_dir = Path(tmp)
            full_f32 = tmp_dir / "full.f32"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(ref_wav), "-ac", "2", "-ar", str(SAMPLE_RATE),
                    "-f", "f32le", str(full_f32),
                ],
                check=True,
            )
            pcm = np.fromfile(full_f32, dtype="<f4").reshape(-1, 2)
            begin, end = reference.window(pcm, "style")
            passage = reference.clip(pcm, begin, end)
            clip_f32 = tmp_dir / "passage.f32"
            passage.astype("<f4").tofile(clip_f32)
            text_json = tmp_dir / "text.json"
            text_json.write_text(json.dumps({"caption": "", "lyrics": ""}), encoding="utf-8")
            enc_npz = tmp_dir / "enc.npz"
            proc = subprocess.run(
                [
                    sys.executable, "-m", "acemusic.backend.song_encoder",
                    "--backend", "pytorch",
                    "--audio", str(clip_f32),
                    "--encoder", str(models_dir / "audio-encoder"),
                    "--decoder", str(models_dir / "decoder"),
                    "--lm", str(models_dir / "lm"),
                    "--text", str(text_json),
                    "--out", str(enc_npz),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                msg = (proc.stderr or proc.stdout or "").strip()
                raise RuntimeError(f"style reference encoding failed (rc={proc.returncode}): {msg[-500:]}")
            with np.load(enc_npz) as enc:
                latent = enc["latent"]
                tokens = enc["tokens"]
                first = int(enc["first"])
            n = (min(len(tokens), len(latent)) // 2) * 2
            reference.save(
                cache_npz,
                "style",
                latent[:n],
                tokens[:n],
                first,
                {"start": round(begin / SAMPLE_RATE, 2), "end": round(end / SAMPLE_RATE, 2)},
            )
    else:
        print("Reusing cached 20s style reference clip...", file=sys.stderr, flush=True)
    dst = out_dir / reference.file_name("style")
    shutil.copy2(cache_npz, dst)
    return hashlib.md5(str(ref_wav).encode("utf-8")).hexdigest()


def run_one(pipeline: Pipeline, req: dict, models_dir: Path | None = None) -> dict:
    out_dir = Path(req["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    score_text = None
    score_path = req.get("score") or ""
    if score_path:
        p = Path(score_path)
        if p.is_file():
            score_text = p.read_text(encoding="utf-8")

    dur = req.get("duration")
    if dur is not None and float(dur) <= 0:
        dur = None
    seed = req.get("seed")
    if seed is not None and int(seed) <= 0:
        seed = None

    opt_dict = dict(
        caption=req["caption"],
        lyrics=req.get("lyrics") or "",
        seed=seed,
        duration=dur,
        abc=bool(req.get("abc", True)) if not score_text else False,
        music=True,
        score=score_text,
        cfg_scale=1,
        fixed_window=True,
        streaming=True,
    )

    # v0.5.0 musical plan & audio controls
    if req.get("bpm") and float(req["bpm"]) > 0:
        opt_dict["bpm"] = float(req["bpm"])
    if req.get("keyscale"):
        opt_dict["keyscale"] = str(req["keyscale"]).strip()
    if req.get("timesignature"):
        opt_dict["timesignature"] = str(req["timesignature"]).strip()
    if req.get("language"):
        opt_dict["language"] = str(req["language"]).strip().lower()
    if req.get("sampler") in ("euler", "ab3", "midpoint"):
        opt_dict["sampler"] = req["sampler"]
    if req.get("hissyfilter") and float(req["hissyfilter"]) > 0:
        opt_dict["hissyfilter"] = float(req["hissyfilter"])

    # v0.5.0 ABC score remix controls (only active when a score is provided)
    if score_text:
        if req.get("score_semitones"):
            opt_dict["score_semitones"] = int(req["score_semitones"])
        if req.get("score_octaves"):
            opt_dict["score_octaves"] = int(req["score_octaves"])
        if req.get("score_bpm") and float(req["score_bpm"]) > 0:
            opt_dict["score_bpm"] = float(req["score_bpm"])
        elif req.get("score_speed") and float(req["score_speed"]) > 0 and float(req["score_speed"]) != 1.0:
            opt_dict["score_speed"] = float(req["score_speed"])
        if req.get("score_chords") is False:
            opt_dict["score_chords"] = False
        if req.get("score_instrumental") is True:
            opt_dict["score_instrumental"] = True

    # v0.5.0 Style Reference from a library track
    style_ref_wav = req.get("style_ref_wav") or ""
    if style_ref_wav:
        ref_path = Path(style_ref_wav)
        if not ref_path.is_file():
            raise FileNotFoundError(f"style reference audio not found: {ref_path}")
        if models_dir is None:
            raise ValueError("models directory not configured for style reference encoding")
        ref_id = prepare_style_reference(ref_path, models_dir, out_dir)
        opt_dict["style"] = ref_id
        opt_dict["style_slot"] = True

    options = validate_options(opt_dict)
    session = Session(out_dir, options)
    pipeline.run(session)
    if session.status != "complete":
        error = next((e.get("message", "") for e in reversed(session.events) if e.get("event") == "error"), "")
        raise RuntimeError(f"generation {session.status}: {error}")

    audio = committed_pcm(session.pcm)
    if not len(audio):
        raise ValueError("empty generated audio")
    dst_wav = out_dir / "song.wav"
    write_wav(audio, dst_wav)
    sess_wav = session.directory / "music.wav"
    try:
        if sess_wav.exists():
            sess_wav.unlink()
        os.link(dst_wav, sess_wav)
    except OSError:
        shutil.copy2(dst_wav, sess_wav)

    # Save ABC score (including transposed/retimed score) for future melody-preserving remixes
    if options.get("score"):
        (out_dir / "score.abc").write_text(str(options["score"]).strip() + "\n", encoding="utf-8")
    else:
        last_abc = ""
        for ev in session.events:
            if ev.get("event") == "abc" and ev.get("text"):
                last_abc = ev["text"]
        if last_abc.strip():
            (out_dir / "score.abc").write_text(last_abc.strip() + "\n", encoding="utf-8")

    dur_s = len(audio) / float(SAMPLE_RATE)
    print(f"saved {dst_wav} ({dur_s:.1f}s)", file=sys.stderr, flush=True)
    return {"ok": True, "wav": str(dst_wav), "duration": round(dur_s, 2)}


def main():
    utf8_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    models_dir = (args.models or (args.dit.parent if args.dit else None))
    if models_dir is not None:
        models_dir = models_dir.resolve()

    configure("cli")
    log_dir = Path(tempfile.mkdtemp(prefix="ace_worker_logs_"))
    print("Loading ACE Music v1 Flash into GPU memory...", file=sys.stderr, flush=True)
    pipeline = Pipeline(worker_commands(args), log_dir, staged=args.staged, quiet=args.quiet)
    if os.environ.get("ACE_TURBO_PAUSE_LM") == "1":
        pipeline.pause_lm = True
    print("ACE_WORKER_READY", file=sys.stderr, flush=True)

    try:
        for raw in sys.stdin:
            raw = raw.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
                res = run_one(pipeline, req, models_dir=models_dir)
            except Exception as exc:
                res = {"ok": False, "error": str(exc)}
            print(json.dumps(res, ensure_ascii=False), flush=True)
    finally:
        print("Releasing ACE Music v1 Flash GPU memory...", file=sys.stderr, flush=True)
        pipeline.close()


if __name__ == "__main__":
    main()
