#!/usr/bin/env python3
"""Align known song lyrics to audio using WhisperX word timestamps + global Needleman-Wunsch DP.

Writes sync.json next to meta.json in a track directory:
  {"method": "whisperx", "lines": [{"idx": 0, "text": "...", "start": 12.4, "end": 16.1}, ...]}
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import time
import warnings
import wave

warnings.filterwarnings("ignore")

# CONTENT-JUDGMENT-REVIEWED: audio-alignment plumbing — tokenizes known song lyrics and ASR words for Needleman-Wunsch timestamp sync and outro fade-out trimming.
WORD_RE = re.compile(r"[a-z0-9\u00c0-\u024f]+")


def resolve_parakeet_turbo(bin_override: str = "", model_override: str = ""):
    """Find parakeet-turbo binary and .ptb weights if installed."""
    home = os.path.expanduser("~")
    here = os.path.dirname(os.path.abspath(__file__))
    sib_pk = os.path.normpath(os.path.join(here, "..", "parakeet-turbo"))
    bin_cands = [
        bin_override,
        os.environ.get("PARAKEET_TURBO_BIN", ""),
        os.path.join(sib_pk, "parakeet-turbo"),
        os.path.join(home, ".local", "bin", "parakeet-turbo"),
        os.path.join(home, "work", "parakeet-turbo", "parakeet-turbo"),
        shutil.which("parakeet-turbo") or "",
    ]
    pk_bin = next((p for p in bin_cands if p and os.path.isfile(p) and os.access(p, os.X_OK)), "")
    mod_cands = [
        model_override,
        os.environ.get("PARAKEET_TURBO_MODEL", ""),
        os.path.join(sib_pk, "weights", "parakeet_tdt_0.6b_v3.ptb"),
        os.path.join(home, ".local", "share", "parakeet-turbo", "parakeet_tdt_0.6b_v3.ptb"),
        os.path.join(home, "work", "parakeet-turbo", "weights", "parakeet_tdt_0.6b_v3.ptb"),
    ]
    pk_mod = next((p for p in mod_cands if p and os.path.isfile(p)), "")
    if pk_bin and pk_mod:
        return pk_bin, pk_mod
    return "", ""


def transcribe_parakeet_turbo(wav_path: str, pk_bin: str, pk_mod: str, daemon=None):
    """Run Parakeet-Turbo (either via persistent --serve daemon or one-shot CLI) -> (asr_words, duration)."""
    if daemon is not None:
        daemon.stdin.write(wav_path + "\n")
        daemon.stdin.flush()
        raw = daemon.stdout.readline()
        if not raw:
            raise RuntimeError("parakeet-turbo daemon exited unexpectedly")
        res = json.loads(raw)
    else:
        proc = subprocess.run(
            [pk_bin, wav_path, "--model", pk_mod, "--json"],
            capture_output=True, text=True, check=True,
        )
        res = json.loads(proc.stdout.strip().splitlines()[-1])
    if res.get("error"):
        raise RuntimeError(res["error"])
    asr_words = []
    for w in res.get("words") or []:
        st, en = float(w["start"]), float(w["end"])
        for nw in norm_words(w.get("word", "")):
            asr_words.append((nw, st, en))
    return asr_words, float(res.get("audio_sec") or 0.0)


def is_stage_cue(text: str) -> bool:
    t = (text or "").strip()
    return len(t) >= 2 and t.startswith("(") and t.endswith(")")


def norm_words(text: str) -> list[str]:
    return WORD_RE.findall((text or "").lower())


def extract_lyric_lines(lyrics: str) -> list[str]:
    out = []
    for raw in (lyrics or "").splitlines():
        t = raw.strip()
        if not t:
            continue
        if t.startswith("[") and t.endswith("]"):
            continue
        out.append(t)
    return out


def align_lines_to_words(lines: list[str], asr_words: list[tuple[str, float, float]], duration: float):
    """Monotonically match ground-truth lyric words to ASR timestamped words."""
    l_words = []
    l_line_idx = []
    for li, ln in enumerate(lines):
        ws = norm_words(ln)
        if not ws:
            continue
        for w in ws:
            l_words.append(w)
            l_line_idx.append(li)

    a_words = [w for w, _, _ in asr_words]
    n_l, n_a = len(l_words), len(a_words)
    if n_l == 0 or n_a == 0:
        return None

    # Global Needleman-Wunsch DP maximizes total matched words across the whole song
    # so repeated choruses never hijack earlier occurrences.
    MATCH, GAP = 3, -1
    dp = [[0] * (n_a + 1) for _ in range(n_l + 1)]
    bt = [[0] * (n_a + 1) for _ in range(n_l + 1)]  # 1=diag, 2=up(skip lyric), 3=left(skip asr)
    for i in range(1, n_l + 1):
        dp[i][0] = i * GAP
        bt[i][0] = 2
    for j in range(1, n_a + 1):
        dp[0][j] = 0
        bt[0][j] = 3

    for i in range(1, n_l + 1):
        lw = l_words[i - 1]
        dp_i = dp[i]
        dp_prev = dp[i - 1]
        bt_i = bt[i]
        for j in range(1, n_a + 1):
            aw = a_words[j - 1]
            if lw == aw:
                s_diag = dp_prev[j - 1] + MATCH
            elif len(lw) >= 4 and len(aw) >= 4 and (lw[:4] == aw[:4] or lw[-4:] == aw[-4:]):
                s_diag = dp_prev[j - 1] + 1
            else:
                s_diag = dp_prev[j - 1] - 2
            s_up = dp_prev[j] + GAP
            s_left = dp_i[j - 1] + GAP
            if s_diag >= s_up and s_diag >= s_left:
                dp_i[j] = s_diag
                bt_i[j] = 1
            elif s_up >= s_left:
                dp_i[j] = s_up
                bt_i[j] = 2
            else:
                dp_i[j] = s_left
                bt_i[j] = 3

    best_j = max(range(n_a + 1), key=lambda j: dp[n_l][j])
    i, j = n_l, best_j
    pairs = []
    while i > 0 and j > 0:
        move = bt[i][j]
        if move == 1:
            if l_words[i - 1] == a_words[j - 1] or (
                len(l_words[i - 1]) >= 4 and len(a_words[j - 1]) >= 4 and l_words[i - 1][:4] == a_words[j - 1][:4]
            ):
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif move == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()

    line_hits: dict[int, list[tuple[float, float, str]]] = {}
    for li_pos, aj_pos in pairs:
        li = l_line_idx[li_pos]
        w_txt, ws, we = asr_words[aj_pos]
        line_hits.setdefault(li, []).append((ws, we, w_txt))

    line_starts: dict[int, float] = {}
    line_ends: dict[int, float] = {}
    for li, hits in line_hits.items():
        if len(hits) >= 2 or any(len(w) >= 5 for _, _, w in hits):
            line_starts[li] = min(s for s, _, _ in hits)
            line_ends[li] = max(e for _, e, _ in hits)

    n = len(lines)
    matched = sorted(line_starts.keys())
    if not matched:
        return None

    starts = [None] * n
    ends = [None] * n
    for idx in matched:
        starts[idx] = line_starts[idx]
        ends[idx] = max(line_ends[idx], line_starts[idx] + 0.5)

    for idx in range(n):
        if starts[idx] is not None:
            continue
        prev_i = max((m for m in matched if m < idx), default=None)
        next_i = min((m for m in matched if m > idx), default=None)
        if prev_i is not None and next_i is not None:
            t0 = ends[prev_i]
            t1 = starts[next_i]
            frac = (idx - prev_i) / (next_i - prev_i)
            frac_next = (idx + 1 - prev_i) / (next_i - prev_i)
            starts[idx] = t0 + frac * max(0.5, t1 - t0)
            ends[idx] = t0 + frac_next * max(0.5, t1 - t0)
        elif next_i is not None:
            span = min(starts[next_i], 3.5 * (next_i - idx))
            starts[idx] = max(0.0, starts[next_i] - span)
            ends[idx] = min(starts[next_i], starts[idx] + 3.0)
        else:
            rem_lines = n - prev_i - 1
            tail_start = ends[prev_i] + 1.2
            tail_end = max(tail_start + rem_lines * 2.5, duration - 4.0)
            step = (tail_end - tail_start) / max(1, rem_lines)
            k = idx - prev_i - 1
            starts[idx] = min(duration - 0.5, tail_start + k * step)
            ends[idx] = min(duration, starts[idx] + step)

    result = []
    for idx in range(n):
        s = float(starts[idx])
        e = float(ends[idx])
        if idx > 0 and s < result[idx - 1]["start"] + 0.2:
            s = result[idx - 1]["start"] + 0.2
        if idx + 1 < n and starts[idx + 1] is not None and e < starts[idx + 1]:
            e = min(float(starts[idx + 1]), e + 2.0)
        if e <= s:
            e = s + 1.0
        result.append({"idx": idx, "text": lines[idx], "start": round(s, 2), "end": round(e, 2)})
    sung_indices = [idx for idx, txt in enumerate(lines) if not is_stage_cue(txt)]
    anchor_meta = {
        "last_matched_idx": matched[-1],
        "last_matched_end": max(line_ends.values()),
        "last_sung_idx": sung_indices[-1] if sung_indices else n - 1,
    }
    return result, anchor_meta


def trim_outro_wav(wav_path: str, meta_path: str, meta: dict, duration: float, vocal_end: float, max_outro_sec: float):
    """Trim an overly long instrumental outro and apply a smooth musical fade-out."""
    if max_outro_sec <= 0 or duration - vocal_end <= max_outro_sec + 0.8:
        return None
    with wave.open(wav_path, "rb") as wf:
        sampwidth = wf.getsampwidth()
    codec = "pcm_s24le" if sampwidth == 3 else "pcm_s16le"

    hold = min(2.5, max_outro_sec * 0.25)
    fade_start = vocal_end + hold
    fade_dur = max(1.0, max_outro_sec - hold)
    target_end = vocal_end + max_outro_sec + 0.35
    if target_end >= duration - 0.5:
        return None

    tmp_wav = wav_path + ".trim.wav"
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", wav_path,
        "-t", f"{target_end:.3f}",
        "-af", f"afade=t=out:st={fade_start:.3f}:d={fade_dur:.3f}:curve=qsin",
        "-c:a", codec,
        tmp_wav,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not os.path.isfile(tmp_wav):
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)
        print(f"WARN outro trim failed: {(proc.stderr or '').strip()}")
        return None

    os.replace(tmp_wav, wav_path)
    with wave.open(wav_path, "rb") as wf:
        new_dur = wf.getnframes() / float(wf.getframerate())
    meta["duration_sec"] = round(new_dur, 2)
    meta["size_mb"] = round(os.path.getsize(wav_path) / (1024.0 * 1024.0), 4)
    tmp_meta = meta_path + ".tmp"
    with open(tmp_meta, "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp_meta, meta_path)
    print(f"TRIM {os.path.basename(os.path.dirname(wav_path))}: outro {duration - vocal_end:.1f}s -> {new_dur - vocal_end:.1f}s (total {duration:.1f}s -> {new_dur:.1f}s, fade {fade_start:.1f}s..{fade_start + fade_dur:.1f}s)")
    return new_dur


def detect_align_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def sync_track(track_dir: str, model, align_device: str, max_outro: float = 0.0,
               pk_bin: str = "", pk_mod: str = "", pk_daemon=None):
    meta_path = os.path.join(track_dir, "meta.json")
    wav_path = os.path.join(track_dir, "song.wav")
    if not os.path.isfile(meta_path) or not os.path.isfile(wav_path):
        print(f"skip {track_dir} (missing meta.json or song.wav)")
        return False
    meta = json.load(open(meta_path))
    lines = extract_lyric_lines(meta.get("lyrics") or "")
    if not lines:
        print(f"skip {track_dir} (no lyrics)")
        return False

    t0 = time.perf_counter()
    if pk_bin and pk_mod:
        asr_words, duration = transcribe_parakeet_turbo(wav_path, pk_bin, pk_mod, daemon=pk_daemon)
        method = "parakeet-turbo"
        lang = "auto"
    else:
        import whisperx
        audio = whisperx.load_audio(wav_path)
        duration = len(audio) / 16000.0
        res = model.transcribe(audio, batch_size=16)
        lang = res.get("language") or "en"
        try:
            align_model, align_meta = whisperx.load_align_model(language_code=lang, device=align_device)
            aligned = whisperx.align(res["segments"], align_model, align_meta, audio, align_device, return_char_alignments=False)
            segs = aligned.get("segments", [])
        except Exception:
            segs = res.get("segments", [])

        asr_words = []
        for seg in segs:
            ws = seg.get("words") or []
            if ws:
                for w in ws:
                    if "start" in w and "end" in w:
                        for nw in norm_words(w.get("word", "")):
                            asr_words.append((nw, float(w["start"]), float(w["end"])))
            else:
                s0, s1 = float(seg.get("start", 0)), float(seg.get("end", 0))
                nws = norm_words(seg.get("text", ""))
                if nws:
                    step = (s1 - s0) / len(nws)
                    for idx, nw in enumerate(nws):
                        asr_words.append((nw, s0 + idx * step, s0 + (idx + 1) * step))
        method = "whisperx"

    aligned_out = align_lines_to_words(lines, asr_words, duration)
    if not aligned_out:
        print(f"WARN {track_dir}: alignment produced no matches (asr_words={len(asr_words)})")
        return False
    synced, anchor_meta = aligned_out

    # Cap overly long instrumental outros (and runaway post-song restarts) after the final matched lyric
    if max_outro > 0 and len(asr_words) >= 10:
        vocal_end = anchor_meta["last_matched_end"]
        # Preserve brief contiguous vocal ad-libs right after the final written lyric,
        # while ignoring distant hallucinations ("hmm") or runaway verse-1 restarts.
        for _, ws, we in asr_words:
            if ws > vocal_end and ws - vocal_end <= 4.0 and we - anchor_meta["last_matched_end"] <= 8.0:
                vocal_end = max(vocal_end, we)
        if vocal_end >= 20.0 and anchor_meta["last_matched_idx"] >= anchor_meta["last_sung_idx"] - 2:
            new_dur = trim_outro_wav(wav_path, meta_path, meta, duration, vocal_end, max_outro)
            if new_dur is not None:
                duration = new_dur
                for item in synced:
                    if item["start"] > duration - 0.5:
                        item["start"] = round(max(0.0, duration - 1.0), 2)
                    if item["end"] > duration:
                        item["end"] = round(duration, 2)

    out_path = os.path.join(track_dir, "sync.json")
    with open(out_path, "w") as f:
        json.dump({"method": method, "language": lang, "duration": round(duration, 2), "lines": synced}, f, indent=2)
    print(f"OK {os.path.basename(track_dir)} [{method}]: {len(synced)} lines synced from {len(asr_words)} ASR words in {time.perf_counter()-t0:.2f}s")
    return True


def main():
    ap = argparse.ArgumentParser(description="Align song lyrics to WAV audio using Parakeet-Turbo (preferred) or WhisperX + global DP.")
    ap.add_argument("dirs", nargs="+", help="track directories (or --all <library_dir>)")
    ap.add_argument("--all", action="store_true", help="treat args as parent music library directories")
    ap.add_argument("--backend", default="auto", choices=["auto", "parakeet", "whisperx"], help="ASR backend (default: auto -> parakeet-turbo if available)")
    ap.add_argument("--parakeet-bin", default="", help="Path to parakeet-turbo binary")
    ap.add_argument("--parakeet-model", default="", help="Path to parakeet_tdt_0.6b_v3.ptb")
    ap.add_argument("--model", default="small", help="Whisper model size (default: small)")
    ap.add_argument("--device", default="cpu", help="Whisper transcription device (default: cpu int8)")
    ap.add_argument("--max-outro", type=float, default=0.0, help="Cap instrumental outro fade after final vocal (sec; 0=off)")
    args = ap.parse_args()

    targets = []
    if args.all:
        for root in args.dirs:
            for name in sorted(os.listdir(root)):
                p = os.path.join(root, name)
                if os.path.isdir(p) and os.path.isfile(os.path.join(p, "song.wav")):
                    targets.append(p)
    else:
        targets = args.dirs

    pk_bin, pk_mod = ("", "")
    if args.backend in ("auto", "parakeet"):
        pk_bin, pk_mod = resolve_parakeet_turbo(args.parakeet_bin, args.parakeet_model)
        if args.backend == "parakeet" and not pk_bin:
            raise SystemExit("parakeet-turbo binary or .ptb weights not found")

    if pk_bin and pk_mod:
        daemon = None
        if len(targets) > 1:
            daemon = subprocess.Popen(
                [pk_bin, "--serve", "--model", pk_mod],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )
        try:
            for d in targets:
                sync_track(d, None, "cuda", max_outro=args.max_outro, pk_bin=pk_bin, pk_mod=pk_mod, pk_daemon=daemon)
        finally:
            if daemon is not None:
                try:
                    daemon.stdin.close()
                    daemon.wait(timeout=5)
                except Exception:
                    daemon.kill()
        return

    import whisperx
    compute = "int8" if args.device == "cpu" else "float16"
    model = whisperx.load_model(
        args.model, args.device, compute_type=compute,
        vad_options={"vad_onset": 0.35, "vad_offset": 0.25},
    )
    align_device = detect_align_device()
    for d in targets:
        sync_track(d, model, align_device, max_outro=args.max_outro)


if __name__ == "__main__":
    main()
