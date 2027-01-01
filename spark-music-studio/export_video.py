#!/usr/bin/env python3
"""Render a shareable 720p 30fps MP4 with a 3D perspective receding spectrum terrain
and synced closed-caption lyrics (both burned-in CC and embedded mov_text SRT track).

Usage:
  python3 export_video.py <track_dir>
Outputs:
  <track_dir>/video.mp4  (and <track_dir>/captions.srt when sync.json is present)
"""
import json
import math
import os
import subprocess
import sys
import time
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
FPS = 30
BANDS = 64
DEPTH = 22


def find_font(bold=False, size=28):
    cands = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ]
    )
    for p in cands:
        if os.path.isfile(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def load_wav_mono(wav_path: str):
    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 3:
        a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        vals = a[:, 0].astype(np.int32) | (a[:, 1].astype(np.int32) << 8) | (a[:, 2].astype(np.int32) << 16)
        vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
        data = vals.astype(np.float32) / 8388608.0
    else:
        data = np.frombuffer(raw, dtype=np.float32)
    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)
    return data, sr, len(data) / float(sr)


def compute_fft_frames(mono: np.ndarray, sr: int, n_frames: int):
    """Compute [n_frames, BANDS] normalized log-spaced FFT magnitudes."""
    fft_size = 2048
    hop = sr / float(FPS)
    win = np.hanning(fft_size).astype(np.float32)
    freqs = np.fft.rfftfreq(fft_size, 1.0 / sr)
    edges = np.geomspace(40.0, min(14000.0, sr * 0.48), BANDS + 1)
    bin_ranges = []
    for i in range(BANDS):
        idx = np.where((freqs >= edges[i]) & (freqs < edges[i + 1]))[0]
        if len(idx) == 0:
            lo = int(np.searchsorted(freqs, edges[i]))
            idx = np.array([min(lo, len(freqs) - 1)])
        bin_ranges.append(idx)

    spec = np.zeros((n_frames, BANDS), dtype=np.float32)
    pad = np.pad(mono, (0, fft_size))
    for f in range(n_frames):
        pos = int(f * hop)
        chunk = pad[pos : pos + fft_size] * win
        mag = np.abs(np.fft.rfft(chunk))
        for b, idx in enumerate(bin_ranges):
            spec[f, b] = mag[idx].mean()

    spec = np.log1p(spec * 2.2)
    p98 = float(np.percentile(spec, 98.5)) or 1.0
    spec = np.clip(spec / p98, 0.0, 1.25)
    for f in range(1, n_frames):
        spec[f] = 0.62 * spec[f] + 0.38 * spec[f - 1]
    return spec


def fmt_srt_time(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    h = ms // 3600000
    ms %= 3600000
    m = ms // 60000
    ms %= 60000
    s = ms // 1000
    ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(lines: list[dict], srt_path: str):
    with open(srt_path, "w", encoding="utf-8") as f:
        for i, ln in enumerate(lines, 1):
            f.write(f"{i}\n{fmt_srt_time(ln['start'])} --> {fmt_srt_time(ln['end'])}\n{ln['text']}\n\n")


def make_backdrop():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = (xx - W * 0.5) / (W * 0.55)
    dy = (yy - H * 0.44) / (H * 0.55)
    r = np.clip(np.sqrt(dx * dx + dy * dy), 0.0, 1.4)
    glow = np.exp(-r * r * 1.8)
    bg = np.zeros((H, W, 3), dtype=np.uint8)
    bg[:, :, 0] = np.clip(10 + glow * 32, 0, 255).astype(np.uint8)
    bg[:, :, 1] = np.clip(10 + glow * 16, 0, 255).astype(np.uint8)
    bg[:, :, 2] = np.clip(16 + glow * 44, 0, 255).astype(np.uint8)
    return Image.fromarray(bg, mode="RGB")


def lerp_color(c1, c2, t):
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def wrap_text(draw, text, font, max_w):
    words = text.split()
    if not words:
        return []
    out, cur = [], words[0]
    for w in words[1:]:
        test = cur + " " + w
        if draw.textlength(test, font=font) <= max_w:
            cur = test
        else:
            out.append(cur)
            cur = w
    out.append(cur)
    return out


def render_video(track_dir: str):
    t0 = time.perf_counter()
    wav_path = os.path.join(track_dir, "song.wav")
    meta_path = os.path.join(track_dir, "meta.json")
    sync_path = os.path.join(track_dir, "sync.json")
    out_mp4 = os.path.join(track_dir, "video.mp4")
    tmp_mp4 = os.path.join(track_dir, "video.tmp.mp4")
    srt_path = os.path.join(track_dir, "captions.srt")

    meta = json.load(open(meta_path)) if os.path.isfile(meta_path) else {}
    title = meta.get("title") or os.path.basename(track_dir)
    engine = meta.get("engine") or "Spark Music Studio"

    mono, sr, duration = load_wav_mono(wav_path)
    n_frames = int(math.ceil(duration * FPS))
    spec = compute_fft_frames(mono, sr, n_frames)

    sync_lines = []
    if os.path.isfile(sync_path):
        sync_lines = json.load(open(sync_path)).get("lines") or []
    if sync_lines:
        write_srt(sync_lines, srt_path)

    base_img = make_backdrop()
    draw0 = ImageDraw.Draw(base_img)
    f_title = find_font(bold=True, size=34)
    f_sub = find_font(bold=False, size=17)
    f_cc = find_font(bold=True, size=30)
    f_cc_next = find_font(bold=False, size=20)

    tw = draw0.textlength(title, font=f_title)
    draw0.text(((W - tw) / 2, 26), title, font=f_title, fill=(244, 244, 250))
    sub = f"Spark Music Studio  ·  {engine}  ·  48 kHz Stereo"
    sw = draw0.textlength(sub, font=f_sub)
    draw0.text(((W - sw) / 2, 68), sub, font=f_sub, fill=(148, 148, 172))

    def build_ffmpeg(vcodec_args):
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS), "-i", "-",
            "-i", wav_path,
        ]
        if sync_lines:
            cmd += ["-i", srt_path]
        cmd += ["-map", "0:v:0", "-map", "1:a:0"]
        if sync_lines:
            cmd += ["-map", "2:s:0", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng"]
        cmd += vcodec_args + [
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "256k",
            "-movflags", "+faststart",
            tmp_mp4,
        ]
        return cmd

    nvenc_ok = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=64x64:d=0.1", "-c:v", "h264_nvenc", "-f", "null", "-"],
        capture_output=True,
    ).returncode == 0
    vcodec = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21"] if nvenc_ok else ["-c:v", "libx264", "-preset", "fast", "-crf", "20"]
    proc = subprocess.Popen(build_ffmpeg(vcodec), stdin=subprocess.PIPE)

    horizon_y = 225.0
    front_y = 515.0
    c_front = (255, 77, 121)
    c_mid = (255, 140, 66)
    c_back = (99, 102, 241)
    xs_norm = np.linspace(-1.0, 1.0, BANDS, dtype=np.float32)

    sync_idx = 0
    for f in range(n_frames):
        img = base_img.copy()
        draw = ImageDraw.Draw(img, "RGBA")

        prev_pts = None
        for z in range(DEPTH - 1, -1, -1):
            src_f = max(0, f - z * 2)
            row = spec[src_f]
            depth_t = z / float(DEPTH - 1)
            persp = 1.0 / (1.0 + z * 0.16)
            base_y = horizon_y + (front_y - horizon_y) * (1.0 - depth_t) ** 1.18
            half_w = (W * 0.46) * (0.28 + 0.72 * persp)
            amp_scale = 170.0 * persp

            if depth_t < 0.45:
                col = lerp_color(c_front, c_mid, depth_t / 0.45)
            else:
                col = lerp_color(c_mid, c_back, (depth_t - 0.45) / 0.55)
            alpha = int(255 * (1.0 - depth_t * 0.76))

            pts = []
            for b in range(BANDS):
                x = W * 0.5 + xs_norm[b] * half_w
                taper = math.sin(math.pi * (b + 0.5) / BANDS) ** 0.35
                y = base_y - float(row[b]) * amp_scale * taper
                pts.append((x, y))

            poly = [(pts[0][0], base_y + 12)] + pts + [(pts[-1][0], base_y + 12)]
            fill_a = int(175 * (1.0 - depth_t * 0.5))
            draw.polygon(poly, fill=(14, 12, 24, fill_a))

            lw = 3 if z == 0 else (2 if z < 5 else 1)
            draw.line(pts, fill=(col[0], col[1], col[2], alpha), width=lw)

            if prev_pts is not None and z < DEPTH - 1:
                rib_a = int(alpha * 0.35)
                for b in range(0, BANDS, 8):
                    draw.line([prev_pts[b], pts[b]], fill=(col[0], col[1], col[2], rib_a), width=1)
            prev_pts = pts

        t_sec = f / float(FPS)
        while sync_idx + 1 < len(sync_lines) and t_sec >= sync_lines[sync_idx + 1]["start"]:
            sync_idx += 1
        cur_txt = ""
        nxt_txt = ""
        if sync_lines and sync_idx < len(sync_lines):
            cur = sync_lines[sync_idx]
            if cur["start"] - 0.15 <= t_sec <= cur["end"] + 0.4:
                cur_txt = cur["text"]
            if sync_idx + 1 < len(sync_lines):
                nxt = sync_lines[sync_idx + 1]
                if nxt["start"] - t_sec <= 6.0:
                    nxt_txt = nxt["text"]

        if cur_txt or nxt_txt:
            pill_y0, pill_y1 = 562, 686
            draw.rounded_rectangle([(84, pill_y0), (W - 84, pill_y1)], radius=16, fill=(10, 10, 16, 195), outline=(255, 77, 121, 90), width=1)
            if cur_txt:
                wrapped = wrap_text(draw, cur_txt, f_cc, W - 220)[:2]
                y_pos = pill_y0 + (18 if nxt_txt and len(wrapped) == 1 else 14)
                for ln in wrapped:
                    lw_px = draw.textlength(ln, font=f_cc)
                    draw.text(((W - lw_px) / 2 + 1, y_pos + 1), ln, font=f_cc, fill=(0, 0, 0, 220))
                    draw.text(((W - lw_px) / 2, y_pos), ln, font=f_cc, fill=(255, 255, 255, 255))
                    y_pos += 36
            if nxt_txt:
                w2 = wrap_text(draw, nxt_txt, f_cc_next, W - 240)[:1]
                for ln in w2:
                    lw_px = draw.textlength(ln, font=f_cc_next)
                    draw.text(((W - lw_px) / 2, pill_y1 - 36), ln, font=f_cc_next, fill=(165, 165, 190, 210))

        prog_w = int((W - 160) * min(1.0, t_sec / max(1.0, duration)))
        draw.rectangle([(80, H - 14), (W - 80, H - 11)], fill=(45, 45, 62, 180))
        if prog_w > 0:
            draw.rectangle([(80, H - 14), (80 + prog_w, H - 11)], fill=(255, 77, 121, 255))

        proc.stdin.write(img.tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with rc={rc}")
    os.replace(tmp_mp4, out_mp4)
    sz_mb = os.path.getsize(out_mp4) / (1024 * 1024)
    print(f"OK {os.path.basename(track_dir)}: rendered {out_mp4} ({sz_mb:.1f} MB, {duration:.1f}s) in {time.perf_counter()-t0:.1f}s (nvenc={nvenc_ok})", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: export_video.py <track_dir>")
    render_video(sys.argv[1])
