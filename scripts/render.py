"""Sub-pixel float32 GTA VI loading screen renderer with GPU hardware encoding (NVENC/AMF/QSV) & multi-threaded compositing."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from scripts.auto_match import match_custom_folder
from scripts.gfx_parser import discover_gfx_map, parse_gfx_scene

BG_RGB = np.array([32.0, 32.0, 44.0], dtype=np.float32) / 255.0
_CACHED_ENCODER: Optional[str] = None


def ensure_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError(
            "ffmpeg / ffprobe not found in PATH. Install FFmpeg and add its bin/ folder to PATH."
        )


def detect_video_encoder(force_cpu: bool = False) -> str:
    """Auto-detect fastest available H.264 encoder: NVENC (NVIDIA) -> AMF (AMD) -> QSV (Intel) -> libx264 (CPU)."""
    global _CACHED_ENCODER
    if force_cpu:
        return "libx264"
    if _CACHED_ENCODER is not None:
        return _CACHED_ENCODER

    for enc in ("h264_nvenc", "h264_amf", "h264_qsv"):
        res = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.05:r=30",
                "-c:v", enc, "-pix_fmt", "yuv420p", "-f", "null", "-",
            ],
            capture_output=True, text=True,
        )
        if res.returncode == 0:
            _CACHED_ENCODER = enc
            return enc

    _CACHED_ENCODER = "libx264"
    return _CACHED_ENCODER


def smooth_linear_tracks(frames: List[Dict[int, dict]], depth_objs: Dict[int, dict]) -> None:
    """Remove +/-0.05 px SWF twip quantization wobble on linear tracks (max residual < 0.25 px)."""
    n = len(frames)
    if n < 3:
        return
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    for dep, obj in sorted(depth_objs.items()):
        if obj["kind"] != "bmp":
            continue
        if not all(dep in f for f in frames):
            continue
        mats = np.array([f[dep]["mat"] for f in frames], dtype=np.float64)
        fitted = np.empty_like(mats)
        max_pos_err = 0.0
        for col in range(6):
            k, b = np.polyfit(t, mats[:, col], 1)
            fitted[:, col] = k * t + b
            if col in (4, 5):
                max_pos_err = max(max_pos_err, float(np.max(np.abs(mats[:, col] - fitted[:, col]))))
        if max_pos_err < 0.25:
            for i in range(n):
                frames[i][dep]["mat"] = tuple(float(x) for x in fitted[i])


def load_premul_rgba(
    path: str,
    target_wh: Optional[Tuple[int, int]] = None,
    orig_aspect: Optional[float] = None,
) -> np.ndarray:
    im = Image.open(path).convert("RGBA")
    if target_wh is not None:
        tw, th = target_wh
        src_ar = im.width / max(1.0, float(im.height))
        ref_ar = orig_aspect if orig_aspect else (tw / max(1.0, float(th)))
        # If aspect ratio differs significantly (>25%, e.g. square meme/logo in tall character slot),
        # preserve aspect ratio centered on a transparent canvas instead of stretching.
        if abs(src_ar - ref_ar) / max(ref_ar, 1e-6) > 0.25:
            scale = min(tw / float(im.width), th / float(im.height))
            nw = max(1, int(round(im.width * scale)))
            nh = max(1, int(round(im.height * scale)))
            resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
            canvas_im = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
            canvas_im.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
            im = canvas_im
        else:
            im = im.resize((tw, th), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    arr[:, :, :3] *= arr[:, :, 3:4]
    return np.ascontiguousarray(arr)


def composite_subpixel(
    canvas_rgb: np.ndarray,
    src_premul: np.ndarray,
    bounds: List[float],
    mat: Tuple[float, float, float, float, float, float],
    alpha: float = 1.0,
) -> None:
    stage_h, stage_w = canvas_rgb.shape[:2]
    xmin, xmax, ymin, ymax = bounds
    sx, sy, r0, r1, tx, ty = mat
    src_h, src_w = src_premul.shape[:2]

    ux = (xmax - xmin) / float(src_w)
    vy = (ymax - ymin) / float(src_h)

    a00 = sx * ux
    a01 = r1 * vy
    a02 = tx + sx * xmin + r1 * ymin
    a10 = r0 * ux
    a11 = sy * vy
    a12 = ty + r0 * xmin + sy * ymin

    corners_u = np.array([0.0, src_w, 0.0, src_w])
    corners_v = np.array([0.0, 0.0, src_h, src_h])
    xs = a00 * corners_u + a01 * corners_v + a02
    ys = a10 * corners_u + a11 * corners_v + a12

    x0 = max(0, int(np.floor(xs.min())) - 2)
    y0 = max(0, int(np.floor(ys.min())) - 2)
    x1 = min(stage_w, int(np.ceil(xs.max())) + 2)
    y1 = min(stage_h, int(np.ceil(ys.max())) + 2)
    if x1 <= x0 or y1 <= y0:
        return

    m_roi = np.array([[a00, a01, a02 - float(x0)], [a10, a11, a12 - float(y0)]], dtype=np.float32)
    warped = cv2.warpAffine(
        src_premul,
        m_roi,
        (x1 - x0, y1 - y0),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )

    roi = canvas_rgb[y0:y1, x0:x1]
    if alpha < 0.999:
        wa = warped[:, :, 3:4] * alpha
        np.multiply(roi, 1.0 - wa, out=roi)
        np.add(roi, warped[:, :, :3] * alpha, out=roi)
    else:
        np.multiply(roi, 1.0 - warped[:, :, 3:4], out=roi)
        np.add(roi, warped[:, :, :3], out=roi)


def draw_solid_rect(
    canvas_rgb: np.ndarray,
    bounds: List[float],
    mat: Tuple[float, float, float, float, float, float],
    rgba: Tuple[int, int, int, int],
    alpha: float,
) -> None:
    a = (rgba[3] / 255.0) * alpha
    if a <= 0.001:
        return
    stage_h, stage_w = canvas_rgb.shape[:2]
    xmin, xmax, ymin, ymax = bounds
    sx, sy, _, _, tx, ty = mat
    xa, xb = tx + xmin * sx, tx + xmax * sx
    ya, yb = ty + ymin * sy, ty + ymax * sy
    x0 = max(0, int(round(min(xa, xb))))
    y0 = max(0, int(round(min(ya, yb))))
    x1 = min(stage_w, int(round(max(xa, xb))))
    y1 = min(stage_h, int(round(max(ya, yb))))
    if x1 <= x0 or y1 <= y0:
        return
    col = np.array(rgba[:3], dtype=np.float32) / 255.0
    roi = canvas_rgb[y0:y1, x0:x1]
    if a >= 0.999:
        roi[:, :] = col
    else:
        np.multiply(roi, 1.0 - a, out=roi)
        np.add(roi, col * a, out=roi)


def _master_encoder_args(encoder: str) -> List[str]:
    if encoder == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "17", "-b:v", "0"]
    if encoder == "h264_amf":
        return ["-c:v", "h264_amf", "-quality", "quality", "-rc", "cqp", "-qp_i", "16", "-qp_p", "16"]
    if encoder == "h264_qsv":
        return ["-c:v", "h264_qsv", "-preset", "medium", "-global_quality", "17"]
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "14"]


def render_single_screen(
    screen: str,
    gfx_path: str,
    tex_dir: str,
    out_mp4: str,
    encoder: str = "libx264",
    replacement: Optional[Tuple[str, str]] = None,
) -> str:
    t0 = time.perf_counter()
    (stage_w, stage_h), fps, frames, images, depth_objs = parse_gfx_scene(gfx_path)
    smooth_linear_tracks(frames, depth_objs)

    loaded_bmps: Dict[int, np.ndarray] = {}
    for dep, obj in depth_objs.items():
        if obj["kind"] != "bmp":
            continue
        fname = images[obj["bmp_id"]]
        if replacement and fname == replacement[0]:
            bw = int(round((obj["bounds"][1] - obj["bounds"][0]) * 1.25))
            bh = int(round((obj["bounds"][3] - obj["bounds"][2]) * 1.25))
            orig_path = os.path.join(tex_dir, fname)
            orig_ar = None
            if os.path.isfile(orig_path):
                with Image.open(orig_path) as oim:
                    orig_ar = oim.width / max(1.0, float(oim.height))
            loaded_bmps[dep] = load_premul_rgba(replacement[1], target_wh=(bw, bh), orig_aspect=orig_ar)
            print(f"  [{screen}] Depth {dep:2d}: replaced {fname} with {os.path.basename(replacement[1])}")
        else:
            src_path = os.path.join(tex_dir, fname)
            if not os.path.isfile(src_path):
                raise FileNotFoundError(f"Missing texture layer: {src_path}")
            loaded_bmps[dep] = load_premul_rgba(src_path)

    sorted_depths = sorted(depth_objs.keys())
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{stage_w}x{stage_h}", "-r", str(fps), "-i", "-",
        *_master_encoder_args(encoder),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        out_mp4,
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None

    def render_one_frame(fstate: Dict[int, dict]) -> bytes:
        canvas = np.empty((stage_h, stage_w, 3), dtype=np.float32)
        canvas[:, :] = BG_RGB
        for dep in sorted_depths:
            if dep not in fstate:
                continue
            obj = depth_objs[dep]
            st = fstate[dep]
            if obj["kind"] == "bmp":
                composite_subpixel(canvas, loaded_bmps[dep], obj["bounds"], st["mat"], st["alpha"])
            else:
                draw_solid_rect(canvas, obj["bounds"], st["mat"], obj["rgba"], st["alpha"])
        np.multiply(canvas, 255.0, out=canvas)
        np.add(canvas, 0.5, out=canvas)
        np.clip(canvas, 0.0, 255.0, out=canvas)
        return canvas.astype(np.uint8).tobytes()

    total_frames = len(frames)
    workers = max(2, min(8, os.cpu_count() or 4))
    max_in_flight = workers * 2

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        written = 0
        for fstate in frames:
            pending.append(pool.submit(render_one_frame, fstate))
            if len(pending) >= max_in_flight:
                proc.stdin.write(pending.popleft().result())
                written += 1
                if written % 5 == 0 or written == total_frames:
                    pct = int(written * 100 / total_frames)
                    filled = int(pct / 5)
                    bar = "#" * filled + "-" * (20 - filled)
                    print(f"\r  [{screen}] [{bar}] {written}/{total_frames} ({pct}%)", end="", flush=True)
        while pending:
            proc.stdin.write(pending.popleft().result())
            written += 1
            if written % 5 == 0 or written == total_frames:
                pct = int(written * 100 / total_frames)
                filled = int(pct / 5)
                bar = "#" * filled + "-" * (20 - filled)
                print(f"\r  [{screen}] [{bar}] {written}/{total_frames} ({pct}%)", end="", flush=True)
    print()

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace")
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg ({encoder}) failed for {screen}: {err[-400:]}")
    elapsed = time.perf_counter() - t0
    size_mb = os.path.getsize(out_mp4) / (1024 * 1024)
    print(f"  [{screen}] Rendered in {elapsed:.1f}s ({encoder}) -> {os.path.basename(out_mp4)} ({size_mb:.2f} MB)")
    return out_mp4


def probe_duration(video_path: str) -> float:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", video_path],
        capture_output=True, text=True, check=True,
    )
    return float(res.stdout.strip())


def concat_and_mux(video_paths: List[str], out_master: str, music_path: Optional[str]) -> str:
    out_dir = os.path.dirname(out_master)
    concat_file = os.path.join(out_dir, "_concat_list.txt")
    raw_concat = os.path.join(out_dir, "_concat_video_only.mp4")

    if len(video_paths) == 1:
        video_only = video_paths[0]
    else:
        with open(concat_file, "w", encoding="utf-8") as f:
            for p in video_paths:
                escaped = os.path.abspath(p).replace("\\", "/").replace("'", "'\\''")
                f.write(f"file '{escaped}'\n")
        res = subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_file, "-c", "copy", "-movflags", "+faststart", raw_concat],
            capture_output=True, text=True,
        )
        if os.path.exists(concat_file):
            os.remove(concat_file)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg concat failed: {res.stderr[-400:]}")
        video_only = raw_concat

    if music_path:
        vdur = probe_duration(video_only)
        fade_len = min(2.0, vdur * 0.25)
        fade_start = max(0.0, round(vdur - fade_len, 2))
        res = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", video_only,
                "-i", music_path,
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy",
                "-af", f"afade=t=out:st={fade_start}:d={fade_len:.2f}",
                "-c:a", "aac", "-b:a", "320k",
                "-t", f"{vdur:.3f}",
                "-movflags", "+faststart",
                out_master,
            ],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg audio mux failed: {res.stderr[-400:]}")
    else:
        if os.path.abspath(video_only) != os.path.abspath(out_master):
            shutil.copy2(video_only, out_master)

    if os.path.exists(raw_concat):
        os.remove(raw_concat)
    return out_master


def encode_discord_preset(input_mp4: str, output_mp4: str, encoder: str = "libx264", target_mb: float = 18.2) -> str:
    """Encode under 20 MB keeping 2560x1440 resolution and Discord-safe yuv420p (GPU multipass when available)."""
    t0 = time.perf_counter()
    dur = probe_duration(input_mp4)
    has_audio_res = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0", input_mp4],
        capture_output=True, text=True,
    )
    has_audio = "audio" in has_audio_res.stdout

    audio_kbps = 192 if has_audio else 0
    total_kbps = int((target_mb * 8192.0) / max(dur, 1.0))
    video_kbps = max(600, min(9000, total_kbps - audio_kbps - 40))
    maxrate = int(video_kbps * 1.5)
    bufsize = int(video_kbps * 2.0)
    audio_args = ["-c:a", "aac", "-b:a", f"{audio_kbps}k"] if has_audio else ["-an"]

    if encoder == "h264_nvenc":
        print(f"  [discord] GPU NVENC multipass ({video_kbps} kbps video + {audio_kbps} kbps audio, target < 20 MB)...")
        res = subprocess.run(
            [
                "ffmpeg", "-y", "-i", input_mp4,
                "-c:v", "h264_nvenc", "-preset", "p6", "-multipass", "fullres", "-rc", "vbr",
                "-b:v", f"{video_kbps}k", "-maxrate", f"{maxrate}k", "-bufsize", f"{bufsize}k",
                "-pix_fmt", "yuv420p", *audio_args, "-movflags", "+faststart", output_mp4,
            ],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg nvenc discord encode failed: {res.stderr[-400:]}")
        print(f"  [discord] Done in {time.perf_counter() - t0:.1f}s (GPU)")
        return output_mp4

    if encoder in ("h264_amf", "h264_qsv"):
        print(f"  [discord] GPU {encoder} ({video_kbps} kbps video + {audio_kbps} kbps audio, target < 20 MB)...")
        res = subprocess.run(
            [
                "ffmpeg", "-y", "-i", input_mp4,
                "-c:v", encoder,
                "-b:v", f"{video_kbps}k", "-maxrate", f"{maxrate}k", "-bufsize", f"{bufsize}k",
                "-pix_fmt", "yuv420p", *audio_args, "-movflags", "+faststart", output_mp4,
            ],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg {encoder} discord encode failed: {res.stderr[-400:]}")
        print(f"  [discord] Done in {time.perf_counter() - t0:.1f}s (GPU)")
        return output_mp4

    # CPU fallback: 2-pass libx264 slow
    passlog = os.path.join(os.path.dirname(output_mp4), "_ffmpeg2pass")
    null_sink = "NUL" if os.name == "nt" else "/dev/null"
    print(f"  [discord] CPU 2-pass libx264 ({video_kbps} kbps video + {audio_kbps} kbps audio, target < 20 MB)...")
    p1 = subprocess.run(
        [
            "ffmpeg", "-y", "-i", input_mp4,
            "-c:v", "libx264", "-preset", "slow",
            "-b:v", f"{video_kbps}k", "-maxrate", f"{maxrate}k", "-bufsize", f"{bufsize}k",
            "-pix_fmt", "yuv420p", "-pass", "1", "-passlogfile", passlog,
            "-an", "-f", "mp4", null_sink,
        ],
        capture_output=True, text=True,
    )
    if p1.returncode != 0:
        raise RuntimeError(f"ffmpeg pass 1 failed: {p1.stderr[-400:]}")

    p2 = subprocess.run(
        [
            "ffmpeg", "-y", "-i", input_mp4,
            "-c:v", "libx264", "-preset", "slow",
            "-b:v", f"{video_kbps}k", "-maxrate", f"{maxrate}k", "-bufsize", f"{bufsize}k",
            "-pix_fmt", "yuv420p", "-pass", "2", "-passlogfile", passlog,
            *audio_args, "-movflags", "+faststart", output_mp4,
        ],
        capture_output=True, text=True,
    )
    for fn in os.listdir(os.path.dirname(output_mp4)):
        if fn.startswith("_ffmpeg2pass"):
            try:
                os.remove(os.path.join(os.path.dirname(output_mp4), fn))
            except OSError:
                pass
    if p2.returncode != 0:
        raise RuntimeError(f"ffmpeg pass 2 failed: {p2.stderr[-400:]}")
    print(f"  [discord] Done in {time.perf_counter() - t0:.1f}s (CPU)")
    return output_mp4


def normalize_screen_list(raw: str) -> List[str]:
    out = []
    for tok in raw.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok.isdigit():
            out.append(f"loading_screen_{int(tok):02d}")
        elif tok.startswith("loading_screen_"):
            out.append(tok)
        else:
            raise ValueError(f"Unrecognized screen specifier: {tok}")
    return out


def run_pipeline(
    screens: Optional[List[str]] = None,
    preset: str = "master",
    music: Optional[str] = None,
    assets_dir: str = os.path.join(ROOT_DIR, "assets"),
    custom_dir: str = os.path.join(ROOT_DIR, "custom"),
    output_dir: str = os.path.join(ROOT_DIR, "output"),
    keep_individual: bool = False,
    force_cpu: bool = False,
) -> Dict[str, str]:
    ensure_ffmpeg()
    os.makedirs(output_dir, exist_ok=True)

    encoder = detect_video_encoder(force_cpu=force_cpu)
    enc_label = f"GPU ({encoder})" if encoder != "libx264" else "CPU (libx264)"
    print(f"Encoder: {enc_label} | Compositing threads: {max(2, min(8, os.cpu_count() or 4))}")

    textures_dir = os.path.join(assets_dir, "textures")
    gfx_dir = os.path.join(assets_dir, "gfx")
    gfx_map = discover_gfx_map(gfx_dir)
    if not gfx_map:
        raise RuntimeError(f"No loading_screen .gfx files found in {gfx_dir}. Unpack assets first.")

    print("Scanning custom/ folder for replacement PNGs...")
    matches = match_custom_folder(custom_dir, textures_dir, allowed_screens=screens, gfx_map=gfx_map)

    if screens:
        target_screens = screens
    elif matches:
        target_screens = sorted(matches.keys())
    else:
        raise RuntimeError("No PNGs matched in custom/ and no --screens specified.")

    rendered_clips: List[str] = []
    for scr in target_screens:
        if scr not in gfx_map:
            raise FileNotFoundError(f"No .gfx file found for {scr} in {gfx_dir}")
        tex_dir = os.path.join(textures_dir, scr)
        if not os.path.isdir(tex_dir):
            raise FileNotFoundError(f"Missing texture directory: {tex_dir}")
        clip_name = f"{scr}_custom.mp4" if keep_individual else f"_tmp_{scr}.mp4"
        clip_out = os.path.join(output_dir, clip_name)
        rep = (matches[scr][0], matches[scr][1]) if scr in matches else None
        render_single_screen(scr, gfx_map[scr], tex_dir, clip_out, encoder=encoder, replacement=rep)
        rendered_clips.append(clip_out)

    outputs: Dict[str, str] = {}
    master_path = os.path.join(output_dir, "loading_screens_master.mp4")
    concat_and_mux(rendered_clips, master_path, music)
    master_mb = os.path.getsize(master_path) / (1024 * 1024)

    if preset in ("master", "both"):
        outputs["master"] = master_path
        print(f"\n[DONE] Master (1440p): {master_path} ({master_mb:.2f} MB)")

    if preset in ("discord", "both"):
        discord_path = os.path.join(output_dir, "loading_screens_discord.mp4")
        encode_discord_preset(master_path, discord_path, encoder=encoder)
        disc_mb = os.path.getsize(discord_path) / (1024 * 1024)
        outputs["discord"] = discord_path
        print(f"[DONE] Discord (<20MB): {discord_path} ({disc_mb:.2f} MB)")
        if preset == "discord" and os.path.exists(master_path):
            os.remove(master_path)

    if not keep_individual:
        for p in rendered_clips:
            if os.path.exists(p):
                os.remove(p)

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 1-to-1 GTA VI loading screens with custom faces.")
    parser.add_argument("--screens", type=str, default=None, help="Comma-separated screen numbers, e.g. 02,04,07,11,12,14 (default: auto from custom/)")
    parser.add_argument("--preset", choices=["master", "discord", "both"], default="master", help="Export preset: master (1440p), discord (<20 MB), or both")
    parser.add_argument("--music", type=str, default=None, help="Optional audio file (.mp3/.wav/.m4a) muxed from 0:00 to end with smooth fade-out")
    parser.add_argument("--assets", type=str, default=os.path.join(ROOT_DIR, "assets"), help="Assets directory containing textures/, gfx/, audio/")
    parser.add_argument("--custom", type=str, default=os.path.join(ROOT_DIR, "custom"), help="Folder containing your custom face-swapped PNGs")
    parser.add_argument("--out", type=str, default=os.path.join(ROOT_DIR, "output"), help="Output folder for rendered MP4s")
    parser.add_argument("--keep-clips", action="store_true", help="Also keep individual silent per-screen MP4 clips in output/")
    parser.add_argument("--cpu", action="store_true", help="Force CPU libx264 encoding instead of GPU (NVENC/AMF/QSV)")
    args = parser.parse_args()

    screens = normalize_screen_list(args.screens) if args.screens else None
    run_pipeline(
        screens=screens,
        preset=args.preset,
        music=args.music,
        assets_dir=args.assets,
        custom_dir=args.custom,
        output_dir=args.out,
        keep_individual=args.keep_clips,
        force_cpu=args.cpu,
    )


if __name__ == "__main__":
    main()
