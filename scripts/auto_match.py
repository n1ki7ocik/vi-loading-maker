"""Automatically match custom PNGs in custom/ to their target loading_screen_XX layer.

Two modes:
1. Explicit screen/layer in filename (e.g. `02.png`, `flork_2screen.png`, `loading_screen_30_id.png`):
   Replaces the specified layer (or main foreground character layer from .gfx) unconditionally —
   works for altered poses, memes, logos, or any custom cutout.
2. No screen number in filename (e.g. raw Nano Banana output `Generated Image ....png`):
   Auto-detects screen & layer via strict silhouette + RGB similarity (IoU >= 0.88, diff <= 45).
"""

import glob
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from scripts.gfx_parser import parse_gfx_scene


def extract_screen_hint(filename: str) -> Optional[str]:
    """Read a loading_screen_XX hint from filenames like '4screen.png', 'screen_04.png', 'flork_02.png', '04.png'."""
    stem = os.path.splitext(os.path.basename(filename))[0].lower()
    patterns = [
        r"loading_screen_(\d{1,2})",
        r"(\d{1,2})\s*screen",
        r"screen[_\-\s]*(\d{1,2})",
        r"(?:^|[_\-\s])(\d{1,2})$",
    ]
    for pat in patterns:
        m = re.search(pat, stem)
        if m:
            num = int(m.group(1))
            if 1 <= num <= 36:
                return f"loading_screen_{num:02d}"
    return None


def _load_thumb(path: str) -> Tuple[np.ndarray, np.ndarray]:
    im = Image.open(path).convert("RGBA").resize((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32)
    mask = arr[:, :, 3] > 20.0
    rgb = arr[:, :, :3]
    return mask, rgb


def _score_pair(u_mask: np.ndarray, u_rgb: np.ndarray, c_mask: np.ndarray, c_rgb: np.ndarray) -> Tuple[float, float]:
    inter = float(np.logical_and(u_mask, c_mask).sum())
    union = float(np.logical_or(u_mask, c_mask).sum()) + 1e-6
    iou = inter / union
    rgb_diff = float(np.mean(np.abs(u_rgb[c_mask] - c_rgb[c_mask]))) if c_mask.any() else 255.0
    return iou, rgb_diff


def _find_main_character_layer(scr: str, textures_dir: str, gfx_path: Optional[str]) -> Optional[str]:
    """Identify the main foreground character PNG layer of `scr` using its .gfx depth order."""
    if gfx_path and os.path.isfile(gfx_path):
        try:
            _, _, _, images, depth_objs = parse_gfx_scene(gfx_path)
            # Find the first cinema bar (MorphShape solid rect that isn't full 2560x1440 fade)
            bar_depths = [
                d for d, o in depth_objs.items()
                if o["kind"] == "solid" and (o["bounds"][3] - o["bounds"][2]) < 1000
            ]
            # Character layer is the largest bitmap placed AFTER the first cinema bar (pops over the frame)
            if bar_depths:
                min_bar = min(bar_depths)
                after_bar = [
                    (
                        (o["bounds"][1] - o["bounds"][0]) * (o["bounds"][3] - o["bounds"][2]),
                        images[o["bmp_id"]],
                    )
                    for d, o in depth_objs.items()
                    if d > min_bar and o["kind"] == "bmp" and o["bmp_id"] in images
                ]
                if after_bar:
                    after_bar.sort(reverse=True)
                    return after_bar[0][1]
            # Fallback: highest-depth bitmap layer
            bmp_depths = sorted(
                (d, images[o["bmp_id"]])
                for d, o in depth_objs.items()
                if o["kind"] == "bmp" and o["bmp_id"] in images
            )
            if bmp_depths:
                return bmp_depths[-1][1]
        except Exception:
            pass

    # Fallback if no .gfx: pick last PNG in screen folder
    sdir = os.path.join(textures_dir, scr)
    pngs = sorted(glob.glob(os.path.join(sdir, "*.png")))
    return os.path.basename(pngs[-1]).lower() if pngs else None


def match_custom_folder(
    custom_dir: str,
    textures_dir: str,
    allowed_screens: Optional[List[str]] = None,
    gfx_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Tuple[str, str, float]]:
    """
    Scan `custom_dir` for PNG files and match each to `(target_layer_png_name, custom_png_path, iou)`.
    Returns dict: `loading_screen_XX -> (layer_png_name, custom_png_path, iou)`.
    """
    results: Dict[str, Tuple[str, str, float]] = {}
    if not os.path.isdir(custom_dir) or not os.path.isdir(textures_dir):
        return results

    custom_pngs = sorted(glob.glob(os.path.join(custom_dir, "*.png")))
    if not custom_pngs:
        return results

    available_screens = sorted(
        d for d in os.listdir(textures_dir)
        if os.path.isdir(os.path.join(textures_dir, d)) and d.startswith("loading_screen_")
    )
    if allowed_screens:
        allowed_set = set(allowed_screens)
        search_pool = [s for s in available_screens if s in allowed_set]
    else:
        search_pool = available_screens

    thumb_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def get_thumb(p: str) -> Tuple[np.ndarray, np.ndarray]:
        if p not in thumb_cache:
            thumb_cache[p] = _load_thumb(p)
        return thumb_cache[p]

    for upath in custom_pngs:
        base_lower = os.path.basename(upath).lower()
        hint = extract_screen_hint(upath)

        # Mode 1: Explicit screen hint in filename -> allow ANY custom PNG (different pose, meme, logo)
        if hint and hint in available_screens:
            sdir = os.path.join(textures_dir, hint)
            # 1a. Exact layer filename match (e.g. loading_screen_30_id.png)
            if os.path.isfile(os.path.join(sdir, base_lower)):
                results[hint] = (base_lower, upath, 1.0)
                print(f"  [match] {os.path.basename(upath)} -> {hint}/{base_lower} (exact name)")
                continue

            # 1b. Check if silhouette closely matches a specific layer on this screen; else use main character layer
            u_mask, u_rgb = _load_thumb(upath)
            best_local = (-1.0, -255.0)
            best_layer = None
            for cpath in sorted(glob.glob(os.path.join(sdir, "*.png"))):
                c_mask, c_rgb = get_thumb(cpath)
                iou, rgb_diff = _score_pair(u_mask, u_rgb, c_mask, c_rgb)
                if (iou, -rgb_diff) > best_local:
                    best_local = (iou, -rgb_diff)
                    best_layer = (os.path.basename(cpath).lower(), iou, rgb_diff)

            if best_layer and best_layer[1] >= 0.85 and best_layer[2] <= 55.0:
                results[hint] = (best_layer[0], upath, best_layer[1])
                print(f"  [match] {os.path.basename(upath)} -> {hint}/{best_layer[0]} (IoU={best_layer[1]:.3f}, diff={best_layer[2]:.1f})")
            else:
                char_layer = _find_main_character_layer(hint, textures_dir, gfx_map.get(hint) if gfx_map else None)
                if char_layer:
                    results[hint] = (char_layer, upath, best_layer[1] if best_layer else 0.0)
                    print(f"  [match] {os.path.basename(upath)} -> {hint}/{char_layer} (by screen number, custom pose/image)")
            continue

        # Mode 2: No screen number in filename -> strict auto-match across screens
        u_mask, u_rgb = _load_thumb(upath)
        best_score = (-1.0, -255.0)
        best_match: Optional[Tuple[str, str, float, float]] = None

        for scr in search_pool:
            sdir = os.path.join(textures_dir, scr)
            for cpath in sorted(glob.glob(os.path.join(sdir, "*.png"))):
                c_mask, c_rgb = get_thumb(cpath)
                iou, rgb_diff = _score_pair(u_mask, u_rgb, c_mask, c_rgb)
                score = (iou, -rgb_diff)
                if score > best_score:
                    best_score = score
                    best_match = (scr, os.path.basename(cpath).lower(), iou, rgb_diff)

        if best_match and best_match[2] >= 0.88 and best_match[3] <= 45.0:
            scr, layer_name, iou, rgb_diff = best_match
            results[scr] = (layer_name, upath, iou)
            print(f"  [match] {os.path.basename(upath)} -> {scr}/{layer_name} (IoU={iou:.3f}, diff={rgb_diff:.1f})")
        else:
            b_iou = best_match[2] if best_match else 0.0
            b_diff = best_match[3] if best_match else 255.0
            stem = os.path.splitext(os.path.basename(upath))[0]
            print(
                f"  [skip]  {os.path.basename(upath)} (IoU={b_iou:.3f}, diff={b_diff:.1f}) "
                f"— добавь номер экрана в имя (напр. {stem}_02screen.png), чтобы вставить на нужный экран"
            )

    return results
