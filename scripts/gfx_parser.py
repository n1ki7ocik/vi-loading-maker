"""Scaleform GFX parser for GTA VI-style parallax loading screens."""

import glob
import os
import re
import struct
import zlib
from typing import Dict, List, Optional, Tuple


class BitReader:
    def __init__(self, buf: bytes, off: int = 0):
        self.buf = buf
        self.bp = off * 8

    def align(self) -> None:
        r = self.bp % 8
        if r:
            self.bp += 8 - r

    def ub(self, n: int) -> int:
        v = 0
        for _ in range(n):
            v = (v << 1) | ((self.buf[self.bp >> 3] >> (7 - (self.bp & 7))) & 1)
            self.bp += 1
        return v

    def sb(self, n: int) -> int:
        v = self.ub(n)
        if n > 0 and (v & (1 << (n - 1))):
            v -= 1 << n
        return v

    def fb(self, n: int) -> float:
        return self.sb(n) / 65536.0

    def rect(self) -> List[float]:
        nb = self.ub(5)
        r = [self.sb(nb) / 20.0 for _ in range(4)]
        self.align()
        return r

    def matrix(self) -> Tuple[float, float, float, float, float, float]:
        sx = sy = 1.0
        r0 = r1 = 0.0
        if self.ub(1):
            nb = self.ub(5)
            sx = self.fb(nb)
            sy = self.fb(nb)
        if self.ub(1):
            nb = self.ub(5)
            r0 = self.fb(nb)
            r1 = self.fb(nb)
        nb = self.ub(5)
        tx = self.sb(nb) / 20.0
        ty = self.sb(nb) / 20.0
        self.align()
        return (sx, sy, r0, r1, tx, ty)

    def cxform(self) -> Tuple[float, List[int], List[int]]:
        ha = self.ub(1)
        hm = self.ub(1)
        nb = self.ub(4)
        mul = [self.sb(nb) for _ in range(4)] if hm else [256, 256, 256, 256]
        add = [self.sb(nb) for _ in range(4)] if ha else [0, 0, 0, 0]
        self.align()
        return (mul[3] / 256.0, mul, add)


def _read_gfx_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:3] == b"CFX":
        return raw[:8] + zlib.decompress(raw[8:])
    return raw


def iter_tags(buf: bytes, s: int, e: int):
    pos = s
    while pos + 2 <= e:
        hdr = struct.unpack_from("<H", buf, pos)[0]
        pos += 2
        tag = hdr >> 6
        ln = hdr & 0x3F
        if ln == 0x3F:
            ln = struct.unpack_from("<I", buf, pos)[0]
            pos += 4
        yield tag, buf[pos : pos + ln]
        pos += ln
        if tag == 0:
            break


def discover_gfx_map(gfx_dir: str) -> Dict[str, str]:
    """Scan a folder of .gfx files and map 'loading_screen_XX' -> full path."""
    mapping: Dict[str, str] = {}
    if not os.path.isdir(gfx_dir):
        return mapping
    for path in sorted(glob.glob(os.path.join(gfx_dir, "**", "*.gfx"), recursive=True)):
        try:
            data = _read_gfx_bytes(path)
        except Exception:
            continue
        m = re.search(rb"(loading_screen_\d+)", data)
        if m:
            screen = m.group(1).decode("ascii").lower()
            mapping[screen] = path
    return mapping


def parse_gfx_scene(gfx_path: str):
    """Parse full Scaleform GFX scene graph: stage, fps, per-frame state, images, and depth objects."""
    data = _read_gfx_bytes(gfx_path)
    br = BitReader(data, 8)
    stage_rect = br.rect()
    off = br.bp // 8
    fps = struct.unpack_from("<H", data, off)[0] / 256.0
    off += 4

    images: Dict[int, str] = {}
    shapes: Dict[int, dict] = {}
    morphs: Dict[int, dict] = {}
    sprites: Dict[int, Tuple[int, bytes]] = {}
    sprite_map: Dict[int, int] = {}

    for tag, body in iter_tags(data, off, len(data)):
        if tag == 1009:  # DefineExternalImage2
            cid = struct.unpack_from("<H", body, 0)[0]
            m = re.search(rb"loading_screen_[0-9A-Za-z_]+\.dds", body)
            if m:
                images[cid] = m.group(0).decode("ascii").lower().replace(".dds", ".png")
        elif tag in (2, 22, 32, 83):  # DefineShape 1..4
            cid = struct.unpack_from("<H", body, 0)[0]
            b = BitReader(body, 2)
            bounds = b.rect()
            if tag == 83:
                b.rect()
                b.ub(8)
            fc = body[b.bp // 8]
            p2 = b.bp // 8 + 1
            bmp_id: Optional[int] = None
            solid_rgba: Optional[Tuple[int, int, int, int]] = None
            for _ in range(fc):
                ft = body[p2]
                p2 += 1
                if ft == 0:
                    if tag in (32, 83):
                        solid_rgba = tuple(body[p2 : p2 + 4])  # type: ignore[assignment]
                        p2 += 4
                    else:
                        solid_rgba = tuple(body[p2 : p2 + 3]) + (255,)  # type: ignore[assignment]
                        p2 += 3
                elif ft in (0x40, 0x41, 0x42, 0x43):
                    bid = struct.unpack_from("<H", body, p2)[0]
                    p2 += 2
                    bm = BitReader(body, p2)
                    bm.matrix()
                    p2 = bm.bp // 8
                    if bid in images:
                        bmp_id = bid
                else:
                    break
            if bmp_id is not None:
                shapes[cid] = {"kind": "bmp", "bounds": bounds, "bmp_id": bmp_id}
            elif solid_rgba is not None:
                shapes[cid] = {"kind": "solid", "bounds": bounds, "rgba": solid_rgba}
        elif tag == 46:  # DefineMorphShape (used for cinematic letterbox bars)
            cid = struct.unpack_from("<H", body, 0)[0]
            b = BitReader(body, 2)
            r1 = b.rect()
            b.rect()
            off2 = b.bp // 8 + 4
            fc = body[off2]
            ft = body[off2 + 1]
            c1 = tuple(body[off2 + 2 : off2 + 6]) if (fc > 0 and ft == 0) else (32, 32, 44, 255)
            morphs[cid] = {"kind": "solid", "bounds": r1, "rgba": c1}
        elif tag == 39:  # DefineSprite
            sid, sfr = struct.unpack_from("<HH", body, 0)
            sprites[sid] = (sfr, body[4:])
            for st, sb in iter_tags(body, 4, len(body)):
                if st in (26, 70) and (sb[0] & 2):
                    po = 2 if st == 70 else 1
                    child_cid = struct.unpack_from("<H", sb, po + 2)[0]
                    sprite_map[sid] = child_cid
                    break

    if not sprites:
        raise ValueError(f"No DefineSprite timeline found in {gfx_path}")

    main_sid = max(sprites.keys(), key=lambda s: len(sprites[s][1]))
    main_body = sprites[main_sid][1]

    state: Dict[int, dict] = {}
    frames: List[Dict[int, dict]] = []
    for tag, body in iter_tags(main_body, 0, len(main_body)):
        if tag == 1:  # ShowFrame
            frames.append({d: dict(v) for d, v in state.items()})
        elif tag in (26, 70):  # PlaceObject2 / PlaceObject3
            fl = body[0]
            po = 2 if tag == 70 else 1
            dep = struct.unpack_from("<H", body, po)[0]
            po += 2
            cid = None
            if fl & 2:
                cid = struct.unpack_from("<H", body, po)[0]
                po += 2
            cur = state.setdefault(dep, {"cid": cid, "mat": (1.0, 1.0, 0.0, 0.0, 0.0, 0.0), "alpha": 1.0})
            if cid is not None:
                cur["cid"] = cid
            b2 = BitReader(body, po)
            if fl & 4:
                cur["mat"] = b2.matrix()
            if fl & 8:
                a_mul, _, _ = b2.cxform()
                cur["alpha"] = max(0.0, min(1.0, a_mul))
        elif tag == 28:  # RemoveObject2
            dep = struct.unpack_from("<H", body, 0)[0]
            state.pop(dep, None)

    def resolve(cid: int) -> Optional[dict]:
        if cid in shapes:
            return shapes[cid]
        if cid in morphs:
            return morphs[cid]
        if cid in sprite_map:
            return resolve(sprite_map[cid])
        return None

    depth_objs: Dict[int, dict] = {}
    for f in frames:
        for d, v in f.items():
            if d not in depth_objs and v["cid"] is not None:
                obj = resolve(v["cid"])
                if obj is not None:
                    depth_objs[d] = obj

    stage_w = int(round(stage_rect[1] - stage_rect[0])) or 2560
    stage_h = int(round(stage_rect[3] - stage_rect[2])) or 1440
    return (stage_w, stage_h), fps, frames, images, depth_objs
