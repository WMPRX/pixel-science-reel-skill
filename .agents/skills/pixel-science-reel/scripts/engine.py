"""
Universal 16-bit Pixel Science Reel Animation & Compositing Engine (@8bit_sciences style).
Config-driven via storyboard.json. Supports:
  - 4 biological mechanism presets: 'puncture', 'impact', 'friction', 'internal'
  - Hybrid mode: automatically uses external AI video clips (clips/shot_01.mp4, clips/shot_06.mp4)
    when present, or drives 30fps procedural pixel animation on top of 2 pixel-locked base plates
  - Native 270x480 pixel canvas -> 4x integer NEAREST scale (1080x1920)
  - Built-in crisp 5x7 bitmap pixel font, VCR time HUD, 1px white leader lines, typewriter callouts
  - Auto-exports publish.txt with Instagram/Shorts caption & hashtags
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from audio_synth import synthesize_track

NW, NH = 270, 480
SCALE = 4
OUT_W, OUT_H = NW * SCALE, NH * SCALE

# Crisp 5x7 uppercase bitmap pixel font
FONT_5X7 = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10011", "10001", "10001", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10011", "10101", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
}
ICON_PLAY = ["10000", "11000", "11100", "11110", "11100", "11000", "10000"]
ICON_FF = ["10001000", "11001100", "11101110", "11111111", "11101110", "11001100", "10001000"]

# Reusable Pixel Sprites
MACROPHAGE_OPEN = [
    "....OOOOO.......", "..OOYYYYYOO.....", ".OYYHHHHHYYOO...", "OYHYYYYYYYYYYO..",
    "OYYYYNNNNYYOO...", "OYYYNNNNNYO.....", "OYYYNNDDNO......", "OYYYYNNNNYO.....",
    ".OYYYYYYYYYOO...", "..OOYYYYYYAAAO..", "....OYYYYYAAOO..", ".....OOOOOOO....",
]
MACROPHAGE_CLOSED = [
    "....OOOOO.......", "..OOYYYYYOO.....", ".OYYHHHHHYYOO...", "OYHYYYYYYYYYYO..",
    "OYYYYNNNNYYYYOO.", "OYYYNNNNNNYYYYYO", "OYYYNNDDNNYYYYYO", "OYYYYNNNNYYYYYAO",
    ".OYYYYYYYYYYYAAO", "..OOYYYYYYAAAAO.", "....OYYYYYAAOO..", ".....OOOOOOO....",
]
MACROPHAGE_PAL = {
    "O": (88, 38, 14, 255), "Y": (244, 170, 60, 255), "H": (255, 222, 134, 255),
    "A": (210, 120, 36, 255), "N": (176, 86, 48, 255), "D": (124, 48, 28, 255),
}

MOSQUITO_UP = [
    "....WWWW..........", "...WGGGGW.........", "....WGGGGW........", ".....WGGW...OO....",
    "......OO..OOBBO...", "..OOOOBBBOOBBBO...", ".OBWRBWRBBOOOOBO..", "..OOOOOOO..O..O.O.",
    "....O..O..O....O.O", "...O....O.........",
]
MOSQUITO_DOWN = [
    "..................", "..................", "............OO....", "......OO..OOBBO...",
    "..OOOOBBBOOBBBO...", ".OBWRBWRBBOOOOBO..", "..WGGWOOO..O..O.O.", ".WGGGGWO..O....O.O",
    "..WWWW..O.........", "..................",
]
MOSQUITO_PAL = {
    "O": (26, 22, 28, 255), "B": (68, 62, 74, 255), "W": (225, 232, 240, 255),
    "G": (165, 180, 198, 210), "R": (195, 42, 42, 255),
}

BEE_UP = [
    "....WWWW........", "...WGGGGW.......", "....WGGW........", "..OOYBYBYBOO....",
    ".OYYBYBYBYYYO...", "OYYYBYBYBYYBWO..", ".OYYBYBYBYYYO...", "..OOYBYBYBOO....",
    "....O...O.......",
]
BEE_DOWN = [
    "................", "................", "..OOYBYBYBOO....", ".OYYBYBYBYYYO...",
    "OYYYBYBYBYYBWO..", ".OWGGWBYBYYYO...", "..WGGGGWYBOO....", "...WWWW.O.......",
    "................",
]
BEE_PAL = {
    "O": (28, 22, 18, 255), "Y": (250, 206, 44, 255), "B": (42, 34, 28, 255),
    "W": (235, 242, 255, 255), "G": (180, 210, 235, 210),
}


def draw_pixel_bitmap(draw, bitmap, x, y, scale, color=(255, 255, 255, 255), outline=(0, 0, 0, 255)):
    if outline:
        for r, row in enumerate(bitmap):
            for c, ch in enumerate(row):
                if ch == "1":
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            px, py = x + (c + dc) * scale, y + (r + dr) * scale
                            draw.rectangle([px, py, px + scale - 1, py + scale - 1], fill=outline)
    for r, row in enumerate(bitmap):
        for c, ch in enumerate(row):
            if ch == "1":
                px, py = x + c * scale, y + r * scale
                draw.rectangle([px, py, px + scale - 1, py + scale - 1], fill=color)


def draw_pixel_text(draw, text, x, y, scale):
    cx = x
    for ch in text.upper():
        draw_pixel_bitmap(draw, FONT_5X7.get(ch, FONT_5X7[" "]), cx, y, scale)
        cx += 6 * scale
    return cx - x


def measure_pixel_text(text, scale):
    return (len(text) * 6 * scale - scale, 7 * scale)


def draw_hud(overlay, icon, text):
    draw = ImageDraw.Draw(overlay)
    scale = 6
    x, y = 54, 78
    bmp = ICON_FF if icon == "FF" else ICON_PLAY
    draw_pixel_bitmap(draw, bmp, x, y, scale)
    draw_pixel_text(draw, text, x + len(bmp[0]) * scale + 18, y, scale)


def draw_callout(overlay, callout, t, w, h):
    elapsed = t - callout["start"]
    if elapsed < 0:
        return
    full_text = callout["text"].upper()
    n_chars = min(len(full_text), max(1, int(elapsed * float(callout.get("type_speed", 26)))))
    shown_text = full_text[:n_chars]

    scale = 5
    lx, ly = int(callout["label_pos"][0] * w), int(callout["label_pos"][1] * h)
    ax, ay = int(callout["anchor"][0] * w), int(callout["anchor"][1] * h)
    text_w, text_h = measure_pixel_text(full_text, scale)
    sx, sy = lx + text_w // 2, ly + text_h + 14

    prog = min(1.0, elapsed / 0.25)
    cax, cay = int(sx + (ax - sx) * prog), int(sy + (ay - sy) * prog)

    draw = ImageDraw.Draw(overlay)
    draw.line([(sx, sy), (cax, cay)], fill=(0, 0, 0, 220), width=8)
    draw.line([(sx, sy), (cax, cay)], fill=(255, 255, 255, 255), width=4)
    if prog >= 0.95:
        r = 6
        draw.rectangle([ax - r - 2, ay - r - 2, ax + r + 2, ay + r + 2], fill=(0, 0, 0, 255))
        draw.rectangle([ax - r, ay - r, ax + r, ay + r], fill=(255, 255, 255, 255))
    draw_pixel_text(draw, shown_text, lx, ly, scale)


def draw_sprite(img, sprite, palette, cx, cy, px=1, flip=False):
    draw = ImageDraw.Draw(img, "RGBA")
    h, w = len(sprite), len(sprite[0])
    x0, y0 = int(round(cx)) - (w * px) // 2, int(round(cy)) - (h * px) // 2
    for r, row in enumerate(sprite):
        seq = row[::-1] if flip else row
        for c, ch in enumerate(seq):
            if ch in palette:
                x, y = x0 + c * px, y0 + r * px
                if px == 1:
                    draw.point((x, y), fill=palette[ch])
                else:
                    draw.rectangle([x, y, x + px - 1, y + px - 1], fill=palette[ch])


def draw_sparkle(draw, cx, cy, size, color=(255, 255, 255, 255)):
    if size <= 0:
        return
    draw.rectangle([cx, cy - size, cx, cy + size], fill=color)
    draw.rectangle([cx - size, cy, cx + size, cy], fill=color)
    if size >= 2:
        draw.rectangle([cx - 1, cy - 1, cx + 1, cy + 1], fill=color)


def load_clip_native(clip_path: Path, n_frames: int, fps: int) -> list[Image.Image]:
    cmd = [
        "ffmpeg", "-y", "-i", str(clip_path),
        "-vf", f"fps={fps},scale={NW}:{NH}:force_original_aspect_ratio=increase,crop={NW}:{NH}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    raw = proc.stdout
    fb = NW * NH * 3
    total = max(1, len(raw) // fb)
    return [Image.frombytes("RGB", (NW, NH), raw[min(i, total - 1) * fb : (min(i, total - 1) + 1) * fb]) for i in range(n_frames)]


def deform_skin(base_arr: np.ndarray, amp: float, redness: float, y_epidermis: int = 142, blister_tint: bool = False) -> np.ndarray:
    """Physically shifts epidermis + dermis up (amp > 0 swelling) or down (amp < 0 impact compression)."""
    if abs(amp) <= 0.1 and redness <= 0.01:
        return base_arr.copy()
    out = base_arr.copy()
    cx, sigma = NW * 0.50, 40.0
    y_top, y_bot = max(0, y_epidermis - 42), min(NH, y_epidermis + 120)
    for x in range(NW):
        g = math.exp(-0.5 * ((x - cx) / sigma) ** 2)
        shift = int(round(amp * g))
        if shift > 0:
            for y in range(y_top, y_bot):
                sy = y + shift
                out[y, x] = base_arr[sy, x] if sy < y_bot else base_arr[y_bot - 1, x]
        elif shift < 0:
            s = -shift
            for y in range(y_top, y_bot):
                sy = y - s
                out[y, x] = base_arr[sy, x] if sy >= y_top else (0, 0, 0)
        if redness > 0.01 and g > 0.15:
            d0 = max(0, y_epidermis - max(0, shift) - 4)
            d1 = min(NH, y_epidermis + 78 - max(0, shift) // 2)
            strength = redness * g * (0.58 if blister_tint else 0.50)
            region = out[d0:d1, x].astype(np.float32)
            non_black = (region[:, 0] + region[:, 1] + region[:, 2]) > 30
            target = np.array([250.0, 224.0, 118.0] if blister_tint else [235.0, 68.0, 62.0], dtype=np.float32)
            region[non_black] = region[non_black] * (1.0 - strength) + target * strength
            out[d0:d1, x] = np.clip(region, 0, 255).astype(np.uint8)
    return out


def zoom_crop(img: Image.Image, zoom: float, cx_norm: float = 0.5, cy_norm: float = 0.5) -> Image.Image:
    if zoom <= 1.001:
        return img
    w, h = img.size
    cw, ch = max(16, int(round(w / zoom))), max(16, int(round(h / zoom)))
    cx, cy = int(round(w * cx_norm)), int(round(h * cy_norm))
    left = max(0, min(w - cw, cx - cw // 2))
    top = max(0, min(h - ch, cy - ch // 2))
    return img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.Resampling.NEAREST)


def render_project(project_dir: Path) -> Path:
    sb_path = project_dir / "storyboard.json"
    sb = json.loads(sb_path.read_text(encoding="utf-8"))
    fps = int(sb.get("fps", 30))
    total_dur = float(sb.get("total_duration", 28.0))
    total_frames = int(round(total_dur * fps))
    slug = sb.get("slug", project_dir.name)
    mechanism = sb.get("mechanism", "puncture")

    # 1. Audio mix (5-channel 8-bit BGM or external BGM + Foley SFX)
    wav_path = project_dir / "build" / "sfx.wav"
    synthesize_track(project_dir, wav_path)

    # 2. Load 16-bit base plates + optional hybrid AI video clips
    assets = sb.get("assets", {})
    macro_plate = Image.open(project_dir / assets.get("macro_clean", "frames/macro_clean.png")).convert("RGB").resize((NW, NH), Image.Resampling.NEAREST)
    micro_plate = Image.open(project_dir / assets.get("micro_clean", "frames/micro_clean.png")).convert("RGB").resize((NW, NH), Image.Resampling.NEAREST)
    macro_arr, micro_arr = np.array(macro_plate), np.array(micro_plate)

    macro_clip_frames = None
    if assets.get("macro_clip") and (project_dir / assets["macro_clip"]).exists():
        print(f"[HYBRID] Using AI video clip for macro hook: {assets['macro_clip']}")
        macro_clip_frames = load_clip_native(project_dir / assets["macro_clip"], int(4.2 * fps), fps)

    healed_clip_frames = None
    if assets.get("healed_clip") and (project_dir / assets["healed_clip"]).exists():
        print(f"[HYBRID] Using AI video clip for healed ending: {assets['healed_clip']}")
        healed_clip_frames = load_clip_native(project_dir / assets["healed_clip"], int(4.2 * fps), fps)

    mcfg = sb.get("macro_config", {})
    ucfg = sb.get("micro_config", {})
    tx, ty = mcfg.get("target_xy", [148, 294])
    actor = mcfg.get("actor", "mosquito")
    bump_col = tuple(mcfg.get("bump_color", [224, 72, 68]))
    bump_max_r = int(mcfg.get("bump_max_radius", 11))
    zoom_tx, zoom_ty = mcfg.get("zoom_target_norm", [0.58, 0.61])

    cap_y0 = float(ucfg.get("capillary_y_base", 294.0))
    epi_y = int(ucfg.get("epidermis_y", 142))
    lymph_x = int(ucfg.get("lymph_x", 233))
    p_outer = tuple(ucfg.get("particle_color_outer", [116, 214, 34]))
    p_inner = tuple(ucfg.get("particle_color_inner", [198, 255, 86]))
    swell_max = float(ucfg.get("swell_amp", 22.0))
    swell_red = float(ucfg.get("swell_redness", 1.0))
    n_macs = int(ucfg.get("macrophage_count", 4))
    nerve_x, nerve_y = ucfg.get("nerve_xy", [48, 232])

    # 3. Deterministic particles & macrophage hunt waypoints
    rng = np.random.default_rng(42)
    num_particles = 16
    particles = []
    for i in range(num_particles):
        ang = rng.uniform(-math.pi * 0.85, -math.pi * 0.15)
        dist = rng.uniform(10.0, 52.0)
        particles.append({
            "spawn_t": 5.2 + (i / num_particles) * 3.0,
            "tx": NW * 0.50 + math.cos(ang) * dist * 1.15,
            "ty": (cap_y0 - 36.0) + math.sin(ang) * dist * 0.85 - rng.uniform(0, 22),
            "size": int(rng.choice([2, 3, 3])),
            "phase": rng.uniform(0, 6.28),
            "eaten_t": 999.0,
        })

    order = sorted(range(num_particles), key=lambda idx: particles[idx]["tx"])
    mac_targets = [[] for _ in range(n_macs)]
    for rank, idx in enumerate(order):
        mac_targets[min(n_macs - 1, rank * n_macs // num_particles)].append(idx)

    mac_waypoints = []
    for m_id in range(n_macs):
        hx = 78.0 + (116.0 * m_id / max(1, n_macs - 1))
        hy = cap_y0 - 6.0
        wps = [(15.0 + m_id * 0.12, hx, hy + 10), (15.5 + m_id * 0.12, hx, hy - 14)]
        for k, s_idx in enumerate(mac_targets[m_id]):
            eat_t = 16.0 + m_id * 0.15 + k * 0.82
            particles[s_idx]["eaten_t"] = eat_t
            wps.append((eat_t, particles[s_idx]["tx"], particles[s_idx]["ty"]))
        wps.append((20.2, hx, hy + 4))
        mac_waypoints.append(wps)

    sparkles = [
        {"spawn_t": 9.6 + (i / 24.0) * 1.4, "x": NW * 0.50 + rng.uniform(-68, 68), "y": rng.uniform(epi_y + 24, cap_y0 - 28), "phase": rng.uniform(0, 6.28), "size": int(rng.choice([1, 2, 2, 3]))}
        for i in range(24)
    ]
    lymph_drops = [{"offset": i / 14.0, "size": int(rng.choice([3, 4, 4]))} for i in range(14)]

    def cap_y(x):
        return cap_y0 - 7.0 * math.sin((x / NW) * math.pi * 1.15) + 9.0 * (x / NW)

    def interp_wps(wps, t):
        if t <= wps[0][0]:
            return wps[0][1], wps[0][2], False
        if t >= wps[-1][0]:
            return wps[-1][1], wps[-1][2], False
        for i in range(len(wps) - 1):
            t0, x0, y0 = wps[i]
            t1, x1, y1 = wps[i + 1]
            if t0 <= t <= t1:
                u = (t - t0) / max(0.001, t1 - t0)
                u = u * u * (3.0 - 2.0 * u)
                return x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, (x1 < x0)
        return wps[-1][1], wps[-1][2], False

    def render_macro(t: float, healed: bool) -> Image.Image:
        if not healed and macro_clip_frames is not None:
            return macro_clip_frames[min(len(macro_clip_frames) - 1, max(0, int(t * fps)))]
        if healed and healed_clip_frames is not None:
            return healed_clip_frames[min(len(healed_clip_frames) - 1, max(0, int((t - 24.5) * fps)))]

        frame = Image.fromarray(macro_arr.copy(), "RGB").convert("RGBA")
        draw = ImageDraw.Draw(frame, "RGBA")
        if not healed:
            if actor in ("mosquito", "bee"):
                spr_u, spr_d, pal = (MOSQUITO_UP, MOSQUITO_DOWN, MOSQUITO_PAL) if actor == "mosquito" else (BEE_UP, BEE_DOWN, BEE_PAL)
                if t < 1.1:
                    u = t / 1.1
                    mx = 30 + (tx - 30) * u
                    my = 160 + (ty - 18 - 160) * u + math.sin(t * 16.0) * 8.0
                    draw_sprite(frame, spr_u if ((int(t * fps) // 2) % 2 == 0) else spr_d, pal, mx, my, px=3)
                elif t < 2.4:
                    my = ty - 16 + (1 if int(t * 20) % 2 == 0 else 0)
                    draw_sprite(frame, spr_u if (int(t * fps) % 2 == 0) else spr_d, pal, tx, my, px=3)
                    draw.rectangle([tx + 12, ty - 2, tx + 15, ty + 1], fill=(220, 28, 28, 255))
                elif t < 3.3:
                    u = (t - 2.4) / 0.9
                    draw_sprite(frame, spr_u if ((int(t * fps) // 2) % 2 == 0) else spr_d, pal, tx - 170 * u, (ty - 16) - 130 * u, px=3, flip=True)
            elif actor == "splinter":
                # Wooden shard drops in at an angle, jabs the skin and stays embedded
                dx, dy = 0.5, -0.87
                bx, by = tx + 10, ty + 1
                if t < 1.1:
                    u = t / 1.1
                    u = u * u
                    cx_, cy_ = bx + 70 * (1 - u), by - 110 * (1 - u)
                    vis = 22
                else:
                    cx_, cy_, vis = bx, by, 22 if t < 1.3 else 13
                    if 1.1 <= t <= 1.35:
                        for ang in (-2.6, -2.0, -1.1, -0.5):
                            draw.line([(bx, by - 1), (bx + int(9 * math.cos(ang)), by - 1 + int(9 * math.sin(ang)))], fill=(255, 255, 255, 255), width=1)
                ex, ey = cx_ + dx * vis, cy_ + dy * vis
                draw.line([(cx_, cy_), (ex, ey)], fill=(60, 34, 16, 255), width=5)
                draw.line([(cx_, cy_), (ex, ey)], fill=(150, 98, 50, 255), width=3)
                draw.line([(cx_ + 1, cy_), (ex + 1, ey)], fill=(206, 150, 84, 255), width=1)
            elif actor == "mallet" and t < 1.8:
                # Wooden mallet bonk + comic impact rays
                if t < 0.9:
                    my = int(ty - 90 + 82 * (t / 0.9) ** 2)
                else:
                    my = int(ty - 8 - 80 * ((t - 0.9) / 0.9))
                draw.rectangle([tx - 18, my - 22, tx + 18, my], fill=(168, 108, 56, 255), outline=(62, 34, 16, 255))
                if 0.85 <= t <= 1.25:
                    for ang in (-2.4, -1.9, -1.2, -0.7):
                        draw.line([(tx, ty - 4), (tx + int(24 * math.cos(ang)), ty - 4 + int(24 * math.sin(ang)))], fill=(255, 255, 255, 255), width=2)
            elif actor == "shoe_rub" and t < 2.6:
                dx = int(12 * math.sin(t * 16.0))
                draw.rectangle([tx - 24 + dx, ty - 10, tx + 24 + dx, ty + 4], fill=(195, 48, 52, 255), outline=(45, 16, 18, 255))
                if int(t * 15) % 2 == 0:
                    draw_sparkle(draw, tx + dx, ty - 12, 3, (255, 235, 120, 255))

            if t >= 1.5:
                u = min(1.0, (t - 1.5) / 1.4)
                r = int(round(2 + (bump_max_r - 2) * u))
                draw.ellipse([tx + 10 - r, ty - r // 2 - 2, tx + 10 + r, ty + r // 2 + 1], fill=(*bump_col, 210))
        else:
            u = max(0.0, min(1.0, (t - 24.5) / 1.4))
            if u < 1.0:
                r = int(round(bump_max_r * (1.0 - u)))
                if r > 0:
                    draw.ellipse([tx + 10 - r, ty - r // 2 - 2, tx + 10 + r, ty + r // 2 + 1], fill=(*bump_col, int(200 * (1.0 - u))))
            if t >= 25.3:
                su = t - 25.3
                draw_sparkle(draw, tx - 6, ty - 38, 1 + int(2.5 * abs(math.sin(su * 4.5))))
                draw_sparkle(draw, tx + 8, ty - 22, 1 + int(2.0 * abs(math.sin(su * 4.5 + 1.4))))
                draw_sparkle(draw, tx - 16, ty - 24, 1 + int(2.0 * abs(math.sin(su * 4.5 + 2.8))))
        return frame.convert("RGB")

    def render_micro(t: float) -> Image.Image:
        # Swelling / compression envelope based on mechanism
        if mechanism == "impact" and 4.2 <= t < 6.4:
            # Downward blunt compression before hematoma rebounds upward!
            u = math.sin(((t - 4.2) / 2.2) * math.pi)
            amp, redness = -16.0 * u, 0.35 * u
        elif t < 9.5:
            amp, redness = 0.0, 0.0
        elif t < 11.4:
            u = (t - 9.5) / 1.9
            u = u * u * (3.0 - 2.0 * u)
            amp, redness = swell_max * u, swell_red * u
        elif t < 16.0:
            amp = swell_max + 1.5 * math.sin((t - 11.4) * 5.0)
            redness = swell_red
        elif t < 20.5:
            u = (t - 16.0) / 4.5
            amp, redness = swell_max - (swell_max * 0.28) * u, swell_red * (1.0 - 0.35 * u)
        elif t < 24.0:
            u = (t - 20.5) / 3.5
            u = u * u * (3.0 - 2.0 * u)
            amp, redness = (swell_max * 0.72) * (1.0 - u), (swell_red * 0.65) * (1.0 - u)
        else:
            amp, redness = 0.0, 0.0

        deformed = deform_skin(micro_arr, amp, redness, y_epidermis=epi_y, blister_tint=(mechanism == "friction"))
        frame = Image.fromarray(deformed, "RGB").convert("RGBA")
        draw = ImageDraw.Draw(frame, "RGBA")

        # Continuous flowing RBCs
        for i in range(18):
            x = ((i * (NW + 20) / 18) + t * 38.0) % (NW + 20) - 10
            y = cap_y(x) + ((i % 3) - 1) * 4.2 + math.sin(t * 4.0 + i) * 0.8
            ix, iy = int(round(x)), int(round(y))
            draw.rectangle([ix - 2, iy - 1, ix + 2, iy + 1], fill=(135, 14, 18, 255))
            draw.rectangle([ix - 1, iy - 1, ix + 1, iy + 1], fill=(224, 38, 42, 255))
            draw.point((ix - 1, iy - 1), fill=(255, 118, 110, 255))

        # Mechanism-specific Act 2 tool/trigger
        if mechanism == "puncture" and 4.0 <= t <= 9.45:
            if t < 5.1:
                u = (t - 4.0) / 1.1
                tip_y = int((cap_y0 - 8) * (u * u * (3.0 - 2.0 * u)))
                pulsing = False
            elif t < 8.6:
                tip_y = int(cap_y0 - 8 + round(math.sin(t * 14.0) * 1.5))
                pulsing = True
            else:
                tip_y = int((cap_y0 - 8) * (1.0 - (t - 8.6) / 0.85))
                pulsing = False
            cx = NW // 2
            if actor == "splinter":
                draw.rectangle([cx - 3, 0, cx + 2, tip_y], fill=(60, 34, 16, 255))
                draw.rectangle([cx - 2, 0, cx + 1, tip_y], fill=(150, 98, 50, 255))
                draw.rectangle([cx - 1, 0, cx - 1, tip_y], fill=(206, 150, 84, 255))
            else:
                draw.rectangle([cx - 2, 0, cx + 1, tip_y], fill=(26, 20, 34, 255))
                draw.rectangle([cx - 1, 0, cx - 1, tip_y], fill=(78, 66, 94, 255))
            if pulsing:
                py = int((t * 140) % max(10, tip_y))
                draw.rectangle([cx - 2, py, cx + 1, min(tip_y, py + 6)], fill=(*p_inner, 255))
            draw.rectangle([cx - 1, tip_y, cx, tip_y + 5], fill=(20, 16, 26, 255))
        elif mechanism == "impact" and 4.0 <= t <= 6.8:
            u = math.sin(max(0.0, min(1.0, (t - 4.2) / 2.2)) * math.pi)
            bar_y = int(epi_y - 26 + 34 * u)
            draw.rectangle([NW // 2 - 48, 0, NW // 2 + 48, bar_y], fill=(156, 96, 48, 255), outline=(60, 30, 14, 255))
        elif mechanism == "friction" and 4.0 <= t <= 9.5:
            dx = int(28 * math.sin((t - 4.0) * 10.0))
            draw.rectangle([NW // 2 - 44 + dx, epi_y - 18, NW // 2 + 44 + dx, epi_y - 1], fill=(190, 48, 52, 255), outline=(45, 14, 16, 255))
            if int(t * 14) % 2 == 0:
                draw_sparkle(draw, NW // 2 + dx, epi_y - 2, 3, (255, 240, 130, 255))

        # Foreign / inflammatory particles (saliva / pooled blood / fluid debris)
        for s in particles:
            if t >= s["spawn_t"] and t < s["eaten_t"]:
                travel = 1.0 - (1.0 - min(1.0, (t - s["spawn_t"]) / 0.9)) ** 2
                sx = NW * 0.50 + (s["tx"] - NW * 0.50) * travel + math.sin(t * 4.5 + s["phase"]) * 1.5
                sy = (cap_y0 - 30.0) + (s["ty"] - (cap_y0 - 30.0)) * travel + math.cos(t * 3.8 + s["phase"]) * 1.5 - max(0.0, amp) * 0.35
                ix, iy, r = int(round(sx)), int(round(sy)), s["size"]
                draw.ellipse([ix - r, iy - r, ix + r, iy + r], fill=(*p_outer, 255))
                draw.ellipse([ix - r + 1, iy - r + 1, ix + r - 1, iy + r - 1], fill=(*p_inner, 255))
            elif 0.0 <= (t - s["eaten_t"]) < 0.22:
                draw_sparkle(draw, int(round(s["tx"])), int(round(s["ty"] - max(0.0, amp) * 0.35)), 3, (255, 248, 160, 255))

        # Histamine / inflammation sparkles
        if 9.6 <= t <= 15.6:
            fade = 1.0 if t < 14.5 else max(0.0, 1.0 - (t - 14.5) / 1.1)
            for sp in sparkles:
                if t >= sp["spawn_t"]:
                    tw = 0.5 + 0.5 * math.sin(t * 9.0 + sp["phase"])
                    if tw > 0.35:
                        draw_sparkle(draw, int(sp["x"] + math.sin(t * 2.5 + sp["phase"]) * 2), int(sp["y"] - max(0.0, amp) * 0.45), max(1, int(round(sp["size"] * tw))), (255, 210, 255, int(245 * fade)))

        # Nerve spark
        if 12.2 <= t <= 14.8 and abs(math.sin((t - 12.2) * 14.0)) > 0.45:
            draw_sparkle(draw, nerve_x, nerve_y, 4, (255, 242, 110, 230))
            draw_sparkle(draw, nerve_x + 6, nerve_y - 16, 2, (255, 255, 200, 220))

        # Chomping macrophages
        if 15.0 <= t <= 20.5:
            for m_id, wps in enumerate(mac_waypoints):
                mx, my, flip = interp_wps(wps, t)
                spr = MACROPHAGE_OPEN if ((int((t + m_id * 0.09) * 6.5)) % 2 == 0) else MACROPHAGE_CLOSED
                draw_sprite(frame, spr, MACROPHAGE_PAL, mx, my - max(0.0, amp) * 0.25, px=2, flip=flip)

        # Lymphatic vessel fluid drainage
        if 20.5 <= t <= 24.5:
            for ld in lymph_drops:
                prog = (ld["offset"] + (t - 20.5) * 0.42) % 1.0
                ly = int(epi_y + 30 + prog * 235)
                lx = int(lymph_x + 5.0 * math.sin((ly - 170) / 55.0))
                r = ld["size"]
                draw.ellipse([lx - r, ly - r - 1, lx + r, ly + r + 1], fill=(165, 248, 255, 220))
                draw.ellipse([lx - r + 1, ly - r, lx + r - 1, ly + r], fill=(242, 255, 255, 255))

        return frame.convert("RGB")

    output_mp4 = project_dir / f"output_{slug}.mp4"
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{OUT_W}x{OUT_H}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        str(output_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    try:
        for f_idx in range(total_frames):
            t = f_idx / fps
            if t < 3.45:
                native = render_macro(t, healed=False)
            elif t < 4.05:
                u = (t - 3.45) / 0.60
                native = Image.blend(zoom_crop(render_macro(t, False), 1.0 + 2.4 * u * u, zoom_tx, zoom_ty), render_micro(4.0), u * u)
            elif t < 24.0:
                native = render_micro(t)
                if 15.2 <= t <= 20.2:
                    z = 1.0 + 0.16 * (min(1.0, (t - 15.2) / 0.7) if t < 15.9 else (min(1.0, (20.2 - t) / 0.7) if t > 19.5 else 1.0))
                    native = zoom_crop(native, z, 0.50, 0.50)
            elif t < 24.6:
                u = (t - 24.0) / 0.60
                native = Image.blend(render_micro(24.0), zoom_crop(render_macro(24.6, True), 1.0 + 2.2 * (1.0 - u) ** 2, zoom_tx, zoom_ty), u)
            else:
                native = render_macro(t, healed=True)

            up = native.resize((OUT_W, OUT_H), Image.Resampling.NEAREST)
            overlay = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
            for hud in sb.get("hud_events", []):
                if hud["start"] <= t <= hud["end"]:
                    draw_hud(overlay, hud["icon"], hud["text"])
            for callout in sb.get("callouts", []):
                if callout["start"] <= t <= callout["end"]:
                    draw_callout(overlay, callout, t, OUT_W, OUT_H)

            proc.stdin.write(Image.alpha_composite(up.convert("RGBA"), overlay).convert("RGB").tobytes())
    finally:
        if proc.stdin:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("FFmpeg encoding failed")

    # Export ready-to-post publish.txt
    topic_name = sb.get("topic", slug)
    default_caption = f"How {topic_name} Work #animation #science #medical #8bit"
    pub_path = project_dir / "publish.txt"
    pub_path.write_text(
        f"Topic: {topic_name}\n"
        f"Mechanism: {mechanism}\n"
        f"Video: {output_mp4.name} ({OUT_W}x{OUT_H}, {fps}fps, {total_dur:.1f}s)\n\n"
        f"Caption (Instagram Reels / YouTube Shorts / TikTok):\n"
        f"{sb.get('caption', default_caption)}\n",
        encoding="utf-8",
    )
    print(f"Rendered: {output_mp4}")
    print(f"Publish copy: {pub_path}")
    return output_mp4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render 16-bit Pixel Science Reel")
    parser.add_argument("--project", required=True, help="Project directory containing storyboard.json")
    args = parser.parse_args()
    render_project(Path(args.project).resolve())
