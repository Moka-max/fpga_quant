"""Generate dark-mode animated GIFs for fpga_quant_project/README.md."""

from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

BG = (13, 17, 23)        # #0d1117 GitHub dark
CARD = (22, 27, 34)      # #161b22
BORDER = (48, 54, 61)    # #30363d
CYAN = (88, 166, 255)    # #58a6ff
GREEN = (63, 185, 80)    # #3fb950
AMBER = (240, 136, 62)   # #f0883e
PURPLE = (188, 140, 255) # #bc8cff
TEXT = (230, 237, 243)   # #e6edf3
MUTED = (139, 148, 158)  # #8b949e


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def build_hero_banner() -> Path:
    w, h = 960, 220
    n_frames = 40
    frames: list[Image.Image] = []

    f_title = _load_font(26, bold=True)
    f_sub = _load_font(14, bold=False)
    f_badge = _load_font(12, bold=True)
    f_mono = _load_font(11, bold=False)

    for idx in range(n_frames):
        img = Image.new("RGB", (w, h), BG)
        draw = ImageDraw.Draw(img)

        # Subtle grid lines
        for gx in range(0, w, 40):
            draw.line([(gx, 0), (gx, h)], fill=(20, 26, 35), width=1)
        for gy in range(0, h, 40):
            draw.line([(0, gy), (w, gy)], fill=(20, 26, 35), width=1)

        # Outer frame
        draw.rounded_rectangle([8, 8, w - 9, h - 9], radius=12, outline=BORDER, width=2)

        # Animated RTL clock square wave at top right
        clk_x0, clk_y0 = 670, 24
        pts = []
        phase = idx * 0.4
        for i in range(60):
            x = clk_x0 + i * 4.2
            bit = 1 if math.sin((i * 0.55) - phase) >= 0 else 0
            y = clk_y0 + (0 if bit else 16)
            if pts:
                pts.append((x, pts[-1][1]))
            pts.append((x, y))
        draw.line(pts, fill=GREEN, width=2)
        draw.text((clk_x0, clk_y0 + 22), f"CLK 27MHz  |  T={idx:02d}  |  1 VEC/CLK", fill=MUTED, font=f_mono)

        # Title & subtitle
        draw.text((32, 28), "FPGA-BASED LOW-LATENCY", fill=CYAN, font=f_title)
        draw.text((32, 60), "QUANTITATIVE TRADING SYSTEM", fill=TEXT, font=f_title)
        draw.text(
            (32, 98),
            "5-Level Order Book RTL  •  35-Cycle Feature Engine  •  Adaptive Neural SSM  •  Gowin GW2AR-18",
            fill=MUTED,
            font=f_sub,
        )

        # Animated OBI waveform bar at bottom
        wave_y = 140
        for b in range(44):
            bx = 32 + b * 20
            amp = math.sin(b * 0.35 - idx * (2 * math.pi / n_frames)) * 18
            color = GREEN if amp >= 0 else AMBER
            y_top = wave_y - max(0, amp)
            y_bot = wave_y + max(0, -amp)
            draw.rounded_rectangle([bx, y_top, bx + 12, y_bot + 2], radius=3, fill=color)

        # Status pills
        pills = [
            ("8 VERILOG MODULES", CYAN),
            ("35-CYCLE LATENCY", GREEN),
            ("0 RTL MISMATCHES", PURPLE),
            ("TANG NANO 20K", AMBER),
        ]
        px = 32
        for p_idx, (label, col) in enumerate(pills):
            pulse = (idx // 10) == p_idx
            fill_col = (30, 40, 56) if pulse else CARD
            outline_col = col if pulse else BORDER
            tw = len(label) * 8 + 20
            draw.rounded_rectangle([px, 174, px + tw, 200], radius=6, fill=fill_col, outline=outline_col, width=1)
            draw.text((px + 10, 180), label, fill=col, font=f_badge)
            px += tw + 12

        frames.append(img.convert("P", palette=Image.Palette.ADAPTIVE, colors=64))

    out = ASSETS_DIR / "hero_banner.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=65, loop=0, optimize=True)
    return out


def build_pipeline_animation() -> Path:
    w, h = 960, 340
    n_frames = 50
    frames: list[Image.Image] = []

    f_hdr = _load_font(16, bold=True)
    f_box = _load_font(13, bold=True)
    f_sm = _load_font(11, bold=False)

    stages = [
        ("L2 ORDER BOOK", "5-Level Bid/Ask\nShoonya Replay", CYAN, 30),
        ("FEATURE ENGINE", "OBI | WOBI | Mid\nSpread | Micro | Mom\n35 Cycles (RTL)", GREEN, 215),
        ("ADAPTIVE SSM", "State-Space Model\nIC +0.2021 (H=5)\nPython / PyTorch", PURPLE, 415),
        ("SIGNAL GEN", "Q8.8 Threshold\nConfidence & Expiry\n1 Cycle (800 cells)", AMBER, 610),
        ("RISK MANAGER", "Kill Switch | MaxQty\nInventory & PnL\n1 Cycle (610 cells)", GREEN, 790),
    ]
    box_w, box_h = 150, 120
    box_y = 95

    for idx in range(n_frames):
        img = Image.new("RGB", (w, h), BG)
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([8, 8, w - 9, h - 9], radius=12, outline=BORDER, width=2)

        draw.text((28, 24), "SYNCHRONIZED HARDWARE–SOFTWARE PIPELINE", fill=TEXT, font=f_hdr)
        draw.text((28, 48), "Deterministic 1 Feature Vector / Clock  •  Bit-Exact Python–Verilog Verification", fill=MUTED, font=f_sm)

        # Packet x position sweeping from left to right
        pkt_x = 30 + (idx / (n_frames - 1)) * (w - 80)
        bus_y = box_y + box_h // 2

        # Draw connecting bus arrows
        for i in range(len(stages) - 1):
            x1 = stages[i][3] + box_w
            x2 = stages[i + 1][3]
            draw.line([(x1, bus_y), (x2, bus_y)], fill=BORDER, width=3)
            draw.polygon([(x2 - 8, bus_y - 5), (x2, bus_y), (x2 - 8, bus_y + 5)], fill=CYAN)

        # Draw stage boxes with active highlight when packet passes
        active_stage = 0
        for s_idx, (title, body, col, sx) in enumerate(stages):
            is_active = sx <= pkt_x <= sx + box_w + 30
            if is_active:
                active_stage = s_idx
            b_fill = (28, 36, 48) if is_active else CARD
            b_out = col if is_active else BORDER
            draw.rounded_rectangle([sx, box_y, sx + box_w, box_y + box_h], radius=10, fill=b_fill, outline=b_out, width=2)
            draw.text((sx + 12, box_y + 12), title, fill=col, font=f_box)
            draw.multiline_text((sx + 12, box_y + 38), body, fill=TEXT if is_active else MUTED, font=f_sm, spacing=4)

        # Moving glowing packet
        draw.ellipse([pkt_x - 8, bus_y - 8, pkt_x + 8, bus_y + 8], fill=CYAN, outline=TEXT, width=2)

        # Bottom telemetry bar
        draw.rounded_rectangle([28, 245, w - 28, 312], radius=8, fill=CARD, outline=BORDER, width=1)
        stage_name = stages[active_stage][0]
        draw.text((44, 258), f"ACTIVE STAGE: {stage_name}", fill=CYAN, font=f_box)
        draw.text(
            (44, 282),
            "RTL Tests: 70/70 Feature Engine  |  162/162 Signal Gen  |  163/163 Risk Mgr  |  0 Latches (synth_gowin)",
            fill=MUTED,
            font=f_sm,
        )

        # Progress bar inside telemetry
        prog_w = int(((idx + 1) / n_frames) * 260)
        draw.rounded_rectangle([650, 260, 910, 274], radius=4, fill=BG, outline=BORDER, width=1)
        draw.rounded_rectangle([650, 260, 650 + prog_w, 274], radius=4, fill=GREEN)

        frames.append(img.convert("P", palette=Image.Palette.ADAPTIVE, colors=64))

    out = ASSETS_DIR / "pipeline_animation.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=65, loop=0, optimize=True)
    return out


if __name__ == "__main__":
    p1 = build_hero_banner()
    p2 = build_pipeline_animation()
    print(f"Generated {p1} ({p1.stat().st_size} bytes)")
    print(f"Generated {p2} ({p2.stat().st_size} bytes)")
