"""Generates 6 profile-README themes: <theme>/hero.svg, <theme>/work.svg, <theme>/README.md.
Edit DATA below, rerun `python3 gen.py`. SVGs are self-contained (no web fonts, no JS) so GitHub renders them."""
import random
from pathlib import Path
from xml.sax.saxutils import escape as esc

OUT = Path(__file__).parent
SANS = "-apple-system, 'Segoe UI', Inter, 'Helvetica Neue', Helvetica, Arial, sans-serif"
SERIF = "'Iowan Old Style', 'Palatino Linotype', Palatino, Georgia, serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

NAME = "Shivam Johri"
ROLE = "Senior Forward Deployed Engineer · Amgen"
TAG = "I put agentic AI into production, and build the safety layers that keep it honest."
FACTS = [("10+", "years in ML"), ("4", "preprints"), ("2", "PyPI packages")]
PROJECTS = [
    ("tripwire", "Python", ["Prompt-injection firewall. Runs suspicious", "content in decoy agents before yours reads it."], "agent security"),
    ("kintrel", "Rust", ["Version control for AI agents. Many agents,", "one repo, merged per symbol, never blocked."], "multi-agent infra"),
    ("diff-guard", "Python", ["Blast-radius analysis for AI-written diffs.", "Pre-commit gate for Claude Code and Cursor."], "pip install diffguard-cli"),
    ("mnemo", "Python", ["Local-first agent memory that forgets on", "purpose. Ebbinghaus decay, served over MCP."], "agent memory"),
    ("botl-pdf", "Rust", ["PDF text extraction with a from-scratch", "Rust core. No poppler, no pdfium."], "pip install botlpdf"),
    ("GenNER", "Rust", ["Generative NER on small language models,", "LoRA adapters and continual learning."], "SLM fine-tuning"),
]
PAPERS = [
    ("Provenance-Graded Input for LLM Household Robots", "8 defenses vs. injected notes, peer robots and notifications", "24687445"),
    ("Side-Effect Ledgers for Context-Isolated Subtask Workers", "a ledger + commit check stops workers undoing earlier work", "24687441"),
    ("Self-Verifying Scene-Graph Memory", "long-horizon task success 0.15 → 0.60, open-weight LLMs", "21965132"),
    ("Dynamic Skill Safety Filters", "0 safety violations at 100% task success", "21965130"),
]
CAREER = [("2016", "TCS", "OCR at scale"), ("2021", "Accenture", "Document AI"), ("2024", "EPAM", "NER, +77% accuracy"),
          ("2025", "Suzega", "AI Architect"), ("2026", "Amgen", "Sr Forward Deployed Eng")]
LINKS = {"LinkedIn": "https://linkedin.com/in/shivam-johri", "Email": "mailto:shivamjohri247@gmail.com",
         "Zenodo": "https://zenodo.org/search?q=Shivam%20Johri", "Twitter": "https://twitter.com/sicdrummer247"}
GH = "https://github.com/Shivamjohri247/"

REDUCED = "@media (prefers-reduced-motion: reduce){*{animation:none!important}}"


def svg(w, h, body, style="", defs="", label=""):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}">'
            f'<style>{style}{REDUCED}</style><defs>{defs}</defs>{body}</svg>')


def t(x, y, s, size, fill, font=SANS, weight=400, extra=""):
    return f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" font-weight="{weight}" fill="{fill}" {extra}>{esc(s)}</text>'


def stars(n, w, h, seed, color="#fff", twinkle=0.3, rmax=1.3):
    r = random.Random(seed)
    out = []
    for i in range(n):
        cls = f' class="tw" style="animation-delay:-{r.uniform(0, 6):.1f}s"' if r.random() < twinkle else ""
        out.append(f'<circle cx="{r.uniform(0, w):.0f}" cy="{r.uniform(0, h):.0f}" r="{r.uniform(.3, rmax):.2f}" '
                   f'fill="{color}" opacity="{r.uniform(.3, .9):.2f}"{cls}/>')
    return "".join(out)


TWINKLE = "@keyframes tw{0%,100%{opacity:.15}50%{opacity:1}}.tw{animation:tw 4s ease-in-out infinite}"
GRAIN = ('<filter id="grain"><feTurbulence type="fractalNoise" baseFrequency=".9" numOctaves="2" stitchTiles="stitch"/>'
         '<feColorMatrix values="0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 0 0 0 .5 0"/></filter>')

# ---------------------------------------------------------------- shared work panel
def work_panel(th):
    """th: dict of colors/fonts + optional 'bg' (svg string) and 'defs'."""
    W, H = 1200, 980
    hf, bf = th["hfont"], th.get("bfont", SANS)
    b = [th["bg"](W, H)]
    def label(y, s):
        b.append(t(60, y, s.upper(), 13, th["accent"], MONO, 600, 'letter-spacing="3"'))
        b.append(f'<line x1="{60 + len(s) * 10.6 + 20:.0f}" y1="{y - 4}" x2="1140" y2="{y - 4}" stroke="{th["line"]}" stroke-width="1"/>')
    label(60, "Selected work")
    for i, (name, lang, lines, foot) in enumerate(PROJECTS):
        x, y = 60 + (i % 3) * 370, 85 + (i // 3) * 175
        b.append(f'<rect x="{x}" y="{y}" width="340" height="150" rx="{th["rx"]}" fill="{th["card"]}" stroke="{th["stroke"]}"/>')
        b.append(t(x + 24, y + 40, name, 22, th["title"], hf, th.get("hw", 600)))
        b.append(t(x + 316, y + 38, lang, 12, th["muted"], MONO, 400, 'text-anchor="end"'))
        for j, ln in enumerate(lines):
            b.append(t(x + 24, y + 72 + j * 21, ln, 14.5, th["text"], bf))
        b.append(t(x + 24, y + 130, foot, 12, th["accent"], MONO))
    label(470, "Research")
    for i, (title, res, doi) in enumerate(PAPERS):
        x, y = 60 + (i % 2) * 550, 495 + (i // 2) * 120
        b.append(f'<rect x="{x}" y="{y}" width="530" height="100" rx="{th["rx"]}" fill="{th["card"]}" stroke="{th["stroke"]}"/>')
        b.append(t(x + 24, y + 36, title, 16.5, th["title"], hf, th.get("hw", 600)))
        b.append(t(x + 24, y + 62, res, 14, th["text"], bf))
        b.append(t(x + 24, y + 84, f"doi:10.5281/zenodo.{doi}", 12, th["muted"], MONO))
    label(780, "Trajectory")
    y = 860
    b.append(f'<line x1="120" y1="{y}" x2="1080" y2="{y}" stroke="{th["line"]}" stroke-width="2"/>')
    b.append(f'<line x1="120" y1="{y}" x2="1080" y2="{y}" stroke="{th["accent"]}" stroke-width="2" class="draw"/>')
    for i, (yr, co, what) in enumerate(CAREER):
        x = 120 + i * 240
        now = i == len(CAREER) - 1
        if now:
            b.append(f'<circle cx="{x}" cy="{y}" r="16" fill="{th["accent"]}" opacity=".25" class="pulse"/>')
        b.append(f'<circle cx="{x}" cy="{y}" r="{7 if now else 5}" fill="{th["accent"] if now else th["card_solid"]}" stroke="{th["accent"]}" stroke-width="2"/>')
        b.append(t(x, y - 24, yr, 13, th["muted"], MONO, 400, 'text-anchor="middle"'))
        b.append(t(x, y + 36, co, 17, th["title"], hf, th.get("hw", 600), 'text-anchor="middle"'))
        b.append(t(x, y + 58, what, 13, th["accent"] if now else th["text"], bf, 400, 'text-anchor="middle"'))
    style = (TWINKLE + th.get("style", "") +
             "@keyframes draw{from{stroke-dashoffset:960}to{stroke-dashoffset:0}}.draw{stroke-dasharray:960;animation:draw 3s ease-out forwards}"
             "@keyframes pulse{0%,100%{transform:scale(1);opacity:.35}50%{transform:scale(1.6);opacity:0}}"
             ".pulse{transform-box:fill-box;transform-origin:center;animation:pulse 2.4s ease-out infinite}")
    return svg(W, H, "".join(b), style, th.get("defs", ""), "Selected work, research papers and career trajectory")


# ---------------------------------------------------------------- 1. Somnium (surreal night, Magritte-ish)
def somnium_hero():
    W, H = 1200, 440
    defs = ('<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0b1030"/><stop offset=".5" stop-color="#2e2363"/>'
            '<stop offset=".8" stop-color="#b0628a"/><stop offset="1" stop-color="#f4b98a"/></linearGradient>'
            '<linearGradient id="sea" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3b2a5e"/><stop offset="1" stop-color="#0a0a1e"/></linearGradient>'
            '<radialGradient id="glow"><stop offset="0" stop-color="#ffe9c9" stop-opacity=".55"/><stop offset="1" stop-color="#ffe9c9" stop-opacity="0"/></radialGradient>'
            '<radialGradient id="door"><stop offset="0" stop-color="#fff6dc"/><stop offset="1" stop-color="#ffcf8a"/></radialGradient>'
            '<filter id="soft"><feGaussianBlur stdDeviation="6"/></filter>' + GRAIN)
    def cloud(x, y, s, d, o=.9):
        return (f'<g class="drift" style="animation-duration:{d}s" opacity="{o}"><g transform="translate({x} {y}) scale({s})">'
                '<ellipse cx="0" cy="0" rx="60" ry="26" fill="#fde7f0"/><ellipse cx="40" cy="-14" rx="42" ry="30" fill="#fff4f8"/>'
                '<ellipse cx="-38" cy="-8" rx="36" ry="22" fill="#f7d6e6"/><ellipse cx="78" cy="4" rx="34" ry="18" fill="#f3cfe0"/></g></g>')
    hz = 318
    body = [
        f'<rect width="{W}" height="{hz}" fill="url(#sky)"/>', stars(90, W, 220, 1),
        '<circle cx="880" cy="140" r="170" fill="url(#glow)"/><circle cx="880" cy="140" r="64" fill="#fdf0da"/>',
        '<circle cx="903" cy="124" r="9" fill="#f1dfc2" opacity=".7"/><circle cx="862" cy="160" r="6" fill="#f1dfc2" opacity=".6"/>',
        cloud(620, 110, .9, 46), cloud(1060, 230, .7, 38, .8), cloud(760, 262, .55, 52, .7),
        f'<rect y="{hz}" width="{W}" height="{H - hz}" fill="url(#sea)"/>',
        f'<ellipse cx="880" cy="{hz + 40}" rx="40" ry="90" fill="#fdf0da" opacity=".16" filter="url(#soft)"/>',
    ]
    r = random.Random(7)
    for i in range(26):
        x, y, w = r.uniform(760, 1000), r.uniform(hz + 8, H - 20), r.uniform(10, 50)
        body.append(f'<line x1="{x:.0f}" y1="{y:.0f}" x2="{x + w:.0f}" y2="{y:.0f}" stroke="#fde7c8" stroke-width="1.4" class="tw" style="animation-delay:-{r.uniform(0, 4):.1f}s"/>')
    body += [
        # the floating door: a lit doorway standing on water
        '<g class="bob"><rect x="1018" y="204" width="56" height="108" rx="2" fill="url(#door)"/>'
        '<rect x="1012" y="198" width="68" height="116" rx="3" fill="none" stroke="#2a1c46" stroke-width="5"/>'
        '<rect x="1018" y="204" width="56" height="108" fill="#ffd9a0" opacity=".6" filter="url(#soft)"/>'
        '<circle cx="1064" cy="262" r="3" fill="#2a1c46"/></g>',
        f'<rect x="1018" y="{hz + 6}" width="56" height="90" fill="#ffd9a0" opacity=".14" filter="url(#soft)"/>',
        f'<rect width="{W}" height="{H}" filter="url(#grain)" opacity=".06"/>',
        t(80, 150, NAME, 70, "#fff6ea", SERIF, 400, 'letter-spacing="-1"'),
        t(84, 196, ROLE.upper(), 15, "#f6c9a6", SANS, 600, 'letter-spacing="3"'),
        t(84, 238, TAG, 19, "#efe3f5", SERIF, 400, 'font-style="italic" opacity=".9"'),
        t(84, 390, "Hyderabad  ·  agentic systems  ·  agent safety  ·  10+ years in ML", 14, "#cbbde6", MONO, 400, 'opacity=".85"'),
    ]
    style = (TWINKLE + "@keyframes drift{0%,100%{transform:translateX(0)}50%{transform:translateX(-46px)}}.drift{animation:drift 40s ease-in-out infinite}"
             "@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-6px)}}.bob{animation:bob 6s ease-in-out infinite}")
    return svg(W, H, "".join(body), style, defs, f"{NAME}, {ROLE}. {TAG}")


SOMNIUM = dict(hfont=SERIF, hw=400, accent="#f6b98f", title="#fff6ea", text="#d9cdec", muted="#9d8fc0", line="#3d3170",
               card="#ffffff0d", card_solid="#1b1640", stroke="#ffffff1f", rx=14,
               defs='<linearGradient id="bgg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0a0a1e"/><stop offset="1" stop-color="#1d1546"/></linearGradient>',
               bg=lambda w, h: f'<rect width="{w}" height="{h}" fill="url(#bgg)"/>' + stars(70, w, h, 3, twinkle=.2, rmax=1))

# ---------------------------------------------------------------- 2. Aurora glass
def aurora_hero():
    W, H = 1200, 440
    defs = '<filter id="blur" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="70"/></filter>' + GRAIN + \
           '<linearGradient id="nm" x1="0" x2="1"><stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="#cfc6ff"/></linearGradient>'
    blobs = [("#16e0c0", 260, 120, 220, 18), ("#7b5cff", 640, 320, 260, 24), ("#ff4fa3", 980, 110, 200, 21), ("#2b7bff", 1080, 380, 220, 27)]
    body = [f'<rect width="{W}" height="{H}" fill="#06060f"/>']
    for i, (c, x, y, r, d) in enumerate(blobs):
        body.append(f'<g class="b{i % 2}" style="animation-duration:{d}s"><circle cx="{x}" cy="{y}" r="{r}" fill="{c}" opacity=".55" filter="url(#blur)"/></g>')
    body += [
        f'<rect width="{W}" height="{H}" filter="url(#grain)" opacity=".07"/>',
        '<rect x="50" y="50" width="1100" height="340" rx="28" fill="#ffffff0f" stroke="#ffffff26"/>',
        '<rect x="90" y="88" width="330" height="32" rx="16" fill="#ffffff12" stroke="#ffffff22"/>',
        '<circle cx="110" cy="104" r="5" fill="#3ef0b0"/><circle cx="110" cy="104" r="5" fill="#3ef0b0" class="ping"/>',
        t(124, 109, "Now · Forward Deployed Engineering @ Amgen", 13, "#e9e6ff", SANS, 500),
        t(88, 200, NAME, 76, "url(#nm)", SANS, 700, 'letter-spacing="-2.5"'),
        t(92, 244, "Senior Forward Deployed Engineer", 22, "#d8d3ff", SANS, 500),
        t(92, 282, TAG, 16.5, "#b9b4d9", SANS),
    ]
    x = 92
    for chip in ["Agentic AI", "Multi-agent systems", "Agent safety", "Python", "Rust"]:
        w = len(chip) * 8 + 28
        body.append(f'<rect x="{x}" y="314" width="{w}" height="30" rx="15" fill="none" stroke="#ffffff33"/>')
        body.append(t(x + w / 2, 334, chip, 13, "#ecebff", SANS, 500, 'text-anchor="middle"'))
        x += w + 10
    for i, (n, l) in enumerate(FACTS):
        y = 140 + i * 82
        body.append(t(1100, y, n, 44, "#ffffff", SANS, 700, 'text-anchor="end" letter-spacing="-1"'))
        body.append(t(1100, y + 24, l.upper(), 11.5, "#b9b4d9", MONO, 400, 'text-anchor="end" letter-spacing="2"'))
    body.append('<line x1="900" y1="110" x2="900" y2="340" stroke="#ffffff1f"/>')
    style = ("@keyframes b0{0%,100%{transform:translate(0,0)}50%{transform:translate(70px,-30px)}}"
             "@keyframes b1{0%,100%{transform:translate(0,0)}50%{transform:translate(-80px,40px)}}"
             ".b0{animation:b0 20s ease-in-out infinite}.b1{animation:b1 24s ease-in-out infinite}"
             "@keyframes ping{0%{transform:scale(1);opacity:.8}100%{transform:scale(3);opacity:0}}"
             ".ping{transform-box:fill-box;transform-origin:center;animation:ping 2s ease-out infinite}")
    return svg(W, H, "".join(body), style, defs, f"{NAME}, {ROLE}. {TAG}")


AURORA = dict(hfont=SANS, accent="#8f7bff", title="#f4f2ff", text="#bdb8dc", muted="#7d78a3", line="#25233d",
              card="#ffffff0a", card_solid="#0b0b18", stroke="#ffffff1c", rx=18,
              defs='<filter id="blur" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="90"/></filter>',
              bg=lambda w, h: f'<rect width="{w}" height="{h}" fill="#06060f"/><circle cx="1100" cy="80" r="200" fill="#7b5cff" opacity=".25" filter="url(#blur)"/>'
                              f'<circle cx="80" cy="900" r="220" fill="#16e0c0" opacity=".16" filter="url(#blur)"/>')

# ---------------------------------------------------------------- 3. Constellation
def constellation_hero():
    W, H = 1200, 440
    defs = ('<radialGradient id="sp" cx=".65" cy=".45" r=".8"><stop offset="0" stop-color="#16214a"/><stop offset="1" stop-color="#03050d"/></radialGradient>'
            '<filter id="g" x="-200%" y="-200%" width="500%" height="500%"><feGaussianBlur stdDeviation="3"/></filter>'
            '<filter id="neb"><feGaussianBlur stdDeviation="40"/></filter>')
    nodes = {"agent": (900, 215), "tripwire": (760, 110), "mnemo": (1050, 100), "kintrel": (1090, 290),
             "diff-guard": (920, 360), "provenance": (720, 300), "ledger": (800, 400)}
    edges = [("agent", "tripwire"), ("agent", "mnemo"), ("agent", "kintrel"), ("kintrel", "diff-guard"),
             ("agent", "provenance"), ("provenance", "ledger"), ("tripwire", "provenance"), ("mnemo", "kintrel")]
    body = [f'<rect width="{W}" height="{H}" fill="url(#sp)"/>',
            '<ellipse cx="760" cy="230" rx="420" ry="70" fill="#5a6cff" opacity=".12" filter="url(#neb)" transform="rotate(-18 760 230)"/>',
            stars(220, W, H, 11, "#dfe6ff", .35)]
    for i, (a, b2) in enumerate(edges):
        (x1, y1), (x2, y2) = nodes[a], nodes[b2]
        body.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#9fb4ff" stroke-width="1" opacity=".45"/>'
                    f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#e4ecff" stroke-width="1.6" class="edge" style="animation-delay:-{i * .7:.1f}s"/>')
    for name, (x, y) in nodes.items():
        big = name == "agent"
        body.append(f'<circle cx="{x}" cy="{y}" r="{9 if big else 5}" fill="#cfe0ff" filter="url(#g)" class="tw" style="animation-duration:{5 + len(name) % 3}s"/>')
        body.append(f'<circle cx="{x}" cy="{y}" r="{4 if big else 2.4}" fill="#ffffff"/>')
        body.append(t(x + 12, y - 10, name.upper(), 10.5, "#aab8e8", MONO, 400, 'letter-spacing="2"'))
    body += [
        t(80, 70, "OBSERVED FROM HYDERABAD · 17.38°N 78.48°E", 11.5, "#7f8cc0", MONO, 400, 'letter-spacing="2.5"'),
        t(78, 175, "Shivam", 74, "#f2f5ff", SANS, 200, 'letter-spacing="1"'),
        t(78, 250, "Johri", 74, "#f2f5ff", SANS, 700, 'letter-spacing="1"'),
        t(82, 300, ROLE, 18, "#a9bcff", SANS, 500),
        t(82, 336, "Mapping how agents think, remember and fail,", 16, "#8e9ac6", SANS),
        t(82, 360, "then building the systems that keep them in orbit.", 16, "#8e9ac6", SANS),
        t(1120, 425, "Agens multiplex · a constellation of my open-source work", 11, "#5f6a99", MONO, 400, 'text-anchor="end"'),
    ]
    style = TWINKLE + "@keyframes e{from{stroke-dashoffset:424}to{stroke-dashoffset:0}}.edge{stroke-dasharray:400;stroke-dashoffset:400;animation:e 2.5s ease-out forwards}"
    return svg(W, H, "".join(body), style, defs, f"{NAME}, {ROLE}. A star map of his agent projects.")


CONSTELLATION = dict(hfont=SANS, accent="#9fb4ff", title="#eef2ff", text="#aeb8dc", muted="#6c77a6", line="#1d2547",
                     card="#0b1230cc", card_solid="#060a1a", stroke="#2a3566", rx=6,
                     defs='<radialGradient id="sp" cx=".5" cy=".3" r=".9"><stop offset="0" stop-color="#101a3c"/><stop offset="1" stop-color="#03050d"/></radialGradient>',
                     bg=lambda w, h: f'<rect width="{w}" height="{h}" fill="url(#sp)"/>' + stars(260, w, h, 21, "#dfe6ff", .25))

# ---------------------------------------------------------------- 4. Orbits
def orbits_hero():
    W, H = 1200, 440
    cx, cy = 880, 220
    defs = ('<radialGradient id="sun"><stop offset="0" stop-color="#fff3d1"/><stop offset=".5" stop-color="#ffb347"/><stop offset="1" stop-color="#ff7a18"/></radialGradient>'
            '<radialGradient id="halo"><stop offset="0" stop-color="#ff9a3c" stop-opacity=".45"/><stop offset="1" stop-color="#ff9a3c" stop-opacity="0"/></radialGradient>'
            '<linearGradient id="bg4" x1="0" x2="1"><stop offset="0" stop-color="#0b0a0f"/><stop offset="1" stop-color="#171019"/></linearGradient>')
    rings = [(125, 44, 20, [("tripwire", "#7dd3fc"), ("mnemo", "#c4b5fd")]),
             (205, 74, 34, [("kintrel", "#fda4af"), ("diff-guard", "#86efac")]),
             (290, 106, 52, [("botl-pdf", "#fde68a"), ("GenNER", "#f9a8d4"), ("4 papers", "#e5e7eb")])]
    body = [f'<rect width="{W}" height="{H}" fill="url(#bg4)"/>', stars(110, W, H, 5, twinkle=.2, rmax=1),
            f'<circle cx="{cx}" cy="{cy}" r="150" fill="url(#halo)"/>']
    for rx, ry, d, planets in rings:
        p = f"M{cx - rx},{cy} a{rx},{ry} 0 1,0 {2 * rx},0 a{rx},{ry} 0 1,0 {-2 * rx},0"
        body.append(f'<path d="{p}" fill="none" stroke="#ffffff22" stroke-width="1"/>')
        for k, (name, col) in enumerate(planets):
            off = -d * k / len(planets)
            body.append(f'<g><circle r="6" fill="{col}"/><circle r="12" fill="{col}" opacity=".18"/>'
                        f'{t(12, 4, name, 12, "#e8e6f0", MONO)}'
                        f'<animateMotion dur="{d}s" begin="{off:.1f}s" repeatCount="indefinite" path="{p}"/></g>')
    body += [
        f'<circle cx="{cx}" cy="{cy}" r="36" fill="url(#sun)"/>',
        t(cx, cy + 6, "SJ", 17, "#3a1d00", SANS, 800, 'text-anchor="middle"'),
        t(70, 80, "GRAVITATIONAL CENTER", 11.5, "#ff9a3c", MONO, 500, 'letter-spacing="3"'),
        t(66, 160, NAME, 64, "#fbf7f2", SANS, 700, 'letter-spacing="-2"'),
        t(70, 202, "Senior Forward Deployed Engineer", 20, "#ffcf99", SANS, 500),
        t(70, 228, "Amgen · Hyderabad", 15, "#a19aa8", SANS),
        t(70, 290, "Everything I build orbits one idea:", 16.5, "#cfc8d6", SANS),
        t(70, 314, "agents that can be trusted in production.", 16.5, "#cfc8d6", SANS, 600),
    ]
    for i, (n, l) in enumerate(FACTS):
        x = 70 + i * 150
        body.append(t(x, 378, n, 28, "#fbf7f2", SANS, 700))
        body.append(t(x, 400, l, 12, "#8c8594", MONO))
    return svg(W, H, "".join(body), TWINKLE, defs, f"{NAME}, {ROLE}. Projects orbiting a central idea.")


ORBITS = dict(hfont=SANS, accent="#ffa24c", title="#fbf7f2", text="#c5bfcc", muted="#857e8d", line="#2b2430",
              card="#ffffff08", card_solid="#120f15", stroke="#ffffff1a", rx=16,
              defs='<linearGradient id="bg4" x1="0" x2="1"><stop offset="0" stop-color="#0b0a0f"/><stop offset="1" stop-color="#171019"/></linearGradient>',
              bg=lambda w, h: f'<rect width="{w}" height="{h}" fill="url(#bg4)"/>' + stars(80, w, h, 9, twinkle=.15, rmax=.9))

# ---------------------------------------------------------------- 5. Specimen plate (light, scientific-surreal)
INK, OX, PAPER = "#1e1b16", "#8b2e1f", "#f3eee2"


def specimen_hero():
    W, H = 1200, 460
    cx, cy = 900, 225
    defs = ('<filter id="paper"><feTurbulence type="fractalNoise" baseFrequency=".75" numOctaves="3"/>'
            '<feColorMatrix values="0 0 0 0 .35 0 0 0 0 .3 0 0 0 0 .22 0 0 0 .35 0"/></filter>')
    spec = [f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{INK}" stroke-width="{sw}" opacity="{o}"/>'
            for r, sw, o in [(150, 1.2, .9), (128, .6, .6), (96, 1, .85), (60, .6, .6), (30, 1.2, .9)]]
    import math
    for i in range(36):
        a = i * math.pi / 18
        r1, r2 = (30, 150) if i % 3 == 0 else (60, 128)
        spec.append(f'<line x1="{cx + r1 * math.cos(a):.1f}" y1="{cy + r1 * math.sin(a):.1f}" x2="{cx + r2 * math.cos(a):.1f}" y2="{cy + r2 * math.sin(a):.1f}" stroke="{INK}" stroke-width=".6" opacity=".7"/>')
        if i % 3 == 0:
            spec.append(f'<circle cx="{cx + 150 * math.cos(a):.1f}" cy="{cy + 150 * math.sin(a):.1f}" r="3.2" fill="{PAPER}" stroke="{INK}" stroke-width="1"/>')
        if i % 2 == 0:
            spec.append(f'<circle cx="{cx + 96 * math.cos(a):.1f}" cy="{cy + 96 * math.sin(a):.1f}" r="2" fill="{INK}"/>')
    nucleus = f'<circle cx="{cx}" cy="{cy}" r="13" fill="{OX}" opacity=".85"/>'
    notes = [("a", "membrane · tripwire", 1040, 130, cx + 106, cy - 106), ("b", "memory · mnemo", 1040, 345, cx + 92, cy + 92),
             ("c", "nucleus · kintrel", 700, 92, cx - 10, cy - 10)]
    lab = []
    for k, s, x, y, px, py in notes:
        anchor = "start" if x > cx else "end"
        lab.append(f'<line x1="{px}" y1="{py}" x2="{x - 6 if x > cx else x + 6}" y2="{y - 4}" stroke="{INK}" stroke-width=".6"/>')
        lab.append(t(x, y, f"{k}. {s}", 12.5, INK, SERIF, 400, f'font-style="italic" text-anchor="{anchor}"'))
    body = [f'<rect width="{W}" height="{H}" fill="{PAPER}"/>', f'<rect width="{W}" height="{H}" filter="url(#paper)" opacity=".5"/>',
            f'<rect x="22" y="22" width="{W - 44}" height="{H - 44}" fill="none" stroke="{INK}" stroke-width="1.5"/>',
            f'<rect x="30" y="30" width="{W - 60}" height="{H - 60}" fill="none" stroke="{INK}" stroke-width=".6"/>',
            t(60, 72, "PLATE I.", 13, INK, SERIF, 600, 'letter-spacing="4"'),
            t(W - 60, 72, "FIG. MMXXVI", 13, INK, SERIF, 600, 'letter-spacing="4" text-anchor="end"'),
            f'<g class="rot">{"".join(spec)}</g>', nucleus, *lab,
            t(cx, 420, "Agens multiplex — the many-agent organism, observed in production", 13, INK, SERIF, 400, 'font-style="italic" text-anchor="middle"'),
            t(60, 180, "Shivam", 66, INK, SERIF, 400, 'letter-spacing="-1"'),
            t(60, 248, "Johri", 66, INK, SERIF, 400, 'font-style="italic" letter-spacing="-1"'),
            f'<line x1="62" y1="276" x2="420" y2="276" stroke="{OX}" stroke-width="1.5"/>',
            t(62, 306, "SENIOR FORWARD DEPLOYED ENGINEER · AMGEN", 12.5, OX, SANS, 600, 'letter-spacing="2.2"'),
            t(62, 342, "Field studies in agentic AI: how agents", 17, INK, SERIF),
            t(62, 366, "read, remember, act — and how they fail.", 17, INK, SERIF),
            t(62, 418, "Hyderabad · 10+ years in machine learning · 4 preprints", 12.5, "#5c554a", MONO)]
    style = f"@keyframes rot{{to{{transform:rotate(360deg)}}}}.rot{{transform-origin:{cx}px {cy}px;animation:rot 160s linear infinite}}"
    return svg(W, H, "".join(body), style, defs, f"{NAME}, {ROLE}. Drawn as a scientific plate.")


SPECIMEN = dict(hfont=SERIF, hw=600, accent=OX, title=INK, text="#3d382f", muted="#7a7264", line="#cfc6b3",
                card="#fbf8f1", card_solid=PAPER, stroke="#d8cfbb", rx=2,
                defs='<filter id="paper"><feTurbulence type="fractalNoise" baseFrequency=".75" numOctaves="3"/><feColorMatrix values="0 0 0 0 .35 0 0 0 0 .3 0 0 0 0 .22 0 0 0 .35 0"/></filter>',
                bg=lambda w, h: f'<rect width="{w}" height="{h}" fill="{PAPER}"/><rect width="{w}" height="{h}" filter="url(#paper)" opacity=".45"/>'
                                f'<rect x="22" y="14" width="{w - 44}" height="{h - 28}" fill="none" stroke="{INK}" stroke-width="1"/>')

# ---------------------------------------------------------------- 6. Eclipse (monochrome, premium)
def eclipse_hero():
    W, H = 1200, 440
    cx, cy = 905, 220
    defs = ('<radialGradient id="cor"><stop offset=".55" stop-color="#fff" stop-opacity="1"/><stop offset=".62" stop-color="#ffe2b8" stop-opacity=".55"/>'
            '<stop offset=".8" stop-color="#ff9e5e" stop-opacity=".12"/><stop offset="1" stop-color="#000" stop-opacity="0"/></radialGradient>'
            '<filter id="bl" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="8"/></filter>'
            '<filter id="fl" x="-300%" y="-300%" width="700%" height="700%"><feGaussianBlur stdDeviation="5"/></filter>')
    body = [f'<rect width="{W}" height="{H}" fill="#000"/>', stars(60, W, H, 2, twinkle=.2, rmax=.8),
            f'<circle cx="{cx}" cy="{cy}" r="220" fill="url(#cor)" filter="url(#bl)" class="breath"/>',
            f'<g class="spin"><circle cx="{cx}" cy="{cy}" r="170" fill="none" stroke="#fff" stroke-opacity=".22" stroke-dasharray="1 7"/>'
            f'<circle cx="{cx}" cy="{cy}" r="196" fill="none" stroke="#fff" stroke-opacity=".08" stroke-dasharray="40 14 2 14"/></g>',
            f'<circle cx="{cx}" cy="{cy}" r="122" fill="#000"/>',
            f'<circle cx="{cx - 88}" cy="{cy - 84}" r="7" fill="#fff" filter="url(#fl)" class="flare"/><circle cx="{cx - 88}" cy="{cy - 84}" r="2.5" fill="#fff"/>',
            t(80, 82, "01 — PROFILE", 12, "#7a7a7a", MONO, 400, 'letter-spacing="3"'),
            t(76, 172, NAME, 72, "#ffffff", SANS, 600, 'letter-spacing="-2.5"'),
            t(80, 214, "Senior Forward Deployed Engineer at Amgen.", 21, "#d4d4d4", SANS, 400),
            t(80, 242, "Agentic AI, taken all the way to production.", 21, "#8a8a8a", SANS, 400),
            '<line x1="80" y1="290" x2="560" y2="290" stroke="#2a2a2a"/>']
    for i, (n, l) in enumerate(FACTS):
        x = 80 + i * 170
        body.append(t(x, 342, n, 34, "#fff", SANS, 600, 'letter-spacing="-1"'))
        body.append(t(x, 368, l.upper(), 11, "#7a7a7a", MONO, 400, 'letter-spacing="2"'))
    style = (TWINKLE + f".spin{{transform-origin:{cx}px {cy}px;animation:spin 90s linear infinite}}@keyframes spin{{to{{transform:rotate(360deg)}}}}"
             f".breath{{transform-origin:{cx}px {cy}px;animation:br 8s ease-in-out infinite}}@keyframes br{{0%,100%{{transform:scale(1)}}50%{{transform:scale(1.04)}}}}"
             "@keyframes fl{0%,100%{opacity:.6}50%{opacity:1}}.flare{animation:fl 3s ease-in-out infinite}")
    return svg(W, H, "".join(body), style, defs, f"{NAME}, {ROLE}. Agentic AI, taken all the way to production.")


ECLIPSE = dict(hfont=SANS, accent="#ffffff", title="#ffffff", text="#a3a3a3", muted="#6b6b6b", line="#262626",
               card="#0c0c0c", card_solid="#000", stroke="#222", rx=10, bg=lambda w, h: f'<rect width="{w}" height="{h}" fill="#000"/>')

THEMES = [
    ("1-somnium", "Somnium", "Surreal night sea: drifting clouds, a moonlit horizon and a lit doorway standing on the water.", somnium_hero, SOMNIUM, "2e2363", "f6b98f"),
    ("2-aurora-glass", "Aurora glass", "Moving aurora light behind a frosted-glass card. Modern product-launch polish.", aurora_hero, AURORA, "06060f", "8f7bff"),
    ("3-constellation", "Constellation", "Your projects as a star map, with the links drawing themselves in.", constellation_hero, CONSTELLATION, "060a1a", "9fb4ff"),
    ("4-orbits", "Orbits", "Live orbital system: your projects circle a single idea.", orbits_hero, ORBITS, "120f15", "ffa24c"),
    ("5-specimen-plate", "Specimen plate", "A 19th-century scientific plate on paper, with a slowly turning 'agent organism'.", specimen_hero, SPECIMEN, "1e1b16", "c9583f"),
    ("6-eclipse", "Eclipse", "Monochrome, premium and minimal: one total eclipse and a few large numbers.", eclipse_hero, ECLIPSE, "000000", "ffffff"),
]


def readme(bg, accent):
    def badge(label, logo, url):
        return f'<a href="{url}"><img src="https://img.shields.io/badge/{label}-{bg}?style=for-the-badge&logo={logo}&logoColor={accent}&labelColor={bg}" alt="{label}"/></a>'
    badges = " ".join([badge("LinkedIn", "linkedin", LINKS["LinkedIn"]), badge("Email", "gmail", LINKS["Email"]),
                       badge("Zenodo", "zenodo", LINKS["Zenodo"]), badge("Twitter", "x", LINKS["Twitter"])])
    projects = " · ".join(f'<a href="{GH}{p[0]}">{p[0]}</a>' for p in PROJECTS)
    papers = " · ".join(f'<a href="https://doi.org/10.5281/zenodo.{p[2]}">{p[0].split(" for ")[0].split(" via ")[0]}</a>' for p in PAPERS)
    return f"""<p align="center">
  <img src="hero.svg" width="100%" alt="{esc(NAME)}, {esc(ROLE)}. {esc(TAG)}"/>
</p>

<p align="center">{badges}</p>

<p align="center">
  <img src="work.svg" width="100%" alt="Selected work: {', '.join(p[0] for p in PROJECTS)}. Research: {'; '.join(p[0] for p in PAPERS)}. Trajectory: {', '.join(f'{c[0]} {c[1]}' for c in CAREER)}."/>
</p>

<p align="center"><sub><b>Projects</b> · {projects}</sub><br/><sub><b>Papers</b> · {papers}</sub></p>
"""


if __name__ == "__main__":
    for slug, title, blurb, hero, th, bg, accent in THEMES:
        d = OUT / slug
        d.mkdir(exist_ok=True)
        (d / "hero.svg").write_text(hero())
        (d / "work.svg").write_text(work_panel(th))
        (d / "README.md").write_text(readme(bg, accent))
    print("ok")
