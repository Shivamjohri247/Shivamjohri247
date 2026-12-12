"""Builds the profile README: assets/plate{1,2,3}.svg + README.md. Edit the data in gen.py, then run: python3 tools/specimen.py"""
import math
import random
from pathlib import Path
from xml.sax.saxutils import escape as esc

from gen import CAREER, GH, LINKS, PAPERS, PROJECTS, SANS, SERIF, MONO, NAME, ROLE

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets"
INK, OX, PAPER, SEPIA, FAINT = "#1e1b16", "#8b2e1f", "#f2ecdf", "#6b5f4c", "#b9ad95"
W = 1200
REDUCED = "@media (prefers-reduced-motion: reduce){*{animation:none!important}}"


def t(x, y, s, size, fill=INK, font=SERIF, weight=400, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" font-weight="{weight}" fill="{fill}" {extra}>{esc(s)}</text>'


def it(x, y, s, size, fill=INK, anchor="start"):
    return t(x, y, s, size, fill, SERIF, 400, f'font-style="italic" text-anchor="{anchor}"')


def caps(x, y, s, size=12.5, fill=INK, anchor="start", ls=3.5):
    return t(x, y, s.upper(), size, fill, SERIF, 600, f'letter-spacing="{ls}" text-anchor="{anchor}"')


DEFS = f'''
<filter id="grain" x="0" y="0" width="100%" height="100%"><feTurbulence type="fractalNoise" baseFrequency=".8" numOctaves="3" seed="4"/>
<feColorMatrix values="0 0 0 0 .38 0 0 0 0 .31 0 0 0 0 .2 0 0 0 .42 0"/></filter>
<filter id="fiber" x="0" y="0" width="100%" height="100%"><feTurbulence type="fractalNoise" baseFrequency=".012 .2" numOctaves="2" seed="9"/>
<feColorMatrix values="0 0 0 0 .45 0 0 0 0 .36 0 0 0 0 .22 0 0 0 .5 0"/></filter>
<filter id="fox" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="14"/></filter>
<radialGradient id="vig" cx=".5" cy=".5" r=".75"><stop offset=".6" stop-color="#7a5a2c" stop-opacity="0"/><stop offset="1" stop-color="#7a5a2c" stop-opacity=".22"/></radialGradient>
<pattern id="hatch" width="3.2" height="3.2" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="3.2" stroke="{INK}" stroke-width=".55"/></pattern>
<pattern id="hatch2" width="4.5" height="4.5" patternUnits="userSpaceOnUse" patternTransform="rotate(-35)"><line x1="0" y1="0" x2="0" y2="4.5" stroke="{INK}" stroke-width=".45"/></pattern>
<pattern id="xhatch" width="3.4" height="3.4" patternUnits="userSpaceOnUse" patternTransform="rotate(30)"><path d="M0 0V3.4M0 0H3.4" stroke="{INK}" stroke-width=".45"/></pattern>
<pattern id="stip" width="7" height="7" patternUnits="userSpaceOnUse"><circle cx="1.2" cy="1.5" r=".55" fill="{INK}"/><circle cx="4.8" cy="3.2" r=".5" fill="{INK}"/><circle cx="2.6" cy="5.6" r=".45" fill="{INK}"/><circle cx="6.1" cy="6.3" r=".4" fill="{INK}"/></pattern>
<pattern id="shale" width="18" height="5" patternUnits="userSpaceOnUse"><path d="M0 2.5H11" stroke="{INK}" stroke-width=".6"/><path d="M13 0.5H18" stroke="{INK}" stroke-width=".5"/></pattern>
<pattern id="lime" width="22" height="11" patternUnits="userSpaceOnUse"><path d="M0 .5H22M0 5.5H22M5 .5V5.5M16 5.5V11" stroke="{INK}" stroke-width=".55" fill="none"/></pattern>
<pattern id="oxstip" width="5" height="5" patternUnits="userSpaceOnUse"><circle cx="1.5" cy="1.5" r=".7" fill="{OX}"/><circle cx="4" cy="3.8" r=".55" fill="{OX}"/></pattern>
'''


def paper(h, seed):
    r = random.Random(seed)
    out = [f'<rect width="{W}" height="{h}" fill="{PAPER}"/>', f'<rect width="{W}" height="{h}" filter="url(#fiber)" opacity=".35"/>',
           f'<rect width="{W}" height="{h}" filter="url(#grain)" opacity=".55"/>']
    for _ in range(7):  # foxing stains
        x, y = r.choice([r.uniform(20, 200), r.uniform(1000, 1180)]), r.uniform(20, h - 20)
        out.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r.uniform(8, 30):.0f}" fill="#a0702e" opacity="{r.uniform(.06, .14):.2f}" filter="url(#fox)"/>')
    out.append(f'<rect width="{W}" height="{h}" fill="url(#vig)"/>')
    return "".join(out)


def frame(h):
    o = [f'<rect x="20" y="20" width="{W - 40}" height="{h - 40}" fill="none" stroke="{INK}" stroke-width="2"/>',
         f'<rect x="28" y="28" width="{W - 56}" height="{h - 56}" fill="none" stroke="{INK}" stroke-width=".6"/>']
    for cx, cy, sx, sy in [(28, 28, 1, 1), (W - 28, 28, -1, 1), (28, h - 28, 1, -1), (W - 28, h - 28, -1, -1)]:
        o.append(f'<g transform="translate({cx} {cy}) scale({sx} {sy})" fill="none" stroke="{INK}" stroke-width=".7">'
                 '<path d="M8 0 A8 8 0 0 0 0 8"/><path d="M16 0 Q16 16 0 16"/><circle cx="7" cy="7" r="1.6" fill="#1e1b16"/>'
                 '<path d="M22 4 H34 M4 22 V34"/></g>')
    return "".join(o)


def rule(x1, x2, y, diamond=True):
    m = (x1 + x2) / 2
    o = f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{INK}" stroke-width=".7"/>'
    if diamond:
        o += (f'<path d="M{m - 7} {y} L{m} {y - 4.5} L{m + 7} {y} L{m} {y + 4.5}Z" fill="{PAPER}" stroke="{INK}" stroke-width=".8"/>'
              f'<circle cx="{m}" cy="{y}" r="1.3" fill="{OX}"/><circle cx="{x1}" cy="{y}" r="1.6" fill="{INK}"/><circle cx="{x2}" cy="{y}" r="1.6" fill="{INK}"/>')
    return o


def header(h, left, mid, right):
    return (caps(64, 74, left, 13) + caps(W / 2, 74, mid, 12, anchor="middle", ls=5) + caps(W - 64, 74, right, 13, anchor="end")
            + rule(64, W - 64, 92))


def svg(h, body, style, label):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" role="img" aria-label="{esc(label)}">'
            f'<style>{style}{REDUCED}</style><defs>{DEFS}</defs>{body}</svg>')


def pol(cx, cy, r, a):
    return cx + r * math.cos(a), cy + r * math.sin(a)


def leader(px, py, lx, ly, letter, title, sub, anchor):
    dx = -6 if anchor == "start" else 6
    return (f'<path d="M{px:.1f} {py:.1f} L{lx + dx:.1f} {ly - 4:.1f}" stroke="{INK}" stroke-width=".6" fill="none"/>'
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.8" fill="{OX}"/>'
            + it(lx, ly, f"{letter}. {title}", 14, INK, anchor) + t(lx, ly + 17, sub, 11, OX, MONO, 400, f'text-anchor="{anchor}" letter-spacing=".5"'))


# ======================================================================= PLATE I
def radiolarian(cx, cy, R):
    r = random.Random(3)
    rot, counter, still = [], [], []
    # spines
    for i in range(28):
        a = i * 2 * math.pi / 28
        L = R + (44 if i % 2 == 0 else 22) + r.uniform(-3, 3)
        x0, y0 = pol(cx, cy, R - 2, a - .022)
        x1, y1 = pol(cx, cy, R - 2, a + .022)
        xt, yt = pol(cx, cy, L, a)
        rot.append(f'<path d="M{x0:.1f} {y0:.1f} L{xt:.1f} {yt:.1f} L{x1:.1f} {y1:.1f}Z" fill="{INK}" opacity=".85"/>')
        if i % 2 == 0:
            rot.append(f'<circle cx="{xt:.1f}" cy="{yt:.1f}" r="2.2" fill="{PAPER}" stroke="{INK}" stroke-width=".8"/>')
            bx, by = pol(cx, cy, R + 24, a)
            for s in (-1, 1):  # barbs
                ex, ey = pol(bx, by, 8, a + s * .9)
                rot.append(f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{INK}" stroke-width=".6"/>')
    # shell lattice
    rot.append(f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="{PAPER}" stroke="{INK}" stroke-width="1.6"/>')
    rot.append(f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="url(#stip)" opacity=".28"/>')
    rot.append(f'<circle cx="{cx}" cy="{cy}" r="{R - 7}" fill="none" stroke="{INK}" stroke-width=".5"/>')
    for i in range(60):
        a = i * 2 * math.pi / 60
        x0, y0 = pol(cx, cy, R * .52, a)
        x1, y1 = pol(cx, cy, R - 7, a)
        rot.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{INK}" stroke-width=".3" opacity=".6"/>')
    for rr, pr, n in [(R * .86, 5.2, 34), (R * .72, 4.4, 28), (R * .6, 3.6, 22)]:
        for i in range(n):
            a = (i + (.5 if n == 28 else 0)) * 2 * math.pi / n
            x, y = pol(cx, cy, rr, a)
            rot.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{pr}" fill="{PAPER}" stroke="{INK}" stroke-width=".8"/>'
                       f'<circle cx="{x + pr * .25:.1f}" cy="{y + pr * .25:.1f}" r="{pr * .45:.1f}" fill="url(#hatch)" opacity=".7"/>')
    # inner medullary shell, counter-rotating
    ri = R * .44
    counter.append(f'<circle cx="{cx}" cy="{cy}" r="{ri}" fill="{PAPER}" stroke="{INK}" stroke-width="1.2"/>')
    counter.append(f'<circle cx="{cx}" cy="{cy}" r="{ri}" fill="url(#stip)" opacity=".6"/>')
    for i in range(12):
        a = i * math.pi / 6
        x, y = pol(cx, cy, ri * .7, a)
        counter.append(f'<path d="M{cx} {cy} L{x:.1f} {y:.1f}" stroke="{INK}" stroke-width=".5"/>'
                       f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{PAPER}" stroke="{INK}" stroke-width=".7"/>')
    counter.append(f'<circle cx="{cx}" cy="{cy}" r="{ri * .42:.1f}" fill="url(#xhatch)" stroke="{INK}" stroke-width=".9"/>')
    # nucleus
    still.append(f'<circle cx="{cx}" cy="{cy}" r="{ri * .3:.1f}" fill="{OX}" class="pulse"/>'
                 f'<circle cx="{cx - 4}" cy="{cy - 4}" r="3.2" fill="{PAPER}" opacity=".75"/>')
    # form shadow (lower right), clipped to shell
    still.append(f'<clipPath id="sh"><circle cx="{cx}" cy="{cy}" r="{R}"/></clipPath>'
                 f'<g clip-path="url(#sh)"><path d="M{cx + R} {cy - R * .9} A{R} {R} 0 0 1 {cx - R * .9} {cy + R} '
                 f'A{R * 1.15} {R * 1.15} 0 0 0 {cx + R} {cy - R * .9}Z" fill="url(#hatch2)" opacity=".55"/></g>')
    return (f'<g class="spin" style="transform-origin:{cx}px {cy}px">{"".join(rot)}</g>'
            f'<g class="spinr" style="transform-origin:{cx}px {cy}px">{"".join(counter)}</g>{"".join(still)}')


def plate1():
    H = 640
    cx, cy, R = 875, 300, 132
    b = [paper(H, 1), frame(H), header(H, "Plate I.", "An Atlas of Agentic Systems", "Fig. 1"),
         t(64, 202, "Shivam", 82, INK, SERIF, 400, 'letter-spacing="-1.5"'),
         t(72, 282, "Johri", 82, INK, SERIF, 400, 'font-style="italic" letter-spacing="-1.5"'),
         rule(66, 487, 312),
         t(66, 346, ROLE.upper(), 13, OX, SANS, 700, 'letter-spacing="2.4"'),
         t(66, 386, "Field studies in agentic AI: how agents read,", 18.5),
         t(66, 412, "remember and act — and how they fail in production.", 18.5)]
    rows = [("Habitat", "Hyderabad, India"), ("Collected", "2016 — present"), ("Order", "Machine Learning, 10+ yrs"),
            ("Range", "agents · RAG · safety · Rust"), ("Records", "4 preprints · 2 PyPI packages")]
    for i, (k, v) in enumerate(rows):
        y = 458 + i * 22
        b.append(t(66, y, k.upper(), 11, SEPIA, MONO, 400, 'letter-spacing="1.5"'))
        b.append(f'<line x1="{66 + len(k) * 8.6 + 8:.0f}" y1="{y - 3}" x2="210" y2="{y - 3}" stroke="{SEPIA}" stroke-width=".8" stroke-dasharray="1 3"/>')
        b.append(t(218, y, v, 13, INK, SERIF))
    b.append(radiolarian(cx, cy, R))
    # leaders
    L = [(-.75, 1062, 150, "a", "membrane", "tripwire"), (.05, 1062, 318, "b", "spinae", "diff-guard"),
         (.85, 1062, 482, "c", "lattice pores", "mnemo"), (-2.25, 672, 150, "d", "nucleus", "kintrel"),
         (2.4, 672, 482, "e", "medulla", "the agent loop")]
    for a, lx, ly, k, ti, sub in L:
        rr = R * {"a": 1.0, "b": 1.25, "c": .86, "d": .14, "e": .44}[k]
        px, py = pol(cx, cy, rr, a) if k != "d" else (cx - 6, cy - 8)
        b.append(leader(px, py, lx, ly, k, ti, sub, "start" if lx > cx else "end"))
    # scale bar + caption
    sx, sy = cx - 112, 532
    b.append(f'<path d="M{sx} {sy}H{sx + 140}" stroke="{INK}" stroke-width="1.2"/>')
    for i in range(8):
        hh = 7 if i % 7 == 0 else 4
        b.append(f'<path d="M{sx + i * 20} {sy - hh}V{sy}" stroke="{INK}" stroke-width=".8"/>')
    b.append(f'<rect x="{sx}" y="{sy}" width="40" height="3.5" fill="{INK}"/><rect x="{sx + 80}" y="{sy}" width="40" height="3.5" fill="{INK}"/>')
    b.append(t(sx + 150, sy + 4, "50 μ-agents", 11, SEPIA, MONO))
    b.append(it(cx, 578, "Fig. 1.  Agens multiplex Johri, 2026 — the many-agent organism, observed in production.  ×400", 13.5, INK, "middle"))
    b.append(t(76, 598, "J. del. et sc.", 11, SEPIA, SERIF, 400, 'font-style="italic"'))
    b.append(t(W - 76, 598, "No. 247", 11, SEPIA, MONO, 400, 'text-anchor="end"'))
    style = ("@keyframes s{to{transform:rotate(360deg)}}@keyframes sr{to{transform:rotate(-360deg)}}"
             ".spin{animation:s 240s linear infinite}.spinr{animation:sr 120s linear infinite}"
             "@keyframes p{0%,100%{opacity:.85}50%{opacity:1}}.pulse{animation:p 4s ease-in-out infinite}")
    return svg(H, "".join(b), style, f"Plate I. {NAME}, {ROLE}. Field studies in agentic AI, drawn as a 19th-century scientific plate of a radiolarian, 'Agens multiplex', whose parts are labelled tripwire, diff-guard, mnemo, kintrel and the agent loop.")


# ======================================================================= PLATE II specimens
def fig_tripwire(cx, cy):
    r = random.Random(11)
    o = []
    anchors = [(cx - 122, cy - 74), (cx, cy - 120), (cx + 122, cy - 74), (cx + 112, cy + 96), (cx - 112, cy + 96)]
    for i, (ax, ay) in enumerate(anchors):  # the trip-wires
        for j, (bx, by) in enumerate(anchors):
            if j == i + 1 or (i == 0 and j == 2):
                o.append(f'<line x1="{ax}" y1="{ay}" x2="{bx}" y2="{by}" stroke="{SEPIA}" stroke-width=".5" stroke-dasharray="2 2"/>')
        o.append(f'<line x1="{ax}" y1="{ay}" x2="{cx}" y2="{cy}" stroke="{INK}" stroke-width=".55"/>'
                 f'<circle cx="{ax}" cy="{ay}" r="2.6" fill="{PAPER}" stroke="{INK}" stroke-width=".8"/>')
    o.append('<g class="sway">')
    for i in range(54):  # cilia
        a = i * 2 * math.pi / 54
        x0, y0 = pol(cx, cy, 64, a)
        x1, y1 = pol(cx, cy, 78 + r.uniform(-3, 3), a + .12)
        qx, qy = pol(cx, cy, 72, a - .06)
        o.append(f'<path d="M{x0:.1f} {y0:.1f} Q{qx:.1f} {qy:.1f} {x1:.1f} {y1:.1f}" stroke="{INK}" stroke-width=".6" fill="none"/>')
    o.append('</g>')
    o.append(f'<circle cx="{cx}" cy="{cy}" r="64" fill="{PAPER}" stroke="{INK}" stroke-width="1.5"/>'
             f'<circle cx="{cx}" cy="{cy}" r="58" fill="none" stroke="{INK}" stroke-width=".5"/>'
             f'<circle cx="{cx}" cy="{cy}" r="58" fill="url(#stip)" opacity=".35"/>')
    for _ in range(9):  # organelles
        a, d = r.uniform(0, 6.28), r.uniform(14, 44)
        x, y = pol(cx, cy, d, a)
        o.append(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{r.uniform(4, 8):.1f}" ry="{r.uniform(2.5, 4):.1f}" transform="rotate({r.uniform(0, 180):.0f} {x:.1f} {y:.1f})" fill="url(#hatch)" stroke="{INK}" stroke-width=".6"/>')
    o.append(f'<circle cx="{cx + 4}" cy="{cy - 2}" r="13" fill="{OX}" opacity=".85"/>')
    # budding decoy cell
    dx, dy = cx + 70, cy + 62
    o.append(f'<circle cx="{dx}" cy="{dy}" r="21" fill="{PAPER}" stroke="{INK}" stroke-width="1.1"/><circle cx="{dx}" cy="{dy}" r="21" fill="url(#hatch2)" opacity=".6"/>'
             f'<circle cx="{dx}" cy="{dy}" r="6" fill="none" stroke="{OX}" stroke-width="1.2"/>' + it(dx + 28, dy + 20, "decoy", 11.5, SEPIA))
    return "".join(o)


def fig_kintrel(cx, cy):
    r = random.Random(5)
    o, nodes = [], []

    def br(x, y, a, L, d):
        if d == 0 or L < 7:
            o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.6" fill="{INK}"/>')
            return
        x2, y2 = x + L * math.cos(a), y + L * math.sin(a)
        mx, my = (x + x2) / 2 + r.uniform(-4, 4), (y + y2) / 2 + r.uniform(-4, 4)
        o.append(f'<path d="M{x:.1f} {y:.1f} Q{mx:.1f} {my:.1f} {x2:.1f} {y2:.1f}" stroke="{INK}" stroke-width="{d * .55:.2f}" fill="none" stroke-linecap="round"/>')
        nodes.append((x2, y2, d))
        for s in (-1, 1):
            br(x2, y2, a + s * r.uniform(.3, .55), L * r.uniform(.68, .8), d - 1)
    br(cx, cy + 112, -math.pi / 2, 58, 6)
    # merges: arcs that rejoin branches (symbol-level merge)
    pts = [n for n in nodes if n[2] == 3]
    for a, b in [(0, 1), (2, 3)]:
        if b < len(pts):
            (x1, y1, _), (x2, y2, _) = pts[a], pts[b]
            o.append(f'<path d="M{x1:.1f} {y1:.1f} Q{(x1 + x2) / 2:.1f} {min(y1, y2) - 30:.1f} {x2:.1f} {y2:.1f}" stroke="{OX}" stroke-width="1" fill="none" stroke-dasharray="3 2"/>')
    for x, y, d in nodes:
        if d >= 4:
            o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{d * .7:.1f}" fill="{PAPER}" stroke="{INK}" stroke-width=".9" class="tw" style="animation-delay:-{d}s"/>')
    o.append(f'<path d="M{cx - 40} {cy + 118} Q{cx} {cy + 106} {cx + 40} {cy + 118}" fill="url(#hatch)" stroke="{INK}" stroke-width=".8"/>')
    return "".join(o)


def fig_nautilus(cx, cy):
    o = []
    a, k = 6.2, .2
    raw = [(a * math.exp(k * x) * math.cos(x), a * math.exp(k * x) * math.sin(x)) for x in [i * .05 for i in range(252)]]
    ox = cx - (min(p[0] for p in raw) + max(p[0] for p in raw)) / 2   # centre the shell's bounding box
    oy = cy - (min(p[1] for p in raw) + max(p[1] for p in raw)) / 2
    def P(th):
        rr = a * math.exp(k * th)
        return ox + rr * math.cos(th), oy + rr * math.sin(th)
    for i in range(4, 0, -1):  # blast-radius ripples
        o.append(f'<circle cx="{cx}" cy="{cy}" r="{86 + i * 13}" fill="none" stroke="{SEPIA}" stroke-width=".5" stroke-dasharray="{1 + i} 4" opacity="{.25 + .12 * (4 - i)}"/>')
    th = [i * .05 for i in range(0, int(4 * math.pi / .05) + 1)]
    outer = " ".join(f"{P(x)[0]:.1f},{P(x)[1]:.1f}" for x in th)
    tmax = th[-1]
    shell = f"M{P(tmax - 2 * math.pi)[0]:.1f},{P(tmax - 2 * math.pi)[1]:.1f} " + " ".join(
        f"L{P(x)[0]:.1f},{P(x)[1]:.1f}" for x in th if x >= tmax - 2 * math.pi) + "Z"
    o.append(f'<path d="{shell}" fill="{PAPER}" stroke="none"/>')
    o.append(f'<path d="{shell}" fill="url(#hatch2)" opacity=".35"/>')
    for x in [i * .32 for i in range(int(2 * math.pi / .32), int(tmax / .32) + 1)]:  # septa
        (x1, y1), (x2, y2) = P(x), P(x - 2 * math.pi)
        mx, my = (x1 + x2) / 2 + (cx - (x1 + x2) / 2) * .12, (y1 + y2) / 2 + (cy - (y1 + y2) / 2) * .12
        o.append(f'<path d="M{x1:.1f} {y1:.1f} Q{mx:.1f} {my:.1f} {x2:.1f} {y2:.1f}" stroke="{INK}" stroke-width=".7" fill="none"/>')
    for x in [i * .09 for i in range(int(2 * math.pi / .09), int(tmax / .09))]:  # growth lines
        (x1, y1) = P(x)
        x2, y2 = P(x)[0] + (cx - P(x)[0]) * .06, P(x)[1] + (cy - P(x)[1]) * .06
        o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{INK}" stroke-width=".4"/>')
    o.append(f'<polyline points="{outer}" fill="none" stroke="{INK}" stroke-width="1.5"/>')
    sx, sy = P(1.2)
    o.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="3" fill="{OX}"/>')
    return "".join(o)


def fig_neuron(cx, cy):
    r = random.Random(8)
    o = []
    sx, sy = cx - 38, cy - 18

    def dend(x, y, a, L, d):
        if d == 0:
            return
        x2, y2 = x + L * math.cos(a), y + L * math.sin(a)
        op = .25 + .75 * d / 4  # fading branches = forgetting
        o.append(f'<path d="M{x:.1f} {y:.1f} Q{(x + x2) / 2 + r.uniform(-5, 5):.1f} {(y + y2) / 2 + r.uniform(-5, 5):.1f} {x2:.1f} {y2:.1f}" '
                 f'stroke="{INK}" stroke-width="{d * .5:.2f}" fill="none" opacity="{op:.2f}" stroke-linecap="round"/>')
        if d == 1:
            o.append(f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="1.2" fill="{INK}" opacity="{op:.2f}"/>')
        for s in (-1, 1):
            dend(x2, y2, a + s * r.uniform(.35, .7), L * .72, d - 1)
    for a in [-2.6, -1.9, -1.1, 2.5, 3.1]:
        dend(sx, sy, a, 30, 4)
    axon = f"M{sx + 14} {sy + 10} C{cx + 10} {cy + 10}, {cx + 20} {cy + 70}, {cx + 92} {cy + 88}"
    o.append(f'<path d="{axon}" stroke="{INK}" stroke-width="1.6" fill="none"/>')
    o.append(f'<path d="{axon}" stroke="{OX}" stroke-width="3" fill="none" stroke-linecap="round" class="sig"/>')
    for i, (mx, my, ang) in enumerate([(cx - 4, cy + 14, 45), (cx + 14, cy + 44, 62), (cx + 40, cy + 72, 30), (cx + 66, cy + 84, 14)]):
        o.append(f'<rect x="{mx - 9}" y="{my - 4}" width="18" height="8" rx="4" transform="rotate({ang} {mx} {my})" fill="url(#hatch)" stroke="{INK}" stroke-width=".8"/>')
    for a in [-.6, 0, .6]:
        ex, ey = pol(cx + 92, cy + 88, 16, a)
        o.append(f'<line x1="{cx + 92}" y1="{cy + 88}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{INK}" stroke-width=".8"/><circle cx="{ex:.1f}" cy="{ey:.1f}" r="2.6" fill="{PAPER}" stroke="{INK}" stroke-width=".8"/>')
    o.append(f'<path d="M{sx - 20} {sy} Q{sx - 18} {sy - 22} {sx + 2} {sy - 20} Q{sx + 24} {sy - 14} {sx + 20} {sy + 6} Q{sx + 10} {sy + 24} {sx - 6} {sy + 18} Q{sx - 22} {sy + 14} {sx - 20} {sy}Z" fill="{PAPER}" stroke="{INK}" stroke-width="1.3"/>')
    o.append(f'<circle cx="{sx}" cy="{sy}" r="18" fill="url(#stip)" opacity=".7"/><circle cx="{sx + 1}" cy="{sy}" r="6.5" fill="{OX}" opacity=".85"/>')
    return "".join(o)


def fig_leaf(cx, cy):
    o = []
    top, bot = (cx + 40, cy - 108), (cx - 30, cy + 92)
    leaf = f"M{bot[0]} {bot[1]} C{cx - 120} {cy + 20}, {cx - 50} {cy - 90}, {top[0]} {top[1]} C{cx + 90} {cy - 40}, {cx + 60} {cy + 60}, {bot[0]} {bot[1]}Z"
    o.append(f'<g class="leaf" style="transform-origin:{bot[0]}px {bot[1] + 20}px">')
    o.append(f'<path d="{leaf}" fill="{PAPER}" stroke="{INK}" stroke-width="1.4"/>')
    o.append(f'<clipPath id="lf"><path d="{leaf}"/></clipPath><g clip-path="url(#lf)"><rect x="{cx}" y="{cy - 120}" width="140" height="240" fill="url(#hatch2)" opacity=".45" transform="rotate(20 {cx} {cy})"/></g>')
    o.append(f'<path d="M{bot[0]} {bot[1]} Q{cx} {cy} {top[0]} {top[1]}" stroke="{INK}" stroke-width="1.2" fill="none"/>')
    for i in range(1, 9):
        f = i / 9
        mx = bot[0] + (top[0] - bot[0]) * f + 8 * math.sin(f * math.pi)
        my = bot[1] + (top[1] - bot[1]) * f
        ln = 52 * math.sin(f * math.pi) + 8
        for s in (-1, 1):
            ex, ey = mx + s * ln * .9, my - ln * .55
            o.append(f'<path d="M{mx:.1f} {my:.1f} Q{mx + s * ln * .45:.1f} {my - 4:.1f} {ex:.1f} {ey:.1f}" stroke="{INK}" stroke-width=".7" fill="none"/>')
            for j in (1, 2):
                vx, vy = mx + s * ln * .3 * j, my - 2 - ln * .14 * j
                o.append(f'<line x1="{vx:.1f}" y1="{vy:.1f}" x2="{vx + s * 6:.1f}" y2="{vy - 8:.1f}" stroke="{INK}" stroke-width=".35"/>')
    o.append('</g>')
    o.append(f'<path d="M{bot[0]} {bot[1]} q-6 14 -2 26" stroke="{INK}" stroke-width="1.5" fill="none"/>')
    return "".join(o)


def fig_diatom(cx, cy):
    o = []
    rx, ry = 118, 40
    o.append(f'<g transform="rotate(-18 {cx} {cy})">')
    o.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx + 8}" ry="{ry + 8}" fill="none" stroke="{INK}" stroke-width=".5"/>')
    o.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="{PAPER}" stroke="{INK}" stroke-width="1.5"/>')
    tagged = {-7, -6, -5, 4, 5}
    for i in range(-11, 12):
        x = cx + i * 9.6
        h = ry * math.sqrt(max(0, 1 - ((x - cx) / rx) ** 2))
        if abs(i) == 0:
            continue
        col, sw = (OX, 1.5) if i in tagged else (INK, .7)
        for s in (-1, 1):
            o.append(f'<line x1="{x:.1f}" y1="{cy + s * 5:.1f}" x2="{x + s * 1.5:.1f}" y2="{cy + s * (h - 3):.1f}" stroke="{col}" stroke-width="{sw}"/>')
            for k in range(1, 4):
                yy = cy + s * (5 + (h - 8) * k / 4)
                o.append(f'<circle cx="{x + 4.8:.1f}" cy="{yy:.1f}" r=".6" fill="{INK}"/>')
    o.append(f'<line x1="{cx - rx + 10}" y1="{cy}" x2="{cx - 8}" y2="{cy}" stroke="{INK}" stroke-width="1.1"/><line x1="{cx + 8}" y1="{cy}" x2="{cx + rx - 10}" y2="{cy}" stroke="{INK}" stroke-width="1.1"/>')
    o.append(f'<ellipse cx="{cx}" cy="{cy}" rx="8" ry="11" fill="url(#xhatch)" stroke="{INK}" stroke-width="1"/>')
    o.append('</g>')
    o.append(t(cx - 96, cy - 30, "@@", 12, OX, MONO, 700) + t(cx + 40, cy + 66, "##", 12, OX, MONO, 700))
    return "".join(o)


SPECIMENS = [
    (fig_tripwire, "Insidiator vigilans", "the watchful trap"),
    (fig_kintrel, "Ramus concors", "the branch that merges"),
    (fig_nautilus, "Nautilus custos", "the guarding shell"),
    (fig_neuron, "Memoria evanescens", "the memory that fades"),
    (fig_leaf, "Folium extractum", "the pressed page"),
    (fig_diatom, "Diatoma nominans", "the naming diatom"),
]


def plate2():
    H = 1140
    b = [paper(H, 2), frame(H), header(H, "Plate II.", "Specimens of the Collection", "Figs. 2–7")]
    cw, top0, ch = (W - 128) / 3, 112, 460
    for i, ((fig, latin, gloss), (name, lang, lines, foot)) in enumerate(zip(SPECIMENS, PROJECTS)):
        col, row = i % 3, i // 3
        x0, y0 = 64 + col * cw, top0 + row * ch
        cx = x0 + cw / 2
        if col:
            b.append(f'<line x1="{x0}" y1="{y0 + 20}" x2="{x0}" y2="{y0 + ch - 30}" stroke="{FAINT}" stroke-width=".8"/>')
        b.append(fig(cx, y0 + 150))
        ty = y0 + 300
        b.append(caps(cx, ty, f"Fig. {i + 2}.", 11.5, SEPIA, "middle", 3))
        b.append(it(cx, ty + 28, latin, 21, INK, "middle"))
        b.append(t(cx, ty + 48, f"“{gloss}”", 12.5, SEPIA, SERIF, 400, 'text-anchor="middle"'))
        b.append(f'<line x1="{cx - 22}" y1="{ty + 62}" x2="{cx + 22}" y2="{ty + 62}" stroke="{OX}" stroke-width="1"/>')
        b.append(t(cx, ty + 88, name, 18, INK, SERIF, 700, 'text-anchor="middle"') +
                 t(cx, ty + 106, lang.upper(), 10.5, SEPIA, MONO, 400, 'text-anchor="middle" letter-spacing="2"'))
        for j, ln in enumerate(lines):
            b.append(t(cx, ty + 130 + j * 19, ln, 13.5, "#38332a", SERIF, 400, 'text-anchor="middle"'))
        if row == 0:
            b.append(rule(x0 + 40, x0 + cw - 40, y0 + ch + 2, False))
    b.append(rule(64, W - 64, H - 62))
    b.append(it(W / 2, H - 40, "All specimens collected in the field and released under open licences.", 13, SEPIA, "middle"))
    style = ("@keyframes tw{0%,100%{opacity:1}50%{opacity:.45}}.tw{animation:tw 5s ease-in-out infinite}"
             "@keyframes sw{0%,100%{transform:rotate(0)}50%{transform:rotate(4deg)}}"
             f".sway{{transform-box:view-box;transform-origin:{64 + cw / 2:.0f}px {top0 + 150}px;animation:sw 9s ease-in-out infinite}}"
             ".leaf{animation:sw 7s ease-in-out infinite}"
             "@keyframes sig{from{stroke-dashoffset:260}to{stroke-dashoffset:0}}.sig{stroke-dasharray:14 246;animation:sig 3.2s linear infinite}")
    return svg(H, "".join(b), style, "Plate II. Six specimens, each an open-source project: " +
               "; ".join(f"{p[0]} ({s[1]}): {' '.join(p[2])}" for p, s in zip(PROJECTS, SPECIMENS)))


# ======================================================================= PLATE III papers + strata
def wrap(s, n):
    out, line = [], ""
    for w_ in s.split():
        if len(line) + len(w_) + 1 > n:
            out.append(line)
            line = w_
        else:
            line = (line + " " + w_).strip()
    return out + [line]


def balance(s, n):
    if len(s) <= n:
        return [s]
    words = s.split()
    best = min(range(1, len(words)), key=lambda i: abs(len(" ".join(words[:i])) - len(" ".join(words[i:]))))
    return [" ".join(words[:best]), " ".join(words[best:])]


def plate3():
    H = 800
    b = [paper(H, 3), frame(H), header(H, "Plate III.", "Published Observations & Strata", "Figs. 8–10")]
    b.append(caps(64, 136, "Fig. 8.  Observations", 12, OX, ls=3))
    y = 176
    for i, (title, res, doi) in enumerate(PAPERS):
        b.append(t(64, y, f"[{i + 1}]", 15, OX, SERIF, 700))
        for j, ln in enumerate(balance(title, 50)):
            b.append(it(100, y + j * 22, ln, 18))
            last = j
        y2 = y + last * 22 + 24
        b.append(t(100, y2, res, 14, "#38332a", SERIF))
        b.append(t(100, y2 + 20, f"doi:10.5281/zenodo.{doi}  ·  preprint  ·  CC-BY-4.0", 11, SEPIA, MONO))
        y = y2 + 62
    # instruments (stack + certifications) under the papers
    y += 6
    b.append(caps(64, y, "Fig. 9.  Instruments", 12, OX, ls=3))
    for i, (k, v) in enumerate([("agents", "LangGraph · CrewAI · MCP · OpenAI Agents SDK"), ("models", "PyTorch · HuggingFace · PEFT / LoRA"),
                                ("languages", "Python · Rust · Go"), ("field kit", "AWS Bedrock · GCP Vertex · Kubernetes · pgvector"),
                                ("certified", "GCP Associate Cloud Engineer · AWS AI Practitioner")]):
        yy = y + 30 + i * 22
        b.append(t(100, yy, k.upper(), 10.5, SEPIA, MONO, 400, 'letter-spacing="1.5"'))
        b.append(t(206, yy, v, 14, INK, SERIF))
    # strata
    X0, X1, top = 690, 900, 178
    b.append(caps(X0, 136, "Fig. 10.  Stratigraphic section", 12, OX, ls=3))
    layers = list(reversed(CAREER))  # newest on top
    heights = [64, 64, 72, 96, 150]
    fills = ["url(#oxstip)", "url(#xhatch)", "url(#lime)", "url(#shale)", "url(#stip)"]
    ys = [top + 24]
    for hh in heights:
        ys.append(ys[-1] + hh)

    def edge(y0, ph):
        return [(X0 + k * 10, y0 + 3.5 * math.sin(k * .7 + ph)) for k in range(22)]
    b.append(f'<path d="M{X0 - 30} {top + 24} H{X1 + 30}" stroke="{INK}" stroke-width=".5" stroke-dasharray="1 3"/>')
    for gx in range(X0 - 20, X1 + 24, 9):  # grass / surface
        b.append(f'<path d="M{gx} {top + 24} l-2 -7 M{gx + 3} {top + 24} l2 -9" stroke="{INK}" stroke-width=".6"/>')
    for i, ((yr, co, what), fill) in enumerate(zip(layers, fills)):
        e1, e2 = edge(ys[i], i * 1.7), edge(ys[i + 1], (i + 1) * 1.7)
        if i == 0:
            e1 = [(x, ys[0]) for x, _ in e1]
        d = "M" + " L".join(f"{x:.1f} {y_:.1f}" for x, y_ in e1) + " L" + " L".join(f"{x:.1f} {y_:.1f}" for x, y_ in reversed(e2)) + "Z"
        b.append(f'<path d="{d}" fill="{PAPER}"/><path d="{d}" fill="{fill}" opacity="{.9 if i else 1}" stroke="{INK}" stroke-width="1"/>')
        mid = (ys[i] + ys[i + 1]) / 2
        now = i == 0
        b.append(f'<line x1="{X1 + 6}" y1="{mid:.0f}" x2="{X1 + 34}" y2="{mid:.0f}" stroke="{INK}" stroke-width=".6"/>')
        b.append(t(X1 + 42, mid - 6, f"{yr} — {co}", 16, OX if now else INK, SERIF, 700))
        b.append(it(X1 + 42, mid + 14, what + (" · present" if now else ""), 13.5, "#38332a"))
        b.append(t(X0 - 12, mid + 4, "ABCDE"[i], 11, SEPIA, MONO, 400, 'text-anchor="end"'))
    b.append(f'<path d="M{X0 - 30} {ys[-1] + 14} H{X1 + 30}" stroke="{INK}" stroke-width=".5" stroke-dasharray="1 3"/>')
    b.append(it(X0, ys[-1] + 38, "Johri formation, 2016 – present. Youngest beds at top.", 13, SEPIA))
    # you-are-here marker
    b.append(f'<path d="M{X0 + 105} {top - 4} l-6 -12 h12Z" fill="{OX}" class="bob"/>' + it(X0 + 122, top - 8, "you are here", 12, OX))
    # colophon
    b.append(rule(64, W - 64, H - 74))
    b.append(it(W / 2, H - 46, "Drawn from nature by S. J., Hyderabad, MMXXVI.  Correspondence welcomed: see the links below.", 13.5, SEPIA, "middle"))
    style = "@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-4px)}}.bob{animation:bob 2.6s ease-in-out infinite}"
    return svg(H, "".join(b), style, "Plate III. Papers: " + "; ".join(f"{p[0]} ({p[1]})" for p in PAPERS) +
               ". Career as rock strata, newest on top: " + ", ".join(f"{c[0]} {c[1]}, {c[2]}" for c in reversed(CAREER)) + ".")


def readme():
    bg, fg = "f2ecdf", "1e1b16"
    def badge(label, logo, url):
        return f'<a href="{url}"><img src="https://img.shields.io/badge/{label}-{bg}?style=for-the-badge&logo={logo}&logoColor=8b2e1f&labelColor={bg}&color={bg}" alt="{label}"/></a>'
    badges = "\n  ".join([badge("LinkedIn", "linkedin", LINKS["LinkedIn"]), badge("Email", "gmail", LINKS["Email"]),
                          badge("Zenodo", "zenodo", LINKS["Zenodo"]), badge("Twitter", "x", LINKS["Twitter"])])
    projects = " &nbsp;·&nbsp; ".join(f'<a href="{GH}{p[0]}"><i>Fig. {i + 2}</i> {p[0]}</a>' for i, p in enumerate(PROJECTS))
    papers = " &nbsp;·&nbsp; ".join(f'<a href="https://doi.org/10.5281/zenodo.{p[2]}">[{i + 1}]</a>' for i, p in enumerate(PAPERS))
    return f"""<p align="center">
  <img src="assets/plate1.svg" width="100%" alt="Plate I. {esc(NAME)}, {esc(ROLE)}. Field studies in agentic AI."/>
</p>

<p align="center">
  {badges}
</p>

<p align="center">
  <img src="assets/plate2.svg" width="100%" alt="Plate II. Specimens: {', '.join(p[0] for p in PROJECTS)}."/>
</p>
<p align="center"><sub>{projects}</sub></p>

<p align="center">
  <img src="assets/plate3.svg" width="100%" alt="Plate III. Published papers and career strata."/>
</p>
<p align="center"><sub><b>Observations</b> &nbsp; {papers}</sub></p>

<p align="center">
  <img src="https://komarev.com/ghpvc/?username=Shivamjohri247&label=Visitors%20to%20the%20collection&color=8b2e1f&style=for-the-badge&abbreviated=true" alt="Profile views"/>
</p>
"""


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, fn in [("plate1", plate1), ("plate2", plate2), ("plate3", plate3)]:
        (OUT / f"{name}.svg").write_text(fn())
    (ROOT / "README.md").write_text(readme())
    print("ok")
