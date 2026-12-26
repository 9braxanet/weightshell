"""Regenerate the manual's figures (docs/fig-*.svg). Run: python docs/gen_figures.py"""
import os

BG, BORDER = "#0b0f14", "#2a3140"
CYAN, BLUE, VIOLET, GREEN, AMBER = "#7ee8fa", "#5aa9ff", "#8b7bff", "#34d399", "#fbbf24"
TXT, DIM, FAINT = "#e5e7eb", "#9aa4b2", "#4b5563"
FONT = 'font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"'
HERE = os.path.dirname(os.path.abspath(__file__))


class Fig:
    def __init__(self, w, h):
        self.w, self.h, self.el = w, h, []
        self.el.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" {FONT}>')
        self.el.append('<defs>'
                       f'<marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{DIM}"/></marker>'
                       f'<marker id="ac" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{CYAN}"/></marker>'
                       '</defs>')
        self.el.append(f'<rect x=".5" y=".5" width="{w-1}" height="{h-1}" rx="10" fill="{BG}" stroke="{BORDER}"/>')

    def box(self, x, y, w, h, label, sub=None, color=BLUE, dashed=False, fill_alpha=.12):
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        self.el.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{color}" fill-opacity="{fill_alpha}" stroke="{color}"{dash}/>')
        cy = y + h / 2 + (-2 if sub else 5)
        self.el.append(f'<text x="{x + w/2}" y="{cy}" font-size="14" fill="{TXT}" text-anchor="middle">{label}</text>')
        if sub:
            self.el.append(f'<text x="{x + w/2}" y="{cy + 17}" font-size="11.5" fill="{DIM}" text-anchor="middle">{sub}</text>')

    def arrow(self, x1, y1, x2, y2, label=None, color=DIM, above=True, curve=None):
        m = "ac" if color == CYAN else "a"
        if curve is None:
            d = f"M{x1} {y1}L{x2} {y2}"
        else:
            d = f"M{x1} {y1}Q{curve[0]} {curve[1]} {x2} {y2}"
        self.el.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.5" marker-end="url(#{m})"/>')
        if label:
            lx = (x1 + x2) / 2 if curve is None else (x1 + 2 * curve[0] + x2) / 4
            ly = ((y1 + y2) / 2 if curve is None else (y1 + 2 * curve[1] + y2) / 4) + (-8 if above else 16)
            self.el.append(f'<text x="{lx}" y="{ly}" font-size="12" fill="{color}" text-anchor="middle">{label}</text>')

    def text(self, x, y, s, size=12, color=DIM, anchor="start", weight=None):
        w = f' font-weight="{weight}"' if weight else ""
        self.el.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}"{w}>{s}</text>')

    def title(self, s):
        self.text(22, 28, s.upper(), 11.5, DIM, weight="600")
        self.el.append(f'<line x1="22" y1="38" x2="{self.w-22}" y2="38" stroke="{BORDER}"/>')

    def save(self, name):
        self.el.append("</svg>")
        with open(os.path.join(HERE, name), "w") as f:
            f.write("\n".join(self.el))


# ── figure 1: the edit loop ───────────────────────────────────────────────
f = Fig(1180, 250)
f.title("the loop every edit follows")
steps = [("address", "layers.12.mlp.down_proj", CYAN), ("verb", "scale · laser · merge …", CYAN),
         ("staged edit", "proposed values", AMBER), ("diff", "what moved, how much", BLUE),
         ("commit -m \"why\"", "becomes a patch", GREEN), ("patch", "undo · export · apply", VIOLET)]
x, y, w, h, gap = 34, 66, 172, 58, 16
for i, (lab, sub, col) in enumerate(steps):
    f.box(x + i * (w + gap), y, w, h, lab, sub, col)
    if i < len(steps) - 1:
        f.arrow(x + i * (w + gap) + w, y + h / 2, x + (i + 1) * (w + gap), y + h / 2)
def drop(i, label, note, col):
    cx = x + i * (w + gap) + w / 2
    f.arrow(cx, y + h, cx, y + h + 44, None, col)
    f.text(cx, y + h + 62, label, 12.5, col, "middle")
    f.text(cx, y + h + 80, note, 11.5, FAINT, "middle")
drop(2, "discard", "nothing happened", AMBER)
drop(3, "check --set prompts", "loss before vs after: the judge", BLUE)
drop(5, "undo · redo", "history is a stack you can walk", VIOLET)
f.text(34, 232, "every recipe scans first (--scan, doctor) and writes nothing · --apply is what fills the staged edit", 11.5, FAINT)
f.save("fig-loop.svg")

# ── figure 2: what you read, and where it can go ─────────────────────────
f = Fig(1180, 400)
f.title("what a read sees: checkpoint + committed patches + the staged overlay")
bx, bw, rowh, step = 40, 360, 38, 46
by = 254  # y of the bottom row (checkpoint)
f.box(bx, by, bw, rowh, "checkpoint on disk", None, DIM, fill_alpha=.08)
layers = [("patch 1 · laser 0.5 on 12.down_proj", VIOLET, .12), ("patch 2 · remove-direction refusal", VIOLET, .18), ("patch 3 · merge tuned 0.5", VIOLET, .24)]
for i, (lab, col, a) in enumerate(layers):
    f.box(bx, by - step * (i + 1), bw, rowh, lab, None, col, fill_alpha=a)
f.box(bx, by - step * 4, bw, rowh, "staged edit · not yet committed", None, AMBER, dashed=True)
ax = bx + bw + 18
def note(i, s, col=DIM):
    f.text(ax, by - step * i + 24, s, 12, col)
note(0, "read-only · never modified in place · save writes elsewhere")
note(1, "snapshot names a level · rollback returns to it")
note(2, "committed state = checkpoint + every patch up to the pointer")
note(3, "◀ pointer · undo moves it down, redo moves it up")
note(4, "◀ what info / stats / run see right now · diff shows it · commit or discard", AMBER)
# exits row
ey = 322
f.text(bx, ey - 10, "A COMMITTED PATCH CAN LEAVE THE SESSION", 11, DIM, weight="600")
ex = [("save path/", "new checkpoint · --patched-only for deltas", GREEN),
      ("patch export N file.wsp", "patch.json + delta/*.npz · stored exactly", VIOLET),
      ("patch apply file.wsp", "another copy · hash + shapes checked", CYAN)]
ew, eg = 360, 20
for i, (lab, sub, col) in enumerate(ex):
    f.box(bx + i * (ew + eg), ey, ew, 56, lab, sub, col)
f.save("fig-staging.svg")

# ── figure 3: several models ─────────────────────────────────────────────
f = Fig(1180, 300)
f.title("several models open · edits land on the current one · the others are sources")
lx, lw, mx, mw, rx, rw = 40, 200, 290, 580, 920, 220
rows = [68, 128, 188]
f.box(lx, rows[0], lw, rows[-1] + 50 - rows[0], "tuned", "load tuned/ --as tuned", DIM, fill_alpha=.08)
f.box(rx, rows[0], rw, rows[-1] + 50 - rows[0], "base ★ current", "the prompt shows it: ws[base]>", CYAN, fill_alpha=.18)
ops = [("merge tuned --method ties | linear | dare | stock | soup", "weights blended into base, staged", BLUE),
       ("task-vector make base tuned → τ = tuned − base", "then apply --scale s · line-scale --start a --end b", VIOLET),
       ("transplant tuned:layers.1.0 layers.1.0 · graft tuned:&lt;sel&gt; &lt;dst&gt;", "one head, or any region", GREEN)]
for yy, (lab, sub, col) in zip(rows, ops):
    f.box(mx, yy, mw, 50, lab, sub, col)
    f.arrow(lx + lw, yy + 25, mx, yy + 25)
    f.arrow(mx + mw, yy + 25, rx, yy + 25, None, col)
f.text(lx, 270, "load switches to the model it loads → use base to come back · compare base tuned --by layer shows how far apart they are", 11.5, AMBER)
f.text(lx, 288, "all three operations default to --scan: nothing moves until --apply", 11.5, FAINT)
f.save("fig-models.svg")
print("ok")
