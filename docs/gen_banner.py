"""Regenerate docs/banner.svg. Run: python docs/gen_banner.py"""
F = {
"W": ["#   #","#   #","# # #","## ##","#   #"],
"E": ["#####","#    ","#### ","#    ","#####"],
"I": ["#####","  #  ","  #  ","  #  ","#####"],
"G": [" ####","#    ","#  ##","#   #"," ####"],
"H": ["#   #","#   #","#####","#   #","#   #"],
"T": ["#####","  #  ","  #  ","  #  ","  #  "],
"S": [" ####","#    "," ### ","    #","#### "],
"L": ["#    ","#    ","#    ","#    ","#####"],
}
word = "WEIGHTSHELL"
# colour + density fade, left → right, like a decaying spectrum
cols = ["#7ee8fa","#7ee8fa","#7ee8fa","#6cc4ff","#5aa9ff","#5aa9ff","#5aa9ff","#8b7bff","#8b7bff","#8b7bff","#8b7bff"]
alph = [1,1,1,.85,.75,.7,.65,.5,.45,.32,.28]
C, G = 11, 3            # cell size, cell gap
pad = 28
cellw = C + G
gridw = 65 * cellw - G
W = gridw + 2 * pad
y0 = pad + 6
out = []
out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="238" viewBox="0 0 {W} 238" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">')
out.append('<defs><linearGradient id="spark" x1="0" x2="1"><stop offset="0" stop-color="#7ee8fa"/><stop offset=".5" stop-color="#5aa9ff"/><stop offset="1" stop-color="#8b7bff" stop-opacity=".35"/></linearGradient></defs>')
out.append(f'<rect x=".5" y=".5" width="{W-1}" height="237" rx="10" fill="#0b0f14" stroke="#2a3140"/>')
# letters
x = pad
for i, ch in enumerate(word):
    for r in range(5):
        for c, px in enumerate(F[ch][r]):
            if px == "#":
                out.append(f'<rect x="{x + c*cellw}" y="{y0 + r*cellw}" width="{C}" height="{C}" rx="1.5" fill="{cols[i]}" fill-opacity="{alph[i]}"/>')
    x += 6 * cellw
# sparkline: 30 bars, heights decay
ys = y0 + 5 * cellw + 18
bh = 22
import math
for k in range(30):
    h = bh * (0.12 + 0.88 * math.exp(-k / 11))
    out.append(f'<rect x="{pad + k*8}" y="{ys + bh - h:.1f}" width="6" height="{h:.1f}" rx="1" fill="url(#spark)"/>')
out.append(f'<text x="{pad + 30*8 + 10}" y="{ys + bh - 3}" font-size="12" fill="#6b7280">(σ, largest → smallest)</text>')
# footer
yf = ys + bh + 30
out.append(f'<text x="{pad}" y="{yf}" font-size="13" fill="#9aa4b2">address <tspan fill="#4b5563">·</tspan> verb <tspan fill="#4b5563">·</tspan> diff <tspan fill="#4b5563">·</tspan> commit <tspan fill="#4b5563">·</tspan> undo</text>')
out.append(f'<text x="{W - pad}" y="{yf}" font-size="13" fill="#e5e7eb" text-anchor="end" letter-spacing="1.5">OPERATOR MANUAL</text>')
# prompt
yp = yf + 30
out.append(f'<text x="{pad}" y="{yp}" font-size="14"><tspan fill="#34d399">ws</tspan><tspan fill="#6b7280">[</tspan><tspan fill="#fbbf24">model</tspan><tspan fill="#6b7280">]&gt;</tspan><tspan fill="#e5e7eb"> </tspan></text>')
out.append(f'<rect x="{pad + 82}" y="{yp - 12}" width="8" height="15" fill="#e5e7eb"><animate attributeName="opacity" values="1;1;0;0" dur="1.1s" repeatCount="indefinite"/></rect>')
out.append('</svg>')
open(__import__("os").path.join(__import__("os").path.dirname(__file__), "banner.svg"), "w").write("\n".join(out))
print(W)
