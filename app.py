"""
SolderSight (CV-01) — Few-shot solder-joint defect detection with diffusion-synthesised defects.
Single-file Streamlit demo. Boots straight into a live, seeded simulation:
10 exemplars -> 500 synthesised defects -> detector fine-tune -> conformal calibration
-> test-panel inspection with heat-maps -> operator review -> live line monitor.
No API keys. No downloads. All PCB imagery is procedurally rendered at runtime.
"""

import io
import json
import math
import time
from collections import deque
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

# ----------------------------------------------------------------------------------
# Page + theme
# ----------------------------------------------------------------------------------
st.set_page_config(page_title="SolderSight · CV-01", page_icon="🔬", layout="wide",
                   initial_sidebar_state="expanded")

PAL = dict(bg="#070c0a", s1="#0c1512", s2="#10201a", line="#1f3529", line2="#2a4a3a",
           txt="#dfe9e2", mut="#8fae9d", dim="#5f7a6c", green="#2fbf71", copper="#e8935a",
           amber="#f5a524", cyan="#35e0ff", acid="#b6f04a", red="#ff4d5e", mag="#ff3d9a",
           vio="#9d6bff", warn="#ffb020", info="#58a6ff", silver="#c9d4d2")

CLASS_META = {
    "bridge":       dict(label="Bridging",     color=PAL["red"]),
    "insufficient": dict(label="Insufficient", color=PAL["warn"]),
    "tombstone":    dict(label="Tombstone",    color=PAL["mag"]),
    "ball":         dict(label="Solder ball",  color=PAL["vio"]),
}
STATUS_COLOR = {"PASS": PAL["acid"], "FLAG": PAL["red"], "REVIEW": PAL["cyan"],
                "GATED": PAL["dim"], "CONFIRMED": PAL["red"], "CLEARED": PAL["green"]}

# Rerun-safe: Streamlit re-executes this script in the same process on every interaction.
if "solderthermal" not in mpl.colormaps:
    mpl.colormaps.register(LinearSegmentedColormap.from_list(
        "solderthermal", ["#08131a", "#0e3a52", "#1587a8", "#35e0ff", "#b6f04a",
                          "#ffd23f", "#ff7a2f", "#ff3d5e"]))
CMAPS = ["solderthermal", "inferno", "magma", "turbo", "viridis"]

LINES = {
    "L2": dict(name="Line 2 · Automotive ECU", code="L2-AU3", seed=20261128,
               mask=(17, 56, 92), trace=(32, 88, 132), dot="#3f7fc4",
               chip_cols=[120, 320, 520, 720], chip_rows=[150, 330, 510, 690],
               ics=[(880, 140), (860, 430)]),
    "L1": dict(name="Line 1 · Consumer controller", code="L1-CN7", seed=1911,
               mask=(18, 74, 46), trace=(30, 108, 66), dot="#2fbf71",
               chip_cols=[150, 400, 650], chip_rows=[180, 410, 640],
               ics=[(840, 160)]),
    "L3": dict(name="Line 3 · Medical sensor", code="L3-MD1", seed=7331,
               mask=(94, 26, 34), trace=(132, 44, 52), dot="#e05563",
               chip_cols=[100, 260, 420, 580, 740], chip_rows=[140, 300, 460, 620],
               ics=[(900, 120), (900, 400)]),
}

W, H, CANON = 1160, 780, 64
GEOM = {
    "chip": dict(pads=[(11, 19, 14, 26), (39, 19, 14, 26)],
                 fillets=[(12.5, 20.5, 29.5, 43.5), (34.5, 20.5, 51.5, 43.5)],
                 body=(24.5, 21, 39.5, 43), gap=(24, 40), cy=32),
    "pin":  dict(pads=[(13, 16, 10, 32), (41, 16, 10, 32)],
                 fillets=[(11.5, 20, 26.5, 46), (37.5, 20, 52.5, 46)],
                 body=None, gap=(23, 41), cy=33),
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root{
  --bg:#070c0a; --s1:#0c1512; --s2:#10201a; --line:#1f3529; --line2:#2a4a3a;
  --txt:#dfe9e2; --mut:#8fae9d; --dim:#5f7a6c; --green:#2fbf71; --copper:#e8935a;
  --amber:#f5a524; --cyan:#35e0ff; --acid:#b6f04a; --red:#ff4d5e; --mag:#ff3d9a;
  --vio:#9d6bff; --warn:#ffb020;
}
html,body,[data-testid="stAppViewContainer"]{background:var(--bg);color:var(--txt);
  font-family:'Space Grotesk',system-ui,sans-serif;color-scheme:dark;}
[data-testid="stAppViewContainer"]{
  background:
    radial-gradient(1100px 560px at 88% -8%, rgba(53,224,255,.055), transparent 62%),
    radial-gradient(900px 520px at -8% 108%, rgba(232,147,90,.06), transparent 60%),
    radial-gradient(700px 400px at 55% 115%, rgba(47,191,113,.05), transparent 60%),
    var(--bg);}
[data-testid="stAppViewContainer"]::before{content:"";position:fixed;inset:0;z-index:0;
  pointer-events:none;opacity:.05;
  background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/><feColorMatrix type='saturate' values='0'/></filter><rect width='160' height='160' filter='url(%23n)' opacity='0.55'/></svg>");}
[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer,[data-testid="stToolbar"]{visibility:hidden;display:none;}
.block-container{padding-top:1.1rem;padding-bottom:2rem;max-width:1560px;}
h1,h2,h3,h4{font-family:'Space Grotesk';color:#eef7f0;letter-spacing:.2px;}
a{color:var(--copper);}
::selection{background:var(--copper);color:#14100a;}
*{scrollbar-width:thin;scrollbar-color:#2fbf71 #0a120f;}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:#0a120f;}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#2fbf71,#e8935a);
  border-radius:8px;border:2px solid #0a120f;}
::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#43e08a,#f5a524);}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0a1310,#0c1a14 55%,#0e2016);
  border-right:1px solid var(--line);}
[data-testid="stSidebar"] *{color:var(--txt);}
[data-testid="stSidebar"] hr{border-color:var(--line);}
[data-testid="stWidgetLabel"] label,[data-testid="stWidgetLabel"] p{color:#bcd3c6 !important;
  font-family:'IBM Plex Mono';font-size:.78rem;letter-spacing:.4px;}
.stButton>button,.stDownloadButton>button{width:100%;background:#10201a;color:#d7e6dc;
  border:1px solid #2a4a3a;border-radius:10px;font-family:'IBM Plex Mono';font-weight:600;
  font-size:.8rem;padding:.45rem .8rem;transition:all .15s ease;}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--copper);
  color:#ffe9d2;box-shadow:0 0 14px rgba(232,147,90,.25);transform:translateY(-1px);}
.stButton>button[kind="primary"],[data-testid="stBaseButton-primary"]{
  background:linear-gradient(135deg,#f5a524,#e8935a) !important;color:#14100a !important;
  border:none !important;}
.stButton>button[kind="primary"]:hover{filter:brightness(1.1);
  box-shadow:0 0 18px rgba(245,165,36,.4);}
div[data-baseweb="select"]>div{background:#0f1d17;border-color:#2a4a3a;color:#e7f0ea;
  border-radius:10px;}
div[data-baseweb="popover"] ul,div[data-baseweb="menu"]{background:#0e1a15 !important;
  border:1px solid #2a4a3a;}
div[data-baseweb="popover"] li,div[data-baseweb="menu"] li{color:#dfe9e2 !important;}
div[data-baseweb="popover"] li:hover,div[data-baseweb="menu"] li:hover{background:#163024 !important;}
span[data-baseweb="tag"]{background:#1c3a2c !important;color:#cfe8da !important;}
input,textarea{background:#0f1d17 !important;color:#e7f0ea !important;
  border-color:#2a4a3a !important;}
div[data-baseweb="slider"]>div>div{background:#22392e !important;}
div[data-baseweb="slider"]>div>div>div{background:linear-gradient(90deg,#2fbf71,#f5a524) !important;}
div[data-baseweb="slider"] div[role="slider"]{background:var(--copper) !important;
  border:2px solid #14100a;box-shadow:0 0 8px rgba(232,147,90,.6);}
input[type="checkbox"],input[type="radio"]{accent-color:var(--copper);}
[data-testid="stToggle"] div[aria-checked="true"]{background:var(--green) !important;}
[data-testid="stToggle"] div[aria-checked="false"]{background:#22392e !important;}
[data-testid="stExpander"] details{background:#0d1713;border:1px solid #22392e;
  border-radius:12px;}
[data-testid="stExpander"] summary{color:#cfe0d6;font-family:'IBM Plex Mono';}
[data-testid="stExpander"] summary:hover{color:var(--copper);}
.stTabs [data-baseweb="tab-list"]{gap:6px;border-bottom:1px solid var(--line);}
.stTabs [data-baseweb="tab"]{font-family:'Space Grotesk';font-weight:600;font-size:.92rem;
  color:#8fae9d;background:transparent;border-radius:10px 10px 0 0;padding:10px 16px;}
.stTabs [aria-selected="true"]{color:#ffe9d2 !important;background:#10201a;}
.stTabs [data-baseweb="tab-highlight"]{background:linear-gradient(90deg,#2fbf71,#f5a524,#e8935a);}
.stTabs [data-baseweb="tab-border"]{background:var(--line);}
[data-testid="stStatusWidget"]{background:#0d1713;border:1px solid #2a4a3a;border-radius:12px;}
[data-testid="stStatusWidget"] *{color:#cfe0d6;}
[data-testid="stToast"]{background:#10231b;color:#e7f0ea;border:1px solid #2fbf71;
  font-family:'IBM Plex Mono';}
[data-testid="stProgress"]>div>div{background:#1a2b22;}
[data-testid="stProgress"]>div>div>div{background:linear-gradient(90deg,#2fbf71,#f5a524);}
pre,code,[data-testid="stCode"]{background:#0a1410 !important;border:1px solid #1f3529;
  border-radius:10px;color:#b6f04a !important;font-family:'IBM Plex Mono' !important;}
[data-testid="stCode"] pre{color:#a8e6c8 !important;}
[data-testid="stCaptionContainer"],.stCaption{color:#8fae9d !important;}
hr{border-color:var(--line);}
[data-testid="stImage"] img{border-radius:12px;}
.ss-hero{border:1px solid #2a4a3a;border-radius:16px;overflow:hidden;
  box-shadow:0 10px 40px rgba(0,0,0,.55),0 0 0 1px rgba(53,224,255,.06),
  inset 0 0 60px rgba(53,224,255,.03);}
.ss-head{display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;
  gap:12px;margin-bottom:14px;}
.ss-brand{font-family:'Space Grotesk';font-weight:700;font-size:2rem;line-height:1;
  color:#eef7f0;letter-spacing:.5px;}
.ss-brand em{font-style:normal;background:linear-gradient(90deg,#2fbf71,#35e0ff);
  -webkit-background-clip:text;background-clip:text;color:transparent;}
.ss-tag{font-family:'IBM Plex Mono';font-size:.72rem;color:#8fae9d;letter-spacing:1.6px;
  text-transform:uppercase;margin-top:6px;}
.ss-chip{display:inline-flex;align-items:center;gap:7px;font-family:'IBM Plex Mono';
  font-size:.72rem;padding:5px 11px;border-radius:999px;border:1px solid #2a4a3a;
  background:#0f1d17;color:#cfe0d6;white-space:nowrap;}
.ss-led{width:8px;height:8px;border-radius:50%;background:var(--acid);
  box-shadow:0 0 8px var(--acid);animation:sspulse 1.8s infinite;}
.ss-led.red{background:var(--red);box-shadow:0 0 8px var(--red);}
.ss-led.cyan{background:var(--cyan);box-shadow:0 0 8px var(--cyan);}
.ss-led.amber{background:var(--warn);box-shadow:0 0 8px var(--warn);}
@keyframes sspulse{0%,100%{opacity:1}50%{opacity:.35}}
.ss-kpis{display:flex;flex-wrap:wrap;gap:10px;margin:6px 0 14px;}
.ss-kpi{flex:1 1 160px;min-width:158px;background:linear-gradient(160deg,#0f1d17,#0b1512);
  border:1px solid #22392e;border-radius:14px;padding:12px 14px;position:relative;overflow:hidden;}
.ss-kpi::before{content:"";position:absolute;top:0;left:0;right:0;height:2px;
  background:linear-gradient(90deg,var(--kc,#2fbf71),transparent);}
.ss-kpi .k-l{font-family:'IBM Plex Mono';font-size:.62rem;letter-spacing:1.6px;
  text-transform:uppercase;color:#7fa08f;}
.ss-kpi .k-v{font-family:'IBM Plex Mono';font-weight:600;font-size:1.5rem;color:#eef7f0;
  margin-top:4px;}
.ss-kpi .k-s{font-family:'IBM Plex Mono';font-size:.66rem;color:#8fae9d;margin-top:3px;}
.ss-kpi .k-d{display:inline-block;font-family:'IBM Plex Mono';font-size:.64rem;
  padding:2px 8px;border-radius:999px;margin-top:5px;}
.ss-card{background:linear-gradient(165deg,#0e1c16,#0b1411);border:1px solid #22392e;
  border-radius:14px;padding:14px 16px;margin-bottom:12px;}
.ss-card h4{margin:0 0 8px;font-size:.95rem;}
.ss-mono{font-family:'IBM Plex Mono';}
.ss-tablewrap{max-height:330px;overflow:auto;border:1px solid #22392e;border-radius:12px;}
table.ss-tbl{width:100%;border-collapse:collapse;font-family:'IBM Plex Mono';font-size:.74rem;}
table.ss-tbl th{position:sticky;top:0;background:#10201a;color:#7fa08f;text-align:left;
  padding:8px 10px;font-size:.62rem;letter-spacing:1.4px;text-transform:uppercase;
  border-bottom:1px solid #2a4a3a;z-index:2;}
table.ss-tbl td{padding:7px 10px;border-bottom:1px solid #16281f;color:#cfe0d6;}
table.ss-tbl tr:hover td{background:#12241b;}
table.ss-tbl tr.sel td{background:#16302a;border-left:3px solid var(--copper);}
.ss-pill{display:inline-block;padding:2px 9px;border-radius:999px;font-size:.64rem;
  font-weight:600;letter-spacing:.6px;}
.ss-bar{height:7px;border-radius:6px;background:#1a2b22;overflow:hidden;min-width:70px;}
.ss-bar>div{height:100%;border-radius:6px;}
.ss-flow{display:flex;flex-wrap:wrap;gap:8px;align-items:stretch;}
.ss-node{flex:1 1 170px;background:#0e1c16;border:1px solid #2a4a3a;border-radius:12px;
  padding:10px 12px;position:relative;}
.ss-node .n-t{font-weight:600;font-size:.83rem;color:#eef7f0;}
.ss-node .n-io{font-family:'IBM Plex Mono';font-size:.62rem;color:#8fae9d;margin-top:6px;
  line-height:1.55;}
.ss-node .n-v{position:absolute;top:9px;right:10px;font-family:'IBM Plex Mono';
  font-size:.58rem;color:#e8935a;border:1px solid #3a2c1e;padding:1px 6px;border-radius:999px;}
.ss-arrow{align-self:center;color:#e8935a;font-size:1.1rem;}
.ss-log{font-family:'IBM Plex Mono';font-size:.72rem;line-height:1.9;}
.ss-log .row{display:flex;gap:10px;align-items:center;border-bottom:1px dashed #16281f;
  padding:3px 2px;flex-wrap:wrap;}
.ss-alert{border:1px solid #6b3a12;background:linear-gradient(160deg,#241505,#170d04);
  border-radius:14px;padding:14px 16px;margin-bottom:12px;}
.ss-alert h4{color:#ffb020;margin:0 0 6px;}
.ss-steps{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px;}
.ss-step{flex:1 1 150px;border:1px solid #22392e;border-radius:12px;padding:9px 11px;
  background:#0d1913;font-family:'IBM Plex Mono';font-size:.66rem;color:#8fae9d;}
.ss-step b{display:block;color:#b6f04a;font-size:.72rem;margin-bottom:3px;}
.ss-step.done{border-color:#2f5c3f;}
.ss-chips{display:flex;flex-wrap:wrap;gap:6px;}
.ss-foot{font-family:'IBM Plex Mono';font-size:.66rem;color:#5f7a6c;text-align:center;
  margin-top:22px;letter-spacing:.6px;}
.ss-legend{display:flex;align-items:center;gap:10px;flex-wrap:wrap;font-family:'IBM Plex Mono';
  font-size:.66rem;color:#8fae9d;margin-top:8px;}
.ss-grad{height:9px;width:150px;border-radius:6px;border:1px solid #22392e;}
.ss-qitem{font-family:'IBM Plex Mono';font-size:.7rem;padding:6px 9px;border-radius:9px;
  border:1px solid #22392e;background:#0d1913;margin-bottom:5px;color:#cfe0d6;}
div[data-testid="stVerticalBlockBorderWrapper"]{border-color:#22392e;border-radius:14px;
  background:#0c1611;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------
def font(sz):
    try:
        return ImageFont.load_default(size=sz)
    except TypeError:
        return ImageFont.load_default()


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def pill(text, color, filled=False):
    r, g, b = hex_rgb(color)
    if filled:
        return f'<span class="ss-pill" style="background:{color};color:#0a120f">{text}</span>'
    return (f'<span class="ss-pill" style="background:rgba({r},{g},{b},.13);'
            f'color:{color};border:1px solid rgba({r},{g},{b},.45)">{text}</span>')


def kpi(label, value, sub="", delta=None, dcolor=None, color=None):
    d = ""
    if delta:
        dc = dcolor or PAL["acid"]
        r, g, b = hex_rgb(dc)
        d = (f'<span class="k-d" style="background:rgba({r},{g},{b},.14);color:{dc};'
             f'border:1px solid rgba({r},{g},{b},.4)">{delta}</span>')
    kc = color or PAL["green"]
    return (f'<div class="ss-kpi" style="--kc:{kc}"><div class="k-l">{label}</div>'
            f'<div class="k-v">{value}</div><div class="k-s">{sub}</div>{d}</div>')


def style_fig(fig, h=250, legend=True):
    fig.update_layout(
        height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,23,19,.55)",
        font=dict(family="IBM Plex Mono", color="#cfe0d6", size=11),
        margin=dict(l=44, r=14, t=34 if legend else 14, b=32),
        showlegend=legend,
        legend=dict(orientation="h", y=1.16, x=0, font=dict(size=10)),
        hoverlabel=dict(bgcolor="#10231b", font=dict(family="IBM Plex Mono", size=11)),
        colorway=[PAL["cyan"], PAL["copper"], PAL["acid"], PAL["mag"],
                  PAL["amber"], PAL["vio"], PAL["green"], PAL["red"]])
    fig.update_xaxes(gridcolor="#1d2b24", zerolinecolor="#1d2b24", linecolor="#22392e")
    fig.update_yaxes(gridcolor="#1d2b24", zerolinecolor="#1d2b24", linecolor="#22392e")
    return fig


# Cross-version Streamlit rendering (width="stretch" is new; use_container_width is old).
_ST_VER = tuple(int(p) for p in st.__version__.split(".")[:2])
_NEW_WIDTH = _ST_VER >= (1, 49)


def show_img(im, caption=None):
    if _NEW_WIDTH:
        st.image(im, caption=caption, width="stretch")
    else:
        st.image(im, caption=caption, use_container_width=True)


def fig_show(fig, key):
    if _NEW_WIDTH:
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)
    else:
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key=key)


def nparr_to_img(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def patch_img(p):
    return Image.fromarray((np.clip(p, 0, 1) * 255).astype(np.uint8))


def clamp_conf(v):
    return float(np.clip(round(float(v), 2), 0.05, 0.95))


# ----------------------------------------------------------------------------------
# Procedural PCB renderer
# ----------------------------------------------------------------------------------
def make_layout(cfg):
    units, n = [], 100
    for ry in cfg["chip_rows"]:
        for cx in cfg["chip_cols"]:
            n += 1
            s = 84 / 64
            units.append(dict(uid=f"R{n}", kind="chip", cx=cx, cy=ry, s=s,
                              ox=cx - 42, oy=ry - 42, box=(cx - 42, ry - 42, cx + 42, ry + 42),
                              ref=f"R{n}"))
    for k, (ix, iy) in enumerate(cfg["ics"]):
        for i in range(4):
            cx = ix + 34 + i * 66
            cy = iy + 120 + 23
            units.append(dict(uid=f"J{k+1}.{i+1}", kind="pin", cx=cx, cy=cy, s=1.0,
                              ox=cx - 32, oy=cy - 32, box=(cx - 32, cy - 32, cx + 32, cy + 32),
                              ref=f"U{k+1}"))
    return units


def solder_col(base, dull, host=1.0):
    c = np.array(base, float) * (1 - dull) + np.array([128, 132, 134], float) * dull
    return tuple(int(min(255, v * host)) for v in c)


def draw_fillet(dr, R, bbox, dull=0.0, scale=1.0, host=1.0, rng=None):
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hh = (x1 - x0) / 2 * scale, (y1 - y0) / 2 * scale
    j = (rng.uniform(-.4, .4) if rng is not None else 0)
    b = [cx - hw + j, cy - hh, cx + hw + j, cy + hh]
    dr.ellipse(R(*b), fill=solder_col((166, 174, 178), dull, host),
               outline=solder_col((88, 95, 99), dull, host), width=1)
    inner = [cx - hw * .68 + j, cy - hh * .68, cx + hw * .68 + j, cy + hh * .68]
    dr.ellipse(R(*inner), fill=solder_col((196, 204, 208), dull, host))
    sp = [cx - hw * .42 - 1.4 + j, cy - hh * .46 - 1.8, cx - hw * .02 + j, cy - hh * .06]
    dr.ellipse(R(*sp), fill=solder_col((240, 246, 248), dull * .5, host))


def draw_ball(dr, R, x, y, r, host=1.0):
    dr.ellipse(R(x - r + 1.2, y - r + 1.9, x + r + 1.2, y + r + 1.9), fill=(12, 17, 14, 150))
    dr.ellipse(R(x - r, y - r, x + r, y + r), fill=solder_col((174, 182, 186), 0, host),
               outline=solder_col((92, 99, 103), 0, host), width=1)
    dr.ellipse(R(x - r * .62, y - r * .68, x - r * .02, y - r * .08),
               fill=solder_col((242, 248, 250), 0, host))


def draw_unit(img, u, defect=None, sev=.8, rng=None, mask=(20, 70, 45)):
    dr = ImageDraw.Draw(img, "RGBA")
    ox, oy, s = u["ox"], u["oy"], u["s"]
    T = lambda x, y: (ox + x * s, oy + y * s)
    R = lambda x0, y0, x1, y1: [ox + x0 * s, oy + y0 * s, ox + x1 * s, oy + y1 * s]
    g = GEOM[u["kind"]]
    gold, goldd = (202, 168, 94), (140, 112, 58)
    for (px, py, pw, ph) in g["pads"]:
        dr.rounded_rectangle(R(px, py, px + pw, py + ph), radius=2 * s,
                             fill=gold, outline=goldd, width=1)
        dr.line([T(px + 1.5, py + 2), T(px + 1.5, py + ph - 2)], fill=(232, 204, 138), width=1)
    if u["kind"] == "pin":
        dr.rectangle(R(0, 0, 64, 10), fill=(24, 27, 31))
        dr.ellipse(R(4, 2.5, 9, 7.5), fill=(52, 57, 63))
        for px in (16, 44):
            dr.rectangle(R(px, 9, px + 4, 17), fill=(152, 160, 164), outline=(96, 102, 106))
    tomb = defect == "tombstone" and u["kind"] == "chip"
    for i, fb in enumerate(g["fillets"]):
        if tomb and i == 1:
            dr.ellipse(R(41, 37, 50, 43.5), fill=solder_col((150, 156, 158), .5))
            continue
        if defect == "insufficient" and i == 0:
            draw_fillet(dr, R, fb, dull=.55 + .25 * sev, scale=1 - .5 * sev, rng=rng)
            for _ in range(4):
                dx, dy = rng.uniform(14, 28), rng.uniform(22, 42)
                dr.point(T(dx, dy), fill=(70, 76, 78))
        else:
            draw_fillet(dr, R, fb, rng=rng)
    if u["kind"] == "chip":
        if not tomb:
            bx0, by0, bx1, by1 = g["body"]
            dr.rounded_rectangle(R(bx0, by0, bx1, by1), radius=1.5 * s, fill=(62, 55, 45),
                                 outline=(30, 27, 22), width=1)
            dr.rectangle(R(bx0, by0, bx0 + 2.6, by1), fill=(178, 186, 190))
            dr.rectangle(R(bx1 - 2.6, by0, bx1, by1), fill=(178, 186, 190))
            dr.line([T(bx0 + 4.5, (by0 + by1) / 2), T(bx1 - 4.5, (by0 + by1) / 2)],
                    fill=(28, 25, 20), width=max(1, int(s)))
        else:
            dr.polygon([T(21, 33), T(45, 38.5), T(45, 44.5), T(21, 39)], fill=(8, 12, 10, 130))
            dr.polygon([T(14.5, 31.5), T(21.5, 31.5), T(25, 7), T(18, 7)],
                       fill=(74, 64, 51), outline=(28, 25, 20))
            dr.rectangle(R(17.4, 4.6, 25.6, 9.4), fill=(184, 192, 196), outline=(96, 102, 106))
    if defect == "bridge":
        gx0, gx1 = g["gap"]
        cy = g["cy"]
        hh = 3.6 + 3.4 * sev
        dr.rounded_rectangle(R(gx0 - .5, cy - hh, gx1 + .5, cy + hh), radius=5 * s,
                             fill=solder_col((172, 180, 184), .08),
                             outline=solder_col((90, 97, 101), .1), width=1)
        dr.rounded_rectangle(R(gx0 + 2.5, cy - hh + 1.6, gx1 - 2.5, cy - hh + 3.8),
                             radius=1.5 * s, fill=solder_col((236, 242, 245), 0))
        for bx in (gx0 + .5, gx1 - .5):
            r = hh * .82
            dr.ellipse(R(bx - r, cy - r, bx + r, cy + r),
                       fill=solder_col((180, 188, 192), .06))
    if defect == "ball":
        pos = [(9, 11), (55, 12), (10, 53), (55, 52)][int(rng.integers(0, 4))]
        bx, by = pos[0] + rng.uniform(-1.5, 1.5), pos[1] + rng.uniform(-1.5, 1.5)
        draw_ball(dr, R, bx, by, 2.8 + 3.4 * sev)


def render_panel(cfg, units, defects, illum="nominal", seed=0, gate_blur=None, gate_dark=None):
    rng = np.random.default_rng(seed)
    mask = np.array(cfg["mask"], float)
    base = np.zeros((H, W, 3), float) + mask
    base += rng.normal(0, 3.2, (H, W, 3))
    tex = ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 26)[..., None] * 7
    base += tex
    yy, xx = np.mgrid[0:H, 0:W]
    vig = 1 - 0.20 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 2
    base *= vig[..., None]
    img = nparr_to_img(base)
    dr = ImageDraw.Draw(img, "RGBA")
    tr = tuple(cfg["trace"])
    for _ in range(7):
        y = int(rng.uniform(60, H - 60))
        dr.line([(30, y), (W - 30, y)], fill=tr + (150,), width=4)
    for u in units:
        cx, cy = u["cx"], u["cy"]
        for sgn in (-1, 1):
            vx = cx + sgn * rng.uniform(58, 86)
            vx = float(np.clip(vx, 30, W - 30))
            dr.line([(cx + sgn * 30, cy), (vx, cy)], fill=tr + (255,), width=5)
            dr.line([(cx + sgn * 30, cy), (cx + sgn * 40, cy)], fill=(202, 168, 94), width=5)
            dr.ellipse([vx - 7, cy - 7, vx + 7, cy + 7], fill=(202, 168, 94),
                       outline=(120, 96, 50))
            dr.ellipse([vx - 3, cy - 3, vx + 3, cy + 3], fill=(14, 18, 16))
    for _ in range(26):
        vx, vy = rng.uniform(40, W - 40), rng.uniform(40, H - 40)
        dr.ellipse([vx - 5, vy - 5, vx + 5, vy + 5], fill=(188, 156, 86), outline=(110, 88, 46))
        dr.ellipse([vx - 2, vy - 2, vx + 2, vy + 2], fill=(12, 16, 14))
    for k, (ix, iy) in enumerate(cfg["ics"]):
        dr.rounded_rectangle([ix, iy, ix + 268, iy + 122], radius=8, fill=(22, 25, 29),
                             outline=(52, 57, 63), width=2)
        dr.ellipse([ix + 12, iy + 12, ix + 26, iy + 26], fill=(58, 63, 69))
        dr.text((ix + 100, iy + 52), f"U{k+1} · SS-ASIC", font=font(17), fill=(196, 206, 212))
    for u in units:
        dspec = defects.get(u["uid"])
        draw_unit(img, u, defect=dspec[0] if dspec else None,
                  sev=dspec[1] if dspec else .8, rng=rng, mask=cfg["mask"])
        dr.text((u["ox"], u["oy"] - 17), u["ref"], font=font(13), fill=(232, 240, 244, 225))
    for hx, hy in [(28, 28), (W - 28, 28), (28, H - 28), (W - 28, H - 28)]:
        dr.ellipse([hx - 13, hy - 13, hx + 13, hy + 13], fill=(190, 158, 88),
                   outline=(110, 88, 46), width=2)
        dr.ellipse([hx - 7, hy - 7, hx + 7, hy + 7], fill=(10, 13, 11))
    for fx, fy in [(W // 2, 34), (56, H // 2), (W - 56, H // 2)]:
        dr.ellipse([fx - 8, fy - 8, fx + 8, fy + 8], outline=(212, 178, 102), width=2)
        dr.line([(fx - 12, fy), (fx + 12, fy)], fill=(212, 178, 102), width=1)
        dr.line([(fx, fy - 12), (fx, fy + 12)], fill=(212, 178, 102), width=1)
    for i in range(8):
        fx = 130 + i * 26
        dr.rounded_rectangle([fx, H - 42, fx + 16, H - 8], radius=3, fill=(214, 180, 104),
                             outline=(130, 104, 54))
    dr.text((W // 2 - 190, H - 34), f"SOLDERSIGHT DEMO · {cfg['code']} · REV C",
            font=font(15), fill=(226, 236, 240, 210))
    arr = np.asarray(img).astype(float)
    if gate_blur:
        u = next(x for x in units if x["uid"] == gate_blur)
        x0, y0, x1, y1 = u["box"]
        arr[y0:y1, x0:x1] = ndimage.gaussian_filter(arr[y0:y1, x0:x1], (2.6, 2.6, 0))
    if gate_dark:
        u = next(x for x in units if x["uid"] == gate_dark)
        x0, y0, x1, y1 = u["box"]
        arr[y0:y1, x0:x1] *= 0.42
    if illum == "dim":
        arr = arr * 0.74 * np.array([0.92, 0.98, 1.10])
    elif illum == "glare":
        arr = arr * 1.08 * np.array([1.10, 1.02, 0.90])
        band = np.exp(-((xx + yy - 950) / 150.0) ** 2) * 52
        arr += band[..., None]
    return np.clip(arr, 0, 255).astype(np.uint8)


def extract_patch(panel, u):
    x0, y0, x1, y1 = u["box"]
    im = Image.fromarray(panel[y0:y1, x0:x1]).resize((CANON, CANON), Image.LANCZOS)
    return np.asarray(im).astype(np.uint8)


# ----------------------------------------------------------------------------------
# Canonical defect synthesis (CPU Poisson-blend fallback for the diffusion stage)
# ----------------------------------------------------------------------------------
def synth_defect(host_u8, kind, dtype, sev, rng, feather=True, match=True):
    host = host_u8.astype(float) / 255.0
    g = GEOM[kind]
    fx0, fy0, fx1, fy1 = g["fillets"][0]
    fil = host[int(fy0):int(fy1), int(fx0):int(fx1)]
    hostL = float(np.clip((fil @ [.299, .587, .114]).mean() / 0.62, .7, 1.3)) if match else 1.0
    before = host.copy()
    img = patch_img(host)
    dr = ImageDraw.Draw(img, "RGBA")
    I = lambda v: int(min(255, v * hostL))
    mid = (I(172), I(180), I(184))
    spec = (I(238), I(244), I(246))
    if dtype == "bridge":
        gx0, gx1 = g["gap"]
        cy = g["cy"]
        hh = 3.6 + 3.4 * sev
        dr.rounded_rectangle([gx0 - .5, cy - hh, gx1 + .5, cy + hh], radius=5,
                             fill=mid, outline=(I(90), I(97), I(101)))
        dr.rounded_rectangle([gx0 + 2.5, cy - hh + 1.6, gx1 - 2.5, cy - hh + 3.8],
                             radius=1.5, fill=spec)
        for bx in (gx0 + .5, gx1 - .5):
            r = hh * .82
            dr.ellipse([bx - r, cy - r, bx + r, cy + r], fill=(I(180), I(188), I(192)))
    elif dtype == "insufficient":
        arr = np.asarray(img).astype(float) / 255.0
        x0, y0, x1, y1 = int(fx0), int(fy0), int(fx1), int(fy1)
        reg = arr[y0:y1, x0:x1]
        L = reg @ [.299, .587, .114]
        sat = (reg.max(2) - reg.min(2)) / (reg.max(2) + 1e-3)
        metal = (L > .52) & (sat < .28)
        er = ndimage.binary_erosion(metal, iterations=1 + int(round(2 * sev)))
        removed = metal & ~er
        gold = np.array([.78, .65, .36]) * hostL
        reg[removed] = gold
        reg[er] = reg[er] * .68 + np.array([.5, .51, .52]) * .32
        arr[y0:y1, x0:x1] = reg
        img = patch_img(arr)
    elif dtype == "tombstone":
        arr = np.asarray(img).astype(float) / 255.0
        maskc = np.median(arr[2:8, 2:8].reshape(-1, 3), axis=0)
        arr[20:44, 24:41] = maskc + np.random.default_rng(int(rng.integers(1e6))).normal(0, .015, (24, 17, 3))
        arr[20:45, 34:53] = maskc
        arr[19:45, 39:53] = np.array([.78, .65, .36]) * hostL
        img = patch_img(arr)
        dr = ImageDraw.Draw(img, "RGBA")
        dr.ellipse([41, 37, 50, 43.5], fill=(I(150), I(156), I(158)))
        dr.polygon([(21, 33), (45, 38.5), (45, 44.5), (21, 39)], fill=(8, 12, 10, 130))
        dr.polygon([(14.5, 31.5), (21.5, 31.5), (25, 7), (18, 7)],
                   fill=(74, 64, 51), outline=(28, 25, 20))
        dr.rectangle([17.4, 4.6, 25.6, 9.4], fill=(I(184), I(192), I(196)),
                     outline=(I(96), I(102), I(106)))
    elif dtype == "ball":
        pos = [(9, 11), (55, 12), (10, 53), (55, 52)][int(rng.integers(0, 4))]
        bx, by = pos[0] + rng.uniform(-1.5, 1.5), pos[1] + rng.uniform(-1.5, 1.5)
        r = 2.8 + 3.4 * sev
        draw_ball(dr, lambda a, b, c, d: [a, b, c, d], bx, by, r, host=hostL)
    after = np.asarray(img).astype(float) / 255.0
    if feather:
        m = (np.abs(after - before).sum(2) > .02).astype(float)
        a = ndimage.gaussian_filter(m, .7)[..., None]
        after = after * a + before * (1 - a)
    return (np.clip(after, 0, 1) * 255).astype(np.uint8)


# ----------------------------------------------------------------------------------
# Features / anomaly model (PaDiM-style positional Gaussians + PatchCore kNN bank)
# ----------------------------------------------------------------------------------
def norm_patch(p, flag):
    if not flag:
        return p
    L = p @ [.299, .587, .114]
    return np.clip(p * (0.46 / (L.mean() + 1e-3)), 0, 1)


def cell_means(L):
    return L.reshape(4, 16, 4, 16).mean((1, 3))


def features(p, tcell):
    L = p @ [.299, .587, .114]
    rgb = p.reshape(4, 16, 4, 16, 3).mean((1, 3)).reshape(-1)
    lstd = L.reshape(4, 16, 4, 16).std((1, 3)).reshape(-1)
    gx = np.abs(np.diff(L, axis=1, prepend=L[:, :1]))
    gy = np.abs(np.diff(L, axis=0, prepend=L[:1, :]))
    g = ((gx + gy) / 2).reshape(4, 16, 4, 16).mean((1, 3)).reshape(-1)
    dev = np.abs(cell_means(L) - tcell).reshape(-1)
    sat = (p.max(2) - p.min(2)) / (p.max(2) + 1e-3)
    glob = np.array([((L > .8) & (sat < .2)).mean(), ((sat < .22) & (L > .45)).mean(),
                     gx.mean(), (L < .18).mean()])
    return np.concatenate([rgb, lstd, g, dev, glob]).astype(np.float32)


def heat_map(p, tmu, tsd):
    z = np.abs(p - tmu) / (tsd + .045)
    h = ndimage.gaussian_filter(z.mean(2), 1.4)
    return np.clip(h / 4.5, 0, 1) ** .85


def knn_score(vstd, bank):
    d2 = ((bank - vstd) ** 2).sum(1)
    k = min(5, len(d2))
    return float(np.sqrt(np.partition(d2, k - 1)[:k].mean()))


def lap_var(p):
    L = p @ [.299, .587, .114]
    return float(ndimage.laplace(L).var())


# ----------------------------------------------------------------------------------
# Cached assets + synthesis batches
# ----------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def gen_assets(line):
    cfg = LINES[line]
    units = make_layout(cfg)
    rng = np.random.default_rng(cfg["seed"])
    train_panels = [render_panel(cfg, units, {}, seed=cfg["seed"] + 10 + i) for i in range(6)]
    train_patches = {k: [] for k in ("chip", "pin")}
    for pn in train_panels:
        for u in units:
            train_patches[u["kind"]].append(extract_patch(pn, u))
    calib = []
    for i, il in enumerate(["nominal", "nominal", "dim", "glare"]):
        pn = render_panel(cfg, units, {}, illum=il, seed=cfg["seed"] + 40 + i)
        for u in units:
            calib.append(dict(patch=extract_patch(pn, u), kind=u["kind"], illum=il))
    chip_uids = [u["uid"] for u in units if u["kind"] == "chip"]
    pin_uids = [u["uid"] for u in units if u["kind"] == "pin"]
    tests = []
    for pi in range(3):
        r = np.random.default_rng(cfg["seed"] + 100 + pi)
        defects = {}
        picks = list(r.choice(chip_uids, 4, replace=False)) + list(r.choice(pin_uids, 2, replace=False))
        types = ["insufficient", "tombstone", "ball", "insufficient", "bridge", "bridge"]
        for uid, t in zip(picks, types):
            if t == "tombstone" and uid in pin_uids:
                t = "insufficient"
            defects[uid] = (t, float(r.uniform(.45, .95)))
        if pi == 1:
            cu, pu = chip_uids, pin_uids
            defects = {cu[5 % len(cu)]: ("bridge", .93), cu[6 % len(cu)]: ("bridge", .86),
                       cu[1 % len(cu)]: ("insufficient", .8), cu[9 % len(cu)]: ("insufficient", .5),
                       cu[3 % len(cu)]: ("tombstone", .88), pu[2 % len(pu)]: ("ball", .7),
                       pu[5 % len(pu)]: ("bridge", .75)}
        il = ["dim", "nominal", "glare"][pi]
        normals = [u["uid"] for u in units if u["uid"] not in defects]
        gb = normals[2] if pi == 0 else None
        gd = normals[4] if pi == 2 else None
        pn = render_panel(cfg, units, defects, illum=il, seed=cfg["seed"] + 100 + pi,
                          gate_blur=gb, gate_dark=gd)
        recs = []
        for u in units:
            t, sev = defects.get(u["uid"], (None, 0.0))
            recs.append(dict(uid=f"{cfg['code']}-P{pi+1}-{u['uid']}", ref=u["uid"],
                             kind=u["kind"], box=u["box"], truth=t, sev=sev,
                             lighting=il, cam="cam-01" if u["cx"] < W / 2 else "cam-02",
                             difficulty="hard" if (t and sev < .65) else "std",
                             patch=extract_patch(pn, u)))
        tests.append(dict(pid=f"P{pi+1}", img=pn, illum=il, recs=recs))
    # Index-safe exemplar plan: 4 bridge / 3 insufficient / 3 tombstone, zero balls.
    ex_r = np.random.default_rng(cfg["seed"] + 7)
    chip_pool, pin_pool = list(chip_uids), list(pin_uids)
    ex_r.shuffle(chip_pool)
    ex_r.shuffle(pin_pool)
    ex_plan = [("bridge", "chip"), ("bridge", "chip"), ("bridge", "pin"), ("bridge", "pin"),
               ("insufficient", "chip"), ("insufficient", "chip"), ("insufficient", "chip"),
               ("tombstone", "chip"), ("tombstone", "chip"), ("tombstone", "chip")]
    ex_def, ci, pi2 = {}, 0, 0
    for t, kind in ex_plan:
        if kind == "chip":
            uid = chip_pool[ci % len(chip_pool)]
            ci += 1
        else:
            uid = pin_pool[pi2 % len(pin_pool)]
            pi2 += 1
        ex_def[uid] = (t, float(ex_r.uniform(.78, .95)))
    ex_panel = render_panel(cfg, units, ex_def, seed=cfg["seed"] + 7)
    exemplars = [dict(patch=extract_patch(ex_panel, u), type=ex_def[u["uid"]][0],
                      sev=ex_def[u["uid"]][1], uid=u["uid"],
                      kind=u["kind"]) for u in units if u["uid"] in ex_def]
    return dict(cfg=cfg, units=units, train_patches=train_patches,
                display_panel=train_panels[0], calib=calib, tests=tests, exemplars=exemplars)


@st.cache_data(show_spinner=False)
def gen_synth(line, count, sev_lo, sev_hi, types, feather, match, seed):
    assets = gen_assets(line)
    rng = np.random.default_rng(seed)
    hosts = assets["train_patches"]
    imgs, metas = [], []
    for i in range(count):
        t = types[int(rng.integers(0, len(types)))]
        kind = "chip" if t == "tombstone" else ("chip" if rng.random() < .6 else "pin")
        pool = hosts[kind]
        hi = int(rng.integers(0, len(pool)))
        sev = float(rng.uniform(sev_lo, sev_hi))
        imgs.append(synth_defect(pool[hi], kind, t, sev, rng, feather, match))
        metas.append(dict(type=t, sev=sev, kind=kind, host=hi, id=f"SYN-{seed%10000:04d}-{i:04d}"))
    return np.stack(imgs), metas


# ----------------------------------------------------------------------------------
# Engine: train, calibrate, evaluate
# ----------------------------------------------------------------------------------
def train_head(Xn, Xe, Xs, Xtest, ytest, seed, epochs=25):
    X = np.vstack([Xn] + ([np.repeat(Xe, 4, axis=0)] if len(Xe) else []) +
                  ([Xs] if len(Xs) else []))
    y = np.concatenate([np.zeros(len(Xn)),
                        np.ones(len(Xe) * 4 if len(Xe) else 0),
                        np.ones(len(Xs) if len(Xs) else 0)]).astype(int)
    clf = SGDClassifier(loss="log_loss", alpha=1e-4, random_state=seed)
    rng = np.random.default_rng(seed)
    hist = []
    for ep in range(epochs):
        idx = rng.permutation(len(X))
        clf.partial_fit(X[idx], y[idx], classes=[0, 1])
        tr = log_loss(y, clf.predict_proba(X)[:, 1], labels=[0, 1])
        te = log_loss(ytest, clf.predict_proba(Xtest)[:, 1], labels=[0, 1]) if len(Xtest) else tr
        hist.append((tr, te))
    return clf, hist


def build_engine(line, norm, synth_imgs, synth_metas):
    t0 = time.perf_counter()
    A = gen_assets(line)
    cfg = A["cfg"]
    fp = lambda u8: norm_patch(u8.astype(np.float32) / 255.0, norm)
    templates, tcells, banks_raw = {}, {}, {}
    for kind in ("chip", "pin"):
        P = np.stack([fp(p) for p in A["train_patches"][kind]])
        templates[kind] = (P.mean(0), P.std(0))
        tcells[kind] = cell_means(templates[kind][0] @ [.299, .587, .114])
        banks_raw[kind] = np.stack([features(p, tcells[kind]) for p in P])
    allvec = np.vstack(list(banks_raw.values()))
    mu, sd = allvec.mean(0), allvec.std(0) + .02
    banks = {k: (v - mu) / sd for k, v in banks_raw.items()}
    lap_ref = {k: float(np.median([lap_var(fp(p)) for p in A["train_patches"][k]]))
               for k in ("chip", "pin")}

    def score_patch(u8, kind):
        p = fp(u8)
        v = (features(p, tcells[kind]) - mu) / sd
        s = knn_score(v, banks[kind])
        return p, v, s

    calib_s, calib_kind, calib_illum = [], [], []
    for c in A["calib"]:
        _, _, s = score_patch(c["patch"], c["kind"])
        calib_s.append(s)
        calib_kind.append(c["kind"])
        calib_illum.append(c["illum"])
    calib_s = np.array(calib_s)
    q95 = float(np.quantile(calib_s, .95)) + 1e-6
    calib_sN = calib_s / q95

    ex_vecs, ex_types = [], []
    for e in A["exemplars"]:
        _, v, _ = score_patch(e["patch"], e["kind"])
        ex_vecs.append(v)
        ex_types.append(e["type"])
    ex_vecs = np.array(ex_vecs)

    syn_vecs, syn_types = [], []
    for img, m in zip(synth_imgs, synth_metas):
        _, v, _ = score_patch(img, m["kind"])
        syn_vecs.append(v)
        syn_types.append(m["type"])
    syn_vecs = np.array(syn_vecs)
    syn_types = np.array(syn_types)

    test_recs, lat = [], []
    for panel in A["tests"]:
        for r in panel["recs"]:
            t1 = time.perf_counter()
            p, v, s = score_patch(r["patch"], r["kind"])
            h = heat_map(p, *templates[r["kind"]])
            lv, lm = lap_var(p), float((p @ [.299, .587, .114]).mean())
            gated = (lv < .35 * lap_ref[r["kind"]]) or lm < .16 or lm > .86
            lat.append((time.perf_counter() - t1) * 1000)
            test_recs.append(dict(r, panel=panel["pid"], v=v, s=s, sN=s / q95, heat=h,
                                  gated=bool(gated), lap=lv, lum=lm))
    ok = [r for r in test_recs if not r["gated"]]
    Xtest = np.stack([r["v"] for r in ok])
    ytest = np.array([1 if r["truth"] else 0 for r in ok])
    Xn = (allvec - mu) / sd
    Xe, Xs = ex_vecs, syn_vecs
    clf, hist = train_head(Xn, Xe, Xs, Xtest, ytest, cfg["seed"])
    base, _ = train_head(Xn, Xe, np.empty((0, Xn.shape[1])), Xtest, ytest, cfg["seed"] + 1)
    for r in test_recs:
        if r["gated"]:
            r["p"], r["pb"] = 0.0, 0.0
            r["ptype"], r["pconf"], r["unc"] = "bridge", 0.0, 0.0
        else:
            r["p"] = float(clf.predict_proba(r["v"][None])[0, 1])
            r["pb"] = float(base.predict_proba(r["v"][None])[0, 1])
    calib_vecs = np.stack([(features(fp(c["patch"]), tcells[c["kind"]]) - mu) / sd
                           for c in A["calib"]])
    calib_p = clf.predict_proba(calib_vecs)[:, 1]
    calib_pb = base.predict_proba(calib_vecs)[:, 1]
    protos = {}
    for t in CLASS_META:
        rows = [syn_vecs[i] for i in range(len(syn_vecs)) if syn_types[i] == t]
        rows += [ex_vecs[i] for i in range(len(ex_vecs)) if ex_types[i] == t]
        protos[t] = np.mean(rows, axis=0) if rows else np.zeros(Xn.shape[1])

    def type_of(v):
        d = np.array([np.linalg.norm(v - protos[t]) for t in CLASS_META])
        pr = np.exp(-d / 1.5)
        pr /= pr.sum() + 1e-9
        i = int(pr.argmax())
        return list(CLASS_META)[i], float(pr[i]), float(1 - pr[i])

    for r in test_recs:
        if not r["gated"]:
            r["ptype"], r["pconf"], r["unc"] = type_of(r["v"])
    build_ms = (time.perf_counter() - t0) * 1000
    return dict(line=line, norm=norm, cfg=cfg, assets=A, templates=templates, tcells=tcells,
                mu=mu, sd=sd, banks=banks, q95=q95, calib_sN=calib_sN, calib_p=calib_p,
                calib_pb=calib_pb, calib_illum=calib_illum, exemplars=A["exemplars"],
                ex_vecs=ex_vecs, ex_types=ex_types, syn_imgs=synth_imgs, syn_metas=synth_metas,
                syn_vecs=syn_vecs, syn_types=syn_types, clf=clf, base=base, hist=hist,
                Xn=Xn, Xe=Xe, Xs=Xs, protos=protos, test=test_recs, lat=lat,
                build_ms=build_ms, fp=fp, score_patch=score_patch, type_of=type_of)


def conformal_tau(eng, extras, fcr):
    sN = np.concatenate([eng["calib_sN"], [e["sN"] for e in extras]])
    p = np.concatenate([eng["calib_p"], [e["p"] for e in extras]])
    return float(np.quantile(sN, 1 - fcr)), float(np.quantile(p, 1 - fcr))


def status_of(r, conf, tau, verdicts):
    if r["gated"]:
        return "GATED"
    v = verdicts.get(r["uid"])
    if v:
        return "CONFIRMED" if v["verdict"] in ("confirm", "reclass") else "CLEARED"
    if r["p"] >= conf and r["sN"] >= tau:
        return "FLAG"
    if (r["p"] >= .6 * conf and r["sN"] >= .7 * tau) or (r["unc"] > .6 and r["p"] >= .5 * conf):
        return "REVIEW"
    return "PASS"


def compute_ops(eng, conf, tau, p_thr, p_thr_b, verdicts):
    recs = eng["test"]
    ok = [r for r in recs if not r["gated"]]
    y = np.array([1 if r["truth"] else 0 for r in ok])
    p = np.array([r["p"] for r in ok])
    pb = np.array([r["pb"] for r in ok])
    statuses = {r["uid"]: status_of(r, conf, tau, verdicts) for r in recs}
    flagged = [r for r in ok if statuses[r["uid"]] in ("FLAG", "CONFIRMED")]
    escapes = [r for r in ok if r["truth"] and statuses[r["uid"]] == "PASS"]
    fcalls = [r for r in ok if not r["truth"] and statuses[r["uid"]] == "FLAG"]
    reviews = [r for r in ok if statuses[r["uid"]] == "REVIEW"]
    rec_full = float(np.mean(p[y == 1] >= p_thr))
    rec_base = float(np.mean(pb[y == 1] >= p_thr_b))
    auc_full = float(roc_auc_score(y, p))
    auc_base = float(roc_auc_score(y, pb))
    rng = np.random.default_rng(42)
    boots = []
    for _ in range(200):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        boots.append(np.mean(p[idx][y[idx] == 1] >= p_thr))
    ci = (float(np.quantile(boots, .025)), float(np.quantile(boots, .975))) if boots else (rec_full, rec_full)
    fpr_op = float(np.mean(p[y == 0] >= conf))
    tpr_op = float(np.mean(p[y == 1] >= conf))
    slices = []
    for key in ("lighting", "cam", "difficulty"):
        for val in sorted(set(r[key] for r in ok)):
            sub = [r for r in ok if r[key] == val]
            dy = np.array([1 if r["truth"] else 0 for r in sub])
            dp = np.array([r["p"] for r in sub])
            rr = float(np.mean(dp[dy == 1] >= p_thr)) if dy.sum() else float("nan")
            ff = float(np.mean(dp[dy == 0] >= conf)) if (dy == 0).sum() else float("nan")
            slices.append(dict(slice=key, value=val, n=len(sub), defects=int(dy.sum()),
                               recall=rr, fcall=ff))
    return dict(statuses=statuses, flagged=flagged, escapes=escapes, fcalls=fcalls,
                reviews=reviews, rec_full=rec_full, rec_base=rec_base, auc_full=auc_full,
                auc_base=auc_base, ci=ci, fpr_op=fpr_op, tpr_op=tpr_op, y=y, p=p, pb=pb,
                slices=slices, ok=ok,
                p95=float(np.quantile(eng["lat"], .95)),
                jps=1000.0 / (float(np.mean(eng["lat"])) + 1e-6))


# ----------------------------------------------------------------------------------
# Overlay compositor
# ----------------------------------------------------------------------------------
def composite_panel(eng, panel_recs, panel_img, ops, toggles, cmap_name, selected, verdicts):
    base = Image.fromarray(panel_img).convert("RGBA")
    heat_full = np.zeros((H, W), float)
    for r in panel_recs:
        if r["gated"]:
            continue
        x0, y0, x1, y1 = r["box"]
        hh = np.asarray(Image.fromarray((r["heat"] * 255).astype(np.uint8))
                        .resize((x1 - x0, y1 - y0), Image.BILINEAR)) / 255.0
        heat_full[y0:y1, x0:x1] = np.maximum(heat_full[y0:y1, x0:x1], hh)
    if toggles["heat"]:
        cm = mpl.colormaps[cmap_name]
        rgba = (cm(np.clip(heat_full, 0, 1)) * 255).astype(np.uint8)
        rgba[..., 3] = (np.clip((heat_full - .10) / .9, 0, 1) ** 1.15 * 178).astype(np.uint8)
        base = Image.alpha_composite(base, Image.fromarray(rgba, "RGBA"))
    if toggles["mask"]:
        m = heat_full > .62
        edge = m ^ ndimage.binary_erosion(m)
        lay = np.zeros((H, W, 4), np.uint8)
        for r in panel_recs:
            if r["gated"]:
                continue
            x0, y0, x1, y1 = r["box"]
            col = hex_rgb(CLASS_META[r.get("ptype", "bridge")]["color"])
            mm = m[y0:y1, x0:x1]
            ee = edge[y0:y1, x0:x1]
            reg = lay[y0:y1, x0:x1]
            reg[mm] = (*col, 55)
            reg[ee] = (*col, 215)
        base = Image.alpha_composite(base, Image.fromarray(lay, "RGBA"))
    dr = ImageDraw.Draw(base, "RGBA")
    for r in panel_recs:
        x0, y0, x1, y1 = r["box"]
        stt = ops["statuses"][r["uid"]]
        if toggles["grid"]:
            dr.rectangle([x0, y0, x1, y1], outline=(47, 191, 113, 80), width=1)
            dr.text((x0 + 2, y0 + 2), r["ref"], font=font(10), fill=(159, 216, 186, 160))
        if toggles["boxes"] and stt in ("FLAG", "REVIEW", "CONFIRMED", "CLEARED", "GATED"):
            col = hex_rgb(STATUS_COLOR[stt])
            dr.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=col + (235,), width=2)
            lab = f'{r["ref"]} {r["p"]:.2f}' if stt != "GATED" else f'{r["ref"]} GATE'
            tw = 7 * len(lab) + 10
            dr.rounded_rectangle([x0 - 2, y0 - 19, x0 - 2 + tw, y0 - 3], radius=4,
                                 fill=(7, 12, 10, 215))
            dr.text((x0 + 3, y0 - 17), lab, font=font(11), fill=col + (255,))
        if r["uid"] == selected:
            c = (53, 224, 255)
            for w, a in ((7, 60), (4, 120), (2, 235)):
                dr.rectangle([x0 - w, y0 - w, x1 + w, y1 + w], outline=c + (a,), width=2)
            L = 12
            for (bx, by, dx, dy) in [(x0 - 6, y0 - 6, 1, 1), (x1 + 6, y0 - 6, -1, 1),
                                     (x0 - 6, y1 + 6, 1, -1), (x1 + 6, y1 + 6, -1, -1)]:
                dr.line([(bx, by), (bx + dx * L, by)], fill=(238, 247, 240, 255), width=3)
                dr.line([(bx, by), (bx, by + dy * L)], fill=(238, 247, 240, 255), width=3)
    return base.convert("RGB")


def heat_patch_view(p_u8, heat, cmap_name):
    cm = mpl.colormaps[cmap_name]
    rgb = p_u8.astype(float)
    rgba = (cm(heat) * 255)
    a = (np.clip((heat - .1) / .9, 0, 1) ** 1.1 * .78)[..., None]
    out = rgb * (1 - a) + rgba[..., :3] * a
    return patch_img(out / 255.0).resize((224, 224), Image.LANCZOS)


def watermark(img_u8, text="SYNTHETIC"):
    im = patch_img(img_u8.astype(float) / 255.0).convert("RGB")
    im = im.resize((224, 224), Image.LANCZOS)
    dr = ImageDraw.Draw(im, "RGBA")
    dr.rounded_rectangle([4, 202, 108, 219], radius=5, fill=(7, 12, 10, 200))
    dr.text((9, 204), text, font=font(12), fill=(255, 176, 32, 255))
    return im


# ----------------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------------
def fig_roc(eng, ops, conf):
    fpr, tpr, _ = roc_curve(ops["y"], ops["p"])
    fprb, tprb, _ = roc_curve(ops["y"], ops["pb"])
    f = go.Figure()
    f.add_trace(go.Scatter(x=fpr, y=tpr, name=f'SolderSight · AUC {ops["auc_full"]:.3f}',
                           line=dict(color=PAL["cyan"], width=2.5),
                           fill="tozeroy", fillcolor="rgba(53,224,255,.07)"))
    f.add_trace(go.Scatter(x=fprb, y=tprb, name=f'10-shot baseline · AUC {ops["auc_base"]:.3f}',
                           line=dict(color=PAL["copper"], width=2, dash="dash")))
    f.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="chance",
                           line=dict(color=PAL["dim"], width=1, dash="dot"), showlegend=False))
    f.add_trace(go.Scatter(x=[ops["fpr_op"]], y=[ops["tpr_op"]], mode="markers",
                           name="operating point",
                           marker=dict(symbol="star", size=13, color=PAL["amber"],
                                       line=dict(color="#14100a", width=1))))
    f.update_xaxes(title="false-call rate", range=[0, 1])
    f.update_yaxes(title="defect recall", range=[0, 1.02])
    return style_fig(f, 290)


def fig_loss(eng):
    h = np.array(eng["hist"])
    f = go.Figure()
    f.add_trace(go.Scatter(y=h[:, 0], name="train (real+synthetic)",
                           line=dict(color=PAL["copper"], width=2.2)))
    f.add_trace(go.Scatter(y=h[:, 1], name="held-out gold joints",
                           line=dict(color=PAL["cyan"], width=2.2)))
    f.update_xaxes(title="epoch")
    f.update_yaxes(title="log loss")
    return style_fig(f, 290)


def fig_calib(eng, tau, extras):
    sN = np.concatenate([eng["calib_sN"], [e["sN"] for e in extras]])
    d = np.array([r["sN"] for r in eng["test"] if r["truth"] and not r["gated"]])
    f = go.Figure()
    f.add_trace(go.Histogram(x=sN, name="normal calibration", nbinsx=36,
                             marker_color=PAL["acid"], opacity=.72))
    f.add_trace(go.Histogram(x=d, name="gold defects", nbinsx=36,
                             marker_color=PAL["red"], opacity=.72))
    f.update_layout(barmode="overlay")
    f.add_vline(x=tau, line_color=PAL["amber"], line_dash="dash", line_width=2,
                annotation_text=f"τ = {tau:.3f}", annotation_font_color=PAL["amber"])
    f.update_xaxes(title="normalised anomaly score")
    f.update_yaxes(title="joints")
    return style_fig(f, 270)


def fig_baseline(ops):
    cats = ["Recall @ fixed FCR", "AUROC"]
    f = go.Figure()
    f.add_trace(go.Bar(name="10-shot supervised baseline", x=cats,
                       y=[ops["rec_base"], ops["auc_base"]], marker_color=PAL["silver"],
                       text=[f'{ops["rec_base"]:.2f}', f'{ops["auc_base"]:.2f}'],
                       textposition="outside"))
    f.add_trace(go.Bar(name="SolderSight (synthetic + conformal)", x=cats,
                       y=[ops["rec_full"], ops["auc_full"]], marker_color=PAL["green"],
                       error_y=dict(type="data", symmetric=False,
                                    array=[max(0, ops["ci"][1] - ops["rec_full"]), 0],
                                    arrayminus=[max(0, ops["rec_full"] - ops["ci"][0]), 0],
                                    color=PAL["amber"]),
                       text=[f'{ops["rec_full"]:.2f}', f'{ops["auc_full"]:.2f}'],
                       textposition="outside"))
    f.update_yaxes(range=[0, 1.15])
    return style_fig(f, 280)


def fig_types(metas):
    cnt = {t: 0 for t in CLASS_META}
    for m in metas:
        cnt[m["type"]] += 1
    f = go.Figure(go.Bar(x=[CLASS_META[t]["label"] for t in cnt], y=list(cnt.values()),
                         marker_color=[CLASS_META[t]["color"] for t in cnt],
                         text=list(cnt.values()), textposition="outside"))
    f.update_yaxes(title="patches")
    return style_fig(f, 220, legend=False)


def fig_tau_hist(hist):
    f = go.Figure(go.Scatter(y=[h["tau"] for h in hist], mode="lines+markers",
                             line=dict(color=PAL["amber"], width=2),
                             marker=dict(size=6, color=PAL["copper"])))
    f.update_xaxes(visible=False)
    f.update_yaxes(title="τ")
    return style_fig(f, 120, legend=False)


# ----------------------------------------------------------------------------------
# Session boot
# ----------------------------------------------------------------------------------
def ss(key, default):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]


def scenario(eng, ops, fast=True):
    """Embedded sim trace — mirrors sim/sim_soldersight.py --fast."""
    lines, t0 = [], time.perf_counter()
    pause = 0.05 if fast else 0.35

    def log(msg):
        lines.append(f"[{time.perf_counter()-t0:06.3f}] {msg}")
        st.write(f"`{lines[-1]}`")
        time.sleep(pause)

    n_ex = len(eng["exemplars"])
    log(f"SolderSight CV-01 · sim_soldersight --fast · line={eng['cfg']['code']} seed={eng['cfg']['seed']}")
    log(f"① line_camera + ROI crop → new board loaded · {n_ex} defect exemplars verified "
        f"(4 bridge / 3 insufficient / 3 tombstone) · {len(eng['assets']['units'])} joints/panel")
    cnt = {t: int((eng['syn_types'] == t).sum()) for t in CLASS_META}
    log(f"② defect_synthesiser → {len(eng['syn_imgs'])} patches · CPU Poisson-blend fallback · "
        f"balance {cnt['bridge']}/{cnt['insufficient']}/{cnt['tombstone']}/{cnt['ball']} · watermark=on")
    h = eng["hist"]
    log(f"③ few_shot_detector → logistic head fine-tuned · {len(h)} epochs · "
        f"loss {h[0][0]:.3f} → {h[-1][0]:.3f} (held-out {h[-1][1]:.3f})")
    tau, p_thr = conformal_tau(eng, [], st.session_state.fcr_target)
    log(f"④ conformal calibration → τ_{eng['line']} = {tau:.3f} @ FCR {st.session_state.fcr_target:.0%} · "
        f"p_thr = {p_thr:.3f} · n_cal = {len(eng['calib_sN'])}")
    log(f"⑤ test panels ×3 → {len(eng['test'])} joints · "
        f"{sum(r['gated'] for r in eng['test'])} rejected by quality gate → recapture queue · "
        f"recall {ops['rec_full']:.2f} vs baseline {ops['rec_base']:.2f} · p95 {ops['p95']:.1f} ms/joint")
    bridges = [r for r in ops["flagged"] if r.get("ptype") == "bridge"]
    if bridges:
        b = bridges[0]
        log(f"⑥ heat-map → bridging flagged @ {b['ref']} ({b['panel']}, conf {b['p']:.2f}) · "
            f"operator queue armed — confirm in Live Inspection, or run scripted replay")
    else:
        log("⑥ heat-map → flags rendered · operator queue armed")
    return lines


def ensure_engine():
    ss("line_key", "L2")
    ss("norm_illum", True)
    ss("fcr_target", 0.05)
    ss("engines", {})
    ss("batches", {})
    ss("reviews", {})
    ss("extras", {})
    ss("al_queue", {})
    ss("undo", {})
    ss("tau_hist", {})
    ss("tau_registry", {})
    ss("applied_al", {})
    ss("monitor", {})
    ss("scenario_trace", [])
    ss("boot_done", False)
    ss("overlay_memo", {})
    line, norm = st.session_state.line_key, st.session_state.norm_illum
    ekey = (line, norm)
    if ekey in st.session_state.engines:
        return st.session_state.engines[ekey]
    first = not st.session_state.boot_done
    if first:
        with st.status("⚡ Booting SolderSight CV-01 — qualifying a new line from 10 shots…",
                       expanded=True) as boot:
            t0 = time.perf_counter()
            st.write("`[boot] procedural board renderer · seeds locked · licence register clean`")
            batch = gen_synth(line, 500, .35, 1.0, tuple(CLASS_META), True, True,
                              LINES[line]["seed"] + 55)
            st.session_state.batches[line] = batch
            eng = build_engine(line, norm, batch[0], batch[1])
            tau, p_thr = conformal_tau(eng, [], st.session_state.fcr_target)
            eng["tau"], eng["p_thr"] = tau, p_thr
            _, p_thr_b = conformal_tau(dict(calib_sN=eng["calib_sN"], calib_p=eng["calib_pb"]),
                                       [], st.session_state.fcr_target)
            eng["p_thr_b"] = p_thr_b
            ops = compute_ops(eng, p_thr, tau, p_thr, p_thr_b, {})
            trace = scenario(eng, ops, fast=True)
            st.session_state.scenario_trace = trace
            st.session_state.changeover = time.perf_counter() - t0
            boot.update(label=f"✅ {LINES[line]['name']} qualified in "
                              f"{st.session_state.changeover:.1f} s — recall {ops['rec_full']:.0%} "
                              f"@ {st.session_state.fcr_target:.0%} FCR · streaming live",
                        state="complete")
        st.toast("Line qualified — live inspection streaming. Two bridges flagged on P2.", icon="🟢")
    else:
        with st.spinner(f"Qualifying {LINES[line]['name']} (bank rebuild)…"):
            batch = st.session_state.batches.get(line) or gen_synth(
                line, 500, .35, 1.0, tuple(CLASS_META), True, True, LINES[line]["seed"] + 55)
            st.session_state.batches[line] = batch
            eng = build_engine(line, norm, batch[0], batch[1])
            tau, p_thr = conformal_tau(eng, st.session_state.extras.get(ekey, []),
                                       st.session_state.fcr_target)
            eng["tau"], eng["p_thr"] = tau, p_thr
            _, p_thr_b = conformal_tau(dict(calib_sN=eng["calib_sN"], calib_p=eng["calib_pb"]),
                                       [], st.session_state.fcr_target)
            eng["p_thr_b"] = p_thr_b
    st.session_state.engines[ekey] = eng
    st.session_state.reviews.setdefault(line, {})
    st.session_state.extras.setdefault(ekey, [])
    st.session_state.al_queue.setdefault(line, [])
    st.session_state.undo.setdefault(line, [])
    st.session_state.tau_hist.setdefault(ekey, [dict(ts=datetime.now().strftime("%H:%M:%S"),
                                                      tau=eng["tau"], n=len(eng["calib_sN"]))])
    st.session_state.tau_registry[ekey] = eng["tau"]
    st.session_state.boot_done = True
    return eng


ENG = ensure_engine()
LINE = st.session_state.line_key
EKEY = (LINE, st.session_state.norm_illum)
CFG = ENG["cfg"]
VERDICTS = st.session_state.reviews[LINE]
EXTRAS = st.session_state.extras[EKEY]

ctx = (LINE, st.session_state.norm_illum, st.session_state.fcr_target)
if ss("ctx", None) != ctx:
    tau, p_thr = conformal_tau(ENG, EXTRAS, st.session_state.fcr_target)
    ENG["tau"], ENG["p_thr"] = tau, p_thr
    st.session_state.conf_thr = clamp_conf(p_thr)
    st.session_state.conf_manual = False
    st.session_state.ctx = ctx
    st.session_state.tau_registry[EKEY] = tau

# Deferred reset (never mutate a widget key after its widget has been instantiated).
if ss("conf_reset_pending", False):
    st.session_state.conf_thr = clamp_conf(ENG["p_thr"])
    st.session_state.conf_manual = False
    st.session_state.conf_reset_pending = False

ss("conf_thr", clamp_conf(ENG["p_thr"]))
ss("conf_manual", False)
ss("panel_pick", "P2")
ss("pick_uid", None)
ss("ov_boxes", True)
ss("ov_heat", True)
ss("ov_mask", False)
ss("ov_grid", False)
ss("cmap_name", "solderthermal")


# ----------------------------------------------------------------------------------
# Live monitor state + fragment
# ----------------------------------------------------------------------------------
def seed_monitor(eng):
    ok = [r for r in eng["test"] if not r["gated"]]
    normals = [(r["sN"], r["p"]) for r in ok if not r["truth"]]
    defects = [(r["sN"], r["p"], r["truth"]) for r in ok if r["truth"]]
    rng = np.random.default_rng(777)
    mu = float(np.mean([s for s, _ in normals]))
    sig = float(np.std([s for s, _ in normals])) + 1e-3
    thr = [rng.normal(168, 14) for _ in range(60)]
    spc = [float(rng.normal(mu, sig / math.sqrt(24))) for _ in range(40)]
    st.session_state.monitor[(eng["line"], eng["norm"])] = dict(
        tick=0, running=True, speed=1, drift=False, ack=False, alert=None,
        boards=1284, joints=30816, flags=1121, reviews=87,
        thr_hist=deque(thr, maxlen=90),
        flag_hist=deque([rng.uniform(3, 8) for _ in range(60)], maxlen=90),
        spc=deque(spc, maxlen=60), s_samples=deque(list(rng.normal(mu, sig, 80)), maxlen=140),
        events=deque(maxlen=9), alerts=[], normals=normals, defects=defects,
        mu=mu, sig=sig, board_scores=[], cam_x=0, lat=deque([2.8] * 30, maxlen=60),
        ref_hist=np.histogram([s for s, _ in normals], bins=np.linspace(0, 2.4, 13))[0] + 1)


if EKEY not in st.session_state.monitor:
    seed_monitor(ENG)


def camera_frame(eng, mon):
    panel = eng["assets"]["display_panel"]
    win_w, win_h, y0 = 620, 300, 110
    x0 = int(mon["cam_x"]) % (W - win_w)
    crop = panel[y0:y0 + win_h, x0:x0 + win_w].astype(float)
    rng = np.random.default_rng(9000 + mon["tick"])
    crop += rng.normal(0, 2.1, crop.shape)
    band_y = (mon["tick"] * 13) % win_h
    crop[max(0, band_y - 12):band_y + 12] += 5
    im = nparr_to_img(crop).convert("RGBA")
    dr = ImageDraw.Draw(im, "RGBA")
    scanx = int(win_w * .62)
    for i in range(22):
        a = int(120 * (1 - i / 22))
        dr.line([(scanx + i, 0), (scanx + i, win_h)], fill=(53, 224, 255, a))
    dr.line([(scanx, 0), (scanx, win_h)], fill=(190, 250, 255, 230), width=2)
    for u in eng["assets"]["units"]:
        bx0, by0, bx1, by1 = u["box"]
        if bx1 > x0 and bx0 < x0 + win_w and by1 > y0 and by0 < y0 + win_h:
            rx0, ry0 = bx0 - x0, by0 - y0
            rx1, ry1 = bx1 - x0, by1 - y0
            dr.rectangle([rx0, ry0, rx1, ry1], outline=(245, 165, 36, 170), width=1)
            if abs((rx0 + rx1) / 2 - scanx) < 26:
                dr.rectangle([rx0 - 2, ry0 - 2, rx1 + 2, ry1 + 2],
                             outline=(53, 224, 255, 255), width=2)
                dr.text((rx0, max(2, ry0 - 15)), f"{u['ref']} · SCAN", font=font(11),
                        fill=(53, 224, 255, 255))
    dr.rounded_rectangle([6, 6, 330, 28], radius=6, fill=(7, 12, 10, 200))
    dr.text((12, 9), f"CAM-02 · {eng['cfg']['code']} · BOARD #{mon['boards']}",
            font=font(13), fill=(207, 224, 214, 255))
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    dr.rounded_rectangle([win_w - 176, 6, win_w - 8, 28], radius=6, fill=(7, 12, 10, 200))
    live_col = (255, 77, 94, 255) if mon["running"] else (255, 176, 32, 255)
    dr.ellipse([win_w - 168, 12, win_w - 158, 22], fill=live_col)
    dr.text((win_w - 150, 9), ("LIVE " if mon["running"] else "HOLD ") + ts,
            font=font(13), fill=(207, 224, 214, 255))
    dr.rounded_rectangle([6, win_h - 27, 418, win_h - 6], radius=6, fill=(7, 12, 10, 190))
    dr.text((12, win_h - 24), "GAIN 12 dB · EXP 1/2000 · ROI 64×64 · GigE-sim · "
            f"frame {mon['tick']:06d}", font=font(12), fill=(143, 174, 157, 255))
    return im.convert("RGB")


def psi_value(mon):
    cur = np.histogram(list(mon["s_samples"]), bins=np.linspace(0, 2.4, 13))[0] + 1
    ref = mon["ref_hist"]
    cr, rr = cur / cur.sum(), ref / ref.sum()
    return float(np.sum((cr - rr) * np.log(cr / rr)))


@st.fragment(run_every=0.7)
def render_monitor():
    eng = st.session_state.engines.get(EKEY)
    if eng is None:
        st.info("Engine warming…")
        return
    if EKEY not in st.session_state.monitor:
        seed_monitor(eng)
    mon = st.session_state.monitor[EKEY]
    c1, c2, c3, c4 = st.columns([1, 1.4, 1.2, 1.6])
    with c1:
        if st.button("⏸ Pause line" if mon["running"] else "▶ Resume line", key="mon_pause"):
            mon["running"] = not mon["running"]
            st.rerun(scope="fragment")
    with c2:
        sp = st.radio("Conveyor speed", [1, 2, 4], index=[1, 2, 4].index(mon["speed"]),
                      horizontal=True, format_func=lambda v: f"{v}×", key="mon_speed")
        mon["speed"] = sp
    with c3:
        if st.button("🔥 Restore reflow profile" if mon["drift"] else "🧪 Inject reflow drift",
                     key="mon_drift"):
            mon["drift"] = not mon["drift"]
            mon["ack"] = False
            if not mon["drift"]:
                mon["alert"] = None
                mon["alerts"].append(dict(ts=datetime.now().strftime("%H:%M:%S"),
                                          msg="Reflow profile restored — drift decaying"))
            st.rerun(scope="fragment")
    with c4:
        st.markdown('<div class="ss-chips" style="padding-top:6px">'
                    + pill("SPC X̄ · anomaly", PAL["cyan"])
                    + pill("PSI drift gate 0.25", PAL["amber"])
                    + pill("conformal τ live", PAL["acid"]) + "</div>",
                    unsafe_allow_html=True)

    if mon["running"]:
        t1 = time.perf_counter()
        mon["tick"] += 1
        mon["cam_x"] += 26 * mon["speed"]
        rng = np.random.default_rng(9000 + mon["tick"])
        tau, conf = eng["tau"], st.session_state.conf_thr
        n = 2 * mon["speed"]
        nflag = 0
        for _ in range(n):
            pdef = 0.10 if mon["drift"] else 0.055
            if rng.random() < pdef:
                s, p, t = mon["defects"][int(rng.integers(0, len(mon["defects"])))]
                if mon["drift"]:
                    if rng.random() < .65:
                        t = "insufficient"
                    s, p = s * 1.3 + .1, min(.99, p * 1.2 + .12)
            else:
                s, p = mon["normals"][int(rng.integers(0, len(mon["normals"])))]
                t = None
                if mon["drift"]:
                    s += .09
            stt = "FLAG" if (p >= conf and s >= tau) else (
                "REVIEW" if (p >= .6 * conf and s >= .7 * tau) else "PASS")
            nflag += stt == "FLAG"
            mon["joints"] += 1
            mon["flags"] += stt == "FLAG"
            mon["reviews"] += stt == "REVIEW"
            mon["board_scores"].append(s)
            mon["s_samples"].append(s)
            mon["events"].appendleft(dict(
                ts=datetime.now().strftime("%H:%M:%S"), board=mon["boards"],
                joint=f"R{int(rng.integers(101, 125))}",
                cls=CLASS_META[t]["label"] if t else "—",
                col=CLASS_META[t]["color"] if t else PAL["dim"],
                conf=p, stt=stt))
            if len(mon["board_scores"]) >= 24:
                mon["spc"].append(float(np.mean(mon["board_scores"])))
                mon["board_scores"] = []
                mon["boards"] += 1
        mon["thr_hist"].append(n * (60 / 0.7))
        mon["flag_hist"].append(100.0 * nflag / n)
        mon["lat"].append((time.perf_counter() - t1) * 1000 / n)
        ucl = mon["mu"] + 3 * mon["sig"] / math.sqrt(24)
        psi = psi_value(mon)
        recent = list(mon["spc"])[-3:]
        if mon["drift"] and not mon["ack"] and (all(v > ucl for v in recent) or psi > .25):
            mon["alert"] = dict(psi=psi, ucl=ucl, last=list(mon["spc"])[-1])
    psi = psi_value(mon)
    ucl = mon["mu"] + 3 * mon["sig"] / math.sqrt(24)
    lcl = mon["mu"] - 3 * mon["sig"] / math.sqrt(24)

    if mon["alert"]:
        a = mon["alert"]
        ac1, ac2 = st.columns([3, 1])
        with ac1:
            st.markdown(
                '<div class="ss-alert"><h4>⚠ PROCESS DRIFT — reflow zone 3 suspected</h4>'
                '<div class="ss-mono" style="font-size:.74rem;color:#e8c9a0">'
                f'Insufficient-solder trend +3σ · X̄ {a["last"]:.3f} &gt; UCL {a["ucl"]:.3f} · '
                f'PSI {a["psi"]:.2f} · matched exemplar: insufficient fillet, paste volume low. '
                'Recommend lot hold + oven profile audit.</div></div>',
                unsafe_allow_html=True)
        with ac2:
            ex = next((e for e in eng["exemplars"] if e["type"] == "insufficient"), None)
            if ex is not None:
                st.image(patch_img(ex["patch"].astype(float) / 255).resize((96, 96)),
                         caption="matched exemplar")
            if st.button("Acknowledge · hold lot", key="mon_ack"):
                mon["ack"] = True
                mon["alert"] = None
                mon["alerts"].append(dict(ts=datetime.now().strftime("%H:%M:%S"),
                                          msg="Operator acknowledged drift — lot placed on hold"))
                st.rerun(scope="fragment")

    g1, g2 = st.columns([2.1, 1])
    with g1:
        st.markdown('<div class="ss-hero">', unsafe_allow_html=True)
        show_img(camera_frame(eng, mon))
        st.markdown("</div>", unsafe_allow_html=True)
        st.caption("Simulated GigE line camera · procedural boards · scan-line ROI hand-off to the "
                   "anomaly scorer · every event below is scored against the live conformal τ.")
    with g2:
        jmin = mon["thr_hist"][-1] if mon["thr_hist"] else 0
        fr = mon["flag_hist"][-1] if mon["flag_hist"] else 0
        p95 = float(np.quantile(list(mon["lat"]), .95))
        st.markdown(
            '<div class="ss-kpis" style="flex-direction:column">'
            + kpi("Boards inspected", f'{mon["boards"]:,}', f'{mon["joints"]:,} joints total',
                  color=PAL["cyan"])
            + kpi("Throughput", f"{jmin:.0f} j/min", f"flag rate {fr:.1f}%",
                  color=PAL["green"])
            + kpi("Engine p95", f"{p95:.2f} ms", "per joint · CPU numpy", color=PAL["copper"])
            + "</div>", unsafe_allow_html=True)
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=psi,
            number=dict(font=dict(family="IBM Plex Mono", size=26, color=PAL["txt"])),
            title=dict(text="PSI · feature drift", font=dict(size=11, color=PAL["mut"])),
            gauge=dict(axis=dict(range=[0, .5], tickfont=dict(size=9)),
                       bar=dict(color=PAL["red"] if psi > .25 else PAL["cyan"]),
                       bgcolor="rgba(13,23,19,.6)", borderwidth=0,
                       steps=[dict(range=[0, .1], color="rgba(47,191,113,.18)"),
                              dict(range=[.1, .25], color="rgba(255,176,32,.18)"),
                              dict(range=[.25, .5], color="rgba(255,77,94,.2)")],
                       threshold=dict(line=dict(color=PAL["amber"], width=3), value=.25))))
        gauge.update_layout(height=150, margin=dict(l=18, r=18, t=34, b=6),
                            paper_bgcolor="rgba(0,0,0,0)",
                            font=dict(family="IBM Plex Mono", color=PAL["mut"]))
        fig_show(gauge, "mon_psi")

    f1, f2 = st.columns(2)
    with f1:
        f = go.Figure()
        f.add_trace(go.Scatter(y=list(mon["thr_hist"]), name="joints / min",
                               line=dict(color=PAL["cyan"], width=2),
                               fill="tozeroy", fillcolor="rgba(53,224,255,.06)"))
        f.add_trace(go.Scatter(y=list(mon["flag_hist"]), name="flag %", yaxis="y2",
                               line=dict(color=PAL["red"], width=2)))
        style_fig(f, 235)
        f.update_layout(yaxis=dict(title="joints/min"),
                        yaxis2=dict(overlaying="y", side="right", range=[0, 40],
                                    gridcolor="rgba(0,0,0,0)",
                                    tickfont=dict(color=PAL["red"])))
        fig_show(f, "mon_stream")
    with f2:
        vals = list(mon["spc"])
        f = go.Figure()
        f.add_trace(go.Scatter(y=vals, name="board X̄ anomaly", mode="lines+markers",
                               line=dict(color=PAL["green"], width=2),
                               marker=dict(size=5, color=[PAL["red"] if v > ucl else PAL["green"]
                                                         for v in vals])))
        for lv, col, nm in [(ucl, PAL["warn"], "UCL"), (lcl, PAL["dim"], "LCL"),
                            (mon["mu"], PAL["cyan"], "CL")]:
            f.add_hline(y=lv, line_color=col, line_dash="dash", line_width=1,
                        annotation_text=nm, annotation_font_size=9,
                        annotation_font_color=col)
        f.update_yaxes(title="X̄ score")
        fig_show(style_fig(f, 235), "mon_spc")

    rows = "".join(
        f'<div class="row"><span style="color:#5f7a6c">{e["ts"]}</span>'
        f'<span style="color:#8fae9d">#{e["board"]}</span>'
        f'<span style="color:#cfe0d6">{e["joint"]}</span>'
        f'<span style="color:{e["col"]}">{e["cls"]}</span>'
        f'<span style="color:#8fae9d">p={e["conf"]:.2f}</span>{pill(e["stt"], STATUS_COLOR[e["stt"]])}</div>'
        for e in list(mon["events"]))
    st.markdown('<div class="ss-card"><h4>📟 Inspection event stream</h4>'
                f'<div class="ss-log">{rows}</div></div>', unsafe_allow_html=True)
    if mon["alerts"]:
        st.caption("Shift log · " + " · ".join(f'{a["ts"]} {a["msg"]}' for a in mon["alerts"][-3:]))


# ----------------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div style="margin-bottom:4px"><span class="ss-brand" style="font-size:1.35rem">'
        'SOLDER<em>SIGHT</em></span><div class="ss-tag">CV-01 · few-shot AOI</div></div>',
        unsafe_allow_html=True)
    st.selectbox("Production line", list(LINES), key="line_key",
                 format_func=lambda k: LINES[k]["name"])
    cfg_now = LINES[st.session_state.line_key]
    st.markdown(f'<div class="ss-chips">{pill(cfg_now["code"], cfg_now["dot"])}'
                f'{pill("LIVE", PAL["acid"])}{pill("CPU engine", PAL["cyan"])}</div>',
                unsafe_allow_html=True)
    st.divider()
    st.markdown('<div class="ss-tag">Inspection controls</div>', unsafe_allow_html=True)
    st.slider("Operator confidence threshold", 0.05, 0.95, key="conf_thr", step=0.01,
              on_change=lambda: st.session_state.update(conf_manual=True))
    if st.session_state.conf_manual:
        st.markdown(f'<div class="ss-chips">{pill("manual override", PAL["warn"])}</div>',
                    unsafe_allow_html=True)
        if st.button("↺ Reset to calibrated threshold"):
            st.session_state.conf_reset_pending = True
            st.rerun()
    else:
        pthr_chip = f"conformal p_thr {ENG['p_thr']:.3f}"
        st.markdown(f'<div class="ss-chips">{pill(pthr_chip, PAL["acid"])}</div>',
                    unsafe_allow_html=True)
    st.slider("Target false-call rate (conformal)", 0.01, 0.10, key="fcr_target", step=0.01,
              format="%.2f")
    t1, t2 = st.columns(2)
    with t1:
        st.toggle("Boxes", key="ov_boxes")
        st.toggle("Heat-map", key="ov_heat")
    with t2:
        st.toggle("Masks", key="ov_mask")
        st.toggle("ROI grid", key="ov_grid")
    st.selectbox("Heat colormap", CMAPS, key="cmap_name")
    st.toggle("Illumination normalisation", key="norm_illum",
              help="Rebuilds the reference bank with gain/temperature-normalised patches. "
                   "Switch off to watch dim/glare slices degrade.")
    st.divider()
    st.markdown('<div class="ss-tag">Actions</div>', unsafe_allow_html=True)
    if st.button("📐 Re-run conformal calibration"):
        tau, p_thr = conformal_tau(ENG, EXTRAS, st.session_state.fcr_target)
        old = ENG["tau"]
        ENG["tau"], ENG["p_thr"] = tau, p_thr
        st.session_state.tau_hist[EKEY].append(
            dict(ts=datetime.now().strftime("%H:%M:%S"), tau=tau,
                 n=len(ENG["calib_sN"]) + len(EXTRAS)))
        st.session_state.tau_registry[EKEY] = tau
        st.toast(f"τ recomputed: {old:.3f} → {tau:.3f} "
                 f"(n={len(ENG['calib_sN']) + len(EXTRAS)})", icon="📐")
        st.rerun()

    OPS_SIDEBAR = compute_ops(ENG, st.session_state.conf_thr, ENG["tau"], ENG["p_thr"],
                              ENG["p_thr_b"], VERDICTS)
    clean_slices = [{**s,
                     "recall": None if math.isnan(s["recall"]) else s["recall"],
                     "fcall": None if math.isnan(s["fcall"]) else s["fcall"]}
                    for s in OPS_SIDEBAR["slices"]]
    report = dict(
        project="SolderSight CV-01", generated=datetime.now().isoformat(timespec="seconds"),
        line=CFG["code"], seed=CFG["seed"], illumination_norm=st.session_state.norm_illum,
        fcr_target=st.session_state.fcr_target, tau=ENG["tau"], p_thr=ENG["p_thr"],
        operator_conf=st.session_state.conf_thr,
        metrics=dict(recall_at_fcr=OPS_SIDEBAR["rec_full"], recall_ci95=OPS_SIDEBAR["ci"],
                     baseline_recall=OPS_SIDEBAR["rec_base"], auroc=OPS_SIDEBAR["auc_full"],
                     baseline_auroc=OPS_SIDEBAR["auc_base"],
                     escapes=len(OPS_SIDEBAR["escapes"]), false_calls=len(OPS_SIDEBAR["fcalls"]),
                     p95_ms_per_joint=OPS_SIDEBAR["p95"], joints_per_s=OPS_SIDEBAR["jps"],
                     changeover_s=st.session_state.get("changeover", 0)),
        slices=clean_slices,
        reviews=[dict(uid=k, **v) for k, v in VERDICTS.items()],
        active_learning_applied=st.session_state.applied_al.get(LINE, 0),
        tau_history=st.session_state.tau_hist[EKEY],
        synthetic_batch=dict(count=len(ENG["syn_imgs"]),
                             types={t: int((ENG["syn_types"] == t).sum()) for t in CLASS_META}),
        quality_gate_rejects=[r["uid"] for r in ENG["test"] if r["gated"]])
    st.download_button("⬇ Evaluation report · JSON",
                       json.dumps(report, indent=2, default=lambda o: float(o)
                                  if isinstance(o, (np.floating, np.integer)) else str(o)),
                       file_name=f"soldersight_{CFG['code']}_report.json", mime="application/json")
    md = ["# SolderSight CV-01 — evaluation report",
          f"*{CFG['name']} · seed {CFG['seed']} · {datetime.now():%Y-%m-%d %H:%M}*", "",
          "| Metric | SolderSight | 10-shot baseline |", "|---|---|---|",
          f"| Recall @ {st.session_state.fcr_target:.0%} FCR | **{OPS_SIDEBAR['rec_full']:.3f}** "
          f"(95% CI {OPS_SIDEBAR['ci'][0]:.2f}–{OPS_SIDEBAR['ci'][1]:.2f}) | "
          f"{OPS_SIDEBAR['rec_base']:.3f} |",
          f"| AUROC (image) | **{OPS_SIDEBAR['auc_full']:.3f}** | {OPS_SIDEBAR['auc_base']:.3f} |",
          f"| Escapes at operating point | {len(OPS_SIDEBAR['escapes'])} | — |",
          f"| False calls at operating point | {len(OPS_SIDEBAR['fcalls'])} | — |",
          f"| p95 latency | {OPS_SIDEBAR['p95']:.2f} ms/joint (CPU) | — |",
          f"| Changeover (10-shot → calibrated) | {st.session_state.get('changeover', 0):.1f} s "
          f"| weeks (industry) |", "", "## Per-slice recall",
          "| slice | value | n | recall |", "|---|---|---|---|"]
    for s in OPS_SIDEBAR["slices"]:
        rec_txt = "—" if math.isnan(s["recall"]) else f"{s['recall']:.2f}"
        md.append(f"| {s['slice']} | {s['value']} | {s['n']} | {rec_txt} |")
    md += ["", "## Failure taxonomy"]
    for r in OPS_SIDEBAR["escapes"][:6]:
        md.append(f"- ESCAPE {r['uid']} · truth={r['truth']} sev={r['sev']:.2f} p={r['p']:.2f}")
    for r in OPS_SIDEBAR["fcalls"][:6]:
        md.append(f"- FALSE CALL {r['uid']} · p={r['p']:.2f} sN={r['sN']:.2f}")
    md += ["", "τ history: " + ", ".join(f"{h['tau']:.3f}" for h in st.session_state.tau_hist[EKEY]),
           "", "*Procedural demo data · decision-support only · synthetic outputs watermarked.*"]
    st.download_button("⬇ Evaluation report · Markdown", "\n".join(md),
                       file_name=f"soldersight_{CFG['code']}_report.md", mime="text/markdown")
    if st.button("♻ Reset demo session"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()
    with st.expander("📜 Data-licence register"):
        st.markdown(
            '<table class="ss-tbl"><tr><th>Dataset</th><th>Licence</th></tr>'
            '<tr><td>MVTec AD</td><td>CC BY-NC-SA 4.0</td></tr>'
            '<tr><td>VisA</td><td>CC BY 4.0</td></tr>'
            '<tr><td>DeepPCB</td><td>research use</td></tr>'
            '<tr><td>PKU-Market-PCB</td><td>research use</td></tr>'
            '<tr><td>Blender normal renders</td><td>own / CC0</td></tr>'
            '<tr><td>Demo boards (this app)</td><td>procedural, runtime</td></tr></table>'
            '<div class="ss-mono" style="font-size:.64rem;color:#8fae9d;margin-top:6px">'
            'No third-party images are bundled or redistributed. Register versioned with DVC + '
            'FiftyOne in the full repo.</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="ss-mono" style="font-size:.62rem;color:#5f7a6c;margin-top:10px">'
                f'seed {CFG["seed"]} · bank build {ENG["build_ms"]:.0f} ms · '
                f'AL applied {st.session_state.applied_al.get(LINE, 0)} · '
                f'queue {len(st.session_state.al_queue[LINE])}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------------
# Header + KPI row
# ----------------------------------------------------------------------------------
OPS = compute_ops(ENG, st.session_state.conf_thr, ENG["tau"], ENG["p_thr"], ENG["p_thr_b"], VERDICTS)
delta_rec = OPS["rec_full"] - OPS["rec_base"]
st.markdown(
    '<div class="ss-head"><div><div class="ss-brand">SOLDER<em>SIGHT</em> '
    '<span class="ss-chip" style="vertical-align:middle">CV-01 · v0.1.0</span></div>'
    '<div class="ss-tag">Few-shot solder-joint inspection · generative defect synthesis · '
    'conformal thresholds · day-one qualification</div></div>'
    '<div class="ss-chips">'
    f'<span class="ss-chip"><span class="ss-led"></span>{CFG["code"]} · STREAMING</span>'
    f'<span class="ss-chip"><span class="ss-led cyan"></span>{datetime.now():%H:%M:%S} · '
    'OP: J. RIVERA</span>'
    f'<span class="ss-chip">τ {ENG["tau"]:.3f} @ {st.session_state.fcr_target:.0%} FCR</span>'
    '</div></div>', unsafe_allow_html=True)
st.markdown('<div class="ss-kpis">'
            + kpi("Recall @ fixed FCR", f'{OPS["rec_full"]:.0%}',
                  f'95% CI {OPS["ci"][0]:.2f}–{OPS["ci"][1]:.2f} · gold joints',
                  delta=f'{delta_rec:+.0%} vs 10-shot baseline',
                  dcolor=PAL["acid"] if delta_rec >= 0 else PAL["red"], color=PAL["green"])
            + kpi("AUROC · image", f'{OPS["auc_full"]:.3f}',
                  f'baseline {OPS["auc_base"]:.3f}', color=PAL["cyan"])
            + kpi("False calls", f'{len(OPS["fcalls"])}',
                  f'{OPS["fpr_op"]:.1%} on test normals', color=PAL["warn"])
            + kpi("Escapes · auto", f'{len(OPS["escapes"])}',
                  "defects below operating point", color=PAL["red"])
            + kpi("p95 latency", f'{OPS["p95"]:.1f} ms',
                  f'{OPS["jps"]:.0f} joints/s · CPU numpy', color=PAL["copper"])
            + kpi("Changeover", f'{st.session_state.get("changeover", 0):.1f} s',
                  "10 shots → calibrated line (demo scale)", color=PAL["vio"])
            + "</div>", unsafe_allow_html=True)

TAB1, TAB2, TAB3, TAB4, TAB5 = st.tabs(
    ["🔬 Live Inspection", "🧪 Synthesis Lab", "🎯 Train & Calibrate",
     "📡 Line Monitor", "📚 Architecture & Docs"])


# ----------------------------------------------------------------------------------
# TAB 1 — Live inspection + operator review
# ----------------------------------------------------------------------------------
with TAB1:
    panels = {p["pid"]: p for p in ENG["assets"]["tests"]}
    pids = list(panels)
    if st.session_state.panel_pick not in pids:
        st.session_state.panel_pick = "P2" if "P2" in pids else pids[0]
    pc1, pc2, pc3 = st.columns([1.2, 2.4, 1.4])
    with pc1:
        st.selectbox("Test panel", pids, key="panel_pick",
                     format_func=lambda p: f"{p} · {panels[p]['illum']} · gold set")
    panel = panels[st.session_state.panel_pick]
    # IMPORTANT: use the SCORED engine records (carry gated/heat/p/sN/unc), not raw assets.
    recs = [r for r in ENG["test"] if r["panel"] == panel["pid"]]
    gated = [r for r in recs if r["gated"]]
    all_uids = [r["uid"] for r in recs]
    if st.session_state.get("pick_uid") not in all_uids:
        flagged_here = [r["uid"] for r in recs
                        if OPS["statuses"][r["uid"]] in ("FLAG", "REVIEW")]
        st.session_state.pick_uid = flagged_here[0] if flagged_here else all_uids[0]
    sel_uid = st.session_state.pick_uid
    n_flag_panel = sum(1 for r in recs if OPS["statuses"][r["uid"]] in ("FLAG", "CONFIRMED"))
    light_chip = f"lighting: {panel['illum']}"
    with pc2:
        st.markdown('<div class="ss-chips" style="padding-top:26px">'
                    + pill(light_chip, PAL["info"])
                    + pill(f"{len(recs)} joints", PAL["silver"])
                    + pill(f"{n_flag_panel} flagged", PAL["red"])
                    + (pill(f"{len(gated)} gated → recapture", PAL["dim"]) if gated else
                       pill("quality gate: all pass", PAL["acid"])) + "</div>",
                    unsafe_allow_html=True)
    with pc3:
        ov_bytes = io.BytesIO()
        toggles = dict(boxes=st.session_state.ov_boxes, heat=st.session_state.ov_heat,
                       mask=st.session_state.ov_mask, grid=st.session_state.ov_grid)
        memo_key = (LINE, st.session_state.norm_illum, panel["pid"], str(toggles),
                    st.session_state.cmap_name, sel_uid,
                    round(st.session_state.conf_thr, 3), round(ENG["tau"], 4),
                    tuple(sorted((k, v["verdict"]) for k, v in VERDICTS.items())))
        if memo_key not in st.session_state.overlay_memo:
            comp = composite_panel(ENG, recs, panel["img"], OPS, toggles,
                                   st.session_state.cmap_name, sel_uid, VERDICTS)
            if len(st.session_state.overlay_memo) > 10:
                st.session_state.overlay_memo.clear()
            st.session_state.overlay_memo[memo_key] = comp
        comp = st.session_state.overlay_memo[memo_key]
        comp.save(ov_bytes, format="PNG")
        st.download_button("⬇ Overlay PNG (current state)", ov_bytes.getvalue(),
                           file_name=f"soldersight_{CFG['code']}_{panel['pid']}.png",
                           mime="image/png", key="dl_overlay")

    left, right = st.columns([2.05, 1])
    with left:
        st.markdown('<div class="ss-hero">', unsafe_allow_html=True)
        show_img(comp)
        st.markdown("</div>", unsafe_allow_html=True)
        cm = mpl.colormaps[st.session_state.cmap_name]
        stops = ",".join(f"#{int(cm(x)[0]*255):02x}{int(cm(x)[1]*255):02x}{int(cm(x)[2]*255):02x}"
                         for x in np.linspace(0, 1, 8))
        legend = "".join(pill(m["label"], m["color"]) for m in CLASS_META.values())
        st.markdown('<div class="ss-legend">' + legend + pill("REVIEW", PAL["cyan"])
                    + pill("GATED", PAL["dim"])
                    + '<span>anomaly 0</span><div class="ss-grad" style="background:'
                      f'linear-gradient(90deg,{stops})"></div><span>1</span></div>',
                    unsafe_allow_html=True)
        st.markdown("")
        fc1, fc2, fc3, fc4 = st.columns([1.2, 1.3, 1.5, 1.2])
        with fc1:
            search = st.text_input("Search joint / class", key="f_search", placeholder="R113, bridge…")
        with fc2:
            f_status = st.multiselect("Status", ["FLAG", "REVIEW", "PASS", "GATED",
                                                 "CONFIRMED", "CLEARED"],
                                      default=["FLAG", "REVIEW", "CONFIRMED", "CLEARED"],
                                      key="f_status")
        with fc3:
            f_class = st.multiselect("Predicted class", [m["label"] for m in CLASS_META.values()],
                                     default=[m["label"] for m in CLASS_META.values()], key="f_class")
        with fc4:
            sort_by = st.selectbox("Sort", ["confidence ↓", "anomaly ↓", "joint id"], key="f_sort")
        rows = []
        for r in recs:
            stt = OPS["statuses"][r["uid"]]
            plabel = CLASS_META[r["ptype"]]["label"] if not r["gated"] else "—"
            if f_status and stt not in f_status:
                continue
            if plabel != "—" and f_class and plabel not in f_class:
                continue
            if search and search.lower() not in (r["ref"] + " " + plabel + " " + r["uid"]).lower():
                continue
            rows.append((r, stt, plabel))
        if sort_by == "confidence ↓":
            rows.sort(key=lambda t: -t[0]["p"])
        elif sort_by == "anomaly ↓":
            rows.sort(key=lambda t: -t[0]["sN"])
        else:
            rows.sort(key=lambda t: t[0]["ref"])
        trs = ""
        for r, stt, plabel in rows:
            v = VERDICTS.get(r["uid"])
            shown_type = CLASS_META[v["type"]]["label"] if v and v["verdict"] == "reclass" else plabel
            tcol = CLASS_META[v["type"]]["color"] if v and v["verdict"] == "reclass" else (
                CLASS_META[r["ptype"]]["color"] if not r["gated"] else PAL["dim"])
            sel = ' class="sel"' if r["uid"] == sel_uid else ""
            confbar = (f'<div class="ss-bar"><div style="width:{r["p"]*100:.0f}%;'
                       f'background:linear-gradient(90deg,#2fbf71,#f5a524,#ff4d5e)"></div></div>')
            trs += (f'<tr{sel}><td>{r["ref"]}</td><td>{r["panel"]}</td>'
                    f'<td style="color:{tcol}">{shown_type}</td>'
                    f'<td>{r["p"]:.2f} {confbar}</td><td>{r["sN"]:.2f}</td>'
                    f'<td>{r["unc"]:.2f}</td><td>{pill(stt, STATUS_COLOR[stt])}</td>'
                    f'<td style="color:#5f7a6c">{r["lighting"]}/{r["cam"]}</td></tr>')
        st.markdown('<div class="ss-tablewrap"><table class="ss-tbl"><tr>'
                    '<th>Joint</th><th>Panel</th><th>Class</th><th>Conf</th><th>Anomaly</th>'
                    '<th>Unc</th><th>Status</th><th>Slice</th></tr>'
                    + (trs or '<tr><td colspan="8" style="color:#5f7a6c">No joints match the '
                              'current filters — loosen status/class filters.</td></tr>')
                    + "</table></div>", unsafe_allow_html=True)
        st.caption(f"{len(rows)} of {len(recs)} joints shown · step with ◀ ▶ or pick a joint "
                   "to inspect · verdicts feed conformal τ and the active-learning queue.")

    with right:
        visible = [r for r, _, _ in rows] or recs
        uids = [r["uid"] for r in visible]
        if sel_uid not in uids:
            st.session_state.pick_uid = uids[0]
            st.rerun()
        idx = uids.index(sel_uid)

        def joint_label(u):
            r = next(x for x in recs if x["uid"] == u)
            lab = CLASS_META[r["ptype"]]["label"] if not r["gated"] else "gated"
            return f'{r["ref"]} · {OPS["statuses"][u]} · {lab} {r["p"]:.2f}'

        chosen = st.selectbox("Joint inspector", uids, index=idx, format_func=joint_label)
        if chosen != sel_uid:
            st.session_state.pick_uid = chosen
            st.rerun()
        cur = next(r for r in recs if r["uid"] == sel_uid)
        b1, b2, b3 = st.columns([1, 1, 2])
        with b1:
            if st.button("◀ Prev", key="j_prev"):
                st.session_state.pick_uid = uids[(idx - 1) % len(uids)]
                st.rerun()
        with b2:
            if st.button("Next ▶", key="j_next"):
                st.session_state.pick_uid = uids[(idx + 1) % len(uids)]
                st.rerun()
        with b3:
            stt = OPS["statuses"][cur["uid"]]
            st.markdown(f'<div style="padding-top:6px">{pill(stt, STATUS_COLOR[stt])} '
                        + pill(cur["difficulty"], PAL["info"]) + "</div>",
                        unsafe_allow_html=True)
        g1, g2 = st.columns(2)
        raw = patch_img(cur["patch"].astype(float) / 255).resize((224, 224), Image.LANCZOS)
        with g1:
            show_img(raw, caption="Registered ROI · 64×64")
            if not cur["gated"]:
                maskv = np.zeros((64, 64, 3), float)
                maskv[...] = np.array(hex_rgb(PAL["bg"])) / 255
                mm = cur["heat"] > .62
                tcol = np.array(hex_rgb(CLASS_META[cur["ptype"]]["color"])) / 255
                maskv[mm] = tcol
                show_img(patch_img(maskv).resize((224, 224), Image.NEAREST),
                         caption="Defect mask · heat > 0.62")
        with g2:
            show_img(heat_patch_view(cur["patch"], cur["heat"], st.session_state.cmap_name),
                     caption="Anomaly heat-map · PaDiM-style")
            if not cur["gated"]:
                same = [i for i in range(len(ENG["syn_vecs"]))
                        if ENG["syn_types"][i] == cur["ptype"]]
                if same:
                    d = np.linalg.norm(ENG["syn_vecs"][same] - cur["v"], axis=1)
                    best = same[int(np.argmin(d))]
                    show_img(watermark(ENG["syn_imgs"][best]),
                             caption=f'Matched synthetic · {ENG["syn_metas"][best]["id"]}')
                else:
                    show_img(raw, caption="No synthetic match")
        if cur["gated"]:
            st.markdown(
                '<div class="ss-card"><h4>🚧 Rejected by ingest quality gate</h4>'
                f'<div class="ss-mono" style="font-size:.72rem;color:#8fae9d">'
                f'laplacian-var {cur["lap"]:.4f} · luminance {cur["lum"]:.2f}<br>'
                'Blur/dark/occlusion checks run before inference. Joint routed to the '
                'recapture queue — no prediction issued, no metric pollution.</div></div>',
                unsafe_allow_html=True)
        else:
            v = VERDICTS.get(cur["uid"])
            tlabel = CLASS_META[v["type"]]["label"] if v and v["verdict"] == "reclass" \
                else CLASS_META[cur["ptype"]]["label"]
            tcol = CLASS_META[v["type"]]["color"] if v and v["verdict"] == "reclass" \
                else CLASS_META[cur["ptype"]]["color"]
            hmax = float(cur["heat"].max())
            conf_chip = f"conf {cur['p']:.2f}"
            anom_chip = f"anomaly {cur['sN']:.2f} / τ {ENG['tau']:.2f}"
            unc_chip = f"uncertainty {cur['unc']:.2f}"
            truth_txt = cur["truth"] or "normal"
            sev_txt = f" · sev {cur['sev']:.2f}" if cur["truth"] else ""
            verdict_chip = ""
            if v:
                verdict_chip = ('<div style="margin-top:8px">'
                                + pill("operator: " + v["verdict"] + " · " + v.get("source", "manual"),
                                       PAL["acid"]) + "</div>")
            st.markdown(
                '<div class="ss-card"><h4>🧾 Prediction & explanation</h4>'
                f'<div class="ss-chips">{pill(tlabel, tcol)}'
                f'{pill(conf_chip, PAL["amber"])}'
                f'{pill(anom_chip, PAL["cyan"])}'
                f'{pill(unc_chip, PAL["vio"])}</div>'
                f'<div class="ss-mono" style="font-size:.68rem;color:#8fae9d;margin-top:8px">'
                f'heat peak {hmax:.2f} · truth (gold): {truth_txt}{sev_txt}'
                f' · slice {cur["lighting"]}/{cur["cam"]}/{cur["difficulty"]}<br>'
                'artefacts: heat-map ✓ mask ✓ matched exemplar ✓ kNN bank ids ✓</div>'
                + verdict_chip + "</div>", unsafe_allow_html=True)
            a1, a2 = st.columns(2)
            with a1:
                if st.button("✅ Confirm defect", key="act_confirm", disabled=bool(v),
                             type="primary"):
                    VERDICTS[cur["uid"]] = dict(verdict="confirm", type=cur["ptype"],
                                                ts=datetime.now().strftime("%H:%M:%S"),
                                                source="manual")
                    st.session_state.al_queue[LINE].append(
                        dict(v=cur["v"].tolist(), y=1, t=cur["ptype"], uid=cur["uid"]))
                    st.session_state.undo[LINE].append(dict(kind="verdict", uid=cur["uid"],
                                                            al=True, extra=False))
                    st.toast(f"{cur['ref']} confirmed · +1 active-learning sample · "
                             f"queue {len(st.session_state.al_queue[LINE])}", icon="✅")
                    st.rerun()
            with a2:
                if st.button("🚫 False call", key="act_clear", disabled=bool(v)):
                    VERDICTS[cur["uid"]] = dict(verdict="false_call", type=None,
                                                ts=datetime.now().strftime("%H:%M:%S"),
                                                source="manual")
                    EXTRAS.append(dict(sN=cur["sN"], p=cur["p"]))
                    old = ENG["tau"]
                    tau, p_thr = conformal_tau(ENG, EXTRAS, st.session_state.fcr_target)
                    ENG["tau"], ENG["p_thr"] = tau, p_thr
                    st.session_state.tau_hist[EKEY].append(
                        dict(ts=datetime.now().strftime("%H:%M:%S"), tau=tau,
                             n=len(ENG["calib_sN"]) + len(EXTRAS)))
                    st.session_state.undo[LINE].append(dict(kind="verdict", uid=cur["uid"],
                                                            al=False, extra=True))
                    st.toast(f"{cur['ref']} cleared · conformal τ {old:.3f} → {tau:.3f} "
                             "(normal score absorbed)", icon="📐")
                    st.rerun()
            rc1, rc2 = st.columns([1.6, 1])
            with rc1:
                reclass = st.selectbox("Reclassify as", list(CLASS_META), key="reclass_pick",
                                       format_func=lambda t: CLASS_META[t]["label"],
                                       disabled=bool(v))
            with rc2:
                st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
                if st.button("Apply correction", key="act_reclass", disabled=bool(v)):
                    VERDICTS[cur["uid"]] = dict(verdict="reclass", type=reclass,
                                                ts=datetime.now().strftime("%H:%M:%S"),
                                                source="manual")
                    st.session_state.al_queue[LINE].append(
                        dict(v=cur["v"].tolist(), y=1, t=reclass, uid=cur["uid"]))
                    st.session_state.undo[LINE].append(dict(kind="verdict", uid=cur["uid"],
                                                            al=True, extra=False))
                    st.toast(f"{cur['ref']} reclassified → {CLASS_META[reclass]['label']} · "
                             "queued for fine-tune", icon="✏️")
                    st.rerun()
        if st.session_state.undo[LINE]:
            if st.button("↩ Undo last review", key="act_undo"):
                act = st.session_state.undo[LINE].pop()
                VERDICTS.pop(act["uid"], None)
                if act["extra"] and EXTRAS:
                    EXTRAS.pop()
                    tau, p_thr = conformal_tau(ENG, EXTRAS, st.session_state.fcr_target)
                    ENG["tau"], ENG["p_thr"] = tau, p_thr
                if act["al"] and st.session_state.al_queue[LINE]:
                    st.session_state.al_queue[LINE].pop()
                st.toast("Last review undone — τ and queue restored.", icon="↩")
                st.rerun()

    st.divider()
    q1, q2, q3 = st.columns([1.6, 1.6, 1.2])
    with q1:
        open_reviews = [r for r in ENG["test"] if OPS["statuses"][r["uid"]] == "REVIEW"]
        items = "".join(
            f'<div class="ss-qitem">{r["ref"]} · {r["panel"]} · p={r["p"]:.2f} '
            f'· unc {r["unc"]:.2f} → {pill("needs human", PAL["cyan"])}</div>'
            for r in open_reviews[:5]) or '<div class="ss-qitem">Queue clear — no low-confidence cases.</div>'
        st.markdown(f'<div class="ss-card"><h4>👷 Human-in-the-loop queue · {len(open_reviews)} open</h4>'
                    + items + "</div>", unsafe_allow_html=True)
    with q2:
        recent = sorted(VERDICTS.items(), key=lambda kv: kv[1]["ts"], reverse=True)[:5]
        items = "".join(
            f'<div class="ss-qitem">{k.split("-")[-1]} · {v["verdict"]}'
            + (f' → {CLASS_META[v["type"]]["label"]}' if v.get("type") else "")
            + f' · {v["ts"]} {pill(v.get("source", "manual"), PAL["dim"])}</div>'
            for k, v in recent) or '<div class="ss-qitem">No verdicts yet — confirm the flagged bridge.</div>'
        st.markdown(f'<div class="ss-card"><h4>🗂 Review audit · {len(VERDICTS)} verdicts</h4>'
                    + items + "</div>", unsafe_allow_html=True)
    with q3:
        nq = len(st.session_state.al_queue[LINE])
        st.markdown(f'<div class="ss-card"><h4>🔁 Active learning</h4>'
                    f'<div class="ss-mono" style="font-size:.7rem;color:#8fae9d">'
                    f'{nq} correction(s) staged · {st.session_state.applied_al.get(LINE, 0)} applied</div></div>',
                    unsafe_allow_html=True)
        if st.button(f"🎯 Fine-tune on {nq} correction(s)", key="apply_al", disabled=nq == 0,
                     type="primary"):
            with st.spinner("Fine-tuning detector head on operator corrections…"):
                extra = st.session_state.al_queue[LINE]
                Xe2 = np.vstack([ENG["Xe"]] + [np.array([e["v"]]) for e in extra])
                ok = OPS["ok"]
                Xtest = np.stack([r["v"] for r in ok])
                ytest = np.array([1 if r["truth"] else 0 for r in ok])
                clf, hist = train_head(ENG["Xn"], Xe2, ENG["Xs"], Xtest, ytest,
                                       CFG["seed"] + 99 + st.session_state.applied_al.get(LINE, 0))
                old_rec = OPS["rec_full"]
                ENG["clf"], ENG["hist"], ENG["Xe"] = clf, hist, Xe2
                for r in ENG["test"]:
                    if not r["gated"]:
                        r["p"] = float(clf.predict_proba(r["v"][None])[0, 1])
                ENG["calib_p"] = clf.predict_proba(
                    np.stack([(features(ENG["fp"](c["patch"]), ENG["tcells"][c["kind"]])
                               - ENG["mu"]) / ENG["sd"] for c in ENG["assets"]["calib"]]))[:, 1]
                tau, p_thr = conformal_tau(ENG, EXTRAS, st.session_state.fcr_target)
                ENG["tau"], ENG["p_thr"] = tau, p_thr
                st.session_state.applied_al[LINE] = st.session_state.applied_al.get(LINE, 0) + nq
                st.session_state.al_queue[LINE] = []
                st.session_state.overlay_memo.clear()
                new_ops = compute_ops(ENG, st.session_state.conf_thr, tau, p_thr,
                                      ENG["p_thr_b"], VERDICTS)
            st.toast(f"Head fine-tuned · recall {old_rec:.2f} → {new_ops['rec_full']:.2f} · "
                     f"{nq} corrections absorbed", icon="🎯")
            st.rerun()


# ----------------------------------------------------------------------------------
# TAB 2 — Synthesis lab
# ----------------------------------------------------------------------------------
with TAB2:
    st.markdown('<div class="ss-card"><h4>📸 10-shot exemplar set — the only real defect labels '
                'this line ever saw</h4><div class="ss-mono" style="font-size:.7rem;color:#8fae9d">'
                '4 bridging · 3 insufficient · 3 tombstone — note: zero solder-ball exemplars. '
                'The synthesiser must cover the gap.</div></div>', unsafe_allow_html=True)
    ex_cols = st.columns(5)
    for i, e in enumerate(ENG["exemplars"]):
        with ex_cols[i % 5]:
            show_img(patch_img(e["patch"].astype(float) / 255).resize((160, 160), Image.LANCZOS),
                     caption=f'{e["uid"]} · {CLASS_META[e["type"]]["label"]} · sev {e["sev"]:.2f}')
    st.divider()
    ctl, gallery = st.columns([1, 2.3])
    with ctl:
        st.markdown('<div class="ss-card"><h4>🎛 Synthesis controls</h4>'
                    '<div class="ss-mono" style="font-size:.66rem;color:#8fae9d">'
                    'Conditional defect renderer on real normal patches. Production: ControlNet-style '
                    'diffusion. Demo CPU fallback: Poisson-style feathered blending with illumination '
                    'matching.</div></div>', unsafe_allow_html=True)
        syn_count = st.slider("Batch size", 100, 1000, 500, step=50, key="syn_count")
        sev = st.slider("Severity range", 0.2, 1.0, (0.35, 1.0), step=0.05, key="syn_sev")
        syn_types = st.multiselect("Defect conditions", list(CLASS_META),
                                   default=list(CLASS_META), key="syn_types",
                                   format_func=lambda t: CLASS_META[t]["label"])
        st.toggle("Feathered (Poisson-style) blend", value=True, key="syn_blend")
        st.toggle("Match host illumination", value=True, key="syn_match")
        st.toggle("Watermark synthetic outputs", value=True, key="syn_wm",
                  help="Ethics gate: every synthetic artefact is flagged in metadata and burned "
                       "into gallery previews. Training tensors stay clean.")
        syn_seed = st.number_input("Synthesis seed", value=int(CFG["seed"]) + 55, step=1,
                                   key="syn_seed")
        if st.button("⚗ Synthesize batch", key="syn_go", type="primary",
                     disabled=not syn_types):
            with st.spinner(f"Rendering {syn_count} conditional defect patches…"):
                batch = gen_synth(LINE, syn_count, sev[0], sev[1], tuple(syn_types),
                                  st.session_state.syn_blend, st.session_state.syn_match,
                                  int(syn_seed))
            st.session_state.batches[LINE] = batch
            st.toast(f"{syn_count} synthetic defects rendered · watermark on · pending fine-tune",
                     icon="🧪")
            st.rerun()
        batch_imgs, batch_metas = st.session_state.batches[LINE]
        pending = batch_imgs is not ENG["syn_imgs"]
        nbatch_chip = f"{len(batch_imgs)} patches"
        st.markdown('<div class="ss-chips" style="margin-top:8px">'
                    + pill(nbatch_chip, PAL["cyan"])
                    + (pill("pending apply", PAL["warn"]) if pending
                       else pill("in training mix", PAL["acid"])) + "</div>",
                    unsafe_allow_html=True)
        if st.button("🎯 Use this batch for fine-tuning", key="syn_apply", disabled=not pending):
            with st.spinner("Rebuilding detector on new synthetic mix…"):
                new = build_engine(LINE, st.session_state.norm_illum, batch_imgs, batch_metas)
                new["p_thr_b"] = ENG["p_thr_b"]
                tau, p_thr = conformal_tau(new, EXTRAS, st.session_state.fcr_target)
                new["tau"], new["p_thr"] = tau, p_thr
                st.session_state.engines[EKEY] = new
                st.session_state.overlay_memo.clear()
            st.toast("Detector fine-tuned on the new synthetic batch — metrics refreshed.", icon="🎯")
            st.rerun()
    with gallery:
        batch_imgs, batch_metas = st.session_state.batches[LINE]
        s1, s2 = st.columns([1.4, 1])
        with s1:
            st.markdown('<div class="ss-card"><h4>🖼 Synthetic defect gallery — latest 16</h4>'
                        '<div class="ss-mono" style="font-size:.66rem;color:#8fae9d">'
                        'Each patch: real normal host + conditional defect overlay. '
                        'Watermarked previews; clean tensors for training.</div></div>',
                        unsafe_allow_html=True)
            gcols = st.columns(4)
            for i in range(min(16, len(batch_imgs))):
                j = len(batch_imgs) - 1 - i
                m = batch_metas[j]
                with gcols[i % 4]:
                    im = (watermark(batch_imgs[j]) if st.session_state.syn_wm else
                          patch_img(batch_imgs[j].astype(float) / 255).resize((224, 224),
                                                                              Image.LANCZOS))
                    show_img(im, caption=f'{CLASS_META[m["type"]]["label"]} · {m["sev"]:.2f}')
        with s2:
            fig_show(fig_types(batch_metas), "syn_dist")
            cmp_idx = st.selectbox("Side-by-side comparison", range(min(64, len(batch_imgs))),
                                   key="syn_cmp",
                                   format_func=lambda i: f'{batch_metas[i]["id"]} · '
                                                         f'{CLASS_META[batch_metas[i]["type"]]["label"]}')
            m = batch_metas[cmp_idx]
            host = ENG["assets"]["train_patches"][m["kind"]][m["host"]]
            h1, h2 = st.columns(2)
            with h1:
                show_img(patch_img(host.astype(float) / 255).resize((200, 200), Image.LANCZOS),
                         caption="Host · real normal")
            with h2:
                show_img(watermark(batch_imgs[cmp_idx]) if st.session_state.syn_wm else
                         patch_img(batch_imgs[cmp_idx].astype(float) / 255).resize((200, 200),
                                                                                   Image.LANCZOS),
                         caption=f'Synthetic · sev {m["sev"]:.2f}')
            st.caption("Retrieval check: the inspector’s “matched synthetic” panel uses kNN over "
                       "these same feature vectors — synthesis you can trace to every flag.")


# ----------------------------------------------------------------------------------
# TAB 3 — Train & calibrate
# ----------------------------------------------------------------------------------
with TAB3:
    steps = [("① Load line", f'10 exemplars · {len(ENG["assets"]["units"])} joints/panel'),
             ("② Synthesise", f'{len(ENG["syn_imgs"])} defects · CPU blend'),
             ("③ Fine-tune", f'{len(ENG["hist"])} epochs · loss {ENG["hist"][-1][0]:.3f}'),
             ("④ Calibrate", f'τ {ENG["tau"]:.3f} @ {st.session_state.fcr_target:.0%} FCR'),
             ("⑤ Test panels", f'{len(ENG["test"])} joints · recall {OPS["rec_full"]:.2f}'),
             ("⑥ Operator", f'{len(VERDICTS)} verdicts · τ live')]
    st.markdown('<div class="ss-steps">' + "".join(
        f'<div class="ss-step done"><b>{a} ✓</b>{b}</div>' for a, b in steps) + "</div>",
        unsafe_allow_html=True)
    r1, r2 = st.columns([1, 3])
    with r1:
        replay = st.button("▶ Replay full scenario (scripted)", key="replay", type="primary")
    with r2:
        st.caption("Runs the six-step demo end-to-end with live logs — including a scripted "
                   "operator confirmation and conformal threshold update. Equivalent to "
                   "`python sim/sim_soldersight.py --fast`.")
    if replay:
        with st.status("▶ Scenario replay — line changeover in progress…", expanded=True) as stat:
            prog = st.progress(0.0)
            ops_now = compute_ops(ENG, st.session_state.conf_thr, ENG["tau"], ENG["p_thr"],
                                  ENG["p_thr_b"], VERDICTS)
            trace = scenario(ENG, ops_now, fast=False)
            prog.progress(0.82)
            bridges = [r for r in ops_now["flagged"]
                       if r.get("ptype") == "bridge" and r["uid"] not in VERDICTS]
            if bridges:
                b = bridges[0]
                VERDICTS[b["uid"]] = dict(verdict="confirm", type="bridge",
                                          ts=datetime.now().strftime("%H:%M:%S"), source="scenario")
                st.session_state.al_queue[LINE].append(dict(v=b["v"].tolist(), y=1,
                                                            t="bridge", uid=b["uid"]))
                st.session_state.undo[LINE].append(dict(kind="verdict", uid=b["uid"],
                                                        al=True, extra=False))
                st.write(f"`[script] operator CONFIRM ✓ {b['ref']} bridging (conf {b['p']:.2f}) "
                         f"→ active-learning queue`")
            fcs = [r for r in ops_now["fcalls"] if r["uid"] not in VERDICTS]
            if fcs:
                fr = fcs[0]
                VERDICTS[fr["uid"]] = dict(verdict="false_call", type=None,
                                           ts=datetime.now().strftime("%H:%M:%S"), source="scenario")
                EXTRAS.append(dict(sN=fr["sN"], p=fr["p"]))
                old = ENG["tau"]
                tau, p_thr = conformal_tau(ENG, EXTRAS, st.session_state.fcr_target)
                ENG["tau"], ENG["p_thr"] = tau, p_thr
                st.session_state.tau_hist[EKEY].append(
                    dict(ts=datetime.now().strftime("%H:%M:%S"), tau=tau,
                         n=len(ENG["calib_sN"]) + len(EXTRAS)))
                st.session_state.undo[LINE].append(dict(kind="verdict", uid=fr["uid"],
                                                        al=False, extra=True))
                st.write(f"`[script] operator FALSE-CALL ✗ {fr['ref']} → conformal τ "
                         f"{old:.3f} → {tau:.3f} · threshold updated ✓`")
            else:
                st.write("`[script] no false calls at current τ — threshold steady ✓`")
            prog.progress(1.0)
            trace.append("[done] scenario complete — KPIs, queue and τ refreshed")
            st.session_state.scenario_trace = trace
            stat.update(label="✅ Scenario complete — bridging confirmed, τ updated, "
                              "queue armed", state="complete")
        st.toast("Scenario replay complete — see Live Inspection for the updated state.", icon="🎬")
        st.rerun()
    with st.expander("🖥 sim trace (last run)"):
        st.code("\n".join(st.session_state.scenario_trace) or "run the scenario to capture a trace",
                language="text")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Few-shot fine-tuning · real+synthetic mix")
        fig_show(fig_loss(ENG), "tr_loss")
    with c2:
        st.markdown("##### ROC · gold joints · operating point moves with your slider")
        fig_show(fig_roc(ENG, OPS, st.session_state.conf_thr), "tr_roc")
    c3, c4 = st.columns([1.5, 1])
    with c3:
        st.markdown("##### Split-conformal calibration · normal scores vs gold defects")
        fig_show(fig_calib(ENG, ENG["tau"], EXTRAS), "tr_calib")
        st.caption(f"τ = quantile(normal scores, 1 − FCR). Every operator false-call absorbs a "
                   f"normal score and re-quantises τ — currently n = "
                   f"{len(ENG['calib_sN']) + len(EXTRAS)}.")
    with c4:
        st.markdown("##### τ audit trail")
        fig_show(fig_tau_hist(st.session_state.tau_hist[EKEY]), "tr_tau")
        reg = "".join(f'<tr><td>{k[0]} · norm={"on" if k[1] else "off"}</td>'
                      f'<td>{v:.3f}</td></tr>'
                      for k, v in st.session_state.tau_registry.items())
        st.markdown('<table class="ss-tbl"><tr><th>Line / mode</th><th>τ</th></tr>'
                    + reg + "</table>", unsafe_allow_html=True)
        pthr_chip2 = f"p_thr {ENG['p_thr']:.3f}"
        st.markdown('<div class="ss-chips" style="margin-top:8px">'
                    + pill(f"FCR target {st.session_state.fcr_target:.0%}", PAL["amber"])
                    + pill(pthr_chip2, PAL["cyan"])
                    + pill("per-line banks", PAL["green"]) + "</div>", unsafe_allow_html=True)
    c5, c6 = st.columns([1.2, 1])
    with c5:
        st.markdown("##### Baseline bake-off · same false-call budget, bootstrap CI")
        fig_show(fig_baseline(OPS), "tr_base")
        st.caption("Baseline = logistic head trained on normals + the 10 real exemplars only. "
                   "SolderSight adds 500 synthetic defects (incl. solder balls the baseline "
                   "never saw) + conformal gating.")
    with c6:
        st.markdown("##### Per-slice recall · robustness report")
        srows = ""
        for s in OPS["slices"]:
            rr = s["recall"]
            bar = ("—" if math.isnan(rr) else
                   f'<div class="ss-bar"><div style="width:{rr*100:.0f}%;background:'
                   f'{"#b6f04a" if rr >= .8 else "#ffb020" if rr >= .5 else "#ff4d5e"}">'
                   f'</div></div>')
            rr_txt = "—" if math.isnan(rr) else f"{rr:.2f}"
            srows += (f'<tr><td>{s["slice"]}</td><td>{s["value"]}</td><td>{s["n"]}</td>'
                      f'<td>{s["defects"]}</td><td>{rr_txt} {bar}</td></tr>')
        st.markdown('<div class="ss-tablewrap" style="max-height:260px"><table class="ss-tbl">'
                    '<tr><th>Slice</th><th>Value</th><th>n</th><th>Def</th><th>Recall</th></tr>'
                    + srows + "</table></div>", unsafe_allow_html=True)
        st.caption("Toggle illumination normalisation in the sidebar and watch the dim/glare "
                   "slices move — the bank rebuild is real.")
    with st.expander("🔬 Failure analysis · escapes & false calls at the current operating point"):
        fails = [(r, "ESCAPE") for r in OPS["escapes"][:4]] + \
                [(r, "FALSE CALL") for r in OPS["fcalls"][:4]]
        if not fails:
            st.markdown('<div class="ss-mono" style="font-size:.74rem;color:#b6f04a">'
                        'No failures at this operating point — tighten the confidence slider '
                        'to stress the detector.</div>', unsafe_allow_html=True)
        else:
            fcols = st.columns(min(4, len(fails)))
            for i, (r, kind) in enumerate(fails):
                with fcols[i % 4]:
                    show_img(heat_patch_view(r["patch"], r["heat"], st.session_state.cmap_name),
                             caption=f'{kind} · {r["ref"]} · truth {r["truth"] or "normal"} · '
                                     f'p {r["p"]:.2f}')
    with st.expander("🪪 Model card · intended use, limits, ethics"):
        st.markdown("""
**Intended use** — decision support for PCB solder-joint inspection on qualified lines.
Human review is mandatory for REVIEW-band predictions; automated dispositions are enabled
only after shadow-mode field trials.

**Training data** — procedural normal boards (Blender-style renderer), 10 real defect
exemplars per line, 500 conditionally synthesised defects. Public datasets (MVTec AD, VisA,
DeepPCB, PKU-Market-PCB) are licence-registered in the full repo; none are redistributed here.

**Known failure modes** — heavy glare bands, sub-6px solder balls, novel package geometries,
and out-of-domain boards (rejected by the ingest quality gate: blur / dark / occlusion checks).

**Calibration** — split conformal per line at a fixed false-call budget; every operator
false-call verdict re-quantises τ. Uncertainty = type-prototype softmax margin.

**Ethics & safety** — synthetic outputs are watermarked and metadata-flagged; no people appear
in PCB imagery; retention limits and audit logs apply; medical lines remain decision-support
only until validated and cleared.
""")


# ----------------------------------------------------------------------------------
# TAB 4 — Live line monitor (auto-streaming fragment)
# ----------------------------------------------------------------------------------
with TAB4:
    st.markdown('<div class="ss-card"><h4>📡 Inline camera → anomaly scoring → SPC → drift alerts</h4>'
                '<div class="ss-mono" style="font-size:.7rem;color:#8fae9d">'
                'This feed is already running. Events are sampled from the real measured score '
                'distributions of this line; inject reflow drift to push insufficient-solder '
                'scores upward and trip the X̄ / PSI gates.</div></div>', unsafe_allow_html=True)
    render_monitor()


# ----------------------------------------------------------------------------------
# TAB 5 — Architecture & docs
# ----------------------------------------------------------------------------------
with TAB5:
    d1, d2 = st.columns([1.1, 1])
    with d1:
        st.markdown("##### Run locally · Windows + VS Code")
        st.code("python -m venv .venv\n.venv\\Scripts\\activate\n"
                "pip install -r requirements.txt\nstreamlit run app.py", language="powershell")
        st.caption("Two files. No API keys, no dataset downloads — every board is procedurally "
                   "rendered at runtime with locked seeds. The embedded scenario replay is the "
                   "in-app equivalent of `sim/sim_soldersight.py --fast`.")
    with d2:
        st.markdown("##### Measured demo engine vs production targets")
        st.markdown(
            '<table class="ss-tbl"><tr><th>Requirement</th><th>Target</th><th>Demo measured</th></tr>'
            f'<tr><td>Interactive p95</td><td>&lt; 2 s / image (GPU)</td>'
            f'<td>{OPS["p95"]*len(ENG["assets"]["units"])/1000:.2f} s / panel (CPU)</td></tr>'
            f'<tr><td>Batch throughput</td><td>20+ img/s / GPU</td>'
            f'<td>{OPS["jps"]/len(ENG["assets"]["units"]):.1f} panels/s (CPU)</td></tr>'
            f'<tr><td>Edge latency</td><td>&lt; 300 ms / image INT8</td>'
            f'<td>{OPS["p95"]:.1f} ms / joint (numpy)</td></tr>'
            '<tr><td>Changeover</td><td>day-one</td>'
            f'<td>{st.session_state.get("changeover",0):.1f} s (demo scale)</td></tr></table>',
            unsafe_allow_html=True)
    st.markdown("##### Vision pipeline · versioned modules, typed contracts")
    nodes = [
        ("📷 line_camera", "v0.1.2", "in: GigE/USB3 frame<br>out: Frame{ts, exp, checksum}"),
        ("🧭 preprocessing_and_roi_crop", "v0.1.1", "in: Frame → registration<br>out: ROI[]{bbox, pose} + illum-norm"),
        ("🌡 anomaly_scorer", "v0.1.3", "in: 64×64 patch<br>out: {score, heat, kNN ids}<br>PaDiM/PatchCore-style"),
        ("🧪 defect_synthesiser", "v0.1.0", "in: normal patch + condition<br>out: synth{type, sev, watermark}<br>diffusion (prod) / blend (demo)"),
        ("🎯 few_shot_detector", "v0.1.4", "in: real+synthetic mix<br>out: boxes, class, conf, unc<br>YOLOv8/RT-DETR (prod)"),
        ("👷 operator_review", "v0.1.1", "in: prediction + artefacts<br>out: verdict → τ update + AL queue"),
    ]
    flow = '<div class="ss-flow">'
    for i, (name, ver, io_txt) in enumerate(nodes):
        flow += (f'<div class="ss-node"><span class="n-v">{ver}</span>'
                 f'<div class="n-t">{name}</div><div class="n-io">{io_txt}</div></div>')
        if i < len(nodes) - 1:
            flow += '<div class="ss-arrow">➜</div>'
    flow += "</div>"
    st.markdown(flow, unsafe_allow_html=True)
    st.caption("The demo runs a CPU stand-in behind every contract; production swaps in the named "
               "models (anomalib, diffusers, Ultralytics) behind identical typed interfaces, served "
               "via ONNX Runtime / Triton with signed artefacts and canary rollouts.")
    a1, a2 = st.columns([1.2, 1])
    with a1:
        st.markdown("##### API surface · FastAPI + async job queue")
        st.markdown(
            '<table class="ss-tbl">'
            '<tr><th>Method</th><th>Endpoint</th><th>Purpose</th></tr>'
            f'<tr><td>{pill("POST", PAL["amber"])}</td><td>/v1/soldersight/analyze</td>'
            '<td>upload image/video or URL → job id</td></tr>'
            f'<tr><td>{pill("GET", PAL["cyan"])}</td><td>/v1/soldersight/jobs/{{id}}</td>'
            '<td>status, results JSON + overlay URLs</td></tr>'
            f'<tr><td>{pill("POST", PAL["amber"])}</td><td>/v1/soldersight/jobs/{{id}}/review</td>'
            '<td>human corrections → active learning</td></tr>'
            f'<tr><td>{pill("GET", PAL["cyan"])}</td><td>/v1/soldersight/metrics</td>'
            '<td>accuracy, drift, latency snapshot</td></tr>'
            '<tr><td colspan="3" style="color:#5f7a6c">webhooks on completion · gRPC video stream · '
            'OAuth2/JWT · rate limits · OpenAPI 3.1</td></tr></table>', unsafe_allow_html=True)
        st.markdown("##### Storage & MLOps")
        st.markdown('<div class="ss-chips">' + "".join(
            pill(x, PAL["green"]) for x in
            ["PostgreSQL jobs/reviews/audit", "S3 media + overlays", "FAISS/pgvector embeddings",
             "MLflow registry", "DVC + FiftyOne", "CVAT / Label Studio", "Redis/Celery queue",
             "Docker → Kubernetes/Helm", "canary + auto-rollback"]) + "</div>",
            unsafe_allow_html=True)
    with a2:
        st.markdown("##### Technology stack")
        st.markdown('<div class="ss-chips">' + "".join(
            pill(x, PAL["copper"]) for x in
            ["Python 3.11", "PyTorch", "anomalib", "diffusers", "Ultralytics", "timm",
             "Albumentations", "OpenCV", "scikit-image", "ONNX Runtime", "TensorRT (opt)",
             "FastAPI", "React (prod UI)", "Streamlit (demo)", "pytest", "GitHub Actions"])
            + "</div>", unsafe_allow_html=True)
        st.markdown("##### Build roadmap · 12 weeks to v0.1")
        st.markdown(
            '<table class="ss-tbl">'
            '<tr><td>W1–2</td><td>task + error costs, licences, gold set, annotation schema</td></tr>'
            '<tr><td>W3–4</td><td>classical / zero-shot baseline + slice metric harness</td></tr>'
            '<tr><td>W5–7</td><td>anomaly scorer + synthesiser training, augmentation</td></tr>'
            '<tr><td>W8–9</td><td>calibration, uncertainty, explanations, robustness suite</td></tr>'
            '<tr><td>W10–12</td><td>review UI, ONNX export, latency tuning, demo, release v0.1</td></tr>'
            '</table>', unsafe_allow_html=True)
    st.markdown("##### Growth roadmap")
    st.markdown('<div class="ss-flow">' + "".join(
        f'<div class="ss-node"><span class="n-v">Q{i+1}</span><div class="n-t">{t}</div>'
        f'<div class="n-io">{b}</div></div>' for i, (t, b) in enumerate([
            ("Cross-line adaptation", "share normal banks across lines;<br>few-shot domain transfer"),
            ("Active learning", "operator corrections auto-queue,<br>nightly fine-tune + canary eval"),
            ("Process-drift alerts", "defect trends → reflow-oven<br>and paste-printer root causes"),
            ("Ecosystem", "marketplace/plugins, SOC 2,<br>design-partner pilots")])) + "</div>",
        unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    cards = [
        ("🔒 Security & privacy", "Signed model artefacts, vaulted secrets, input validation, "
         "adversarial/spoofing tests. No people in PCB imagery; retention limits; GDPR/BIPA-aware "
         "handling where video is captured."),
        ("⚖️ Fairness & governance", "Slice evaluation across lighting, device, geography and "
         "difficulty with minimum per-slice thresholds. Licence register, dataset provenance, "
         "opt-out handling, published model card."),
        ("🛡 Safety gating", "Decision-support only until validated; shadow-mode field trial before "
         "automated dispositions; synthetic outputs watermarked; audit log on every verdict; "
         "medical lines require clearance."),
    ]
    for col, (t, b) in zip((s1, s2, s3), cards):
        with col:
            st.markdown(f'<div class="ss-card"><h4>{t}</h4>'
                        f'<div class="ss-mono" style="font-size:.7rem;color:#8fae9d">{b}</div></div>',
                        unsafe_allow_html=True)
    st.markdown("##### Deliverables checklist")
    st.markdown('<div class="ss-chips">' + "".join(
        pill("✓ " + x, PAL["acid"]) for x in
        ["README + Windows/VS Code guide", "architecture diagram", "licence register",
         "gold-set eval harness", "per-slice report + CI", "calibration + failure taxonomy",
         "model card", "sim trace (embedded)", "review UI + operator loop",
         "JSON/MD/PNG exports", "baseline bake-off", "ONNX export path (repo)"]) + "</div>",
        unsafe_allow_html=True)
    with st.expander("🎬 90-second demo video plan"):
        st.markdown("""
- **0–10 s** — problem hook: a new board line, ten defect photos, escaped defects costing margin.
- **10–60 s** — run the scenario: synthesis → fine-tune → calibrated inspection with heat-map overlays.
- **60–80 s** — hard case: low-confidence joint routed to the operator; correction updates τ live.
- **80–90 s** — KPI summary vs the 10-shot baseline: recall lift at the same false-call budget.

Record with OBS Studio or Windows Game Bar (Win+G) while driving this app — the Line Monitor
tab is already streaming, and the scenario replay button narrates the full loop.
""")

st.markdown('<div class="ss-foot">SOLDERSIGHT CV-01 · PROCEDURAL DEMO DATA · SEEDED RUNS · '
            'NO API KEYS · SYNTHETIC OUTPUTS WATERMARKED · DECISION SUPPORT ONLY</div>',
            unsafe_allow_html=True)