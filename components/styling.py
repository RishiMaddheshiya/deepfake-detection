"""Theme (CSS) and small HTML building blocks used across pages."""
from __future__ import annotations

import html

import streamlit as st

from core.aggregation import FAKE, INSUFFICIENT, NO_FACE, REAL, SMALL_FACES, UNCERTAIN

NAVY, PANEL, TEXT, MUTED, ACCENT = "#0B1426", "#121E36", "#E6ECF8", "#8C9AB8", "#8FA8FF"
VERDICT_HEX = {REAL: "#3DD9A4", FAKE: "#FF5D73", UNCERTAIN: "#F5B44A", NO_FACE: MUTED, INSUFFICIENT: MUTED, SMALL_FACES: MUTED}

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Archivo, sans-serif", color=TEXT, size=13),
    margin=dict(l=10, r=10, t=30, b=10),
    xaxis=dict(gridcolor="rgba(143,168,255,0.08)", zerolinecolor="rgba(143,168,255,0.15)"),
    yaxis=dict(gridcolor="rgba(143,168,255,0.08)", zerolinecolor="rgba(143,168,255,0.15)"),
)

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@100..125,300..800&display=swap');

html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea {{
  font-family: 'Archivo', system-ui, sans-serif;
}}
.stApp {{
  background:
    radial-gradient(1200px 600px at 85% -10%, rgba(143,168,255,0.10), transparent 60%),
    radial-gradient(900px 500px at -10% 110%, rgba(61,217,164,0.05), transparent 60%),
    {NAVY};
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{
  background: rgba(18,30,54,0.72);
  backdrop-filter: blur(14px);
  border-right: 1px solid rgba(143,168,255,0.10);
}}
.block-container {{ padding-top: 2.2rem; max-width: 1240px; }}
h1, h2, h3 {{ font-stretch: 112%; letter-spacing: -0.01em; color: {TEXT}; }}
h1 {{ font-weight: 750; font-size: 2.6rem !important; line-height: 1.08; }}
p, li {{ line-height: 1.6; }}
.df-lede {{ color: {MUTED}; font-size: 1.08rem; max-width: 64ch; margin: 0.2rem 0 1.6rem; }}
.df-muted {{ color: {MUTED}; }}
.df-num {{ font-variant-numeric: tabular-nums; }}

/* glass panels */
.df-glass, [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {{
  border-radius: 16px;
}}
.df-glass {{
  background: linear-gradient(160deg, rgba(160,190,255,0.07), rgba(160,190,255,0.02));
  border: 1px solid rgba(143,168,255,0.14);
  backdrop-filter: blur(12px);
  padding: 1.2rem 1.4rem;
  margin-bottom: 1.1rem;
}}
div[data-testid="stVerticalBlockBorderWrapper"] {{
  background: linear-gradient(160deg, rgba(160,190,255,0.06), rgba(160,190,255,0.015));
  border-color: rgba(143,168,255,0.14) !important;
  backdrop-filter: blur(12px);
}}

/* stats */
.df-stat {{ padding: 0.2rem 0 0.8rem; }}
.df-stat .v {{ font-size: 1.55rem; font-weight: 650; font-stretch: 110%; font-variant-numeric: tabular-nums; color: {TEXT}; }}
.df-stat .l {{ font-size: 0.86rem; color: {MUTED}; }}

/* status pill */
.df-pill {{ display: inline-flex; align-items: center; gap: .45rem; padding: .28rem .75rem; border-radius: 999px;
  font-size: .86rem; border: 1px solid rgba(143,168,255,0.18); background: rgba(143,168,255,0.06); }}
.df-dot {{ width: .55rem; height: .55rem; border-radius: 50%; display: inline-block; }}

/* verdict + evidence meter (the one animated element) */
.df-verdict {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: .4rem 1rem; }}
.df-verdict .word {{ font-size: 2.7rem; font-weight: 800; font-stretch: 118%; line-height: 1; }}
.df-verdict .why {{ color: {MUTED}; flex-basis: 100%; max-width: 70ch; }}
.df-meter {{ position: relative; height: 14px; border-radius: 7px; margin: 1.1rem 0 .4rem;
  background: linear-gradient(90deg, rgba(61,217,164,.18), rgba(245,180,74,.14) 50%, rgba(255,93,115,.18)); }}
.df-meter .band {{ position: absolute; top: -3px; bottom: -3px; background: rgba(245,180,74,.16);
  border-left: 1px dashed rgba(245,180,74,.6); border-right: 1px dashed rgba(245,180,74,.6); }}
.df-meter .tick {{ position: absolute; top: -6px; bottom: -6px; width: 2px; background: {TEXT}; opacity: .7; }}
.df-meter .needle {{ position: absolute; top: 50%; width: 18px; height: 18px; margin: -9px 0 0 -9px; border-radius: 50%;
  border: 3px solid {NAVY}; box-shadow: 0 0 0 2px currentColor, 0 0 18px currentColor; background: currentColor;
  animation: df-slide .9s cubic-bezier(.2,.8,.2,1) both; }}
@keyframes df-slide {{ from {{ left: 0%; }} }}
.df-scale {{ display: flex; justify-content: space-between; font-size: .8rem; color: {MUTED}; }}
@media (prefers-reduced-motion: reduce) {{ .df-meter .needle {{ animation: none; }} }}

/* buttons, uploader, tabs */
.stButton > button, .stDownloadButton > button {{
  border-radius: 10px; border: 1px solid rgba(143,168,255,0.35); background: rgba(143,168,255,0.08);
  color: {TEXT}; font-weight: 600; transition: background .18s ease, transform .18s ease, border-color .18s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
  background: rgba(143,168,255,0.18); border-color: {ACCENT}; transform: translateY(-1px); color: {TEXT};
}}
.stButton > button[kind="primary"] {{ background: {ACCENT}; color: {NAVY}; border-color: {ACCENT}; }}
.stButton > button[kind="primary"]:hover {{ background: #A9BCFF; color: {NAVY}; }}
.stButton > button:focus-visible {{ outline: 2px solid {ACCENT}; outline-offset: 2px; }}
[data-testid="stFileUploaderDropzone"] {{ background: rgba(143,168,255,0.05); border: 1px dashed rgba(143,168,255,0.35); border-radius: 14px; }}
[data-testid="stImage"] img {{ border-radius: 10px; }}
.df-shortcut {{ transition: border-color .2s ease, transform .2s ease; }}
.df-shortcut:hover {{ border-color: rgba(143,168,255,0.4); transform: translateY(-2px); }}
.df-figure figcaption {{ font-size: .82rem; color: {MUTED}; margin-top: .3rem; }}
</style>
"""


def pretty_arch(arch: str) -> str:
    """'efficientnet_b0.ra_in1k' -> 'EfficientNet-B0'."""
    name = arch.split(".")[0]
    if name.startswith("efficientnet_"):
        return "EfficientNet-" + name.split("_", 1)[1].upper()
    return name


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def esc(text) -> str:
    return html.escape(str(text))


def stat(label: str, value: str) -> str:
    return f'<div class="df-stat"><div class="v">{esc(value)}</div><div class="l">{esc(label)}</div></div>'


def stats_row(items: list[tuple[str, str]], widths: list[float] | None = None) -> None:
    cols = st.columns(widths or len(items))
    for col, (label, value) in zip(cols, items):
        col.markdown(stat(label, value), unsafe_allow_html=True)


def pill(text: str, color: str) -> str:
    return f'<span class="df-pill"><span class="df-dot" style="background:{color}"></span>{esc(text)}</span>'


def evidence_meter(p_fake: float | None, threshold: float, margin: float) -> str:
    """Real -> Fake scale with the decision threshold and the uncertain band marked."""
    lo, hi = max(0.0, threshold - margin), min(1.0, threshold + margin)
    needle = ""
    if p_fake is not None:
        from core.aggregation import face_verdict
        color = VERDICT_HEX[face_verdict(p_fake, threshold, margin)]
        needle = f'<div class="needle" style="left:{p_fake * 100:.1f}%;color:{color}" title="P(fake) = {p_fake:.3f}"></div>'
    return (
        f'<div class="df-meter" role="img" aria-label="Fake probability {"n/a" if p_fake is None else f"{p_fake:.2f}"}, '
        f'threshold {threshold:.2f}">'
        f'<div class="band" style="left:{lo * 100:.1f}%;width:{(hi - lo) * 100:.1f}%"></div>'
        f'<div class="tick" style="left:{threshold * 100:.1f}%"></div>{needle}</div>'
        f'<div class="df-scale"><span>Real</span><span>threshold {threshold:.2f}, uncertain band shaded</span><span>Fake</span></div>'
    )


def verdict_block(verdict: str, explanation: str, p_fake: float | None, threshold: float, margin: float,
                  score_label: str = "fake probability") -> None:
    color = VERDICT_HEX.get(verdict, MUTED)
    score = "" if p_fake is None else f'<span class="df-num df-muted">{score_label} {p_fake:.3f}</span>'
    st.markdown(
        f'<div class="df-glass"><div class="df-verdict"><span class="word" style="color:{color}">{esc(verdict)}</span>'
        f'{score}<span class="why">{esc(explanation)}</span></div>'
        f'{evidence_meter(p_fake, threshold, margin) if p_fake is not None else ""}</div>',
        unsafe_allow_html=True,
    )
