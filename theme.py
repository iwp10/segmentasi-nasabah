"""Tema glassmorphism untuk aplikasi Streamlit + gaya matplotlib yang serasi."""
import matplotlib.pyplot as plt
import streamlit as st

PALETTE = ["#8b7bff", "#22d3ee", "#f472b6", "#fbbf24", "#34d399", "#fb7185", "#60a5fa", "#c084fc"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root{
  --glass: rgba(255,255,255,0.07);
  --glass-strong: rgba(255,255,255,0.12);
  --glass-border: rgba(255,255,255,0.18);
  --glass-shadow: 0 8px 32px rgba(0,0,0,0.35);
  --accent: #8b7bff;
  --accent-2: #22d3ee;
  --text: #eef1ff;
  --muted: #aab2d5;
  --radius: 20px;
}

html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, label {
  font-family: 'Plus Jakarta Sans', system-ui, sans-serif !important;
}

/* ---------- Latar: gradien gelap + blob warna (supaya efek kaca terlihat) ---------- */
.stApp{
  background:
    radial-gradient(900px 600px at 8% 10%,  rgba(139,123,255,0.45), transparent 60%),
    radial-gradient(800px 560px at 92% 18%, rgba(34,211,238,0.32), transparent 60%),
    radial-gradient(900px 640px at 70% 95%, rgba(244,114,182,0.30), transparent 60%),
    radial-gradient(700px 500px at 5% 90%,  rgba(251,191,36,0.14), transparent 60%),
    #0a0e1f;
  background-attachment: fixed;
  color: var(--text);
}
[data-testid="stHeader"]{ background: transparent; }
.block-container{ padding-top: 2.2rem; max-width: 1200px; }

/* ---------- Judul ---------- */
h1, h2, h3, h4{ color: var(--text) !important; letter-spacing: -0.02em; }
h1{ font-weight: 800 !important; }
h2{ font-weight: 700 !important; margin-top: 1.2rem; }
[data-testid="stCaptionContainer"], .stCaption{ color: var(--muted) !important; }

/* ---------- Sidebar kaca ---------- */
[data-testid="stSidebar"]{
  background: rgba(14,18,40,0.55) !important;
  backdrop-filter: blur(22px) saturate(140%);
  -webkit-backdrop-filter: blur(22px) saturate(140%);
  border-right: 1px solid var(--glass-border);
}
[data-testid="stSidebar"] [data-testid="stSidebarNav"] a{
  border-radius: 12px; transition: background .2s ease;
}
[data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover{ background: var(--glass); }
[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"]{
  background: var(--glass-strong); border: 1px solid var(--glass-border);
}

/* ---------- Kartu kaca generik ---------- */
.glass, [data-testid="stMetric"], [data-testid="stExpander"], [data-testid="stFileUploader"] section,
[data-testid="stAlert"], [data-testid="stDataFrame"], [data-testid="stTable"], [data-testid="stImage"] img,
div[data-testid="stPyplotRootElement"], .stTabs [data-baseweb="tab-panel"]{
  background: var(--glass);
  border: 1px solid var(--glass-border);
  border-radius: var(--radius);
  box-shadow: var(--glass-shadow);
  backdrop-filter: blur(16px) saturate(140%);
  -webkit-backdrop-filter: blur(16px) saturate(140%);
}
[data-testid="stMetric"]{ padding: 16px 20px; }
[data-testid="stMetricLabel"]{ color: var(--muted) !important; }
[data-testid="stMetricValue"]{ font-weight: 800; }
[data-testid="stDataFrame"]{ padding: 6px; overflow: hidden; }
div[data-testid="stPyplotRootElement"]{ padding: 10px; }
[data-testid="stExpander"] details{ border: none !important; }
[data-testid="stExpander"] summary{ font-weight: 600; }
[data-testid="stAlert"]{ border-left: 4px solid var(--accent-2); }
.stTabs [data-baseweb="tab-panel"]{ padding: 14px; margin-top: 10px; }
.stTabs [data-baseweb="tab-list"]{ gap: 6px; }
.stTabs [data-baseweb="tab"]{
  background: var(--glass); border: 1px solid var(--glass-border);
  border-radius: 12px; padding: 6px 16px; color: var(--muted);
}
.stTabs [aria-selected="true"]{ background: var(--glass-strong); color: var(--text); }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"]{ display:none; }

/* ---------- Input ---------- */
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"],
.stNumberInput input, .stTextInput input{
  background: rgba(255,255,255,0.06) !important;
  border: 1px solid var(--glass-border) !important;
  border-radius: 12px !important;
  color: var(--text) !important;
}
[data-testid="stFileUploader"] section{ border-style: dashed; }

/* ---------- Tombol ---------- */
.stButton > button, .stDownloadButton > button{
  border-radius: 14px; border: 1px solid var(--glass-border);
  background: var(--glass); color: var(--text); font-weight: 600;
  backdrop-filter: blur(10px); transition: transform .15s ease, background .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover{
  background: var(--glass-strong); border-color: rgba(255,255,255,0.35); transform: translateY(-1px);
}
.stButton > button[kind="primary"]{
  background: linear-gradient(135deg, #8b7bff, #22d3ee); border: none; color: #0a0e1f;
  box-shadow: 0 6px 22px rgba(139,123,255,0.45);
}
.stButton > button[kind="primary"]:hover{ filter: brightness(1.08); }
:focus-visible{ outline: 2px solid var(--accent-2) !important; outline-offset: 2px; }

/* ---------- Hero Beranda ---------- */
.hero{
  padding: 34px 36px; border-radius: 28px; margin-bottom: 22px;
  background: linear-gradient(135deg, rgba(255,255,255,0.14), rgba(255,255,255,0.04));
  border: 1px solid var(--glass-border); box-shadow: var(--glass-shadow);
  backdrop-filter: blur(20px) saturate(150%); -webkit-backdrop-filter: blur(20px) saturate(150%);
}
.hero h1{ margin: 0 0 6px 0; font-size: clamp(1.6rem, 3.4vw, 2.4rem); line-height: 1.15; }
.hero p{ margin: 0; color: var(--muted); font-size: 1.02rem; }
.chips{ display:flex; gap:10px; flex-wrap:wrap; margin-top:18px; }
.chip{
  padding: 6px 14px; border-radius: 999px; font-size: .85rem; font-weight: 600;
  background: var(--glass-strong); border: 1px solid var(--glass-border);
}
.steps{ display:grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin: 8px 0 18px; }
.step{ padding: 18px 20px; border-radius: var(--radius); background: var(--glass);
  border: 1px solid var(--glass-border); box-shadow: var(--glass-shadow);
  backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); }
.step b{ display:block; margin-bottom: 4px; }
.step span{ color: var(--muted); font-size: .92rem; }

@media (prefers-reduced-motion: reduce){ *{ transition: none !important; } }
@media (max-width: 640px){ .hero{ padding: 24px 20px; } }
</style>
"""


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)
    plt.rcParams.update({
        "figure.facecolor": "none", "axes.facecolor": (1, 1, 1, 0.04),
        "savefig.transparent": True,
        "text.color": "#eef1ff", "axes.labelcolor": "#cdd3f5", "axes.titlecolor": "#ffffff",
        "xtick.color": "#aab2d5", "ytick.color": "#aab2d5",
        "axes.edgecolor": (1, 1, 1, 0.25), "grid.color": (1, 1, 1, 0.12),
        "axes.prop_cycle": plt.cycler(color=PALETTE),
        "legend.facecolor": (0.05, 0.07, 0.15, 0.6), "legend.edgecolor": (1, 1, 1, 0.2),
        "legend.labelcolor": "#eef1ff",
        "boxplot.boxprops.color": "#8b7bff", "boxplot.whiskerprops.color": "#aab2d5",
        "boxplot.capprops.color": "#aab2d5", "boxplot.medianprops.color": "#22d3ee",
        "boxplot.flierprops.markeredgecolor": "#f472b6",
        "font.family": "sans-serif",
    })
