from pathlib import Path
import joblib
import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="PERM Employment Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent


def artifact_path(name):
    original = Path(name)
    downloaded_name = f"{original.stem} (1){original.suffix}"
    for folder in (BASE_DIR / "models", BASE_DIR):
        for filename in (name, downloaded_name):
            candidate = folder / filename
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"Place {name} in models/ or next to app.py.")


st.markdown("""
<style>
:root {
    --navy:#10243A; --navy2:#183B56; --teal:#16A6A1;
    --ink:#182B3D; --muted:#647789; --line:#E3EAF0;
    --canvas:#F3F6FA; --surface:#FFFFFF;
}
.stApp {
    background: radial-gradient(circle at 92% 2%, rgba(22,166,161,.08), transparent 24rem), var(--canvas);
    color:var(--ink);
}
.block-container {max-width:1380px;padding-top:2rem;padding-bottom:3rem;}
h1,h2,h3,h4 {color:var(--navy);letter-spacing:-.025em;}
p,label {color:var(--ink);}
[data-testid="stCaptionContainer"],small {color:var(--muted)!important;}

/* Premium dark navigation */
section[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#10243A 0%,#173B55 100%);
    border-right:1px solid rgba(255,255,255,.08);
}
section[data-testid="stSidebar"] > div {padding-top:1.5rem;}
section[data-testid="stSidebar"] * {color:#F3F8FC;}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background:rgba(255,255,255,.055);
    border:1px solid rgba(255,255,255,.07);
    border-radius:10px;padding:.55rem .7rem;margin:.2rem 0;
    transition:background .18s ease,border .18s ease;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background:rgba(22,166,161,.22);border-color:rgba(105,226,218,.35);
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {color:white;font-weight:800;}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {color:#B8CBD9!important;}

/* Hero banner */
.hero {
    position:relative;overflow:hidden;
    background:linear-gradient(115deg,#10243A 0%,#17445E 62%,#147C7B 100%);
    padding:2rem 2.2rem;border:1px solid rgba(255,255,255,.12);
    border-radius:20px;color:white;margin:.2rem 0 1.6rem;
    box-shadow:0 14px 34px rgba(16,36,58,.14);
}
.hero:after {
    content:"";position:absolute;width:250px;height:250px;right:-65px;top:-120px;
    border:1px solid rgba(255,255,255,.16);border-radius:50%;
    box-shadow:0 0 0 28px rgba(255,255,255,.035),0 0 0 58px rgba(255,255,255,.025);
}
.hero h1 {color:#fff!important;font-size:clamp(1.8rem,3vw,2.55rem);font-weight:800;line-height:1.12;margin:0 0 .55rem;}
.hero p {color:#D8E9F0!important;font-size:1.02rem;margin:0;max-width:760px;}

/* Metric cards */
div[data-testid="stMetric"] {
    background:var(--surface);border:1px solid var(--line);border-radius:16px;
    padding:1.05rem 1.15rem;box-shadow:0 5px 18px rgba(20,43,64,.045);
    transition:transform .18s ease,box-shadow .18s ease;
}
div[data-testid="stMetric"]:hover {transform:translateY(-2px);box-shadow:0 10px 24px rgba(20,43,64,.09);}
div[data-testid="stMetricLabel"] {color:var(--muted)!important;font-size:.84rem;font-weight:650;}
div[data-testid="stMetricValue"] {color:var(--navy)!important;font-weight:800;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius:16px;}

/* Form surfaces and inputs */
[data-testid="stForm"] {
    background:rgba(255,255,255,.9);border:1px solid var(--line);
    border-radius:18px;padding:1.25rem 1.35rem;
    box-shadow:0 8px 24px rgba(20,43,64,.045);
}
.stTextInput input,.stNumberInput input,.stSelectbox [data-baseweb="select"] > div {border-radius:10px;}
