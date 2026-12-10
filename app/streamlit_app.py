"""Book Cover Genre Studio — Multipage Streamlit entrypoint styled after the TASI Canva deck."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st
import torch

from app.ui_shared import UI_TEXT, get_project_dirs
from src.app.bootstrap import ensure_deploy_assets, get_configured_assets_url
from src.app.inference import available_candidates

st.set_page_config(layout="wide", initial_sidebar_state="expanded")

# Keep CPU thread usage predictable on small cloud containers.
torch.set_num_threads(min(2, os.cpu_count() or 1))

if "ui_lang" not in st.session_state:
    st.session_state.ui_lang = "pt"

dirs = get_project_dirs()
if dirs.outputs_dir is None:
    assets_url = get_configured_assets_url(st.secrets)
    if assets_url and not st.session_state.get("_assets_boot_attempted", False):
        st.session_state._assets_boot_attempted = True
        try:
            with st.status("Preparing trained models and evaluation assets...", expanded=True):
                ensure_deploy_assets(REPO_ROOT, assets_url)
            get_project_dirs.clear()
            st.rerun()
        except Exception as exc:
            st.error(f"Could not download deploy assets from ASSETS_URL: {exc}", icon=":material/error:")
    dirs = get_project_dirs()

cands = available_candidates(dirs.outputs_dir) if dirs.outputs_dir else []

with st.sidebar:
    st.markdown("### Julgando o livro pela capa")
    st.caption("TASI · UESB 2026.2")

    lang_choice = st.segmented_control(
        "Idioma",
        options=["PT", "EN"],
        default="PT" if st.session_state.ui_lang == "pt" else "EN",
        key="sidebar_lang_control",
        label_visibility="collapsed",
        width="stretch",
    )
    if lang_choice is not None:
        st.session_state.ui_lang = lang_choice.lower()

txt = UI_TEXT[st.session_state.ui_lang]

pages = [
    st.Page(
        "app_pages/classify.py",
        title=txt["nav_classify"],
        icon=":material/auto_stories:",
        url_path="classify",
        help=txt["help_classify"],
        default=True,
    ),
    st.Page(
        "app_pages/results.py",
        title=txt["nav_results"],
        icon=":material/analytics:",
        url_path="results",
        help=txt["help_results"],
    ),
    st.Page(
        "app_pages/errors.py",
        title=txt["nav_errors"],
        icon=":material/manage_search:",
        url_path="errors",
        help=txt["help_errors"],
    ),
    st.Page(
        "app_pages/dataset.py",
        title=txt["nav_dataset"],
        icon=":material/science:",
        url_path="dataset",
        help=txt["help_dataset"],
    ),
]

page = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.space("medium")
    if cands:
        st.badge(txt["sidebar_ready"].format(n=len(cands)), icon=":material/check_circle:", color="green")
    else:
        st.badge(txt["sidebar_missing"], icon=":material/warning:", color="orange")
    if dirs.data_dir is not None:
        st.caption("Dataset local · 9.234 capas · 9 gêneros")
    else:
        st.caption("Modo leve · inferência e métricas ativas")

st.title(page.title, icon=page.icon)
page.run()
