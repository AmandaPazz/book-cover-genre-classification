"""Page 3: Interactive error audit, confused-pair exploration, and on-demand Grad-CAM modal."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from app.ui_shared import (
    cached_bundle,
    cached_dashboard,
    get_lang,
    get_project_dirs,
    get_text,
    load_fitted_thumbnail,
    topk_echarts_option,
)
from src.app import CLASSES, format_genre_label
from src.app.analytics import filter_predictions, resolve_cover_path
from src.app.inference import available_candidates, candidate_artifact_dir, predict_cover

lang = get_lang()
txt = get_text()
dirs = get_project_dirs()
cands = available_candidates(dirs.outputs_dir) if dirs.outputs_dir else []

st.caption(txt["errors_sub"])

if dirs.outputs_dir is None:
    st.warning(txt["no_outputs"], icon=":material/warning:")
    st.stop()

dash = cached_dashboard(str(dirs.outputs_dir))
preds_df = dash.get("test_predictions")
if preds_df is None:
    st.warning(txt["no_outputs"], icon=":material/warning:")
    st.stop()

if "err_true" not in st.session_state:
    st.session_state.err_true = "ALL"
if "err_pred" not in st.session_state:
    st.session_state.err_pred = "ALL"
if "err_status" not in st.session_state:
    st.session_state.err_status = "ERRORS"


@st.dialog("Inspeção Grad-CAM" if lang == "pt" else "Grad-CAM inspection", width="large")
def show_gradcam_dialog(row_dict: dict, cover_path_str: str) -> None:
    inspect_cand = "transfer_resnet18" if "transfer_resnet18" in cands else (cands[0] if cands else None)
    if inspect_cand is None:
        st.warning(txt["no_outputs"])
        return

    img = Image.open(cover_path_str).convert("RGB")
    bundle = cached_bundle(inspect_cand, str(candidate_artifact_dir(dirs.outputs_dir, inspect_cand)))
    res = predict_cover(img, bundle, with_gradcam=True, gradcam_alpha=0.45, top_k=3)

    c1, c2 = st.columns(2)
    c1.image(img, caption="Capa original" if lang == "pt" else "Original cover", width="stretch", alt="Selected test book cover")
    if res.gradcam_overlay is not None:
        c2.image(
            res.gradcam_overlay,
            caption=f"Grad-CAM ({format_genre_label(res.predicted_genre, lang)})",
            width="stretch",
            alt=f"Grad-CAM map explaining prediction of {format_genre_label(res.predicted_genre, lang)}",
        )

    st.markdown(
        f"**{'Real' if lang == 'pt' else 'True'}:** {format_genre_label(row_dict['y_true'], lang)} · "
        f"**{'Previsto' if lang == 'pt' else 'Predicted'}:** {format_genre_label(row_dict['y_pred'], lang)} "
        f"({row_dict['confidence']:.1%})"
    )
    opt, _ = topk_echarts_option(res.top_k, lang)
    st.echarts_chart(opt, height=180, alt="Top-3 predicted genres for the inspected test cover")


# Top-5 confused pairs interactive strip
pairs_df = dash.get("confused_pairs")
if pairs_df is not None and not pairs_df.empty:
    with st.container(border=True):
        st.subheader(txt["pairs_heading"], icon=":material/compare_arrows:")
        p_df = pd.DataFrame(
            [
                {
                    "pair": f"{format_genre_label(r['true'], lang)} → {format_genre_label(r['predicted'], lang)}",
                    "count": int(r["count"]),
                }
                for _, r in pairs_df.iloc[::-1].iterrows()
            ]
        )
        pair_opt = {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": 12, "right": 36, "top": 8, "bottom": 8, "containLabel": True},
            "dataset": {"source": p_df},
            "xAxis": {"type": "value"},
            "yAxis": {"type": "category"},
            "series": [
                {
                    "type": "bar",
                    "barMaxWidth": 24,
                    "encode": {"x": "count", "y": "pair"},
                    "label": {"show": True, "position": "right"},
                }
            ],
        }
        st.echarts_chart(
            pair_opt,
            height=210,
            alt="Top-5 confused genre pairs led by horror predicted as fantasy with 29 covers",
        )

        st.caption(txt["pairs_hint"])
        with st.container(horizontal=True):
            for _, pair in pairs_df.iterrows():
                btn_txt = f"{format_genre_label(pair['true'], lang)} → {format_genre_label(pair['predicted'], lang)} ({pair['count']})"
                if st.button(btn_txt, key=f"pair_btn_{pair['true']}_{pair['predicted']}"):
                    st.session_state.err_true = pair["true"]
                    st.session_state.err_pred = pair["predicted"]
                    st.session_state.err_status = "ERRORS"
                    st.rerun()
            if st.button("Limpar filtros" if lang == "pt" else "Reset filters", icon=":material/refresh:", key="btn_reset_err"):
                st.session_state.err_true = "ALL"
                st.session_state.err_pred = "ALL"
                st.session_state.err_status = "ERRORS"
                st.rerun()

# Filter toolbar
with st.container(border=True):
    f1, f2, f3, f4 = st.columns(4, vertical_alignment="bottom")
    genre_opts = ["ALL"] + CLASSES
    all_lbl = "Todos" if lang == "pt" else "All"
    sel_true = f1.selectbox(
        txt["filter_true"],
        genre_opts,
        key="err_true",
        format_func=lambda g: all_lbl if g == "ALL" else format_genre_label(g, lang),
    )
    sel_pred = f2.selectbox(
        txt["filter_pred"],
        genre_opts,
        key="err_pred",
        format_func=lambda g: all_lbl if g == "ALL" else format_genre_label(g, lang),
    )
    status_map = {
        "ALL": txt["status_all"],
        "ERRORS": txt["status_errors"],
        "CORRECT": txt["status_correct"],
        "NEAR_MISS": txt["status_nearmiss"],
    }
    sel_status = f3.selectbox(
        txt["filter_status"],
        list(status_map.keys()),
        key="err_status",
        format_func=lambda k: status_map[k],
    )
    conf_rng = f4.slider(txt["filter_conf"], 0.0, 1.0, (0.0, 1.0), 0.05, key="err_conf_slider")

filtered = filter_predictions(preds_df, sel_true, sel_pred, sel_status, conf_rng)
st.caption(f"{len(filtered)} / {len(preds_df)} {'capas filtradas' if lang == 'pt' else 'matching covers'}")

# Visual cover grid with modal Grad-CAM trigger
if dirs.data_dir is not None and not filtered.empty:
    per_page = 8
    num_pages = max(1, (len(filtered) + per_page - 1) // per_page)
    page_num = 1
    if num_pages > 1:
        with st.container(horizontal_alignment="right"):
            page_num = st.pagination(num_pages, key="err_grid_page")
    start = (page_num - 1) * per_page
    page_slice = filtered.iloc[start : start + per_page]

    grid = st.grid(4, gap="medium")
    for idx, row in page_slice.iterrows():
        c_path = resolve_cover_path(dirs.data_dir, row["image_relpath"])
        with grid.cell():
            with st.container(border=True, height="stretch"):
                if c_path is not None:
                    thumb = load_fitted_thumbnail(str(c_path), size=(200, 300))
                    st.image(
                        thumb,
                        width="stretch",
                        alt=f"Test cover true {format_genre_label(row['y_true'], lang)} predicted {format_genre_label(row['y_pred'], lang)}",
                    )
                if row["correct"]:
                    st.badge("Acerto" if lang == "pt" else "Correct", icon=":material/check_circle:", color="green")
                elif row["in_top3"]:
                    st.badge("Near-miss Top-3", icon=":material/info:", color="orange")
                else:
                    st.badge("Erro" if lang == "pt" else "Error", icon=":material/warning:", color="red")

                st.caption(
                    f"**{'Real' if lang == 'pt' else 'True'}:** {format_genre_label(row['y_true'], lang)}  \n"
                    f"**{'Previsto' if lang == 'pt' else 'Pred'}:** {format_genre_label(row['y_pred'], lang)} ({row['confidence']:.0%})  \n"
                    f"2º {format_genre_label(row['top2_genre'], lang)} ({row['top2_prob']:.0%})"
                )
                st.space("stretch")
                if c_path is not None and cands:
                    if st.button(
                        txt["inspect_btn"],
                        icon=":material/visibility:",
                        key=f"inspect_cam_{start}_{idx}",
                        width="stretch",
                    ):
                        show_gradcam_dialog(row.to_dict(), str(c_path))

# Compact table + pre-rendered Notebook 05 galleries
with st.expander("Tabela de previsões filtradas" if lang == "pt" else "Filtered predictions table", icon=":material/table_chart:"):
    show_cols = ["image_relpath", "y_true", "y_pred", "confidence", "top2_genre", "in_top3", "correct"]
    st.dataframe(
        filtered[show_cols].head(100),
        hide_index=True,
        width="stretch",
        alt="Filtered test predictions sorted by model confidence",
    )

galleries = dash.get("gallery_images", {})
if galleries:
    with st.expander(txt["saved_galleries"], icon=":material/photo_library:", expanded=(dirs.data_dir is None)):
        gal_key = st.selectbox("Galeria" if lang == "pt" else "Gallery", list(galleries.keys()), key="err_gallery_pick")
        st.image(
            str(galleries[gal_key]),
            width="stretch",
            alt=f"Pre-rendered error analysis figure {gal_key}",
        )
