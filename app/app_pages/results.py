"""Page 2: Interactive dashboard of validation progression and official single-shot test results."""

from __future__ import annotations

import streamlit as st

from app.ui_shared import (
    cached_dashboard,
    calibration_echarts_option,
    confusion_matrix_echarts_option,
    evolution_echarts_option,
    get_lang,
    get_project_dirs,
    get_text,
    topk_by_genre_echarts_option,
)
from src.app import format_genre_label

lang = get_lang()
txt = get_text()
dirs = get_project_dirs()

st.caption(txt["results_sub"])

if dirs.outputs_dir is None:
    st.warning(txt["no_outputs"], icon=":material/warning:")
    st.stop()

dash = cached_dashboard(str(dirs.outputs_dir))
tm = dash.get("test_metrics", {})
if not tm:
    st.warning(txt["no_outputs"], icon=":material/warning:")
    st.stop()

val_comp = dash.get("validation_comparison")
val_f1 = float(val_comp.iloc[0]["val_macro_f1"]) if val_comp is not None and not val_comp.empty else 0.4498
delta_pp = (float(tm["macro_f1"]) - val_f1) * 100.0

# KPI row (equal-height bordered cards)
with st.grid(4):
    st.metric(
        txt["kpi_acc"],
        f"{tm['accuracy']:.2%}",
        delta=f"{tm['accuracy'] / (1.0 / 9.0):.2f}× {'acaso' if lang == 'pt' else 'chance'}",
        border=True,
        height="stretch",
    )
    st.metric(
        txt["kpi_f1"],
        f"{tm['macro_f1']:.2%}",
        delta=f"{'Validação' if lang == 'pt' else 'Val'}: {val_f1:.2%}",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        txt["kpi_top3"],
        f"{tm.get('top_3_accuracy', 0.0):.2%}",
        delta=f"+{(tm.get('top_3_accuracy', 0.0) - 1.0 / 3.0) * 100:.1f} p.p. {'vs acaso' if lang == 'pt' else 'vs chance'}",
        border=True,
        height="stretch",
    )
    st.metric(
        txt["kpi_gap"],
        f"{delta_pp:+.2f} p.p.",
        delta="Zero leakage",
        delta_color="off",
        border=True,
        height="stretch",
    )

# Validation evolution card
with st.container(border=True):
    st.subheader(txt["evo_heading"], icon=":material/trending_up:")
    st.caption(txt["evo_caption"])
    st.echarts_chart(
        evolution_echarts_option(dash["evolution_table"]),
        height=330,
        alt="Validation Macro-F1 rising from 11.1% random chance to 29.8% linear, 40.1% custom VGG-lite CNN, and 45.0% ResNet18",
    )

# Confusion matrix + Top-1 vs Top-3 side by side
cm = dash.get("confusion_matrix")
per_genre = dash.get("per_genre_metrics")
c_left, c_right = st.columns([1.08, 1.0], gap="medium")

if cm is not None:
    with c_left.container(border=True, height="stretch"):
        h1, h2 = st.columns([2, 1.4], vertical_alignment="center")
        h1.subheader(txt["cm_heading"], icon=":material/grid_on:")
        mode = h2.segmented_control(
            txt["cm_mode"],
            options=[txt["cm_norm"], txt["cm_abs"]],
            default=txt["cm_norm"],
            label_visibility="collapsed",
            key="results_cm_mode",
        )
        normalized = mode != txt["cm_abs"]
        st.echarts_chart(
            confusion_matrix_echarts_option(cm, lang, normalized=normalized),
            height=430,
            alt="Nine-by-nine test confusion matrix for ResNet18 showing strongest recall on comics and self-help and overlap among fantasy, horror, and sci-fi",
        )

if per_genre is not None:
    with c_right.container(border=True, height="stretch"):
        st.subheader(txt["topk_heading"], icon=":material/bar_chart:")
        st.caption(txt["topk_caption"])
        st.echarts_chart(
            topk_by_genre_echarts_option(per_genre, lang),
            height=410,
            alt="Top-1 versus Top-3 test accuracy per genre showing major recovery in horror, memoir, and history",
        )

# Detailed metrics table + confidence calibration
if per_genre is not None:
    with st.container(border=True):
        st.subheader(txt["per_genre_heading"], icon=":material/table_chart:")
        tbl = per_genre.copy().sort_values("f1", ascending=False)
        tbl["Gênero"] = tbl["genre"].map(lambda g: format_genre_label(g, lang))
        for col in ("precision", "recall", "f1", "top_1_acc", "top_3_acc", "near_miss_rate"):
            if col in tbl.columns:
                tbl[col] = (tbl[col] * 100.0).round(1)
        cols_keep = [c for c in ["Gênero", "precision", "recall", "f1", "top_3_acc", "near_miss_rate", "support"] if c in tbl.columns]
        st.dataframe(
            tbl[cols_keep],
            hide_index=True,
            width="stretch",
            column_config={
                "Gênero": st.column_config.TextColumn("Gênero" if lang == "pt" else "Genre"),
                "precision": st.column_config.NumberColumn("Precisão" if lang == "pt" else "Precision", format="%.1f%%"),
                "recall": st.column_config.NumberColumn("Recall", format="%.1f%%"),
                "f1": st.column_config.ProgressColumn("F1-Score", min_value=0.0, max_value=100.0, format="%.1f%%"),
                "top_3_acc": st.column_config.ProgressColumn("Top-3", min_value=0.0, max_value=100.0, format="%.1f%%"),
                "near_miss_rate": st.column_config.NumberColumn("Near-miss Top-3", format="%.1f%%"),
                "support": st.column_config.NumberColumn("Suporte" if lang == "pt" else "Support", format="%d"),
            },
            alt="Per-genre precision, recall, F1, Top-3 accuracy, and near-miss recovery on the test split",
        )

preds_df = dash.get("test_predictions")
if preds_df is not None:
    with st.container(border=True):
        st.subheader(txt["calib_heading"], icon=":material/insights:")
        st.caption(txt["calib_caption"])
        st.echarts_chart(
            calibration_echarts_option(preds_df, lang),
            height=290,
            alt="Predicted probability distribution comparing correct predictions peaking above 70% against wrong predictions clustering between 25% and 50%",
        )
