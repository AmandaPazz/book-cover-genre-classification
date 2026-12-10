"""Page 4: Dataset curation story (mirroring Canva slides) and batch real-photo out-of-domain lab."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from PIL import Image

from app.ui_shared import (
    METHOD_LABELS,
    cached_bundle,
    cached_detector,
    get_lang,
    get_project_dirs,
    get_text,
)
from src.app import format_genre_label
from src.app.analytics import DATASET_FUNNEL, DISCARD_REASONS, SPLIT_SUMMARY
from src.app.detector import detect_book_cover, normalize_image_orientation
from src.app.inference import available_candidates, candidate_artifact_dir, predict_cover

lang = get_lang()
txt = get_text()
dirs = get_project_dirs()
cands = available_candidates(dirs.outputs_dir) if dirs.outputs_dir else []

st.caption(txt["dataset_sub"])

# 4 numbered pipeline cards mirroring Canva Slide 5
st.subheader(txt["steps_heading"], icon=":material/layers:")
steps_meta = (
    [
        ("1 · Metadados pela API", "22.286 obras", "Título, autor, ano (2000–2026) e assuntos na Open Library."),
        ("2 · Filtro single-label", "9.900 obras", "Apenas obras com exatamente 1 dos 9 gêneros (até 1.100/classe)."),
        ("3 · Limpeza e dedup", "9.406 limpas", "494 descartes: baixa resolução, placeholders, MD5 e pHash."),
        ("4 · Split por autor", "9.234 finais", "1.026 por gênero divididos 70/15/15 sem vazamento de autor."),
    ]
    if lang == "pt"
    else [
        ("1 · API metadata", "22,286 works", "Title, author, year (2000–2026), and subjects from Open Library."),
        ("2 · Single-label filter", "9,900 works", "Kept works matching exactly 1 of 9 genres (capped at 1,100/class)."),
        ("3 · Cleaning & dedup", "9,406 clean", "494 discards: low resolution, placeholders, MD5, and pHash."),
        ("4 · Author-grouped split", "9,234 final", "1,026 per genre split 70/15/15 with zero author leakage."),
    ]
)

with st.grid(4):
    for title_s, num_s, desc_s in steps_meta:
        with st.container(border=True, height="stretch"):
            st.caption(title_s)
            st.markdown(f"### {num_s}")
            st.caption(desc_s)

# Funnel + Discards charts side by side
c1, c2 = st.columns(2, gap="medium")
with c1.container(border=True, height="stretch"):
    st.subheader(txt["funnel_heading"], icon=":material/filter_alt:")
    funnel_df = pd.DataFrame(DATASET_FUNNEL)
    funnel_opt = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 12, "right": 16, "top": 24, "bottom": 12, "containLabel": True},
        "dataset": {"source": funnel_df},
        "xAxis": {"type": "category", "axisLabel": {"interval": 0, "rotate": 12}},
        "yAxis": {"type": "value"},
        "series": [
            {
                "type": "bar",
                "barMaxWidth": 42,
                "encode": {"x": "stage", "y": "count"},
                "label": {"show": True, "position": "top"},
            }
        ],
    }
    st.echarts_chart(
        funnel_opt,
        height=300,
        alt="Dataset curation funnel narrowing from 22,286 Open Library works down to 9,234 balanced covers",
    )

with c2.container(border=True, height="stretch"):
    st.subheader(txt["discard_heading"], icon=":material/delete_sweep:")
    disc_df = pd.DataFrame(DISCARD_REASONS).iloc[::-1].reset_index(drop=True)
    disc_opt = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 12, "right": 36, "top": 12, "bottom": 12, "containLabel": True},
        "dataset": {"source": disc_df},
        "xAxis": {"type": "value"},
        "yAxis": {"type": "category"},
        "series": [
            {
                "type": "bar",
                "barMaxWidth": 22,
                "encode": {"x": "count", "y": "reason"},
                "label": {"show": True, "position": "right"},
            }
        ],
    }
    st.echarts_chart(
        disc_opt,
        height=300,
        alt="Breakdown of 494 discarded images led by 375 low-resolution covers",
    )

with st.container(border=True):
    st.subheader(txt["split_heading"], icon=":material/group_work:")
    st.caption(txt["split_caption"])
    st.dataframe(
        pd.DataFrame(SPLIT_SUMMARY),
        hide_index=True,
        width="stretch",
        alt="Train, validation, and test cover counts grouped by author",
    )

# Out-of-domain real-photo batch lab
with st.container(border=True):
    st.subheader(txt["batch_heading"], icon=":material/photo_camera:")
    st.caption(txt["batch_caption"])

    if not cands:
        st.warning(txt["no_outputs"], icon=":material/warning:")
    else:
        batch_files = st.file_uploader(
            txt["batch_upload"],
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key="dataset_batch_real_photos",
        )
        if batch_files:
            model_key = "transfer_resnet18" if "transfer_resnet18" in cands else cands[0]
            bundle = cached_bundle(model_key, str(candidate_artifact_dir(dirs.outputs_dir, model_key)))
            det_model = cached_detector()

            rows = []
            for f in batch_files:
                photo = normalize_image_orientation(Image.open(f))
                raw_pred = predict_cover(photo, bundle, with_gradcam=False, top_k=3)
                det = detect_book_cover(photo, detector=det_model, score_threshold=0.25, use_contour_fallback=True)
                crop_pred = predict_cover(det.cropped, bundle, with_gradcam=False, top_k=3) if det.found else raw_pred
                rows.append(
                    {
                        "file": f.name,
                        "detected": det.found,
                        "method": METHOD_LABELS[lang].get(det.method, det.method),
                        "detector_score": round(det.score, 3),
                        "raw_pred": format_genre_label(raw_pred.predicted_genre, lang),
                        "raw_conf": round(raw_pred.confidence * 100.0, 1),
                        "cropped_pred": format_genre_label(crop_pred.predicted_genre, lang),
                        "cropped_conf": round(crop_pred.confidence * 100.0, 1),
                        "changed": raw_pred.predicted_genre != crop_pred.predicted_genre,
                    }
                )
                with st.expander(
                    f"{f.name} · {format_genre_label(raw_pred.predicted_genre, lang)} ({raw_pred.confidence:.0%}) → "
                    f"{format_genre_label(crop_pred.predicted_genre, lang)} ({crop_pred.confidence:.0%})",
                    icon=":material/image:",
                ):
                    b1, b2 = st.columns(2)
                    b1.image(
                        det.annotated if det.found else photo,
                        caption=METHOD_LABELS[lang].get(det.method, det.method),
                        width="stretch",
                        alt=f"Real book photo {f.name} with detection overlay",
                    )
                    b2.image(
                        det.cropped,
                        caption="Capa recortada" if lang == "pt" else "Cropped cover",
                        width="stretch",
                        alt=f"Cropped cover extracted from {f.name}",
                    )

            res_df = pd.DataFrame(rows)
            st.dataframe(
                res_df,
                hide_index=True,
                width="stretch",
                alt="Comparison of raw versus automatically cropped predictions on real smartphone photos",
            )
            st.download_button(
                "Baixar domain_shift_results.csv" if lang == "pt" else "Download domain_shift_results.csv",
                res_df.to_csv(index=False).encode("utf-8"),
                file_name="domain_shift_results.csv",
                mime="text/csv",
                icon=":material/download:",
            )
