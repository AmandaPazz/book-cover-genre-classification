"""Page 1: Live book cover classification studio with clickable mystery bookshelf, upload, auto-crop, and Grad-CAM."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from app.bookshelf_component import clickable_bookshelf, image_to_data_url
from app.ui_shared import (
    CANDIDATE_LABELS,
    CANDIDATE_SUBTITLES,
    METHOD_LABELS,
    cached_bundle,
    cached_dashboard,
    cached_detector,
    get_lang,
    get_project_dirs,
    get_shelf_samples,
    get_text,
    load_fitted_thumbnail,
    topk_echarts_option,
)
from src.app import CLASSES, format_genre_label
from src.app.analytics import resolve_cover_path
from src.app.detector import apply_manual_crop, detect_book_cover, normalize_image_orientation
from src.app.inference import (
    available_candidates,
    candidate_artifact_dir,
    compare_candidates,
    predict_cover,
)

lang = get_lang()
txt = get_text()
dirs = get_project_dirs()
cands = available_candidates(dirs.outputs_dir) if dirs.outputs_dir else []
dash = cached_dashboard(str(dirs.outputs_dir)) if dirs.outputs_dir else None

st.caption(txt["classify_sub"])

if not cands:
    st.warning(txt["no_outputs"], icon=":material/warning:")
    st.stop()

if "shelf_seed" not in st.session_state:
    st.session_state.shelf_seed = 42
if "shelf_selected_idx" not in st.session_state:
    st.session_state.shelf_selected_idx = None

samples = get_shelf_samples(
    dash["test_predictions"] if dash else None,
    dirs.data_dir,
    seed=st.session_state.shelf_seed,
    count=6,
)


@st.cache_data(show_spinner=False, max_entries=16)
def _build_shelf_items(paths: tuple[str, ...], lang_code: str) -> list[dict[str, str]]:
    prefix = "Livro" if lang_code == "pt" else "Book"
    items: list[dict[str, str]] = []
    for idx, p_str in enumerate(paths):
        thumb = load_fitted_thumbnail(p_str, size=(180, 270))
        items.append({"src": image_to_data_url(thumb), "label": f"{prefix} {idx + 1}"})
    return items


# Top toolbar: 2 clean input modes (Sample shelf | Upload photo) + real-photo toggle + settings popover
source_options = [txt["src_shelf"], txt["src_upload"]] if samples else [txt["src_upload"]]
source_icons = {
    txt["src_shelf"]: ":material/menu_book:",
    txt["src_upload"]: ":material/upload:",
}

with st.container(horizontal=True, vertical_alignment="center"):
    source = st.segmented_control(
        txt["source_label"],
        options=source_options,
        default=source_options[0],
        format_func=lambda opt: f"{source_icons[opt]} {opt}",
        label_visibility="collapsed",
        key="classify_source",
    )
    if source is None:
        source = source_options[0]

    use_detector = st.toggle(
        txt["real_photo_toggle"],
        value=(source == txt["src_upload"]),
        key="classify_real_photo_mode",
        disabled=(source == txt["src_shelf"]),
    )

    with st.popover(txt["advanced_btn"], icon=":material/tune:"):
        default_cand_idx = cands.index("transfer_resnet18") if "transfer_resnet18" in cands else 0
        chosen_cand = st.selectbox(
            txt["model_label"],
            options=cands,
            index=default_cand_idx,
            format_func=lambda c: CANDIDATE_LABELS[lang].get(c, c),
            key="classify_model",
        )
        gradcam_alpha = st.slider(
            txt["gradcam_alpha"],
            min_value=0.0,
            max_value=0.80,
            value=0.45,
            step=0.05,
            key="classify_alpha",
        )
        det_thresh = st.slider(
            txt["coco_thresh"],
            min_value=0.10,
            max_value=0.80,
            value=0.25,
            step=0.05,
            key="classify_det_thresh",
        )
        use_contour = st.toggle(
            txt["contour_toggle"],
            value=True,
            key="classify_use_contour",
        )

raw_image: Image.Image | None = None
sample_truth: str | None = None
image_name: str = ""

# Step 1: Acquire cover image
if source == txt["src_shelf"]:
    with st.container(border=True):
        h_left, h_right = st.columns([4, 1], vertical_alignment="center")
        h_left.caption(txt["shelf_hint"])
        if h_right.button(txt["shelf_shuffle"], icon=":material/shuffle:", width="stretch", key="btn_shuffle_shelf"):
            st.session_state.shelf_seed = int(np.random.default_rng().integers(1, 99999))
            st.session_state.shelf_selected_idx = None
            st.rerun()

        shelf_key = f"bookshelf_{st.session_state.shelf_seed}"

        def _on_shelf_pick() -> None:
            comp_state = st.session_state.get(shelf_key)
            picked = getattr(comp_state, "picked", None)
            if picked is None and isinstance(comp_state, dict):
                picked = comp_state.get("picked")
            if picked is not None and 0 <= int(picked) < len(samples):
                st.session_state.shelf_selected_idx = int(picked)

        shelf_paths = tuple(
            str(p)
            for s in samples
            if (p := resolve_cover_path(dirs.data_dir, s["image_relpath"])) is not None
        )
        shelf_items = _build_shelf_items(shelf_paths, lang)
        picked_idx = clickable_bookshelf(
            shelf_items,
            selected=st.session_state.shelf_selected_idx,
            key=shelf_key,
            on_picked_change=_on_shelf_pick,
        )
        if picked_idx is not None and 0 <= picked_idx < len(samples):
            st.session_state.shelf_selected_idx = picked_idx

        sel_idx = st.session_state.shelf_selected_idx
        if sel_idx is None or sel_idx >= len(samples):
            fallback_prompt = (
                "Clique em uma das capas acima para rodar o modelo e conferir o resultado."
                if lang == "pt"
                else "Click any book cover above to run the classifier and reveal the result."
            )
            st.caption(txt.get("shelf_prompt_pick", fallback_prompt))
            st.stop()

        active = samples[sel_idx]
        active_path = resolve_cover_path(dirs.data_dir, active["image_relpath"])
        if active_path is not None:
            raw_image = normalize_image_orientation(Image.open(active_path))
            sample_truth = active["y_true"]
            image_name = active_path.name

else:
    uploaded = st.file_uploader(
        txt["upload_label"],
        type=["jpg", "jpeg", "png", "webp"],
        key="classify_uploader",
    )
    if uploaded is not None:
        raw_image = normalize_image_orientation(Image.open(uploaded))
        image_name = uploaded.name

if raw_image is None:
    st.stop()

# Step 2: Optional real-photo detection & manual crop override
cover_for_model = raw_image
if source == txt["src_upload"] and use_detector:
    with st.container(border=True):
        with st.spinner("Detecting book cover..."):
            det = detect_book_cover(
                raw_image,
                detector=cached_detector(),
                score_threshold=det_thresh,
                use_contour_fallback=use_contour,
            )

        bar_l, bar_r = st.columns([3, 1], vertical_alignment="center")
        with bar_r:
            with st.popover(txt["crop_btn"], icon=":material/crop:", width="stretch"):
                use_manual = st.toggle(txt["manual_override"], value=False, key="classify_manual_crop")
                m_left = st.slider("Esq. %" if lang == "pt" else "Left %", 0, 45, 0, disabled=not use_manual, key="m_l")
                m_right = st.slider("Dir. %" if lang == "pt" else "Right %", 0, 45, 0, disabled=not use_manual, key="m_r")
                m_top = st.slider("Topo %" if lang == "pt" else "Top %", 0, 45, 0, disabled=not use_manual, key="m_t")
                m_bot = st.slider("Base %" if lang == "pt" else "Bottom %", 0, 45, 0, disabled=not use_manual, key="m_b")
                if use_manual:
                    det = apply_manual_crop(raw_image, m_left, m_right, m_top, m_bot)

        with bar_l:
            method_text = METHOD_LABELS[lang].get(det.method, det.method)
            if det.found:
                badge_color = {"coco": "blue", "contour": "green", "manual": "violet"}.get(det.method, "gray")
                st.badge(f"{method_text} · {det.score:.0%}", icon=":material/check_circle:", color=badge_color)
                cover_for_model = det.cropped
            else:
                st.caption(txt["det_none"])

        if det.found:
            d1, d2 = st.columns(2)
            d1.image(det.annotated, caption=txt["det_original"], width="stretch", alt="Original photo with detected book bounding box")
            d2.image(det.cropped, caption=txt["det_cropped"], width="stretch", alt="Cropped book cover sent to the classifier")

# Step 3: Prediction + interactive Grad-CAM (true dataset genre revealed ONLY after prediction)
art_dir = candidate_artifact_dir(dirs.outputs_dir, chosen_cand)
bundle = cached_bundle(chosen_cand, str(art_dir))
base_res = predict_cover(cover_for_model, bundle, with_gradcam=False, top_k=3)

top3_genres = [g for g, _ in base_res.top_k]
target_genre = base_res.predicted_genre

with st.container(border=True):
    col_visual, col_pred = st.columns([1.15, 1.0], gap="large")

    with col_pred:
        st.subheader(txt["pred_heading"], icon=":material/auto_stories:")
        m1, m2 = st.columns(2)
        m1.metric(
            CANDIDATE_LABELS[lang].get(chosen_cand, chosen_cand),
            format_genre_label(base_res.predicted_genre, lang),
            border=True,
            height="stretch",
        )
        m2.metric(
            "Confiança" if lang == "pt" else "Confidence",
            f"{base_res.confidence:.1%}",
            delta=f"{base_res.elapsed_ms:.0f} ms",
            delta_color="off",
            border=True,
            height="stretch",
        )

        st.markdown(f"**{txt['top3_heading']}**")
        opt_top3, _ = topk_echarts_option(base_res.top_k, lang)
        st.echarts_chart(
            opt_top3,
            height=195,
            alt=f"Top-3 predicted genres led by {format_genre_label(base_res.predicted_genre, lang)} at {base_res.confidence:.0%}",
        )

        # Reveal true genre from the test dataset only after prediction is displayed
        if sample_truth is not None:
            reveal_lbl = "Categoria real no dataset" if lang == "pt" else "True dataset genre"
            truth_name = format_genre_label(sample_truth, lang)
            if sample_truth == base_res.predicted_genre:
                st.success(
                    f"{truth_name} — {'acerto exato no Top-1!' if lang == 'pt' else 'exact Top-1 match!'}",
                    title=reveal_lbl,
                    icon=":material/check_circle:",
                )
            elif sample_truth in top3_genres:
                st.info(
                    f"{truth_name} — {'apareceu entre os Top-3 (near-miss).' if lang == 'pt' else 'recovered inside Top-3 (near-miss).'}",
                    title=reveal_lbl,
                    icon=":material/info:",
                )
            else:
                st.warning(
                    truth_name,
                    title=reveal_lbl,
                    icon=":material/warning:",
                )

        with st.expander(txt["all_probs"], icon=":material/table_chart:"):
            prob_df = pd.DataFrame(
                [
                    {
                        "Gênero" if lang == "pt" else "Genre": format_genre_label(g, lang),
                        "Probabilidade" if lang == "pt" else "Probability": round(p * 100.0, 1),
                    }
                    for g, p in sorted(base_res.probabilities.items(), key=lambda kv: -kv[1])
                ]
            )
            prob_col = "Probabilidade" if lang == "pt" else "Probability"
            st.dataframe(
                prob_df,
                hide_index=True,
                width="stretch",
                column_config={
                    prob_col: st.column_config.ProgressColumn(
                        prob_col,
                        min_value=0.0,
                        max_value=100.0,
                        format="%.1f%%",
                    )
                },
                alt="Predicted probabilities across all nine book genres",
            )

    with col_visual:
        has_cam = bundle.final_model.cam_layer() is not None
        if has_cam:
            chosen_cam_genre = st.segmented_control(
                txt["gradcam_target"],
                options=top3_genres,
                default=top3_genres[0],
                format_func=lambda g: format_genre_label(g, lang),
                key="classify_cam_target",
            )
            if chosen_cam_genre is not None:
                target_genre = chosen_cam_genre

            res_cam = predict_cover(
                cover_for_model,
                bundle,
                with_gradcam=True,
                gradcam_alpha=gradcam_alpha,
                top_k=3,
                target_class_idx=CLASSES.index(target_genre),
            )
            v1, v2 = st.columns(2, gap="small")
            v1.image(
                cover_for_model,
                caption=txt["cover_title"],
                width="stretch",
                alt=f"Analyzed book cover {image_name}",
            )
            if res_cam.gradcam_overlay is not None:
                v2.image(
                    res_cam.gradcam_overlay,
                    caption=f"{txt['gradcam_title']} · {format_genre_label(target_genre, lang)}",
                    width="stretch",
                    alt=f"Grad-CAM attention map highlighting cover regions for {format_genre_label(target_genre, lang)}",
                )
            st.caption(txt["gradcam_caption"])
        else:
            st.image(
                cover_for_model,
                caption=txt["cover_title"],
                width=260,
                alt=f"Analyzed book cover {image_name}",
            )
            st.caption(txt["gradcam_linear_note"])

# Step 4: Side-by-side comparison across all 3 modeling paradigms
if len(cands) > 1:
    st.space("small")
    show_compare = st.toggle(txt["compare_toggle"], value=True, key="classify_compare_toggle")
    if show_compare:
        st.subheader(txt["compare_heading"], icon=":material/compare:")
        bundles = {c: cached_bundle(c, str(candidate_artifact_dir(dirs.outputs_dir, c))) for c in cands}
        comp_results = compare_candidates(cover_for_model, bundles, top_k=3)

        cols = st.columns(len(comp_results))
        for col, item in zip(cols, comp_results):
            with col.container(border=True, height="stretch"):
                st.markdown(f"**{CANDIDATE_LABELS[lang].get(item.candidate, item.candidate)}**")
                st.caption(CANDIDATE_SUBTITLES[lang].get(item.candidate, ""))
                st.metric(
                    label=format_genre_label(item.predicted_genre, lang),
                    value=f"{item.confidence:.1%}",
                    delta=f"{item.elapsed_ms:.0f} ms",
                    delta_color="off",
                )
                for rank, (g, p) in enumerate(item.top_k, start=1):
                    st.caption(f"{rank}. {format_genre_label(g, lang)} — {p:.1%}")
