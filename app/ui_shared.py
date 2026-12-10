"""Shared cached loaders, bilingual copy, and ECharts builders for the multipage Streamlit app."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src.app import CLASSES, ProjectDirs, format_genre_label, resolve_project_dirs
from src.app.analytics import load_dashboard_data, resolve_cover_path
from src.app.detector import load_book_detector
from src.app.inference import load_candidate_bundle

CANDIDATE_LABELS = {
    "pt": {
        "features_linear": "Features manuais + Linear",
        "custom_cnn": "CNN própria (VGG-lite)",
        "transfer_resnet18": "ResNet18 (Transfer learning)",
    },
    "en": {
        "features_linear": "Hand-crafted + Linear",
        "custom_cnn": "Custom CNN (VGG-lite)",
        "transfer_resnet18": "ResNet18 (Transfer learning)",
    },
}

CANDIDATE_SUBTITLES = {
    "pt": {
        "features_linear": "594 atributos (HSV, LBP, HOG)",
        "custom_cnn": "8 convs treinadas do zero",
        "transfer_resnet18": "Modelo campeão · ImageNet + fine-tuning",
    },
    "en": {
        "features_linear": "594 features (HSV, LBP, HOG)",
        "custom_cnn": "8 conv layers trained from scratch",
        "transfer_resnet18": "Champion model · ImageNet fine-tuned",
    },
}

METHOD_LABELS = {
    "pt": {
        "coco": "Faster R-CNN COCO",
        "contour": "Contorno / Fundo (CV clássico)",
        "manual": "Ajuste manual",
        "none": "Imagem inteira",
    },
    "en": {
        "coco": "Faster R-CNN COCO",
        "contour": "Contour / Background (Classical CV)",
        "manual": "Manual crop",
        "none": "Full image",
    },
}

UI_TEXT = {
    "pt": {
        "nav_classify": "Classificar capa",
        "nav_results": "Resultados",
        "nav_errors": "Auditoria de erros",
        "nav_dataset": "Dataset e fotos reais",
        "help_classify": "Teste capas de livros ao vivo pela estante de exemplos ou enviando uma foto, com Grad-CAM e recorte automático.",
        "help_results": "Explore a evolução dos 3 modelos na validação, a matriz de confusão e o ganho do Top-3 no teste.",
        "help_errors": "Filtre acertos, erros e near-misses no conjunto de teste e inspecione cada capa com Grad-CAM.",
        "help_dataset": "Veja o funil de curadoria da Open Library e teste lotes de fotos reais sem recorte vs. com recorte.",
        "sidebar_menu": "MENU",
        "sidebar_ready": "{n} modelos prontos",
        "sidebar_missing": "Sem pesos em outputs/",
        "no_outputs": "Pasta `outputs/` não encontrada. Extraia os arquivos do Google Drive na raiz do projeto para habilitar o app completo.",
        "classify_sub": "Dá para saber o gênero de um livro só pela capa? Escolha um livro da estante ou envie sua própria foto.",
        "source_label": "Como testar",
        "src_shelf": "Estante de exemplos",
        "src_upload": "Enviar foto",
        "shelf_hint": "Clique direto em qualquer capa para classificar — o gênero real só é revelado após a previsão.",
        "shelf_shuffle": "Sortear outra estante",
        "shelf_prompt_pick": "Clique em uma das capas acima para rodar o modelo e conferir o resultado.",
        "upload_label": "Envie uma capa digital ou foto de um livro físico",
        "real_photo_toggle": "Modo foto real (recorte automático)",
        "advanced_btn": "Ajustes",
        "crop_btn": "Ajustar recorte",
        "model_label": "Modelo",
        "gradcam_alpha": "Opacidade do Grad-CAM",
        "coco_thresh": "Limiar Faster R-CNN COCO",
        "contour_toggle": "Usar plano B clássico (Contorno/Fundo)",
        "manual_override": "Ativar recorte manual pelas margens",
        "cover_title": "Capa analisada",
        "gradcam_title": "Mapa Grad-CAM",
        "gradcam_caption": "Tons quentes destacam as regiões da capa que mais pesaram na decisão.",
        "gradcam_target": "Ver Grad-CAM para",
        "gradcam_linear_note": "O modelo linear usa histogramas globais (sem camadas convolucionais), então não possui Grad-CAM.",
        "pred_heading": "Diagnóstico do modelo",
        "top3_heading": "Top-3 gêneros mais prováveis",
        "all_probs": "Ver todas as 9 probabilidades",
        "compare_toggle": "Comparar os 3 paradigmas nesta capa",
        "compare_heading": "Mesma capa nos 3 paradigmas do trabalho",
        "det_original": "Detecção na foto original",
        "det_cropped": "Capa recortada",
        "det_none": "Nenhum livro isolado detectado automaticamente. Usando a imagem inteira — você pode refinar em «Ajustar recorte».",
        "results_sub": "Comparação das 3 abordagens na validação (1.386 capas) e avaliação única da campeã no teste (1.386 capas).",
        "kpi_acc": "Acurácia no teste (Top-1)",
        "kpi_f1": "Macro-F1 no teste",
        "kpi_top3": "Acurácia Top-3 no teste",
        "kpi_gap": "Diferença validação → teste",
        "evo_heading": "Evolução dos modelos na validação",
        "evo_caption": "Escadinha da aleatoriedade (11,1%) até a ResNet18 regularizada (45,0%), incluindo a evolução V1 → V3 da nossa CNN própria.",
        "cm_heading": "Matriz de confusão no teste",
        "cm_mode": "Visualização da matriz",
        "cm_norm": "Normalizada (%)",
        "cm_abs": "Contagens",
        "topk_heading": "Top-1 vs. Top-3 por gênero",
        "topk_caption": "Em 53% dos erros no Top-1, o gênero verdadeiro já está na 2ª ou 3ª posição (ex.: terror sobe de 45% para 83%).",
        "per_genre_heading": "Métricas detalhadas por gênero",
        "calib_heading": "Calibração de confiança (acertos vs. erros)",
        "calib_caption": "Erros concentram-se em probabilidades mais baixas (0,25–0,50); acertos têm pico claro acima de 0,70.",
        "errors_sub": "Auditoria das 1.386 previsões oficiais do teste: pares mais confundidos, near-misses e Grad-CAM sob demanda.",
        "pairs_heading": "Top-5 pares mais confundidos",
        "pairs_hint": "Clique em um par abaixo para filtrar instantaneamente as capas correspondentes:",
        "filter_true": "Gênero verdadeiro",
        "filter_pred": "Gênero previsto",
        "filter_status": "Resultado",
        "filter_conf": "Confiança",
        "status_all": "Todos",
        "status_errors": "Somente erros",
        "status_correct": "Somente acertos",
        "status_nearmiss": "Near-misses (Top-3)",
        "inspect_btn": "Ver Grad-CAM",
        "saved_galleries": "Galerias oficiais salvas (Notebook 05)",
        "dataset_sub": "Curadoria na Open Library (2000–2026), limpeza de 494 capas e laboratório de fotos reais fora de domínio.",
        "steps_heading": "Etapas de construção do dataset",
        "funnel_heading": "Funil de filtragem",
        "discard_heading": "Motivos dos 494 descartes",
        "split_heading": "Divisão 70 / 15 / 15 agrupada por autor",
        "split_caption": "Um mesmo autor nunca aparece no treino e na validação/teste — evitando memorização de séries editoriais.",
        "batch_heading": "Laboratório fora de domínio (fotos reais em lote)",
        "batch_caption": "Envie fotos de livros físicos tiradas pelo celular para comparar a predição sem recorte vs. com recorte híbrido e exportar o CSV para o artigo.",
        "batch_upload": "Selecionar fotos reais de livros (JPG/PNG)",
    },
    "en": {
        "nav_classify": "Classify cover",
        "nav_results": "Results",
        "nav_errors": "Error audit",
        "nav_dataset": "Dataset & real photos",
        "help_classify": "Test book covers live via sample shelf or photo upload with Grad-CAM and automatic cropping.",
        "help_results": "Inspect model progression on validation, the test confusion matrix, and Top-3 recovery.",
        "help_errors": "Filter test predictions by genre, outcome, or confidence and inspect covers with live Grad-CAM.",
        "help_dataset": "Review Open Library dataset curation and run batch out-of-domain real-photo experiments.",
        "sidebar_menu": "MENU",
        "sidebar_ready": "{n} models ready",
        "sidebar_missing": "Missing outputs/",
        "no_outputs": "`outputs/` directory not found. Extract the Google Drive folder at the repository root to unlock all features.",
        "classify_sub": "Can you judge a book's genre from its cover alone? Pick a book from the shelf or upload your own photo.",
        "source_label": "Input mode",
        "src_shelf": "Sample shelf",
        "src_upload": "Upload photo",
        "shelf_hint": "Click directly on any cover to classify it — the true dataset genre is only revealed after prediction.",
        "shelf_shuffle": "Shuffle shelf",
        "shelf_prompt_pick": "Click any book cover above to run the classifier and reveal the result.",
        "upload_label": "Upload a digital cover or real book photo",
        "real_photo_toggle": "Real photo mode (auto-crop)",
        "advanced_btn": "Settings",
        "crop_btn": "Adjust crop",
        "model_label": "Model",
        "gradcam_alpha": "Grad-CAM opacity",
        "coco_thresh": "Faster R-CNN COCO threshold",
        "contour_toggle": "Enable classical CV fallback (Contour/Background)",
        "manual_override": "Override with manual margin crop",
        "cover_title": "Analyzed cover",
        "gradcam_title": "Grad-CAM heatmap",
        "gradcam_caption": "Warmer colors mark the cover regions that contributed most to the prediction.",
        "gradcam_target": "Show Grad-CAM for",
        "gradcam_linear_note": "The linear model uses global hand-crafted histograms (no conv layers), so Grad-CAM is not applicable.",
        "pred_heading": "Model prediction",
        "top3_heading": "Top-3 most likely genres",
        "all_probs": "View all 9 probabilities",
        "compare_toggle": "Compare all 3 paradigms on this cover",
        "compare_heading": "Same cover across all 3 modeling paradigms",
        "det_original": "Detection on original photo",
        "det_cropped": "Cropped cover",
        "det_none": "No standalone book detected automatically. Using the full image — refine anytime via «Adjust crop».",
        "results_sub": "Comparison of all 3 approaches on validation (1,386 covers) and single-shot evaluation on test (1,386 covers).",
        "kpi_acc": "Test accuracy (Top-1)",
        "kpi_f1": "Test Macro-F1",
        "kpi_top3": "Test Top-3 accuracy",
        "kpi_gap": "Validation → Test gap",
        "evo_heading": "Model progression on validation",
        "evo_caption": "Step-by-step gain from random chance (11.1%) to regularized ResNet18 (45.0%), including Custom CNN V1 → V3.",
        "cm_heading": "Test confusion matrix",
        "cm_mode": "Matrix display",
        "cm_norm": "Normalized (%)",
        "cm_abs": "Counts",
        "topk_heading": "Top-1 vs. Top-3 by genre",
        "topk_caption": "In 53% of Top-1 mistakes, the true genre is already ranked 2nd or 3rd (e.g., horror rises from 45% to 83%).",
        "per_genre_heading": "Detailed metrics by genre",
        "calib_heading": "Confidence calibration (correct vs. wrong)",
        "calib_caption": "Errors cluster at lower probabilities (0.25–0.50); correct predictions peak strongly above 0.70.",
        "errors_sub": "Audit of all 1,386 official test predictions: confused pairs, near-misses, and on-demand Grad-CAM.",
        "pairs_heading": "Top-5 most confused pairs",
        "pairs_hint": "Click a pair below to jump straight to those test covers:",
        "filter_true": "True genre",
        "filter_pred": "Predicted genre",
        "filter_status": "Outcome",
        "filter_conf": "Confidence",
        "status_all": "All",
        "status_errors": "Errors only",
        "status_correct": "Correct only",
        "status_nearmiss": "Near-misses (Top-3)",
        "inspect_btn": "Inspect Grad-CAM",
        "saved_galleries": "Saved official galleries (Notebook 05)",
        "dataset_sub": "Open Library curation (2000–2026), 494 cleaned discards, and out-of-domain real-photo lab.",
        "steps_heading": "Dataset construction pipeline",
        "funnel_heading": "Curation funnel",
        "discard_heading": "Breakdown of 494 cleaning discards",
        "split_heading": "Author-grouped 70 / 15 / 15 split",
        "split_caption": "An author never appears in both train and validation/test — preventing series-template leakage.",
        "batch_heading": "Out-of-domain real-photo batch lab",
        "batch_caption": "Upload smartphone photos of physical books to compare raw vs. hybrid-cropped predictions and export CSV for the paper.",
        "batch_upload": "Select real book photos (JPG/PNG)",
    },
}


def get_lang() -> str:
    return st.session_state.get("ui_lang", "pt")


def get_text() -> dict[str, str]:
    return UI_TEXT[get_lang()]


@st.cache_resource(show_spinner=False, max_entries=1)
def get_project_dirs() -> ProjectDirs:
    return resolve_project_dirs(REPO_ROOT)


@st.cache_resource(show_spinner=False, max_entries=4)
def cached_bundle(candidate: str, artifact_dir_str: str):
    return load_candidate_bundle(candidate, artifact_dir_str)


@st.cache_resource(show_spinner=False, max_entries=1)
def cached_detector():
    return load_book_detector()


@st.cache_data(show_spinner=False, max_entries=2)
def cached_dashboard(outputs_dir_str: str) -> dict:
    return load_dashboard_data(outputs_dir_str)


@st.cache_data(show_spinner=False, max_entries=64)
def load_fitted_thumbnail(path_str: str, size: tuple[int, int] = (200, 300)) -> Image.Image:
    """Load and uniformly fit a cover thumbnail to 2:3 ratio so card grids stay aligned."""
    img = Image.open(path_str).convert("RGB")
    return ImageOps.fit(img, size, method=Image.Resampling.BILINEAR)


def get_shelf_samples(preds_df: pd.DataFrame | None, data_dir: Path | None, seed: int = 42, count: int = 6) -> list[dict]:
    """Return a diverse shelf of real test covers (distinct genres, mix of crisp hits and interesting cases)."""
    if preds_df is None or data_dir is None:
        return []
    available = preds_df[preds_df["image_relpath"].map(lambda rel: resolve_cover_path(data_dir, rel) is not None)]
    if available.empty:
        return []

    rng = np.random.default_rng(seed)
    chosen_genres = list(rng.choice(CLASSES, size=min(count, len(CLASSES)), replace=False))
    picks: list[dict] = []
    for i, genre in enumerate(chosen_genres):
        # Mix confident hits (4) and near-miss / tricky covers (2) for compelling demos.
        if i < count - 2:
            pool = available[(available["y_true"] == genre) & (available["correct"])].sort_values(
                "confidence", ascending=False
            ).head(15)
        else:
            pool = available[(available["y_true"] == genre) & (~available["correct"]) & (available["in_top3"])].sort_values(
                "confidence", ascending=False
            ).head(15)
        if pool.empty:
            pool = available[available["y_true"] == genre].head(15)
        if not pool.empty:
            pick_idx = int(rng.integers(0, len(pool)))
            picks.append(pool.iloc[pick_idx].to_dict())
    return picks


def topk_echarts_option(top_k_items: list[tuple[str, float]], lang: str) -> tuple[dict, pd.DataFrame]:
    """Build an ECharts horizontal bar chart for Top-k genre probabilities."""
    df = pd.DataFrame(
        [
            {"genre": format_genre_label(g, lang), "prob": round(p * 100.0, 1)}
            for g, p in reversed(top_k_items)
        ]
    )
    option = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%.1f%%"},
        "grid": {"left": 12, "right": 48, "top": 10, "bottom": 12, "containLabel": True},
        "dataset": {"source": df},
        "xAxis": {"type": "value", "min": 0, "max": 100, "axisLabel": {"formatter": "{value}%"}},
        "yAxis": {"type": "category"},
        "series": [
            {
                "type": "bar",
                "barMaxWidth": 28,
                "encode": {"x": "prob", "y": "genre"},
                "label": {"show": True, "position": "right", "formatter": "{@prob}%"},
            }
        ],
    }
    return option, df


def evolution_echarts_option(evo_df: pd.DataFrame) -> dict:
    """Build an ECharts bar chart showing Validation Macro-F1 progression with chance markLine."""
    df = evo_df.copy()
    df["macro_f1_pct"] = (df["val_macro_f1"] * 100.0).round(1)
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 16, "right": 20, "top": 28, "bottom": 16, "containLabel": True},
        "dataset": {"source": df[["step", "macro_f1_pct", "family"]]},
        "xAxis": {"type": "category", "axisLabel": {"interval": 0, "rotate": 15}},
        "yAxis": {"type": "value", "min": 0, "max": 55, "axisLabel": {"formatter": "{value}%"}},
        "series": [
            {
                "type": "bar",
                "name": "Val Macro-F1",
                "barMaxWidth": 42,
                "encode": {"x": "step", "y": "macro_f1_pct"},
                "label": {"show": True, "position": "top", "formatter": "{@macro_f1_pct}%"},
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "data": [{"yAxis": 11.1, "name": "Acaso (11,1%)"}],
                    "label": {"formatter": "Acaso 11,1%", "position": "insideEndTop"},
                },
            }
        ],
    }


def confusion_matrix_echarts_option(cm: np.ndarray, lang: str, normalized: bool = True) -> dict:
    """Build an interactive ECharts heatmap for the 9x9 test confusion matrix."""
    labels = [format_genre_label(g, lang) for g in CLASSES]
    if normalized:
        row_sums = cm.sum(axis=1, keepdims=True).clip(min=1)
        mat = np.round((cm / row_sums) * 100.0, 1)
        vmax = float(max(65.0, mat.max()))
    else:
        mat = cm
        vmax = float(max(100, int(cm.max())))

    n = len(labels)
    # Reverse Y so row 0 (fantasy) sits at the top, matching standard confusion matrices.
    y_labels = list(reversed(labels))
    data = []
    for r in range(n):
        y_idx = n - 1 - r
        for c in range(n):
            val = float(mat[r, c]) if normalized else int(mat[r, c])
            data.append([c, y_idx, val])

    return {
        "tooltip": {"position": "top"},
        "grid": {"left": 12, "right": 16, "top": 12, "bottom": 56, "containLabel": True},
        "xAxis": {
            "type": "category",
            "data": labels,
            "axisLabel": {"rotate": 32, "interval": 0, "fontSize": 11},
            "splitArea": {"show": True},
        },
        "yAxis": {
            "type": "category",
            "data": y_labels,
            "axisLabel": {"interval": 0, "fontSize": 11},
            "splitArea": {"show": True},
        },
        "visualMap": {
            "min": 0,
            "max": vmax,
            "calculable": False,
            "orient": "horizontal",
            "left": "center",
            "bottom": 0,
            "show": False,
        },
        "series": [
            {
                "name": "Confusion",
                "type": "heatmap",
                "data": data,
                "label": {"show": True, "fontSize": 10},
                "emphasis": {"itemStyle": {"shadowBlur": 6}},
            }
        ],
    }


def topk_by_genre_echarts_option(per_genre: pd.DataFrame, lang: str) -> dict:
    """Build an ECharts grouped horizontal bar chart comparing Top-1 and Top-3 per genre."""
    df = per_genre.copy().sort_values("top_1_acc", ascending=True)
    plot_df = pd.DataFrame(
        {
            "genre": df["genre"].map(lambda g: format_genre_label(g, lang)),
            "Top-1": (df["top_1_acc"] * 100.0).round(1),
            "Top-3": (df["top_3_acc"] * 100.0).round(1),
        }
    )
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 12, "right": 42, "top": 34, "bottom": 12, "containLabel": True},
        "dataset": {"source": plot_df},
        "xAxis": {"type": "value", "min": 0, "max": 100, "axisLabel": {"formatter": "{value}%"}},
        "yAxis": {"type": "category"},
        "series": [
            {
                "type": "bar",
                "name": "Top-1",
                "encode": {"x": "Top-1", "y": "genre"},
                "label": {"show": True, "position": "right", "formatter": "{@Top-1}%", "fontSize": 10},
            },
            {
                "type": "bar",
                "name": "Top-3",
                "encode": {"x": "Top-3", "y": "genre"},
                "label": {"show": True, "position": "right", "formatter": "{@Top-3}%", "fontSize": 10},
            },
        ],
    }


def calibration_echarts_option(preds_df: pd.DataFrame, lang: str) -> dict:
    """Build an ECharts grouped bar histogram comparing confidence distributions for hits vs. errors."""
    bins = np.linspace(0.0, 1.0, 11)
    labels = [f"{int(bins[i]*100)}–{int(bins[i+1]*100)}%" for i in range(len(bins) - 1)]
    right_counts, _ = np.histogram(preds_df.loc[preds_df["correct"], "confidence"], bins=bins)
    wrong_counts, _ = np.histogram(preds_df.loc[~preds_df["correct"], "confidence"], bins=bins)

    col_ok = "Acertos" if lang == "pt" else "Correct"
    col_err = "Erros" if lang == "pt" else "Errors"
    hist_df = pd.DataFrame({"bin": labels, col_ok: right_counts.astype(int), col_err: wrong_counts.astype(int)})
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 12, "right": 16, "top": 34, "bottom": 16, "containLabel": True},
        "dataset": {"source": hist_df},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value"},
        "series": [
            {"type": "bar", "name": col_ok, "encode": {"x": "bin", "y": col_ok}},
            {"type": "bar", "name": col_err, "encode": {"x": "bin", "y": col_err}},
        ],
    }
