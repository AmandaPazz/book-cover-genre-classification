"""Interactive clickable bookshelf component built with Streamlit Custom Components v2 (CCv2)."""

from __future__ import annotations

import base64
import io
from collections.abc import Callable

import streamlit as st
from PIL import Image

_BOOKSHELF_HTML = """
<div class="shelf-wrap">
  <div id="shelf-grid" class="shelf-grid" role="group" aria-label="Book covers"></div>
  <div class="shelf-ledge" aria-hidden="true"></div>
</div>
"""

_BOOKSHELF_CSS = """
.shelf-wrap {
  width: 100%;
  font-family: var(--st-font, sans-serif);
  padding: 6px 2px 4px 2px;
  box-sizing: border-box;
}
.shelf-grid {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 14px;
  align-items: end;
}
@media (max-width: 780px) {
  .shelf-grid {
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
  }
}
.book-btn {
  appearance: none;
  background: transparent;
  border: 2px solid transparent;
  border-radius: calc(var(--st-base-radius, 10px) * 0.75);
  padding: 4px;
  margin: 0;
  cursor: pointer;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  transition: transform 160ms ease, border-color 160ms ease, box-shadow 160ms ease;
  color: var(--st-text-color, #332C24);
}
.book-btn:hover {
  transform: translateY(-5px);
}
.book-btn:focus-visible {
  outline: 2px solid var(--st-primary-color, #B53D32);
  outline-offset: 2px;
}
.book-btn.selected {
  border-color: var(--st-primary-color, #B53D32);
  background: var(--st-secondary-background-color, #EBE4D7);
  box-shadow: 0 6px 16px rgba(51, 44, 36, 0.14);
  transform: translateY(-3px);
}
.cover-frame {
  width: 100%;
  aspect-ratio: 2 / 3;
  border-radius: calc(var(--st-base-radius, 10px) * 0.55);
  overflow: hidden;
  box-shadow: 0 6px 14px rgba(0, 0, 0, 0.16);
  background: var(--st-secondary-background-color, #EBE4D7);
}
.cover-frame img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.book-caption {
  font-size: 12px;
  font-weight: 500;
  opacity: 0.82;
  letter-spacing: 0.01em;
}
.book-btn.selected .book-caption {
  color: var(--st-primary-color, #B53D32);
  font-weight: 700;
  opacity: 1;
}
.shelf-ledge {
  margin-top: 4px;
  height: 12px;
  width: 100%;
  border-radius: 6px;
  background: var(--st-secondary-background-color, #EBE4D7);
  border: 1px solid var(--st-border-color, #CBBBA2);
  box-shadow: 0 4px 10px rgba(0, 0, 0, 0.08);
}
"""

_BOOKSHELF_JS = """
export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const grid = parentElement.querySelector("#shelf-grid");
  if (!grid) return;

  const items = (data && data.items) || [];
  const selected = data ? data.selected : null;

  grid.innerHTML = "";
  items.forEach((item, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "book-btn" + (selected === idx ? " selected" : "");
    btn.setAttribute("aria-pressed", selected === idx ? "true" : "false");
    btn.setAttribute("aria-label", item.label || ("Book " + (idx + 1)));

    const frame = document.createElement("div");
    frame.className = "cover-frame";

    const img = document.createElement("img");
    img.src = item.src;
    img.alt = item.label || ("Book " + (idx + 1));
    img.loading = "eager";
    frame.appendChild(img);

    const cap = document.createElement("span");
    cap.className = "book-caption";
    cap.textContent = item.label || ("Book " + (idx + 1));

    btn.appendChild(frame);
    btn.appendChild(cap);

    btn.onclick = () => {
      setTriggerValue("picked", idx);
    };

    grid.appendChild(btn);
  });
}
"""

_BOOKSHELF_COMPONENT = st.components.v2.component(
    "clickable_bookshelf",
    html=_BOOKSHELF_HTML,
    css=_BOOKSHELF_CSS,
    js=_BOOKSHELF_JS,
    isolate_styles=True,
)


def image_to_data_url(image: Image.Image, quality: int = 82) -> str:
    """Encode a small RGB PIL thumbnail into an inline JPEG data URL."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def clickable_bookshelf(
    items: list[dict[str, str]],
    *,
    selected: int | None = None,
    key: str = "bookshelf",
    on_picked_change: Callable[[], None] | None = None,
) -> int | None:
    """Render clickable book covers on an editorial shelf and return the newly clicked index (or None)."""
    cb = on_picked_change if on_picked_change is not None else (lambda: None)
    result = _BOOKSHELF_COMPONENT(
        data={"items": items, "selected": selected},
        key=key,
        on_picked_change=cb,
    )
    picked = getattr(result, "picked", None)
    return int(picked) if picked is not None else None
