"""Pure-NumPy/PIL/Matplotlib Grad-CAM post-processing utilities."""

from __future__ import annotations

import base64
import io

import matplotlib
import numpy as np
from PIL import Image


def normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """Apply ReLU and safe min-max normalization to [0.0, 1.0].

    Returns an all-zero float32 array when the heatmap is empty or constant
    near zero, preventing division-by-zero NaNs.
    """
    arr = np.asarray(heatmap, dtype=np.float32)
    if arr.size == 0:
        return arr

    # Keep only positive class-discriminative activations per Grad-CAM definition.
    arr = np.maximum(arr, 0.0)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    max_val = float(np.max(arr))
    if max_val <= 1e-8:
        return np.zeros_like(arr, dtype=np.float32)

    min_val = float(np.min(arr))
    denom = max_val - min_val
    if denom <= 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - min_val) / denom).astype(np.float32)


def render_heatmap_image(
    heatmap: np.ndarray,
    size: tuple[int, int],
    colormap: str = "jet",
) -> Image.Image:
    """Colorize a 2D heatmap with matplotlib and resize to (width, height) RGB PIL image."""
    norm = normalize_heatmap(heatmap)
    if norm.ndim != 2:
        raise ValueError(f"Expected 2D heatmap, got shape {norm.shape}")

    cmap = matplotlib.colormaps.get_cmap(colormap)
    colored_rgba = cmap(norm)
    colored_rgb = np.uint8(np.clip(colored_rgba[:, :, :3] * 255.0, 0, 255))
    return Image.fromarray(colored_rgb, mode="RGB").resize(
        size,
        resample=Image.Resampling.BILINEAR,
    )


def overlay_gradcam(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: str = "jet",
) -> Image.Image:
    """Blend a normalized Grad-CAM heatmap onto a PIL image and return RGB."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be within [0.0, 1.0], got {alpha}")

    rgb_image = image.convert("RGB")
    heatmap_pil = render_heatmap_image(heatmap, rgb_image.size, colormap=colormap)

    base_arr = np.asarray(rgb_image, dtype=np.float32)
    heat_arr = np.asarray(heatmap_pil, dtype=np.float32)
    blended = np.clip((1.0 - alpha) * base_arr + alpha * heat_arr, 0, 255).astype(
        np.uint8
    )
    return Image.fromarray(blended, mode="RGB")


def image_to_base64_png(image: Image.Image) -> str:
    """Encode a PIL Image as a base64 PNG string (without data-URI prefix)."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")
