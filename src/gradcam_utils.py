"""Pure-NumPy/PIL/Matplotlib Grad-CAM and letterbox preprocessing utilities."""

from __future__ import annotations

import base64
import io

import matplotlib
import numpy as np
from PIL import Image


def resize_with_pad_pil(
    image: Image.Image,
    target_size: tuple[int, int] = (224, 224),
) -> Image.Image:
    """Resize RGB image preserving aspect ratio and center-pad with black (0, 0, 0).

    Matches `tf.image.resize_with_pad` geometry to prevent rectangular CT scans
    from being stretched into aspect-ratio shortcut artifacts.
    """
    rgb = image.convert("RGB")
    target_w, target_h = target_size
    src_w, src_h = rgb.size
    if src_w == target_w and src_h == target_h:
        return rgb

    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = rgb.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (target_w, target_h), color=(0, 0, 0))
    offset_x = (target_w - new_w) // 2
    offset_y = (target_h - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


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
    unpad_from_square: bool = False,
) -> Image.Image:
    """Colorize a 2D heatmap with matplotlib and resize to (width, height) RGB PIL image.

    When `unpad_from_square=True`, crops away the letterbox padding introduced by
    `resize_with_pad_pil` so Grad-CAM coordinates stay aligned with non-square CT slices.
    """
    norm = normalize_heatmap(heatmap)
    if norm.ndim != 2:
        raise ValueError(f"Expected 2D heatmap, got shape {norm.shape}")

    cmap = matplotlib.colormaps.get_cmap(colormap)
    colored_rgba = cmap(norm)
    colored_rgb = np.uint8(np.clip(colored_rgba[:, :, :3] * 255.0, 0, 255))
    raw_pil = Image.fromarray(colored_rgb, mode="RGB")

    target_w, target_h = size
    if unpad_from_square and target_w != target_h:
        side = max(target_w, target_h)
        sq = raw_pil.resize((side, side), resample=Image.Resampling.BILINEAR)
        ox = (side - target_w) // 2
        oy = (side - target_h) // 2
        return sq.crop((ox, oy, ox + target_w, oy + target_h))

    return raw_pil.resize(size, resample=Image.Resampling.BILINEAR)


def overlay_gradcam(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: str = "jet",
    unpad_from_square: bool = False,
) -> Image.Image:
    """Blend a normalized Grad-CAM heatmap onto a PIL image and return RGB."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be within [0.0, 1.0], got {alpha}")

    rgb_image = image.convert("RGB")
    heatmap_pil = render_heatmap_image(
        heatmap,
        rgb_image.size,
        colormap=colormap,
        unpad_from_square=unpad_from_square,
    )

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
