"""
Visualization & LabelMe JSON Export Utilities for LUMOS and dataset2024.

Produces:
  1. LabelMe-compatible `.json` files identical in structure to `lumos_vgg16_fpn_dsnt/*.json`
  2. Annotated `*_overlay.png` visualizations showing L1-L4 landmarks and vertebral lines
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from configs.default_config import (
    LANDMARK_BUU_LABELS,
    LANDMARK_NAMES,
    LANDMARK_SHORT_LABELS,
    LINE_NAMES,
    VERTEBRA_COLORS_RGB,
)


def check_out_of_bounds(
    coords_px: np.ndarray, width: int, height: int
) -> List[str]:
    """Return list of landmark names whose predicted coordinates fall outside [0, width) x [0, height)."""
    oob: List[str] = []
    for idx, name in enumerate(LANDMARK_NAMES):
        x, y = float(coords_px[idx, 0]), float(coords_px[idx, 1])
        if x < 0.0 or x >= float(width) or y < 0.0 or y >= float(height):
            oob.append(name)
    return oob


def save_labelme_json(
    output_json_path: Union[str, Path],
    image_filename: str,
    width: int,
    height: int,
    coords_px: np.ndarray,
    arch: str = "efficientnet_b0",
    view: str = "la",
) -> Dict[str, Any]:
    """Save per-image landmark predictions in LabelMe 5.2.1 JSON format matching `lumos_vgg16_fpn_dsnt`."""
    shapes = []
    for idx, label in enumerate(LANDMARK_NAMES):
        x = float(coords_px[idx, 0])
        y = float(coords_px[idx, 1])
        shapes.append(
            {
                "label": label,
                "points": [[x, y]],
                "shape_type": "point",
                "flags": {"model_prediction": True},
            }
        )

    payload = {
        "version": "5.2.1",
        "flags": {
            "model_prediction": True,
            "arch": arch,
            "view": view,
        },
        "shapes": shapes,
        "imagePath": image_filename,
        "imageWidth": int(width),
        "imageHeight": int(height),
    }

    output_json_path = Path(output_json_path)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


def save_overlay_image(
    image_path: Union[str, Path],
    output_overlay_path: Union[str, Path],
    coords_px: np.ndarray,
    gt_coords_px: Optional[np.ndarray] = None,
    draw_endplate_lines: bool = True,
    use_buu_labels: bool = False,
) -> None:
    """Render predicted landmarks (and optional ground-truth points & L1a..L4b lines) onto the image."""
    with Image.open(image_path) as raw_img:
        canvas = raw_img.convert("RGB")

    w, h = canvas.size
    draw = ImageDraw.Draw(canvas)

    # Scale marker radius and line width proportionally to image resolution
    scale_factor = max(w, h) / 2000.0
    radius = max(5, int(round(8 * scale_factor)))
    inner_radius = max(3, int(round(5 * scale_factor)))
    line_width = max(2, int(round(3 * scale_factor)))
    font = ImageFont.load_default()

    # Optionally draw ground-truth landmarks & lines in cyan/yellow dashed style if provided
    if gt_coords_px is not None:
        for line_idx in range(len(LINE_NAMES)):
            i1, i2 = 2 * line_idx, 2 * line_idx + 1
            gx1, gy1 = float(gt_coords_px[i1, 0]), float(gt_coords_px[i1, 1])
            gx2, gy2 = float(gt_coords_px[i2, 0]), float(gt_coords_px[i2, 1])
            if draw_endplate_lines:
                draw.line([(gx1, gy1), (gx2, gy2)], fill=(0, 255, 255), width=max(1, line_width - 1))
            for gx, gy in [(gx1, gy1), (gx2, gy2)]:
                draw.ellipse(
                    [gx - inner_radius, gy - inner_radius, gx + inner_radius, gy + inner_radius],
                    outline=(0, 255, 255),
                    width=2,
                )

    # Draw predicted L1a..L4b endplate lines & keypoints
    for line_idx, line_name in enumerate(LINE_NAMES):
        vert_key = line_name[:2]  # 'L1', 'L2', 'L3', 'L4'
        color = VERTEBRA_COLORS_RGB.get(vert_key, (50, 220, 50))
        i1, i2 = 2 * line_idx, 2 * line_idx + 1
        x1, y1 = float(coords_px[i1, 0]), float(coords_px[i1, 1])
        x2, y2 = float(coords_px[i2, 0]), float(coords_px[i2, 1])

        if draw_endplate_lines:
            draw.line([(x1, y1), (x2, y2)], fill=color, width=line_width)

        for kp_idx in (i1, i2):
            px, py = float(coords_px[kp_idx, 0]), float(coords_px[kp_idx, 1])
            # Outer white ring + inner vertebra-colored circle (matches lumos_vgg16_fpn_dsnt style)
            draw.ellipse(
                [px - radius, py - radius, px + radius, py + radius],
                fill=(255, 255, 255),
                outline=(255, 255, 255),
            )
            draw.ellipse(
                [
                    px - inner_radius,
                    py - inner_radius,
                    px + inner_radius,
                    py + inner_radius,
                ],
                fill=color,
                outline=(255, 255, 255),
            )
            label_txt = (
                LANDMARK_BUU_LABELS[kp_idx]
                if use_buu_labels
                else LANDMARK_SHORT_LABELS[kp_idx]
            )
            draw.text((px + radius + 4, py - radius), label_txt, fill=color, font=font)

    output_overlay_path = Path(output_overlay_path)
    output_overlay_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_overlay_path)
