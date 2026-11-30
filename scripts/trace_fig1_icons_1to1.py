from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.cluster.vq import kmeans2
from skimage import measure, transform


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(r"C:\Users\hepei\.codex\generated_images\019ef9fd-cb03-7e22-bfdd-0f2467966a97\exec-ca5b6807-832a-400b-bb09-70074ddf9e21.png")
OUT = ROOT / "results" / "figures" / "redesigned_manuscript" / "fig1_vector_icon_pack_1to1"

# Tight boxes in the 1821 x 864 source figure. Labels and surrounding card borders
# are deliberately excluded; the visual symbol itself is retained at source scale.
ICONS = {
    "01_pv": (37, 286, 107, 360),
    "02_wind": (38, 393, 102, 466),
    "03_grid": (40, 495, 100, 570),
    "04_chp": (202, 316, 263, 396),
    "05_heat_pump_boiler": (337, 316, 385, 392),
    "06_battery": (217, 480, 270, 545),
    "07_thermal_storage": (340, 452, 393, 528),
    "08_electric_load": (445, 304, 505, 383),
    "09_heat_load": (445, 452, 505, 536),
    "10_load_increase": (1322, 240, 1386, 324),
    "11_cold_wave": (1417, 238, 1484, 326),
    "12_renewable_drop": (1511, 236, 1588, 327),
    "13_equipment_degradation": (1613, 237, 1691, 328),
    "14_compound_stress": (1714, 237, 1784, 328),
}

# Local raster rectangles (relative to each crop) that contain only a network
# stub entering from outside the icon. They are cleared before tracing.
CLEAN_RECTS = {
    "02_wind": [(54, 35, 64, 65)],
    "03_grid": [(55, 26, 60, 41)],
}

TITLES = {
    "01_pv": "PV",
    "02_wind": "Wind",
    "03_grid": "Grid",
    "04_chp": "CHP",
    "05_heat_pump_boiler": "Heat pump / boiler",
    "06_battery": "Battery",
    "07_thermal_storage": "Thermal storage",
    "08_electric_load": "Electric load",
    "09_heat_load": "Heat load",
    "10_load_increase": "Load increase",
    "11_cold_wave": "Cold wave",
    "12_renewable_drop": "Renewable drop",
    "13_equipment_degradation": "Equipment degradation",
    "14_compound_stress": "Compound stress",
}


def foreground_mask(arr: np.ndarray) -> np.ndarray:
    # Source background is white/off-white. Saturated blue/orange strokes and grey
    # equipment fills remain foreground; faint JPEG-like white variation is removed.
    rgb = arr.astype(np.int32)
    saturation = rgb.max(axis=2) - rgb.min(axis=2)
    brightness = rgb.mean(axis=2)
    background = (brightness > 245) & (saturation < 28)
    return ~background


def trim_crop(crop: Image.Image, pad: int = 3):
    arr = np.asarray(crop.convert("RGB"))
    mask = foreground_mask(arr)
    ys, xs = np.where(mask)
    if not len(xs):
        return crop, (0, 0)
    x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad + 1)
    y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad + 1)
    return crop.crop((x0, y0, x1, y1)), (x0, y0)


def remove_edge_components(crop: Image.Image) -> Image.Image:
    """Remove system buses/card borders entering a tight crop from its boundary."""
    arr = np.asarray(crop.convert("RGB")).copy()
    mask = foreground_mask(arr)
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    edge_labels = np.unique(
        np.concatenate((labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]))
    )
    for lab in edge_labels:
        if lab != 0:
            arr[labels == lab] = 255
    return Image.fromarray(arr, mode="RGB")


def clear_known_stubs(crop: Image.Image, stem: str) -> Image.Image:
    arr = np.asarray(crop.convert("RGB")).copy()
    for x0, y0, x1, y1 in CLEAN_RECTS.get(stem, []):
        arr[y0:y1, x0:x1] = 255
    return Image.fromarray(arr, mode="RGB")


def quantize_foreground(arr: np.ndarray, mask: np.ndarray, k: int = 9):
    pixels = arr[mask].reshape(-1, 3).astype(float)
    # Deterministic subsample avoids weighting antialiased background fringes too much.
    if len(pixels) > 6000:
        idx = np.linspace(0, len(pixels) - 1, 6000).astype(int)
        sample = pixels[idx]
    else:
        sample = pixels
    unique = np.unique(sample.astype(np.uint8), axis=0)
    k = max(1, min(k, len(unique)))
    centers, _ = kmeans2(sample, k, minit="++", iter=60, seed=7)
    centers = np.clip(np.rint(centers), 0, 255).astype(np.uint8)
    dist = ((pixels[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    labels = dist.argmin(axis=1)
    indexed = np.full(mask.shape, -1, dtype=np.int16)
    indexed[mask] = labels
    return centers, indexed


def contour_path(mask: np.ndarray, scale: int = 4) -> str:
    # Antialiased resampling before contour extraction approximates the original
    # raster edge with smooth vector boundaries while retaining small details.
    up = transform.resize(
        mask.astype(float),
        (mask.shape[0] * scale, mask.shape[1] * scale),
        order=3,
        mode="constant",
        anti_aliasing=False,
        preserve_range=True,
    )
    contours = measure.find_contours(up, 0.5, fully_connected="high")
    subpaths = []
    for contour in contours:
        if len(contour) < 5:
            continue
        contour = measure.approximate_polygon(contour, tolerance=0.55)
        if len(contour) < 4:
            continue
        xy = np.column_stack((contour[:, 1] / scale, contour[:, 0] / scale))
        commands = [f"M {xy[0,0]:.2f} {xy[0,1]:.2f}"]
        commands.extend(f"L {x:.2f} {y:.2f}" for x, y in xy[1:])
        commands.append("Z")
        subpaths.append(" ".join(commands))
    return " ".join(subpaths)


def vectorize(crop: Image.Image, title: str) -> str:
    arr = np.asarray(crop.convert("RGB"))
    mask = foreground_mask(arr)
    centers, indexed = quantize_foreground(arr, mask)

    # Draw lighter regions first and dark/saturated details last.
    luminance = 0.2126 * centers[:, 0] + 0.7152 * centers[:, 1] + 0.0722 * centers[:, 2]
    saturation = centers.max(axis=1) - centers.min(axis=1)
    order = sorted(range(len(centers)), key=lambda i: (luminance[i], -saturation[i]), reverse=True)
    paths = []
    for i in order:
        region = indexed == i
        if region.sum() < 2:
            continue
        d = contour_path(region)
        if not d:
            continue
        color = "#{:02X}{:02X}{:02X}".format(*centers[i])
        paths.append(f'<path d="{d}" fill="{color}" fill-rule="evenodd"/>')

    w, h = crop.size
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="title">
  <title id="title">{escape(title)} — vector trace of Fig. 1 source icon</title>
  <g>{''.join(paths)}</g>
</svg>\n'''


def contact_sheet() -> str:
    cell_w, cell_h = 290, 178
    cols = 4
    rows = (len(ICONS) + cols - 1) // cols
    pieces = [
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        '<text x="22" y="27" font-family="Arial,sans-serif" font-size="18" font-weight="bold" fill="#123E8A">Fig. 1 icon trace audit — source crop vs SVG</text>',
        '<text x="22" y="48" font-family="Arial,sans-serif" font-size="12" fill="#596775">Left: source raster crop   Right: traced vector</text>',
    ]
    for i, stem in enumerate(ICONS):
        col, row = i % cols, i // cols
        x, y = 20 + col * cell_w, 65 + row * cell_h
        pieces.append(f'<rect x="{x}" y="{y}" width="270" height="158" rx="8" fill="#FFFFFF" stroke="#CCD5DC"/>')
        pieces.append(f'<text x="{x+135}" y="{y+20}" text-anchor="middle" font-family="Arial,sans-serif" font-size="13" font-weight="bold" fill="#263746">{escape(TITLES[stem])}</text>')
        pieces.append(f'<image href="source_png/{stem}.png" x="{x+20}" y="{y+32}" width="100" height="105" preserveAspectRatio="xMidYMid meet"/>')
        pieces.append(f'<line x1="{x+135}" y1="{y+34}" x2="{x+135}" y2="{y+137}" stroke="#E0E5E9"/>')
        pieces.append(f'<image href="svg/{stem}.svg" x="{x+150}" y="{y+32}" width="100" height="105" preserveAspectRatio="xMidYMid meet"/>')
        pieces.append(f'<text x="{x+70}" y="{y+150}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10" fill="#6D7780">source</text>')
        pieces.append(f'<text x="{x+200}" y="{y+150}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10" fill="#6D7780">SVG</text>')
    width = 20 + cols * cell_w
    height = 65 + rows * cell_h + 10
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">{"".join(pieces)}</svg>\n'


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    svg_dir = OUT / "svg"
    png_dir = OUT / "source_png"
    svg_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)

    source = Image.open(SOURCE).convert("RGB")
    for stem, box in ICONS.items():
        crop, _ = trim_crop(clear_known_stubs(source.crop(box), stem))
        crop.save(png_dir / f"{stem}.png")
        (svg_dir / f"{stem}.svg").write_text(vectorize(crop, TITLES[stem]), encoding="utf-8")

    (OUT / "00_trace_audit.svg").write_text(contact_sheet(), encoding="utf-8")
    (OUT / "README.md").write_text(
        """# Fig. 1 icons — 1:1 vector traces

These SVG files are traced from the actual symbols in `fig1_rectangular_framework.png`.
They are not stylistic redraws. Each SVG retains the source crop's aspect ratio and uses
filled vector paths only; no bitmap is embedded in the SVG.

- `svg/`: 14 independent vector icons.
- `source_png/`: exact raster crops used for tracing and visual comparison.
- `00_trace_audit.svg`: side-by-side source/SVG audit sheet.

Because the source figure is raster-generated, subpixel antialiasing is approximated by
smooth vector boundaries and a compact colour palette. The underlying symbol geometry,
proportions, colour roles and internal details follow the source crop.
""",
        encoding="utf-8",
    )
    print(f"Traced {len(ICONS)} source icons into {svg_dir}")


if __name__ == "__main__":
    main()
