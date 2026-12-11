"""Build a NOAA CNN with illustrative coloured features and channel labels.

Run directly with the project's PyTorch Python environment. PowerPoint is used
in the background to render the same objects that remain editable in the PPTX.
The PNG is a design preview; publication delivery follows author review.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageCms, ImageFont, ImageOps
import xarray as xr


# ==================== USER CONFIGURATION ====================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "shared_assets" / "A_CNN_architecture"
SST_INPUT = PROJECT_ROOT / "Data/Obs/SST/SST_NOAA_1871-2025.nc"
FIRST_INPUT_MONTH = "1997-01"
INPUT_MONTHS = 6
INPUT_LATITUDE_RANGE = (-60, 60)
SST_COLOUR_LIMIT = 2.5
MAP_COLOUR_MAP = "RdBu_r"
COASTLINE_FILE = Path.home() / (
    ".local/share/cartopy/shapefiles/natural_earth/physical/ne_50m_coastline.shp"
)

FIGURE_WIDTH_MM = 165.0
FIGURE_HEIGHT_MM = 50.0
BODY_VERTICAL_SHIFT_MM = -8.0
HEADING_Y_MM = 2.0
SUBHEADING_Y_MM = 6.8
PREDICTION_COUNT_Y_MM = 40.6
PREDICTION_UNITS_Y_MM = 44.3
OUTPUT_DISPLAY_LEADS = (1, 2, None, 17, 18)
OUTPUT_CENTER_X_MM = 158.8
OUTPUT_CENTER_Y_MM = 27.0
OUTPUT_ROW_STEP_MM = 4.3
REDUCED_WIDTH_MM = 140.0
PREVIEW_PPI = 600
MAP_PPI = 900
FONT_FAMILY = "Arial"
FONT_REGULAR_FILE = Path("C:/Windows/Fonts/arial.ttf")
FONT_BOLD_FILE = Path("C:/Windows/Fonts/arialbd.ttf")
STEM = "A_NOAA_CNN_depth_subscript"
PREVIEW_FILE_NAME = "A_NOAA_CNN_depth_subscript_preview.png"
MAP_FILE_PREFIX = "noaa_sst_compact"
SHOW_FEATURE_GRID = False
CONV_CHANNEL_COUNTS = (32, 16, 64)
CHANNEL_LABEL_FONT_PT = 6.0
FEATURE_COLOURED_STAGES = ("conv1", "pool1", "conv2", "pool2")
FEATURE_VIEW_CHANNELS = {"conv1": 0, "pool1": 0, "conv2": 1, "pool2": 1}
FEATURE_COLOUR_STRENGTH = 0.74
FEATURE_CONV_GAINS = (2.0, 3.0)

COLOURS = {
    "ink": "161616",
    "outline": "444444",
    "plane": "DEDEDE",
    "plane_back": "EFEFEF",
    "grid": "C2C2C2",
    "flat": "E8E8E8",
    "teal": "444444",
    "teal_light": "D8D8D8",
    "window": "FFFFFF",
    "pool_window": "B0B0B0",
    "support_line": "6A6A6A",
    "white": "FFFFFF",
}

PROTECTED_FILES = [
    SST_INPUT,
    PROJECT_ROOT / "shared_core" / "models.py",
]
# ============================================================

PT_PER_MM = 72.0 / 25.4
ASSET_DIR = OUTPUT_DIR / "assets"
QA_DIR = OUTPUT_DIR / "qa_depth_subscript"
SCENE: list[dict] = []


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256")
    return digest.hexdigest()


def colour_hex(name: str) -> str:
    return COLOURS.get(name, name)


def add_rect(name, x, y, w, h, fill="plane", stroke="outline", line_pt=0.5):
    SCENE.append(dict(kind="rect", name=name, x=x, y=y, w=w, h=h,
                      fill=colour_hex(fill), stroke=colour_hex(stroke), line_pt=line_pt))


def add_ellipse(name, x, y, w, h, fill="plane", stroke="outline", line_pt=0.5):
    SCENE.append(dict(kind="ellipse", name=name, x=x, y=y, w=w, h=h,
                      fill=colour_hex(fill), stroke=colour_hex(stroke), line_pt=line_pt))


def add_line(name, x1, y1, x2, y2, colour="outline", width=0.5, arrow=False, dashed=False):
    SCENE.append(dict(kind="line", name=name, x1=x1, y1=y1, x2=x2, y2=y2,
                      stroke=colour_hex(colour), line_pt=width, arrow=arrow, dashed=dashed))


def add_text(name, text, x, y, w, h=4.2, size=8.5, bold=False, align="center"):
    SCENE.append(dict(kind="text", name=name, text=text, x=x, y=y,
                      w=w, h=h, font_pt=size, bold=bold, align=align,
                      fill=colour_hex("ink")))


def draw_coastline(ax):
    """Draw only locally available coastlines; do not download a basemap."""
    if not COASTLINE_FILE.is_file():
        raise FileNotFoundError(f"Set COASTLINE_FILE to a local coastline: {COASTLINE_FILE}")
    from cartopy.io import shapereader
    for geometry in shapereader.Reader(str(COASTLINE_FILE)).geometries():
        segments = geometry.geoms if hasattr(geometry, "geoms") else [geometry]
        for segment in segments:
            points = np.asarray(segment.coords)
            longitude = np.mod(points[:, 0], 360.0)
            breaks = np.where(np.abs(np.diff(longitude)) > 180)[0] + 1
            for indices in np.split(np.arange(len(points)), breaks):
                if len(indices) > 1:
                    ax.plot(longitude[indices], points[indices, 1], color="#555555",
                            linewidth=0.3, antialiased=True)


def load_noaa_input_fields():
    """Read the exact six-month NOAA input contract, without changing the file."""
    with xr.open_dataset(SST_INPUT) as dataset:
        start = np.datetime64(FIRST_INPUT_MONTH, "M")
        months = np.arange(start, start + INPUT_MONTHS, dtype="datetime64[M]")
        dates = months.astype("datetime64[ns]")
        fields = dataset["sst"].sel(time=dates).sel(
            lat=slice(*INPUT_LATITUDE_RANGE)
        ).load()
    if fields.shape != (6, 49, 144):
        raise ValueError(f"NOAA figure requires (6,49,144), received {fields.shape}")
    return fields, months


def make_input_maps() -> tuple[list[Path], dict]:
    """Render six real preprocessed fields without a physical-unit colour bar."""
    fields, months = load_noaa_input_fields()

    paths = []
    for index, month in enumerate(months):
        path = ASSET_DIR / f"{MAP_FILE_PREFIX}_{month}.png"
        fig = plt.figure(figsize=(25 / 25.4, (25 / 3) / 25.4), dpi=MAP_PPI)
        ax = fig.add_axes((0, 0, 1, 1))
        ax.pcolormesh(fields.lon, fields.lat,
                      np.ma.masked_invalid(fields.isel(time=index).values),
                      shading="nearest", cmap=MAP_COLOUR_MAP,
                      vmin=-SST_COLOUR_LIMIT, vmax=SST_COLOUR_LIMIT,
                      rasterized=True)
        draw_coastline(ax)
        ax.set(xlim=(0, 360), ylim=INPUT_LATITUDE_RANGE)
        ax.set_axis_off()
        fig.savefig(path, dpi=MAP_PPI, facecolor="white", pad_inches=0)
        plt.close(fig)
        paths.append(path)

    return paths, {
        "file": str(SST_INPUT), "variable": "sst", "dates": [str(m) for m in months],
        "dimensions": ["time/channel", "latitude", "longitude"],
        "shape": list(fields.shape), "latitude": list(INPUT_LATITUDE_RANGE),
        "map_colour_limits": [-SST_COLOUR_LIMIT, SST_COLOUR_LIMIT],
        "map_colour_map": MAP_COLOUR_MAP,
        "map_units": "preprocessed, dimensionless; no Celsius label",
        "map_rendering": "nearest-cell colour; no smoothing; local coastline overlay",
    }


def fixed_demonstration_filters(output_channels, input_channels, kernel_shape):
    """Make explicit smoothing/gradient filters, never trained CNN weights."""
    height, width = kernel_shape
    yy, xx = np.meshgrid(np.linspace(-1, 1, height),
                         np.linspace(-1, 1, width), indexing="ij")
    smooth = np.exp(-1.3 * (xx ** 2 + yy ** 2))
    bases = [smooth, smooth * xx, smooth * yy,
             smooth * (1 - 1.5 * (xx ** 2 + yy ** 2))]
    filters = np.empty((output_channels, input_channels, height, width), dtype=np.float32)
    for output_index in range(output_channels):
        spatial = bases[output_index % len(bases)]
        spatial = spatial / np.abs(spatial).sum()
        channel_index = np.arange(input_channels)
        channel_weights = 1 + 0.25 * np.cos(
            2 * np.pi * (channel_index / input_channels + output_index / output_channels)
        )
        channel_weights = channel_weights / np.abs(channel_weights).sum()
        filters[output_index] = channel_weights[:, None, None] * spatial[None]
    return filters


def make_illustrative_features():
    """Demonstrate spatial transformations; do not impersonate trained activations."""
    import torch
    import torch.nn.functional as functional

    fields, months = load_noaa_input_fields()
    input_array = np.nan_to_num(fields.values, nan=0).astype(np.float32)
    filters1 = fixed_demonstration_filters(CONV_CHANNEL_COUNTS[0], INPUT_MONTHS, (4, 8))
    filters2 = fixed_demonstration_filters(CONV_CHANNEL_COUNTS[1], CONV_CHANNEL_COUNTS[0], (2, 4))
    filters3 = fixed_demonstration_filters(CONV_CHANNEL_COUNTS[2], CONV_CHANNEL_COUNTS[1], (2, 4))
    with torch.no_grad():
        inputs = torch.from_numpy(input_array[None])
        conv1 = torch.tanh(FEATURE_CONV_GAINS[0] * functional.conv2d(
            inputs, torch.from_numpy(filters1), padding="same"))
        pool1 = functional.max_pool2d(conv1, kernel_size=2, stride=2)
        conv2 = torch.tanh(FEATURE_CONV_GAINS[1] * functional.conv2d(
            pool1, torch.from_numpy(filters2), padding="same"))
        pool2 = functional.max_pool2d(conv2, kernel_size=2, stride=2)
    arrays = {name: tensor[0].numpy() for name, tensor in
              [("conv1", conv1), ("pool1", pool1), ("conv2", conv2), ("pool2", pool2)]}
    expected = {"conv1": (32, 49, 144), "pool1": (32, 24, 72),
                "conv2": (16, 24, 72), "pool2": (16, 12, 36)}
    for name, array in arrays.items():
        if array.shape != expected[name]:
            raise ValueError(f"Illustrative tensor shape mismatch: {name}: {array.shape}")

    # One scale within each convolution/pooling pair makes their colour change
    # interpretable. This is an illustration scale, not an activation colour bar.
    limits = {}
    for conv_name, pool_name in [("conv1", "pool1"), ("conv2", "pool2")]:
        channel = FEATURE_VIEW_CHANNELS[conv_name]
        limit = max(float(np.abs(arrays[conv_name][channel]).max()), 1e-6)
        limits[conv_name] = limits[pool_name] = limit

    paths = {}
    for name in FEATURE_COLOURED_STAGES:
        array = arrays[name][FEATURE_VIEW_CHANNELS[name]]
        normalised = (array / limits[name] + 1) / 2
        rgb = plt.get_cmap(MAP_COLOUR_MAP)(normalised)[..., :3]
        rgb = 1 - FEATURE_COLOUR_STRENGTH * (1 - rgb)
        # Input maps put north at the top. PIL's first row is the top, whereas
        # this NOAA tensor stores ascending latitude from south to north.
        if float(fields.lat[0]) < float(fields.lat[-1]):
            rgb = np.flipud(rgb)
        source = Image.fromarray(np.round(rgb * 255).astype("uint8"))
        # Preserve exact cell structure; do not smooth or create invented detail.
        image = source.resize((900, 900), Image.Resampling.NEAREST)
        path = ASSET_DIR / f"illustrative_features_{name}.png"
        image.save(path, dpi=(MAP_PPI, MAP_PPI))
        paths[name] = path

    np.savez_compressed(ASSET_DIR / "illustrative_feature_tensors.npz",
                        **arrays, conv1_filters=filters1, conv2_filters=filters2,
                        conv3_filters=filters3)
    record = {
        "status": "illustrative fixed-filter transformations, not trained model activations",
        "input_dates": [str(month) for month in months],
        "input_channels": "all six months; missing inputs replaced by zero",
        "filters": "fixed analytic smoothing/gradient bases; no trained weights or biases",
        "convolution_padding": "PyTorch same, including asymmetric padding for even kernels",
        "activation": "Tanh", "pooling": "exact per-channel2x2 maximum, stride2",
        "gains": list(FEATURE_CONV_GAINS),
        "tensor_shapes": {name: list(array.shape) for name, array in arrays.items()},
        "filter_tensor_shapes": {"conv1": list(filters1.shape), "conv2": list(filters2.shape),
                                 "conv3": list(filters3.shape)},
        "representative_channels_zero_based": FEATURE_VIEW_CHANNELS,
        "display_limits": limits, "colour_strength": FEATURE_COLOUR_STRENGTH,
        "rendering": "nearest-cell colour, muted toward white; ascending latitude displayed upward; no coastlines",
        "interpretation": "no feature-learning, attribution or forecast-skill inference",
    }
    (QA_DIR / "illustrative_feature_provenance.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths, record


def add_feature_stack(name, x, y, w, h, sheets, texture_path=None, step=0.65):
    """Draw native planes and optional explicitly illustrative feature textures."""
    for index in reversed(range(sheets)):
        add_rect(f"{name}-plane-{index}", x + step * index, y - step * index,
                 w, h, fill="plane" if index == 0 else "plane_back")
    if texture_path is not None:
        SCENE.append(dict(kind="image", name=f"{name}-illustrative-texture",
                          path=str(texture_path), x=x + 0.13, y=y + 0.13,
                          w=w - 0.26, h=h - 0.26,
                          role="illustrative-feature",
                          alt_text="Illustrative feature texture from fixed demonstration filters; not a trained CNN activation."))
    if not SHOW_FEATURE_GRID:
        return
    for column in range(1, 6):
        gx = x + w * column / 6
        add_line(f"{name}-grid-x-{column}", gx, y, gx, y + h, "grid", 0.3)
    for row in range(1, 5):
        gy = y + h * row / 5
        add_line(f"{name}-grid-y-{row}", x, gy, x + w, gy, "grid", 0.3)


def add_kernel_mapping(name, source_window, target_cell, pooling=False):
    """Connect a spatial support window to one schematic output cell.

    The lines depict receptive-field geometry, rather than extra network edges.
    Convolution windows span all input channels; pooling is per channel.
    """
    x, y, w, h = source_window
    tx, ty, tw, th = target_cell
    add_line(f"{name}-support-top", x + w, y, tx, ty,
             "support_line", width=0.4)
    add_line(f"{name}-support-bottom", x + w, y + h, tx, ty + th,
             "support_line", width=0.4)
    add_rect(f"{name}-window", x, y, w, h,
             fill="pool_window" if pooling else "window", stroke="ink", line_pt=0.75)
    if pooling:
        inset = 0.15
        cell_width, cell_height = (w - 2 * inset) / 2, (h - 2 * inset) / 2
        shades = (("EEEEEE", "BFBFBF"), ("969696", "5F5F5F"))
        for row in range(2):
            for column in range(2):
                shade = shades[row][column]
                add_rect(f"{name}-window-cell-{row}-{column}",
                         x + inset + column * cell_width,
                         y + inset + row * cell_height,
                         cell_width, cell_height, fill=shade, stroke=shade, line_pt=0.25)
                SCENE[-1].update(role="pooling-window-cell", row=row, column=column)
        add_line(f"{name}-window-grid-vertical", x + w / 2, y + inset,
                 x + w / 2, y + h - inset, "ink", width=0.35)
        add_line(f"{name}-window-grid-horizontal", x + inset, y + h / 2,
                 x + w - inset, y + h / 2, "ink", width=0.35)
    add_rect(f"{name}-output-cell", tx, ty, tw, th,
             fill="pool_window", stroke="ink", line_pt=0.55)


def add_pool_window_label(name, source_window):
    """Centre transparent size text directly below its source-side window."""
    x, y, width, height = source_window
    label_x = x + width / 2 - 4.8 / 2
    label_y = y + height + 0.05
    add_text(f"{name}-window-size", "2×2", label_x, label_y, 4.8,
             h=2.4, size=5.5)
    SCENE[-1].update(role="pool-window-label", target_window=f"{name}-kernel-window",
                     label_placement="centred immediately below source pooling window")


def add_spatial_dimensions(name, x, y, w, h, height, width):
    """Bracket both spatial dimensions, with numbers beside their own axes."""
    bracket_x = x - 0.7
    add_line(f"{name}-latitude-axis", bracket_x, y, bracket_x, y + h, width=0.3)
    for edge, yy in [("top", y), ("bottom", y + h)]:
        add_line(f"{name}-latitude-tick-{edge}", bracket_x - 0.35, yy,
                 bracket_x + 0.35, yy, width=0.3)
    # Feature connections cross the lower part of the left edge. Keep their
    # dimension numbers near the upper endpoint, with no opaque backplate.
    label_y = y + h / 2 - 1.5 if name == "input" else y - 0.5
    if name in {"conv1", "pool2"}:
        label_y -= 1.0
    elif name == "conv3":
        label_y -= 2.0  # Clear the lowered filter title immediately to its left.
    label_x = max(0.1, x - (4.1 if name == "input" else 4.6))
    add_text(f"{name}-latitude", str(height), label_x,
             label_y, 2.8, h=3, size=6.5)
    bracket_y = y + h + 0.7
    add_line(f"{name}-longitude-axis", x, bracket_y, x + w, bracket_y, width=0.3)
    for edge, xx in [("left", x), ("right", x + w)]:
        add_line(f"{name}-longitude-tick-{edge}", xx, bracket_y - 0.35,
                 xx, bracket_y + 0.35, width=0.3)
    add_text(f"{name}-longitude", str(width), x + w / 2 - 4,
             y + h + 1.2, 8, h=3, size=7)


def add_channel_depth(name, x, y, w, h, sheets, symbol, text_x, text_y, text_width=4.5):
    """Bracket the front-to-back axis; M is a depth dimension, not a headline."""
    depth = 0.65 * (sheets - 1)
    ax, ay = x + w + 0.6, y + h + 0.6
    bx, by = ax + depth, ay - depth
    add_line(f"{name}-depth-axis", ax, ay, bx, by, width=0.4)
    for edge, xx, yy in [("front", ax, ay), ("back", bx, by)]:
        add_line(f"{name}-depth-tick-{edge}", xx - 0.3, yy - 0.3,
                 xx + 0.3, yy + 0.3, width=0.4)
    add_text(f"{name}-depth-symbol", symbol, text_x, text_y, text_width,
             h=5.4, size=CHANNEL_LABEL_FONT_PT, bold=False)
    SCENE[-1].update(role="channel-count-label", subscript_positions=[2],
                     subscript_font_scale=2 / 3, subscript_baseline_offset=-0.25)


def add_filter_volume(name, x, y, width, input_channels, output_channels,
                      kernel_shape, output_index, shown_slices):
    """Draw one complete filter volume, with a native coloured spatial grid."""
    kh, kw = kernel_shape
    height = width * kh / kw
    step = 0.22 if shown_slices == 6 else 0.25
    for layer in reversed(range(shown_slices)):
        add_rect(f"{name}-slice-{layer}", x + layer * step, y - layer * step,
                 width, height, fill="plane_back", line_pt=0.35)
    weights = fixed_demonstration_filters(output_channels, input_channels, kernel_shape)
    front = weights[output_index, 0]
    scale = max(float(np.abs(front).max()), 1e-9)
    colours = plt.get_cmap(MAP_COLOUR_MAP)((front / scale + 1) / 2)[..., :3]
    colours = 1 - 0.8 * (1 - colours)
    for row in range(kh):
        for column in range(kw):
            rgb = colours[row, column]
            fill = "".join(f"{int(round(value * 255)):02X}" for value in rgb)
            add_rect(f"{name}-weight-{row}-{column}",
                     x + column * width / kw, y + row * height / kh,
                     width / kw, height / kh, fill=fill, stroke="white", line_pt=0.25)
            SCENE[-1].update(role="illustrative-filter-weight",
                             input_channels=input_channels, output_channels=output_channels,
                             kernel_height=kh, kernel_width=kw)
    # A border without a filled interior keeps every kernel cell editable.
    for edge, points in {
        "top": (x, y, x + width, y), "bottom": (x, y + height, x + width, y + height),
        "left": (x, y, x, y + height), "right": (x + width, y, x + width, y + height),
    }.items():
        add_line(f"{name}-border-{edge}", *points, colour="ink", width=0.45)
    return x, y, width, height


def connect_filter_volume(name, source_window, filter_front, target_cell):
    """Route a source patch through a filter volume to an output feature cell."""
    x, y, w, h = source_window
    fx, fy, fw, fh = filter_front
    tx, ty, tw, th = target_cell
    for edge, sy, fsy, fty, target_y in [
        ("top", y, fy, fy, ty), ("bottom", y + h, fy + fh, fy + fh, ty + th),
    ]:
        add_line(f"{name}-input-{edge}", x + w, sy, fx, fsy,
                 "support_line", width=0.35, dashed=True)
        add_line(f"{name}-output-{edge}", fx + fw, fty, tx, target_y,
                 "support_line", width=0.35, dashed=True)
    add_rect(f"{name}-source-window", x, y, w, h,
             fill="window", stroke="ink", line_pt=0.65)
    add_rect(f"{name}-output-cell", tx, ty, tw, th,
             fill="pool_window", stroke="ink", line_pt=0.5)


def add_forecast_output():
    """Show forecast leads directly inside a centred representative vector."""
    center_x = OUTPUT_CENTER_X_MM
    center_y = OUTPUT_CENTER_Y_MM - BODY_VERTICAL_SHIFT_MM
    add_text("output-heading", "Output", center_x - 5.5, 5.5, 11, size=8, bold=True)
    add_text("output-variable", "Niño 3.4", center_x - 6, 11.4, 12, size=6.8)
    row_midpoint = (len(OUTPUT_DISPLAY_LEADS) - 1) / 2
    for row_index, lead in enumerate(OUTPUT_DISPLAY_LEADS):
        row_y = center_y + (row_index - row_midpoint) * OUTPUT_ROW_STEP_MM
        if lead is None:
            for dot_index, offset in enumerate((-0.65, 0, 0.65)):
                add_ellipse(f"output-ellipsis-{dot_index}", center_x - 0.16,
                            row_y + offset - 0.16, 0.32, 0.32,
                            fill="outline", line_pt=0.25)
            continue
        add_rect(f"output-lead-{lead:02d}", center_x - 5.2, row_y - 1.7,
                 10.4, 3.4, fill="plane_back", line_pt=0.5)
        SCENE[-1].update(role="forecast-lead-node", lead_month=lead)
        add_text(f"output-lead-label-{lead:02d}", f"T+{lead}",
                 center_x - 5.2, row_y - 1.7, 10.4, h=3.4, size=7)
    add_text("output-count", "18", center_x - 5.5, 49, 11, size=8)
    add_text("output-units", "leads", center_x - 5.5, 53.5, 11, size=6.7)


def build_scene(map_paths, feature_paths=None):
    """Use plane stacks and depth brackets, plus separate filter-volume grids."""
    SCENE.clear()
    feature_paths = feature_paths or {}
    input_center_x = (4.7 + 4.7 + 5 * 0.85 + 18) / 2
    add_text("input-heading", "NOAA SST", input_center_x - 12, 5.5, 24, bold=True, size=9)
    add_text("input-subheading", "6 monthly SST fields", input_center_x - 14,
             11.4, 28, size=7)
    # This count describes the six observed input maps, not a filter bank.
    add_line("input-count-leader", input_center_x, 19.4, input_center_x, 21.0,
             "support_line", width=0.3)
    for month_index, path in enumerate(map_paths):
        offset = 5 - month_index
        x, y, w, h = 4.7 + offset * 0.85, 33.5 - offset * 2.4, 18, 6
        add_rect(f"input-map-border-{month_index}", x - 0.12, y - 0.12,
                 w + 0.24, h + 0.24, fill="white", line_pt=0.5)
        SCENE.append(dict(kind="image", name=f"input-map-{month_index}",
                          path=str(path), x=x, y=y, w=w, h=h))
    add_spatial_dimensions("input", 4.7, 33.5, 18, 6, 49, 144)
    add_text("input-time", "T−5, …, T", 0.5, 45.5, 24, size=7.4)

    stages = [
        dict(name="conv1", title="Conv 1", center=45, label_w=17, x=38, y=26,
             w=12, h=12, sheets=6, latitude=49, longitude=144),
        dict(name="pool1", title="MaxPool", center=64, label_w=15, x=59, y=29,
             w=8.5, h=8.5, sheets=6, latitude=24, longitude=72),
        dict(name="conv2", title="Conv 2", center=86, label_w=14, x=81, y=29,
             w=8.5, h=8.5, sheets=4, latitude=24, longitude=72),
        dict(name="pool2", title="MaxPool", center=100.5, label_w=13, x=97, y=31,
             w=6, h=6, sheets=4, latitude=12, longitude=36),
        dict(name="conv3", title="Conv 3", center=120, label_w=13, x=115, y=31,
             w=6, h=6, sheets=8, latitude=12, longitude=36),
    ]
    for stage in stages:
        add_text(f"{stage['name']}-heading", stage["title"], stage["center"] - stage["label_w"] / 2,
                 5.5, stage["label_w"], size=8.2 if stage["name"].startswith("conv") else 7.5, bold=True)
        add_feature_stack(stage["name"], stage["x"], stage["y"], stage["w"], stage["h"],
                          stage["sheets"], feature_paths.get(stage["name"]))
        add_spatial_dimensions(stage["name"], stage["x"], stage["y"], stage["w"], stage["h"],
                               stage["latitude"], stage["longitude"])

    add_channel_depth("conv1", 38, 26, 12, 12, 6,
                      f"M1\n={CONV_CHANNEL_COUNTS[0]}", 53.2, 35.0)
    add_channel_depth("conv2", 81, 29, 8.5, 8.5, 4,
                      f"M2\n={CONV_CHANNEL_COUNTS[1]}", 91.4, 35.6)
    add_channel_depth("conv3", 115, 31, 6, 6, 8,
                      f"M3\n={CONV_CHANNEL_COUNTS[2]}", 126.25, 33.35, text_width=4.4)

    filters = [
        ("filter1", 27.4, 34, 5.2, 6, 32, (4, 8), 0, 6),
        ("filter2", 72.6, 35.3, 3.2, 32, 16, (2, 4), 1, 3),
        ("filter3", 107, 35.3, 3.2, 16, 64, (2, 4), 1, 3),
    ]
    fronts = {args[0]: add_filter_volume(*args) for args in filters}
    filter_heading_y = {"filter1": 27.8, "filter2": 31.5, "filter3": 31.5}
    for name, x, y, width, input_channels, output_channels, kernel_shape, output_index, shown_slices in filters:
        slice_step = 0.22 if shown_slices == 6 else 0.25
        group_center_x = x + (width + (shown_slices - 1) * slice_step) / 2
        label_width = 8.0
        label_x = group_center_x - label_width / 2
        kernel_height, kernel_width = kernel_shape
        front_height = width * kernel_height / kernel_width
        add_text(f"{name}-heading", "filter", label_x,
                 filter_heading_y[name], label_width, h=3, size=6.5)
        SCENE[-1].update(role="filter-label", target_center_x=group_center_x)
        add_text(f"{name}-spatial-size", f"{kernel_height}×{kernel_width}",
                 label_x, y + front_height + 1.1, label_width, h=3,
                 size=6.5 if name == "filter1" else 6.2)
        SCENE[-1].update(role="filter-label", target_center_x=group_center_x)

    connect_filter_volume("conv1-filter", (17, 35, 2.8, 1.4), fronts["filter1"], (38.9, 34.4, 0.8, 0.8))
    connect_filter_volume("conv2-filter", (64.1, 33, 2.7, 1.35), fronts["filter2"], (81.8, 34.6, 0.75, 0.75))
    connect_filter_volume("conv3-filter", (100.4, 33, 2.1, 1.05), fronts["filter3"], (115.6, 34.5, 0.7, 0.7))
    pool1_window = (46.6, 32.4, 2.6, 2.6)
    pool2_window = (86.6, 32.6, 2.4, 2.4)
    add_kernel_mapping("pool1-kernel", pool1_window, (59.7, 33.8, 0.75, 0.75), pooling=True)
    add_kernel_mapping("pool2-kernel", pool2_window, (97.4, 33.7, 0.7, 0.7), pooling=True)
    add_pool_window_label("pool1", pool1_window)
    add_pool_window_label("pool2", pool2_window)

    add_text("flatten-heading", "Flatten", 127, 5.5, 12, size=7.7, bold=True)
    add_rect("flatten-frame", 131, 25, 3.8, 22, fill="white", line_pt=0.6)
    for index in range(10):
        add_rect(f"flatten-entry-{index}", 131.6, 26.1 + index * 2.05,
                 2.6, 0.85, fill="flat", line_pt=0.3)
    add_text("flatten-count", "27,648", 126.8, 49, 13, size=7.6)
    add_text("flatten-units", "features", 126.8, 53.5, 13, size=6.7)
    add_text("dense-heading", "FC", 140.5, 5.5, 10, size=8.3, bold=True)
    dense_center_y = OUTPUT_CENTER_Y_MM - BODY_VERTICAL_SHIFT_MM
    for index in range(7):
        node_center_y = dense_center_y + (index - 3) * 3.05
        if index == 3:
            for dot_index, offset in enumerate((-0.65, 0, 0.65)):
                add_ellipse(f"dense-ellipsis-{dot_index}", 145.5 - 0.16,
                            dense_center_y + offset - 0.16, 0.32, 0.32,
                            fill="outline", line_pt=0.25)
            continue
        add_ellipse(f"dense-node-{index}", 144.4, node_center_y - 1.1,
                    2.2, 2.2, fill="outline", line_pt=0.4)
        SCENE[-1].update(role="representative-dense-unit")
    add_text("dense-count", "512", 140.5, 49, 10, size=8)
    add_text("dense-units", "units", 140.5, 53.5, 10, size=6.7)
    add_forecast_output()
    add_line("flatten-support-top", 121, 31, 131, 25, "support_line", 0.4)
    add_line("flatten-support-bottom", 121, 37, 131, 47, "support_line", 0.4)
    add_line("flatten-dense", 136, 35, 143.1, 35, "ink", width=0.65, arrow=True)
    add_line("dense-output", 147.6, 35, 152.3, 35, "ink", width=0.65, arrow=True)
    compact_vertical_layout()


def compact_vertical_layout():
    """Close the title/body gap and trim margins without scaling editable art."""
    prediction_counts = {"flatten-count", "dense-count", "output-count"}
    prediction_units = {"flatten-units", "dense-units", "output-units"}
    for item in SCENE:
        if item["kind"] == "line":
            item["y1"] += BODY_VERTICAL_SHIFT_MM
            item["y2"] += BODY_VERTICAL_SHIFT_MM
            continue
        item["y"] += BODY_VERTICAL_SHIFT_MM
        if item["name"].endswith("-heading") and not item["name"].startswith("filter"):
            item["y"] = HEADING_Y_MM
        elif item["name"] in {"input-subheading", "output-variable"}:
            item["y"] = SUBHEADING_Y_MM
        elif item["name"] in prediction_counts:
            item["y"], item["h"] = PREDICTION_COUNT_Y_MM, 3.6
        elif item["name"] in prediction_units:
            item["y"], item["h"] = PREDICTION_UNITS_Y_MM, 3.0


def write_svg():
    """Keep a vector companion with live text and embedded map assets."""
    svg_ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", svg_ns)
    root = ET.Element(f"{{{svg_ns}}}svg", {
        "width": f"{FIGURE_WIDTH_MM}mm", "height": f"{FIGURE_HEIGHT_MM}mm",
        "viewBox": f"0 0 {FIGURE_WIDTH_MM * PT_PER_MM} {FIGURE_HEIGHT_MM * PT_PER_MM}",
    })
    defs = ET.SubElement(root, "defs")
    marker = ET.SubElement(defs, "marker", {
        "id": "arrow", "viewBox": "0 0 6 6", "refX": "5.5", "refY": "3",
        "markerWidth": "5", "markerHeight": "5", "orient": "auto",
    })
    ET.SubElement(marker, "path", {"d": "M 0 0 L 6 3 L 0 6 Z", "fill": "#" + colour_hex("ink")})
    ET.SubElement(root, "rect", {"width": "100%", "height": "100%", "fill": "white"})
    for item in SCENE:
        attrs = {"id": item["name"]}
        if item["kind"] in {"rect", "image"}:
            attrs.update({key: str(item[key] * PT_PER_MM) for key in ["x", "y", "w", "h"]})
            attrs["width"], attrs["height"] = attrs.pop("w"), attrs.pop("h")
            if item["kind"] == "image":
                attrs["href"] = "data:image/png;base64," + base64.b64encode(
                    Path(item["path"]).read_bytes()).decode("ascii")
                ET.SubElement(root, "image", attrs)
                continue
        elif item["kind"] == "ellipse":
            attrs.update(cx=str((item["x"] + item["w"] / 2) * PT_PER_MM),
                         cy=str((item["y"] + item["h"] / 2) * PT_PER_MM),
                         rx=str(item["w"] / 2 * PT_PER_MM),
                         ry=str(item["h"] / 2 * PT_PER_MM))
        elif item["kind"] == "line":
            attrs.update({key: str(item[key] * PT_PER_MM) for key in ["x1", "y1", "x2", "y2"]})
            if item["arrow"]:
                attrs["marker-end"] = "url(#arrow)"
            if item.get("dashed"):
                attrs["stroke-dasharray"] = "2 1.5"
        elif item["kind"] == "text":
            anchors = {"left": (0, "start"), "center": (0.5, "middle"), "right": (1, "end")}
            factor, anchor = anchors[item["align"]]
            attrs.update(x=str((item["x"] + item["w"] * factor) * PT_PER_MM),
                         y=str((item["y"] + item["h"] / 2) * PT_PER_MM),
                         **{"text-anchor": anchor, "dominant-baseline": "central",
                            "font-family": FONT_FAMILY, "font-size": str(item["font_pt"]),
                            "font-weight": "bold" if item["bold"] else "normal", "fill": "#" + item["fill"]})
            element = ET.SubElement(root, "text", attrs)
            if item.get("subscript_positions"):
                lines = item["text"].splitlines()
                line_height = item["font_pt"] * 1.2
                center_y = (item["y"] + item["h"] / 2) * PT_PER_MM
                character_position = 1
                for line_index, line in enumerate(lines):
                    row = ET.SubElement(element, "tspan", {
                        "x": attrs["x"],
                        "y": str(center_y + (line_index - (len(lines) - 1) / 2) * line_height),
                    })
                    for character in line:
                        run = ET.SubElement(row, "tspan")
                        run.text = character
                        if character_position in item["subscript_positions"]:
                            script_size = item["font_pt"] * item["subscript_font_scale"]
                            run.set("font-size", str(script_size))
                            run.set("dy", str(-item["font_pt"] * item["subscript_baseline_offset"]))
                        character_position += 1
                    character_position += 1  # Explicit newline between rows.
            else:
                element.text = item["text"]
            continue
        if "fill" in item:
            attrs["fill"] = "#" + item["fill"]
        if "stroke" in item:
            attrs["stroke"] = "#" + item["stroke"]
            attrs["stroke-width"] = str(item["line_pt"])
        ET.SubElement(root, item["kind"], attrs)
    ET.ElementTree(root).write(OUTPUT_DIR / f"{STEM}.svg", encoding="utf-8", xml_declaration=True)


def ole_rgb(hex_colour):
    return int(hex_colour[0:2], 16) + 256 * int(hex_colour[2:4], 16) + 65536 * int(hex_colour[4:6], 16)


def create_powerpoint():
    """Create native shapes and export a proof without opening a slide window."""
    import pythoncom
    import win32com.client
    pythoncom.CoInitialize()
    application = win32com.client.DispatchEx("PowerPoint.Application")
    presentation = None
    try:
        presentation = application.Presentations.Add(WithWindow=0)
        presentation.PageSetup.SlideWidth = FIGURE_WIDTH_MM * PT_PER_MM
        presentation.PageSetup.SlideHeight = FIGURE_HEIGHT_MM * PT_PER_MM
        slide = presentation.Slides.Add(1, 12)  # ppLayoutBlank
        slide.FollowMasterBackground = 0
        slide.Background.Fill.Solid()
        slide.Background.Fill.ForeColor.RGB = ole_rgb("FFFFFF")

        for item in SCENE:
            kind = item["kind"]
            if kind == "image":
                shape = slide.Shapes.AddPicture(item["path"], 0, -1,
                    item["x"] * PT_PER_MM, item["y"] * PT_PER_MM,
                    item["w"] * PT_PER_MM, item["h"] * PT_PER_MM)
                shape.AlternativeText = item.get("alt_text", "Preprocessed NOAA SST input; an illustrative six-month input sequence.")
            elif kind == "line":
                shape = slide.Shapes.AddLine(*(item[key] * PT_PER_MM for key in ["x1", "y1", "x2", "y2"]))
                shape.Line.ForeColor.RGB = ole_rgb(item["stroke"])
                shape.Line.Weight = item["line_pt"]
                if item.get("dashed"):
                    shape.Line.DashStyle = 4
                if item["arrow"]:
                    shape.Line.EndArrowheadStyle = 2
                    shape.Line.EndArrowheadLength = 2
                    shape.Line.EndArrowheadWidth = 2
            elif kind == "text":
                shape = slide.Shapes.AddTextbox(1, item["x"] * PT_PER_MM,
                    item["y"] * PT_PER_MM, item["w"] * PT_PER_MM, item["h"] * PT_PER_MM)
                frame = shape.TextFrame
                frame.MarginLeft = frame.MarginRight = frame.MarginTop = frame.MarginBottom = 0
                frame.WordWrap = 0
                frame.AutoSize = 0
                frame.VerticalAnchor = 3
                text_range = frame.TextRange
                text_range.Text = item["text"]
                text_range.Font.Name = FONT_FAMILY
                text_range.Font.NameAscii = FONT_FAMILY
                text_range.Font.NameFarEast = FONT_FAMILY
                text_range.Font.NameOther = FONT_FAMILY
                text_range.Font.NameComplexScript = FONT_FAMILY
                text_range.LanguageID = 1033
                text_range.Font.Size = item["font_pt"]
                text_range.Font.Bold = -1 if item["bold"] else 0
                text_range.Font.Color.RGB = ole_rgb(item["fill"])
                text_range.ParagraphFormat.Alignment = {"left": 1, "center": 2, "right": 3}[item["align"]]
                text_range.ParagraphFormat.SpaceBefore = 0
                text_range.ParagraphFormat.SpaceAfter = 0
                for position in item.get("subscript_positions", []):
                    script_font = text_range.Characters(position, 1).Font
                    # PowerPoint automatically reduces a shifted character to
                    # two thirds of its nominal size; avoid shrinking it twice.
                    script_font.Size = item["font_pt"]
                    script_font.BaselineOffset = item["subscript_baseline_offset"]
                # PowerPoint can collapse an initially empty textbox while
                # margins/wrapping are changed. Restore its explicit geometry
                # after the text and all frame options have been assigned.
                shape.Left = item["x"] * PT_PER_MM
                shape.Top = item["y"] * PT_PER_MM
                shape.Width = item["w"] * PT_PER_MM
                shape.Height = item["h"] * PT_PER_MM
            else:
                shape = slide.Shapes.AddShape(9 if kind == "ellipse" else 1,
                    item["x"] * PT_PER_MM, item["y"] * PT_PER_MM,
                    item["w"] * PT_PER_MM, item["h"] * PT_PER_MM)
                shape.Fill.Solid()
                shape.Fill.ForeColor.RGB = ole_rgb(item["fill"])
                shape.Line.ForeColor.RGB = ole_rgb(item["stroke"])
                shape.Line.Weight = item["line_pt"]
            shape.Name = item["name"]

        native_text_bounds = []
        for item in SCENE:
            if item["kind"] == "text":
                shape = slide.Shapes.Item(item["name"])
                text_range = shape.TextFrame.TextRange
                bounds = {
                    "name": item["name"], "left_pt": text_range.BoundLeft,
                    "top_pt": text_range.BoundTop, "width_pt": text_range.BoundWidth,
                    "height_pt": text_range.BoundHeight,
                    "textbox_width_pt": shape.Width, "textbox_height_pt": shape.Height,
                }
                bounds["line_bounds"] = []
                for index in range(1, len(item["text"].splitlines()) + 1):
                    row = text_range.Lines(index, 1)
                    bounds["line_bounds"].append({
                        "name": f"{item['name']}-row-{index}", "text": row.Text,
                        "left_pt": row.BoundLeft, "top_pt": row.BoundTop,
                        "width_pt": row.BoundWidth, "height_pt": row.BoundHeight,
                    })
                native_text_bounds.append(bounds)
                if shape.Width < item["w"] * PT_PER_MM - 0.1:
                    raise ValueError(f"Collapsed PowerPoint textbox: {item['name']}")
                if bounds["left_pt"] < -0.1 or bounds["left_pt"] + bounds["width_pt"] > FIGURE_WIDTH_MM * PT_PER_MM + 0.1:
                    raise ValueError(f"PowerPoint text outside canvas: {item['name']}")
        (QA_DIR / "powerpoint_text_bounds.json").write_text(
            json.dumps(native_text_bounds, ensure_ascii=False, indent=2), encoding="utf-8")

        # Embed editable fonts in the PPTX. PDF export is a proof for QA only.
        presentation.SaveAs(str(OUTPUT_DIR / f"{STEM}.pptx"), 24, -1)
        presentation.SaveAs(str(QA_DIR / f"{STEM}_proof.pdf"), 32)
        shutil.copyfile(QA_DIR / f"{STEM}_proof.pdf", OUTPUT_DIR / f"{STEM}.pdf")
        width = round(FIGURE_WIDTH_MM / 25.4 * PREVIEW_PPI)
        height = round(FIGURE_HEIGHT_MM / 25.4 * PREVIEW_PPI)
        slide.Export(str(OUTPUT_DIR / PREVIEW_FILE_NAME), "PNG", width, height)
    finally:
        if presentation is not None:
            presentation.Close()
        application.Quit()
        pythoncom.CoUninitialize()


def check_layout():
    """Measure text width, canvas bounds and declared line weights."""
    errors = []
    for item in SCENE:
        if item["kind"] == "line":
            coordinates = [item["x1"], item["x2"], item["y1"], item["y2"]]
            if min(coordinates) < 0 or max(item["x1"], item["x2"]) > FIGURE_WIDTH_MM or max(item["y1"], item["y2"]) > FIGURE_HEIGHT_MM:
                errors.append(f"Line outside canvas: {item['name']}")
        else:
            if min(item["x"], item["y"]) < 0 or item["x"] + item["w"] > FIGURE_WIDTH_MM + 0.01 or item["y"] + item["h"] > FIGURE_HEIGHT_MM + 0.01:
                errors.append(f"Object outside canvas: {item['name']}")
        if item.get("line_pt", 1) < 0.25:
            errors.append(f"Line below 0.25 pt: {item['name']}")
        if item["kind"] == "text":
            font = ImageFont.truetype(str(FONT_BOLD_FILE if item["bold"] else FONT_REGULAR_FILE), 1000)
            measured = max(font.getlength(line) for line in item["text"].splitlines()) / 1000 * item["font_pt"]
            item["measured_text_width_pt"] = round(measured, 3)
            if measured > item["w"] * PT_PER_MM:
                errors.append(f"Text too wide: {item['name']}: {measured:.2f} pt")
    if errors:
        raise ValueError("\n".join(errors))
    return errors


def save_preview_checks():
    """Keep proof views separate from the user-facing first preview."""
    image = Image.open(OUTPUT_DIR / PREVIEW_FILE_NAME).convert("RGB")
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    image.save(OUTPUT_DIR / PREVIEW_FILE_NAME,
               dpi=(PREVIEW_PPI, PREVIEW_PPI), icc_profile=profile)
    ImageOps.grayscale(image).save(QA_DIR / "preview_grayscale.png")
    reduced = image.resize((round(REDUCED_WIDTH_MM / 25.4 * 150),
                            round(FIGURE_HEIGHT_MM * REDUCED_WIDTH_MM / FIGURE_WIDTH_MM / 25.4 * 150)),
                           Image.Resampling.LANCZOS)
    reduced.save(QA_DIR / "preview_140mm_150ppi.png", dpi=(150, 150))


def inspect_pptx():
    ns = {"p": "http://schemas.openxmlformats.org/presentationml/2006/main",
          "a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    with zipfile.ZipFile(OUTPUT_DIR / f"{STEM}.pptx") as package:
        slide = ET.fromstring(package.read("ppt/slides/slide1.xml"))
        return {
            "populated_text_boxes": sum(
                bool(shape.findall(".//a:t", ns)) for shape in slide.findall(".//p:sp", ns)
            ),
            "picture_count": len(slide.findall(".//p:pic", ns)),
            "connector_count": len(slide.findall(".//p:cxnSp", ns)),
            "native_shape_count": len(slide.findall(".//p:sp", ns)),
            "embedded_font_parts": [name for name in package.namelist() if name.startswith("ppt/fonts/")],
            "all_text": [node.text for node in slide.findall(".//a:t", ns)],
        }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ASSET_DIR.mkdir(exist_ok=True)
    QA_DIR.mkdir(exist_ok=True)
    before = {str(path): file_hash(path) for path in PROTECTED_FILES}
    maps, data_record = make_input_maps()
    feature_paths, feature_record = make_illustrative_features()
    build_scene(maps, feature_paths)
    check_layout()
    write_svg()
    create_powerpoint()
    save_preview_checks()
    protected_unchanged = all(file_hash(Path(path)) == digest for path, digest in before.items())
    report = {
        "status": "design draft awaiting author visual review; not a publication-ready claim",
        "canvas_mm": [FIGURE_WIDTH_MM, FIGURE_HEIGHT_MM],
        "shape_convention": "channels × latitude × longitude; batch excluded",
        "architecture": {
            "input": [6, 49, 144], "kernels": [[4, 8], [2, 4], [2, 4]],
            "padding": "same", "activation": "Tanh after each convolution",
            "pooling": "2×2 stride2 after conv1 and conv2 only",
            "stage_outputs": [[32, 24, 72], [16, 12, 36], [64, 12, 36]],
            "expanded_visual_outputs": [[32, 49, 144], [32, 24, 72],
                                        [16, 24, 72], [16, 12, 36], [64, 12, 36]],
            "flatten": 27648, "dense": [512, 18], "dense_activation": None,
        },
        "kernel_windows": {
            "convolution_windows": [[4, 8], [2, 4], [2, 4]],
            "pooling_windows": [[2, 2], [2, 2]],
            "convolution_input_channels": [6, 32, 16],
            "drawn_windows": "spatial footprint only; enlarged for legibility",
            "support_lines": "two fine lines from source window to representative output cell",
        },
        "filter_volumes": {
            "conv1": {"per_filter_shape": [6, 4, 8], "filter_count": 32},
            "conv2": {"per_filter_shape": [32, 2, 4], "filter_count": 16},
            "conv3": {"per_filter_shape": [16, 2, 4], "filter_count": 64},
            "display": "one representative filter volume per convolution; native coloured spatial cells",
            "colour_status": "fixed demonstration weights, not trained parameters",
        },
        "visual_conventions": {
            "channel_dimension": "M1/M2/M3 marked on front-to-back diagonal depth brackets",
            "numeric_channel_counts": "compact two-line M-subscript labels with32/16/64 immediately beside the depth-bracket ends",
            "channel_subscripts": "PPT native negative-baseline subscript, effectively4pt; main M and counts remain6pt",
            "spatial_dimensions": "latitude and longitude both have dimension lines with two endpoint ticks",
            "spacing": "50 mm canvas, body moved 8 mm upward, compact title and prediction labels",
            "bottom_note": "removed from diagram; illustrative status retained in caption and provenance",
            "forecast_output": "T+1, T+2, vertical ellipsis, T+17, T+18 inside representative output nodes",
            "dense_units": "512 total units; three representative nodes above and below a vertical ellipsis, centred on the incoming/outgoing arrows",
            "output_alignment": "title, variable, lead nodes and count share one horizontal centre; vector centred on incoming arrow",
            "time_notation": "T denotes the last input month; inputT-5 throughT and outputT+1 throughT+18",
            "Tanh_labels": "omitted from diagram as requested; actual model unchanged",
            "kernel_label_backplates": "none; small labels below separate filter grids",
            "pooling_size_labels": "2×2 is centred immediately below the grey source pooling windows onConv1/Conv2; no annotation leaders or text backplates",
            "filter_label_alignment": "title and spatial-size label share the geometric centre of the complete filter stack",
            "six_input_fields": "6 monthly SST fields labelled only above NOAA input maps, with a leader; no six-slices label under filters",
            "reference": "style-only interpretation of user-provided Ham2019 Nature figure screenshot",
        },
        "data": data_record,
        "illustrative_features": feature_record,
        "rendering": "native PowerPoint; slide exported directly to PNG and proof PDF",
        "pptx": inspect_pptx(), "protected_files_sha256_before": before,
        "protected_files_unchanged": protected_unchanged,
        "objects": SCENE,
        "layout_errors": [],
    }
    (QA_DIR / "draft_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not protected_unchanged:
        raise RuntimeError("A protected input changed during generation")
    print(json.dumps({"status": report["status"], "preview": str(OUTPUT_DIR / PREVIEW_FILE_NAME),
                      "pptx": str(OUTPUT_DIR / f"{STEM}.pptx"),
                      "native_shapes": report["pptx"]["native_shape_count"],
                      "protected_files_unchanged": protected_unchanged}, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
