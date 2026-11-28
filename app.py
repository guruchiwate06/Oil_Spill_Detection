"""
app.py
------
Streamlit dashboard for SAR Oil Spill Segmentation using the trained U-Net model.
"""

import datetime
import io
import os
import tempfile
import time
import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st
import torch

from src.unet_model import UNet

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_PATH = os.path.join(BASE_DIR, "outputs", "checkpoints", "unet", "best_unet.pth")
IMG_SIZE = (256, 256)
DEVICE = torch.device("cpu")
ERA5_MIN_DATE = datetime.date(1940, 1, 1)
ERA5_DATASET = "reanalysis-era5-single-levels"
ERA5_GRID_RESOLUTION_DEG = 0.25
STANDARD_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
GEOTIFF_EXTENSIONS = {".tif", ".tiff"}

st.set_page_config(
    page_title="SAR Oil Spill Segmentation | U-Net",
    page_icon="🛰️",
    layout="wide",
)

CUSTOM_CSS = """
<style>
    .hero-box {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: linear-gradient(135deg, rgba(30, 64, 175, 0.12), rgba(15, 118, 110, 0.08));
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .hero-sub {
        font-size: 0.95rem;
        opacity: 0.85;
        margin: 0;
    }
    .info-card {
        padding: 1rem 1.15rem;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        background-color: rgba(128, 128, 128, 0.05);
        height: 100%;
    }
    .info-card h4 {
        margin: 0 0 0.4rem 0;
        font-size: 1rem;
    }
    .info-card p {
        margin: 0;
        font-size: 0.88rem;
        opacity: 0.85;
        line-height: 1.45;
    }
    div[data-testid="stMetric"] {
        padding: 0.75rem 1rem;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        background-color: rgba(128, 128, 128, 0.04);
    }
</style>
"""


@st.cache_resource
def load_unet_model(checkpoint_path: str):
    """Load the U-Net architecture and trained weights onto CPU."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    model = UNet(in_channels=1, out_channels=1).to(DEVICE)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)

    meta = {"epoch": "N/A", "val_loss": None, "val_dice": None, "val_iou": None}
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        meta["epoch"] = checkpoint.get("epoch", "N/A")
        meta["val_loss"] = checkpoint.get("val_loss")
        meta["val_dice"] = checkpoint.get("val_dice")
        meta["val_iou"] = checkpoint.get("val_iou")
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, meta, total_params


def preprocess_image(pil_img: Image.Image) -> tuple[np.ndarray, torch.Tensor]:
    """
    Convert image to grayscale, resize to 256x256 if needed, and normalize to [0, 1].
    Matches the preprocessing in src/dataset.py and src/visualize_unet.py.
    """
    gray_img = pil_img.convert("L")
    if gray_img.size != IMG_SIZE:
        gray_img = gray_img.resize(IMG_SIZE, Image.BILINEAR)

    img_np = np.array(gray_img, dtype=np.float32) / 255.0
    input_tensor = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0)  # (1, 1, 256, 256)
    return img_np, input_tensor


def predict_mask(
    model: torch.nn.Module, input_tensor: torch.Tensor, threshold: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run U-Net forward pass and return probability map, binary mask, and inference time (ms)."""
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(input_tensor.to(DEVICE))
        probs_np = torch.sigmoid(logits).squeeze().cpu().numpy()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    pred_mask = (probs_np >= threshold).astype(np.float32)
    return probs_np, pred_mask, elapsed_ms


def create_prediction_overlay(img_np: np.ndarray, pred_np: np.ndarray) -> np.ndarray:
    """Overlay predicted oil pixels in red on a dimmed grayscale SAR background."""
    base = (img_np * 255.0 * 0.85).astype(np.uint8)
    overlay = np.stack([base, base, base], axis=-1)
    overlay[pred_np == 1.0] = [235, 45, 45]
    return overlay


def create_probability_heatmap(probs_np: np.ndarray) -> np.ndarray:
    """Convert [0, 1] probability map into a clean RGB heatmap (dark -> orange -> yellow)."""
    import matplotlib

    rgba = matplotlib.colormaps["inferno"](probs_np)
    return (rgba[:, :, :3] * 255).astype(np.uint8)


def mask_to_png_bytes(pred_mask: np.ndarray) -> bytes:
    """Encode binary mask as PNG bytes for download."""
    buf = io.BytesIO()
    Image.fromarray((pred_mask * 255).astype(np.uint8), mode="L").save(buf, format="PNG")
    return buf.getvalue()


def parse_acquisition_datetime(
    tags: dict[str, str],
) -> tuple[datetime.date | None, datetime.time | None, str | None]:
    """
    Extract acquisition date and optional time from GeoTIFF/GDAL metadata tags
    only if explicitly present and parseable.
    """
    candidate_keys = [
        "ACQUISITIONDATETIME",
        "ACQUISITION_DATE",
        "SENSING_TIME",
        "PRODUCT_START_TIME",
        "START_TIME",
        "TIME_START",
        "DATE_ACQUIRED",
        "IMAGING_DATE",
        "TIFFTAG_DATETIME",
        "DATETIME",
        "DATE",
    ]
    lower_tags = {str(k).upper(): str(v).strip() for k, v in tags.items() if v}

    for key in candidate_keys:
        raw = lower_tags.get(key)
        if not raw:
            continue

        cleaned = raw.rstrip("Z").strip()
        # Try full datetime formats
        for fmt in (
            "%Y-%m-%dT%H:%M:%S.%f",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%d %H:%M:%S",
            "%Y:%m:%d %H:%M:%S",
            "%Y/%m/%d %H:%M:%S",
            "%Y-%m-%dT%H:%M",
            "%Y-%m-%d %H:%M",
        ):
            try:
                dt = datetime.datetime.strptime(cleaned.split("+")[0], fmt)
                return dt.date(), dt.time(), f"{key}={raw}"
            except ValueError:
                pass

        # Try date-only formats
        for fmt in ("%Y-%m-%d", "%Y:%m:%d", "%Y/%m/%d", "%Y%m%d"):
            try:
                dt = datetime.datetime.strptime(cleaned[:10], fmt)
                return dt.date(), None, f"{key}={raw}"
            except ValueError:
                pass

    return None, None, None


def _band_to_uint8_gray(band: np.ndarray, nodata: float | None) -> np.ndarray:
    """Convert a 2D numeric raster band into a uint8 grayscale array for display & U-Net input."""
    arr = band.astype(np.float32)
    valid_mask = np.isfinite(arr)
    if nodata is not None and np.isfinite(nodata):
        valid_mask &= arr != float(nodata)

    if not np.any(valid_mask):
        raise ValueError("GeoTIFF raster contains no valid finite pixel values.")

    if band.dtype == np.uint8 and np.all(valid_mask):
        return band

    vals = arr[valid_mask]
    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    scaled = np.zeros_like(arr, dtype=np.float32)
    if vmax > vmin:
        scaled[valid_mask] = (vals - vmin) / (vmax - vmin) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def load_geotiff(file_bytes: bytes) -> tuple[Image.Image, dict]:
    """
    Read a GeoTIFF (.tif/.tiff) via Rasterio, preserving original geospatial metadata
    separately from the grayscale image passed to U-Net preprocessing.
    """
    import rasterio
    from rasterio.errors import RasterioError
    from rasterio.io import MemoryFile
    from rasterio.warp import transform_bounds

    try:
        with MemoryFile(file_bytes) as memfile:
            with memfile.open() as src:
                if src.count < 1 or src.width < 1 or src.height < 1:
                    raise ValueError("GeoTIFF has invalid dimensions or zero bands.")

                # Preserve original geospatial metadata
                crs_str = str(src.crs) if src.crs is not None else None
                bounds = src.bounds
                res = src.res
                transform = src.transform

                merged_tags = {}
                merged_tags.update(src.tags() or {})
                merged_tags.update(src.tags(1) or {})
                acq_date, acq_time, dt_source = parse_acquisition_datetime(merged_tags)

                geo_available = False
                geo_status = "No coordinate reference system (CRS) found; geographic location cannot be determined automatically."
                wgs84_bounds = None
                center_lat = None
                center_lon = None

                if src.crs is not None:
                    try:
                        lon_min, lat_min, lon_max, lat_max = transform_bounds(
                            src.crs, "EPSG:4326", bounds.left, bounds.bottom, bounds.right, bounds.top
                        )
                        if (
                            np.all(np.isfinite([lon_min, lat_min, lon_max, lat_max]))
                            and -90.0 <= lat_min <= 90.0
                            and -90.0 <= lat_max <= 90.0
                            and -180.0 <= lon_min <= 180.0
                            and -180.0 <= lon_max <= 180.0
                        ):
                            wgs84_bounds = (lon_min, lat_min, lon_max, lat_max)
                            center_lat = (lat_min + lat_max) / 2.0
                            center_lon = (lon_min + lon_max) / 2.0
                            geo_available = True
                            geo_status = "Derived from GeoTIFF CRS and bounds (EPSG:4326)."
                        else:
                            geo_status = "Transformed bounds are outside valid latitude/longitude ranges."
                    except Exception as exc:
                        geo_status = f"Could not transform bounds to WGS84 (EPSG:4326): {exc}"

                # Build grayscale PIL image from raster data
                if src.count >= 3 and src.dtypes[0] == "uint8":
                    rgb = np.stack([src.read(1), src.read(2), src.read(3)], axis=-1)
                    display_pil = Image.fromarray(rgb, mode="RGB").convert("L")
                else:
                    gray_u8 = _band_to_uint8_gray(src.read(1), src.nodata)
                    display_pil = Image.fromarray(gray_u8, mode="L")

                geo_meta = {
                    "is_geotiff": True,
                    "width": src.width,
                    "height": src.height,
                    "bands": src.count,
                    "dtype": str(src.dtypes[0]),
                    "crs": crs_str,
                    "res": res,
                    "transform": transform,
                    "native_bounds": (bounds.left, bounds.bottom, bounds.right, bounds.top),
                    "wgs84_bounds": wgs84_bounds,
                    "center_lat": center_lat,
                    "center_lon": center_lon,
                    "geo_available": geo_available,
                    "geo_status": geo_status,
                    "acq_date": acq_date,
                    "acq_time": acq_time,
                    "dt_source": dt_source,
                }
                return display_pil, geo_meta
    except RasterioError as exc:
        raise ValueError(f"Invalid or unreadable GeoTIFF file: {exc}") from exc


def load_uploaded_image(uploaded_file) -> tuple[Image.Image, dict | None]:
    """Load PNG/JPG/JPEG via PIL or GeoTIFF (.tif/.tiff) via Rasterio."""
    ext = os.path.splitext(uploaded_file.name)[1].lower()
    if ext in GEOTIFF_EXTENSIONS:
        return load_geotiff(uploaded_file.getvalue())
    if ext in STANDARD_IMAGE_EXTENSIONS:
        pil_img = Image.open(uploaded_file)
        pil_img.load()
        return pil_img, None
    raise ValueError(f"Unsupported file format '{ext}'. Upload PNG, JPG, JPEG, TIF, or TIFF.")


def validate_coordinates(latitude: float | None, longitude: float | None) -> tuple[bool, str | None]:
    """
    Validate user-provided latitude (-90 to 90) and longitude (-180 to 180).
    Returns (is_valid, error_message).
    """
    if latitude is not None and not (-90.0 <= latitude <= 90.0):
        return False, f"Invalid latitude ({latitude}). Must be between -90 and 90."
    if longitude is not None and not (-180.0 <= longitude <= 180.0):
        return False, f"Invalid longitude ({longitude}). Must be between -180 and 180."
    if (latitude is None) != (longitude is None):
        return False, "Please provide both latitude and longitude, or leave both blank."
    return True, None


def round_to_nearest_utc_hour(
    acq_date: datetime.date, acq_time: datetime.time | None
) -> tuple[datetime.datetime, bool]:
    """
    Return the nearest hourly UTC timestamp for ERA5 lookup.
    If acq_time is None, defaults to 12:00 UTC and returns used_default_time=True.
    """
    if acq_time is None:
        return datetime.datetime.combine(acq_date, datetime.time(12, 0)), True

    dt = datetime.datetime.combine(acq_date, acq_time)
    if dt.minute * 60 + dt.second >= 1800:
        dt = dt.replace(minute=0, second=0, microsecond=0) + datetime.timedelta(hours=1)
    else:
        dt = dt.replace(minute=0, second=0, microsecond=0)
    return dt, False


def validate_era5_request(
    latitude: float | None,
    longitude: float | None,
    acq_date: datetime.date | None,
    acq_time: datetime.time | None,
) -> tuple[bool, str | None, datetime.datetime | None, bool]:
    """Validate coordinates and UTC date/time against ERA5 availability."""
    coords_valid, coord_err = validate_coordinates(latitude, longitude)
    if not coords_valid:
        return False, coord_err, None, False
    if latitude is None or longitude is None:
        return False, "Please enter both latitude and longitude before fetching weather.", None, False
    if acq_date is None:
        return False, "Please select an acquisition date (UTC) before fetching weather.", None, False

    target_dt_utc, used_default_time = round_to_nearest_utc_hour(acq_date, acq_time)
    now_utc = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)

    if target_dt_utc.date() < ERA5_MIN_DATE:
        return (
            False,
            f"Date {target_dt_utc.date()} is before ERA5 availability (starts {ERA5_MIN_DATE}).",
            None,
            used_default_time,
        )
    if target_dt_utc > now_utc:
        return (
            False,
            f"Timestamp {target_dt_utc:%Y-%m-%d %H:%M} UTC is in the future and outside the ERA5 period.",
            None,
            used_default_time,
        )
    return True, None, target_dt_utc, used_default_time


def has_cds_credentials() -> bool:
    """Check if Copernicus CDS credentials exist in env vars or .cdsapirc."""
    if os.environ.get("CDSAPI_URL") and os.environ.get("CDSAPI_KEY"):
        return True
    rc_path = os.environ.get("CDSAPI_RC") or os.path.expanduser("~/.cdsapirc")
    return os.path.isfile(rc_path)


def compute_wind_speed(u10: float, v10: float) -> float:
    """Calculate 10 m wind speed (m/s) from U and V components: sqrt(u10^2 + v10^2)."""
    return float(np.sqrt(u10 ** 2 + v10 ** 2))


def parse_era5_netcdf(nc_path: str, target_lat: float, target_lon: float) -> dict:
    """Extract nearest ERA5 grid-point weather values from a downloaded NetCDF file."""
    import pandas as pd
    import xarray as xr

    with xr.open_dataset(nc_path) as ds:
        lon_vals = ds["longitude"].values
        query_lon = target_lon % 360.0 if (lon_vals.min() >= 0 and target_lon < 0) else target_lon
        point = ds.sel(latitude=target_lat, longitude=query_lon, method="nearest")

        time_coord = "valid_time" if "valid_time" in point.coords else "time"
        if time_coord in point.dims:
            point = point.isel({time_coord: 0})

        u10 = float(point["u10"].values.item())
        v10 = float(point["v10"].values.item())
        t2m_k = float(point["t2m"].values.item())
        tp_m = float(point["tp"].values.item())
        tcc_frac = float(point["tcc"].values.item())

        grid_lat = float(point["latitude"].values.item())
        grid_lon = float(point["longitude"].values.item())
        if grid_lon > 180.0:
            grid_lon -= 360.0

        actual_time = pd.Timestamp(point[time_coord].values).strftime("%Y-%m-%d %H:%M UTC")

    return {
        "u10": u10,
        "v10": v10,
        "wind_speed_ms": compute_wind_speed(u10, v10),
        "temp_c": t2m_k - 273.15,
        "precip_mm": tp_m * 1000.0,
        "cloud_cover_pct": tcc_frac * 100.0,
        "grid_lat": grid_lat,
        "grid_lon": grid_lon,
        "actual_time_utc": actual_time,
    }


@st.cache_data(show_spinner=False)
def fetch_era5_weather(lat: float, lon: float, target_iso: str) -> dict:
    """
    Download and parse hourly ERA5 single-levels weather for the nearest grid point.
    Cached by (lat, lon, target_iso) to avoid repeated downloads.
    """
    import cdsapi

    target_dt = datetime.datetime.fromisoformat(target_iso)
    north = min(90.0, lat + ERA5_GRID_RESOLUTION_DEG)
    south = max(-90.0, lat - ERA5_GRID_RESOLUTION_DEG)
    west = max(-180.0, lon - ERA5_GRID_RESOLUTION_DEG)
    east = min(180.0, lon + ERA5_GRID_RESOLUTION_DEG)

    request = {
        "product_type": ["reanalysis"],
        "variable": [
            "10m_u_component_of_wind",
            "10m_v_component_of_wind",
            "2m_temperature",
            "total_precipitation",
            "total_cloud_cover",
        ],
        "year": [f"{target_dt.year:04d}"],
        "month": [f"{target_dt.month:02d}"],
        "day": [f"{target_dt.day:02d}"],
        "time": [f"{target_dt.hour:02d}:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": [north, west, south, east],
    }

    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".nc")
    os.close(tmp_fd)
    try:
        client = cdsapi.Client()
        client.retrieve(ERA5_DATASET, request, tmp_path)
        return parse_era5_netcdf(tmp_path, lat, lon)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def render_overview():
    """Render project overview and validation benchmark when no image is uploaded yet."""
    st.markdown("### Pipeline Overview")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="info-card">'
            "<h4>1. SAR Preprocessing</h4>"
            "<p>Uploaded PNG/JPG/JPEG images are converted to single-channel grayscale, "
            "resized to <b>256 × 256</b> if needed, and normalized to <code>[0.0, 1.0]</code>.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="info-card">'
            "<h4>2. U-Net Inference</h4>"
            "<p>A 4-stage Encoder-Decoder U-Net with skip connections runs on CPU "
            "to produce pixel-wise logits at <b>256 × 256</b> resolution.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="info-card">'
            "<h4>3. Probability & Masking</h4>"
            "<p>Sigmoid converts logits to probabilities <code>[0, 1]</code>, then the "
            "configurable threshold generates the binary oil-spill prediction mask.</p>"
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("### Validation Benchmark (1,615 Images)")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Precision", "80.66%")
    b2.metric("Recall", "79.68%")
    b3.metric("IoU (Jaccard)", "66.90%")
    b4.metric("Dice (F1)", "80.17%")


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        '<div class="hero-box">'
        '<div class="hero-title">🛰️ SAR Oil Spill Segmentation Dashboard</div>'
        '<div class="hero-sub">Pixel-wise U-Net inference on Synthetic Aperture Radar (SAR) imagery • '
        "All outputs are model predictions</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    # Load model & checkpoint
    try:
        model, meta, total_params = load_unet_model(CHECKPOINT_PATH)
    except FileNotFoundError as e:
        st.error(f"Missing checkpoint file: {e}")
        return
    except Exception as e:
        st.error(f"Failed to load U-Net model: {e}")
        return

    # Sidebar
    with st.sidebar:
        st.header("Inference Controls")
        threshold = st.slider(
            "Probability Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Pixels with sigmoid probability >= threshold are classified as oil.",
        )

        st.divider()
        st.subheader("Geospatial Metadata (User-Provided)")
        st.caption("Optional metadata displayed alongside predictions. Not verified from the image.")
        latitude = st.number_input(
            "Latitude (°)",
            value=None,
            placeholder="e.g. 19.0760",
            format="%.6f",
            help="Valid range: -90.0 to 90.0",
        )
        longitude = st.number_input(
            "Longitude (°)",
            value=None,
            placeholder="e.g. 72.8777",
            format="%.6f",
            help="Valid range: -180.0 to 180.0",
        )
        acq_date = st.date_input(
            "Acquisition Date (UTC)",
            value=None,
            help="SAR image acquisition date in UTC (user-provided)",
        )
        include_time = st.checkbox("Include acquisition time in UTC (optional)", value=False)
        acq_time = (
            st.time_input("Acquisition Time (UTC)", value=datetime.time(12, 0))
            if include_time
            else None
        )
        st.caption("All acquisition times must be supplied in **UTC** for ERA5 lookup.")

        st.divider()
        st.subheader("Model & Checkpoint")
        st.success(f"Loaded `best_unet.pth` (Epoch {meta['epoch']})")
        st.markdown(
            f"- **Architecture:** 4-Stage U-Net\n"
            f"- **Parameters:** `{total_params:,}`\n"
            f"- **Input Shape:** `1 × 256 × 256` (Grayscale)\n"
            f"- **Device:** `CPU`"
        )
        if meta["val_dice"] is not None and meta["val_iou"] is not None:
            st.markdown(
                f"- **Checkpoint Val Dice:** `{meta['val_dice'] * 100:.2f}%`\n"
                f"- **Checkpoint Val IoU:** `{meta['val_iou'] * 100:.2f}%`"
            )

        st.divider()
        st.subheader("Overlay Legend")
        st.markdown("🟥 **Red:** Predicted oil-spill pixels\n\n⬛ **Grayscale:** Predicted sea / background")

    # File uploader
    uploaded_file = st.file_uploader(
        "Upload a SAR image (PNG, JPG, JPEG, TIF, or TIFF)",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
    )

    if uploaded_file is None:
        render_overview()
        st.info("Upload a SAR image above (e.g., from `data/images/val/` or a GeoTIFF `.tif`) to inspect U-Net segmentation results.")
        return

    # Open & validate uploaded image
    try:
        original_pil, geo_meta = load_uploaded_image(uploaded_file)
    except (UnidentifiedImageError, OSError, ValueError, Exception) as e:
        st.error(f"Could not load uploaded image: {e}")
        return

    orig_w, orig_h = original_pil.size
    orig_mode = original_pil.mode

    img_np, input_tensor = preprocess_image(original_pil)
    probs_np, pred_mask, elapsed_ms = predict_mask(model, input_tensor, threshold)
    overlay = create_prediction_overlay(img_np, pred_mask)
    heatmap = create_probability_heatmap(probs_np)

    oil_pixels = int(np.sum(pred_mask == 1.0))
    total_pixels = pred_mask.size
    bg_pixels = total_pixels - oil_pixels
    oil_pct = (oil_pixels / total_pixels) * 100.0

    # Summary metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Oil Pixels", f"{oil_pixels:,}", f"{oil_pct:.2f}% of patch")
    m2.metric("Background / Sea Pixels", f"{bg_pixels:,}", f"{100.0 - oil_pct:.2f}% of patch")
    m3.metric("Output Mask Size", f"{pred_mask.shape[1]} × {pred_mask.shape[0]}")
    m4.metric("CPU Inference Time", f"{elapsed_ms:.1f} ms")

    # Resolve effective metadata: GeoTIFF extracted values (if valid) with manual override support
    effective_lat = latitude
    effective_lon = longitude
    loc_source = "User-provided (not verified from image)"

    if geo_meta is not None and geo_meta["geo_available"] and latitude is None and longitude is None:
        effective_lat = geo_meta["center_lat"]
        effective_lon = geo_meta["center_lon"]
        loc_source = "Extracted from GeoTIFF (center of bounds)"

    effective_date = acq_date
    effective_time = acq_time
    dt_label = "User-provided"
    if geo_meta is not None:
        if acq_date is None and geo_meta["acq_date"] is not None:
            effective_date = geo_meta["acq_date"]
            effective_time = geo_meta["acq_time"] if acq_time is None else acq_time
            dt_label = f"Extracted from GeoTIFF ({geo_meta['dt_source']})"
        elif acq_date is None and geo_meta["acq_date"] is None:
            dt_label = "Not available in image metadata"

    # Display GeoTIFF metadata panel if a GeoTIFF was uploaded
    if geo_meta is not None:
        with st.expander("Georeferenced Image Metadata (Original GeoTIFF)", expanded=True):
            g1, g2, g3, g4 = st.columns(4)
            g1.metric("Original Dimensions", f"{geo_meta['width']} × {geo_meta['height']}")
            g2.metric("CRS", geo_meta["crs"] if geo_meta["crs"] else "Missing")
            g3.metric("Pixel Resolution", f"{geo_meta['res'][0]:.6g} × {geo_meta['res'][1]:.6g}")
            g4.metric("Bands / Dtype", f"{geo_meta['bands']} / {geo_meta['dtype']}")

            if geo_meta["geo_available"]:
                lon_min, lat_min, lon_max, lat_max = geo_meta["wgs84_bounds"]
                st.markdown(
                    f"- **Geographic Bounds (EPSG:4326):** `Lat [{lat_min:.6f}°, {lat_max:.6f}°]`, "
                    f"`Lon [{lon_min:.6f}°, {lon_max:.6f}°]`\n"
                    f"- **Derived Center Coordinates:** `Lat {geo_meta['center_lat']:.6f}°`, `Lon {geo_meta['center_lon']:.6f}°`\n"
                    f"- **Native CRS Bounds:** `{tuple(round(v, 4) for v in geo_meta['native_bounds'])}`"
                )
            else:
                st.warning(geo_meta["geo_status"])

            if geo_meta["acq_date"] is not None:
                t_txt = geo_meta["acq_time"].strftime("%H:%M:%S") if geo_meta["acq_time"] else "Time not in tag"
                st.markdown(f"- **Extracted Acquisition Date/Time:** `{geo_meta['acq_date'].isoformat()}` `{t_txt}` (`{geo_meta['dt_source']}`)")
            else:
                st.markdown("- **Extracted Acquisition Date/Time:** `Not available in image metadata` (enter manually in the sidebar if known)")

    # Effective metadata summary & validation
    coords_valid, coord_err = validate_coordinates(effective_lat, effective_lon)
    if not coords_valid:
        st.error(coord_err)

    loc_str = (
        f"{effective_lat:.6f}°, {effective_lon:.6f}°"
        if coords_valid and effective_lat is not None and effective_lon is not None
        else ("Invalid" if not coords_valid else "Not provided")
    )
    date_str = effective_date.isoformat() if effective_date is not None else (
        "Not available in image metadata" if geo_meta is not None else "Not provided"
    )
    time_str = effective_time.strftime("%H:%M:%S") if effective_time is not None else "Not provided"

    st.info(
        f"**Active Metadata ({loc_source}):** "
        f"**Location:** `{loc_str}` • "
        f"**Acquisition Date:** `{date_str}` ({dt_label}) • "
        f"**Acquisition Time:** `{time_str}`"
    )

    resize_note = (
        f"Resized from `{orig_w} × {orig_h}` (`{orig_mode}`) to `256 × 256` grayscale"
        if (orig_w, orig_h) != IMG_SIZE
        else f"Native `256 × 256` (`{orig_mode}` → grayscale)"
    )
    st.caption(
        f"**File:** `{uploaded_file.name}` • **Preprocessing:** {resize_note} • "
        f"**Threshold:** `{threshold:.2f}` • **Max Prob:** `{probs_np.max():.3f}` • "
        f"**Mean Prob:** `{probs_np.mean():.3f}`"
    )

    # Visualization tabs
    tab_main, tab_prob = st.tabs(["Segmentation Results", "Probability Heatmap"])

    with tab_main:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.subheader("1. Original Uploaded Image")
            st.image(original_pil, use_container_width=True)

        with col2:
            st.subheader("2. Predicted Binary Mask")
            st.image((pred_mask * 255).astype(np.uint8), clamp=True, use_container_width=True)

        with col3:
            st.subheader("3. Prediction Overlay")
            st.image(
                overlay,
                use_container_width=True,
                caption="Red = Predicted oil pixels (model output)",
            )

    with tab_prob:
        p1, p2 = st.columns(2)
        with p1:
            st.subheader("Grayscale SAR Input (256 × 256)")
            st.image((img_np * 255).astype(np.uint8), clamp=True, use_container_width=True)
        with p2:
            st.subheader("Sigmoid Probability Map")
            st.image(
                heatmap,
                use_container_width=True,
                caption="Dark = Low oil probability | Bright yellow/orange = High oil probability",
            )

    # Download predicted mask
    st.download_button(
        label="Download Predicted Binary Mask (PNG)",
        data=mask_to_png_bytes(pred_mask),
        file_name=f"pred_mask_{os.path.splitext(uploaded_file.name)[0]}.png",
        mime="image/png",
    )

    render_weather_section(effective_lat, effective_lon, effective_date, effective_time)

    st.warning(
        "Disclaimer: Segmentation outputs are model predictions from the trained U-Net and do not "
        "confirm a real-world oil spill. Any latitude, longitude, and acquisition date/time displayed "
        "above are user-provided metadata and have not been verified from the uploaded image."
    )


def render_weather_section(
    latitude: float | None,
    longitude: float | None,
    acq_date: datetime.date | None,
    acq_time: datetime.time | None,
):
    """Render the Historical Weather Context (ERA5 reanalysis) section."""
    st.divider()
    st.subheader("Historical Weather Context (ERA5 Reanalysis)")
    st.caption(
        f"Dataset: `{ERA5_DATASET}` (Copernicus Climate Data Store) • "
        f"Approximate grid resolution: `{ERA5_GRID_RESOLUTION_DEG}° × {ERA5_GRID_RESOLUTION_DEG}°` (~28 km) • "
        "Acquisition time must be supplied in **UTC**."
    )

    if st.button("Fetch Historical Weather", type="primary"):
        valid, err_msg, target_dt_utc, used_default_time = validate_era5_request(
            latitude, longitude, acq_date, acq_time
        )
        if not valid:
            st.error(err_msg)
            return

        if not has_cds_credentials():
            st.error(
                "Copernicus CDS API credentials not found. Configure `%USERPROFILE%\\.cdsapirc` "
                "or set `CDSAPI_URL` and `CDSAPI_KEY` environment variables."
            )
            return

        with st.spinner("Fetching ERA5 reanalysis weather from Copernicus CDS..."):
            try:
                weather = fetch_era5_weather(
                    float(latitude), float(longitude), target_dt_utc.isoformat()
                )
                st.session_state["era5_weather"] = {
                    "data": weather,
                    "used_default_time": used_default_time,
                    "requested_utc": f"{target_dt_utc:%Y-%m-%d %H:%M} UTC",
                }
            except Exception as e:
                st.error(f"Failed to retrieve ERA5 weather data: {e}")
                return

    cached = st.session_state.get("era5_weather")
    if cached:
        w = cached["data"]
        if cached["used_default_time"]:
            st.info("No acquisition time was specified; defaulted to `12:00 UTC` for the selected date.")

        w1, w2, w3, w4 = st.columns(4)
        w1.metric("10m Wind Speed", f"{w['wind_speed_ms']:.2f} m/s", f"u={w['u10']:.2f}, v={w['v10']:.2f}")
        w2.metric("2m Temperature", f"{w['temp_c']:.2f} °C")
        w3.metric("Total Precipitation", f"{w['precip_mm']:.3f} mm")
        w4.metric("Total Cloud Cover", f"{w['cloud_cover_pct']:.1f} %")

        st.caption(
            f"**ERA5 Reanalysis Weather Context** • "
            f"**Actual ERA5 Timestamp Used:** `{w['actual_time_utc']}` • "
            f"**Nearest ERA5 Grid Point:** `{w['grid_lat']:.2f}°, {w['grid_lon']:.2f}°` "
            f"(~{ERA5_GRID_RESOLUTION_DEG}° resolution) • "
            "Note: Weather context does not confirm, cause, or validate the segmentation prediction."
        )


if __name__ == "__main__":
    main()
