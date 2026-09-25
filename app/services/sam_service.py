"""Lazy, local Segment Anything mask generation.

The SAM Python package and model are deliberately imported/loaded only after a
user requests segmentation. This keeps normal application startup fast while
still making the complete image-to-mask workflow available locally.
"""

from __future__ import annotations

import hashlib
import logging
import os
import ssl
import threading
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np
import certifi

from ..config import SAM_CHECKPOINT, SAM_DEVICE, SAM_MODEL_TYPE


SAM_VIT_B_URL = (
    "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
)
SAM_VIT_B_SHA256 = (
    "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
)

_MODEL_LOCK = threading.Lock()
_GENERATION_LOCK = threading.Lock()
_SAM_MODEL = None
_MODEL_DEVICE = None


class SamError(RuntimeError):
    """A user-facing SAM setup or inference error."""


def _environment_int(name: str, default: int, minimum: int = 1) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return max(minimum, int(raw_value))
    except ValueError:
        logging.warning("Ignoring invalid %s=%r", name, raw_value)
        return default


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_default_checkpoint(checkpoint_path: Path) -> None:
    """Download the official ViT-B checkpoint atomically and verify it."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".part")

    logging.info(
        "Downloading the SAM ViT-B checkpoint (about 375 MB) to %s",
        checkpoint_path,
    )
    try:
        tls_context = ssl.create_default_context(cafile=certifi.where())
        with urlopen(
            SAM_VIT_B_URL, timeout=60, context=tls_context
        ) as response, partial_path.open(
            "wb"
        ) as output_file:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output_file.write(chunk)
    except (HTTPError, URLError, TimeoutError, OSError) as error:
        partial_path.unlink(missing_ok=True)
        raise SamError(
            "The SAM model could not be downloaded. Check your internet connection "
            "and click Segment Image with SAM again."
        ) from error

    if _sha256(partial_path) != SAM_VIT_B_SHA256:
        partial_path.unlink(missing_ok=True)
        raise SamError(
            "The downloaded SAM checkpoint failed its integrity check. Please retry."
        )

    os.replace(partial_path, checkpoint_path)
    logging.info("SAM checkpoint download completed")


def _ensure_checkpoint() -> Path:
    checkpoint_path = Path(SAM_CHECKPOINT).expanduser().resolve()
    if checkpoint_path.is_file() and checkpoint_path.stat().st_size > 0:
        return checkpoint_path

    if SAM_MODEL_TYPE != "vit_b":
        raise SamError(
            f"No checkpoint exists at {checkpoint_path}. Automatic download is "
            "available for the default vit_b model only."
        )

    _download_default_checkpoint(checkpoint_path)
    return checkpoint_path


def _select_device(torch_module) -> str:
    requested_device = SAM_DEVICE.lower()
    if requested_device != "auto":
        return requested_device
    if torch_module.cuda.is_available():
        return "cuda"
    # The original SAM automatic-mask implementation creates float64 prompt
    # coordinates, which Apple MPS does not support. CPU is the reliable local
    # default on Macs; advanced users can still explicitly request mps.
    return "cpu"


def _bounded_number(value, default, minimum, maximum, number_type=float):
    try:
        parsed_value = number_type(value)
    except (TypeError, ValueError):
        parsed_value = number_type(default)
    return max(minimum, min(maximum, parsed_value))


def normalize_sam_parameters(parameters=None):
    """Validate UI/environment settings before constructing a mask generator."""
    parameters = parameters or {}
    defaults = {
        "points_per_side": _environment_int(
            "SEGBUILDER_SAM_POINTS_PER_SIDE", 24, minimum=4
        ),
        "pred_iou_threshold": float(
            os.getenv("SEGBUILDER_SAM_PRED_IOU_THRESHOLD", "0.88")
        ),
        "stability_threshold": float(
            os.getenv("SEGBUILDER_SAM_STABILITY_THRESHOLD", "0.95")
        ),
        "crop_layers": _environment_int(
            "SEGBUILDER_SAM_CROP_LAYERS", 0, minimum=0
        ),
        "nms_threshold": float(
            os.getenv("SEGBUILDER_SAM_NMS_THRESHOLD", "0.70")
        ),
        "minimum_mask_area": _environment_int(
            "SEGBUILDER_SAM_MIN_MASK_AREA", 100, minimum=0
        ),
        "maximum_masks": _environment_int("SEGBUILDER_SAM_MAX_MASKS", 100),
    }
    return {
        "points_per_side": _bounded_number(
            parameters.get("points_per_side"), defaults["points_per_side"], 4, 64, int
        ),
        "pred_iou_threshold": _bounded_number(
            parameters.get("pred_iou_threshold"),
            defaults["pred_iou_threshold"],
            0.0,
            1.0,
        ),
        "stability_threshold": _bounded_number(
            parameters.get("stability_threshold"),
            defaults["stability_threshold"],
            0.0,
            1.0,
        ),
        "crop_layers": _bounded_number(
            parameters.get("crop_layers"), defaults["crop_layers"], 0, 2, int
        ),
        "nms_threshold": _bounded_number(
            parameters.get("nms_threshold"), defaults["nms_threshold"], 0.0, 1.0
        ),
        "minimum_mask_area": _bounded_number(
            parameters.get("minimum_mask_area"),
            defaults["minimum_mask_area"],
            0,
            100000000,
            int,
        ),
        "maximum_masks": _bounded_number(
            parameters.get("maximum_masks"), defaults["maximum_masks"], 1, 500, int
        ),
    }


def _get_sam_model():
    global _SAM_MODEL, _MODEL_DEVICE

    if _SAM_MODEL is not None:
        return _SAM_MODEL, _MODEL_DEVICE

    with _MODEL_LOCK:
        if _SAM_MODEL is not None:
            return _SAM_MODEL, _MODEL_DEVICE

        try:
            import torch
            from segment_anything import sam_model_registry
        except ImportError as error:
            raise SamError(
                "SAM dependencies are not installed. Stop the server and run "
                "./launch.sh once more to install them."
            ) from error

        if SAM_MODEL_TYPE not in sam_model_registry:
            raise SamError(f"Unsupported SAM model type: {SAM_MODEL_TYPE}")

        checkpoint_path = _ensure_checkpoint()
        device = _select_device(torch)
        logging.info("Loading SAM %s on %s", SAM_MODEL_TYPE, device)

        try:
            model = sam_model_registry[SAM_MODEL_TYPE](
                checkpoint=str(checkpoint_path)
            )
            model.to(device=device)
            model.eval()
        except (OSError, RuntimeError, ValueError) as error:
            raise SamError(f"SAM could not be loaded on {device}: {error}") from error

        _SAM_MODEL = model
        _MODEL_DEVICE = device
        return _SAM_MODEL, _MODEL_DEVICE


def _prepare_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 2:
        image = np.repeat(image[..., np.newaxis], 3, axis=2)
    if image.ndim != 3 or image.shape[2] < 3:
        raise SamError("SAM requires a grayscale, RGB, or RGBA image.")
    image = image[:, :, :3]
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def _compact_and_limit_masks(
    masks: list[dict], maximum_masks=None, minimum_mask_area=None
) -> list[dict]:
    """Keep useful SAM metadata and cap the number of UI mask cards."""
    parameters = normalize_sam_parameters(
        {
            "maximum_masks": maximum_masks,
            "minimum_mask_area": minimum_mask_area,
        }
    )
    masks = [
        mask
        for mask in masks
        if mask.get("area", 0) >= parameters["minimum_mask_area"]
    ]
    ranked_masks = sorted(
        masks,
        key=lambda mask: (
            mask.get("predicted_iou", 0),
            mask.get("stability_score", 0),
            mask.get("area", 0),
        ),
        reverse=True,
    )
    # Index zero is the front-most layer in the existing editor. Put smaller
    # objects in front of the large/background masks so the composite remains
    # useful without changing the editor's established ordering behavior.
    selected_masks = sorted(
        ranked_masks[: parameters["maximum_masks"]],
        key=lambda mask: mask.get("area", 0),
    )

    metadata_fields = (
        "segmentation",
        "area",
        "bbox",
        "predicted_iou",
        "point_coords",
        "stability_score",
        "crop_box",
    )
    return [
        {key: mask[key] for key in metadata_fields if key in mask}
        for mask in selected_masks
    ]


def generate_sam_masks(image: np.ndarray, parameters=None) -> tuple[list[dict], str]:
    """Generate automatic SAM masks for one RGB image on the local machine."""
    model, device = _get_sam_model()
    prepared_image = _prepare_image(image)
    parameters = normalize_sam_parameters(parameters)

    try:
        from segment_anything import SamAutomaticMaskGenerator

        # The cached model is shared by callbacks, but inference itself is serialized
        # to avoid excessive memory use from simultaneous requests.
        with _GENERATION_LOCK:
            mask_generator = SamAutomaticMaskGenerator(
                model=model,
                points_per_side=parameters["points_per_side"],
                points_per_batch=_environment_int(
                    "SEGBUILDER_SAM_POINTS_PER_BATCH", 64
                ),
                pred_iou_thresh=parameters["pred_iou_threshold"],
                stability_score_thresh=parameters["stability_threshold"],
                box_nms_thresh=parameters["nms_threshold"],
                crop_n_layers=parameters["crop_layers"],
                crop_nms_thresh=parameters["nms_threshold"],
                crop_n_points_downscale_factor=1,
                min_mask_region_area=parameters["minimum_mask_area"],
                output_mode="binary_mask",
            )
            masks = mask_generator.generate(prepared_image)
    except (ImportError, RuntimeError, TypeError, ValueError) as error:
        raise SamError(f"SAM segmentation failed on {device}: {error}") from error

    return _compact_and_limit_masks(
        masks,
        maximum_masks=parameters["maximum_masks"],
        minimum_mask_area=parameters["minimum_mask_area"],
    ), device
