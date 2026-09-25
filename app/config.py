import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_FOLDER = Path(os.getenv("SEGBUILDER_STORAGE_DIR", PROJECT_ROOT / "local_storage"))
LOCAL_DB_FILE = Path(os.getenv("SEGBUILDER_DB_FILE", PROJECT_ROOT / "local_db.json"))
LOG_FOLDER = Path(os.getenv("SEGBUILDER_LOG_DIR", PROJECT_ROOT / "logs"))

# Built-in Segment Anything (SAM) configuration. The lightweight ViT-B model is
# downloaded on first use so launching the annotation UI never depends on a
# pre-existing checkpoint.
SAM_MODEL_TYPE = os.getenv("SEGBUILDER_SAM_MODEL_TYPE", "vit_b")
SAM_CHECKPOINT = Path(
    os.getenv(
        "SEGBUILDER_SAM_CHECKPOINT",
        PROJECT_ROOT / "models" / "sam_vit_b_01ec64.pth",
    )
)
SAM_DEVICE = os.getenv("SEGBUILDER_SAM_DEVICE", "auto")
