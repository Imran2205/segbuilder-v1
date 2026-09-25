# SegBuilder v2

SegBuilder v2 is a local Dash application for generating, editing, and labeling
Segment Anything (SAM) masks for downstream computer vision applications. It
stores all application data on your computer; Docker and AWS are not required.

## Quick launch (macOS/Linux)

Run:

```sh
./launch.sh
```

The launcher creates a private Python environment, installs dependencies when
needed, and starts SegBuilder v2. Then open <http://127.0.0.1:8050>.

## Manual install

Python 3.11 is recommended.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

Then launch with:

```sh
python3 run.py
```

Then open <http://127.0.0.1:8050>.

On the first launch, SegBuilder v2 automatically creates:

- `local_db.json` for users, projects, and class definitions
- `local_storage/` for images, masks, and project files

The initial login is:

- Username: `local_user`
- Password: `password`

Change the password from the user menu after logging in.

## Built-in SAM workflow

1. Create or select a project and define its classes.
2. Upload a `.jpg` or `.png` image from the Files tab.
3. Open the image and click **Segment Image with SAM**.
4. Label, reorder, edit, or delete the generated mask cards as usual, generate
   the composite image, and click **Save**.

The first segmentation downloads the official SAM ViT-B checkpoint (about
375 MB) into `models/`. Later runs reuse it and work fully locally. Images that
already have masks keep the original workflow; the SAM button is disabled so an
uploaded `.sgbdi` archive cannot be overwritten.

Open **SAM generation settings** on the Annotate tab to tune sampling density,
crop layers, mask quality/stability thresholds, duplicate suppression, minimum
mask area, and the maximum masks retained. To rerun SAM on an image that already
has masks, explicitly enable **Replace existing masks when regenerating**. The
existing archive is replaced only after the new SAM run completes successfully.
The previous composite PNG is also cleared because it no longer matches the new
masks; generate a new composite and click **Save** after relabeling.

The last SAM settings are saved per dataset in
`local_storage/images/<user>/<dataset>/sam_parameters.json`. They are restored
when that dataset is selected and therefore survive browser refreshes and server
restarts without relying on browser-local storage.

Use **Delete All Masks** to remove every mask for the selected image. The app
requires confirmation, deletes the mask archive and derived composite, and keeps
the original uploaded image unchanged.

SAM runs on CUDA when available and otherwise CPU. CPU is intentionally the
default on macOS because the original SAM automatic-mask code uses operations
that are not fully supported by Apple MPS. You can override the device with
`SEGBUILDER_SAM_DEVICE`. Advanced controls include
`SEGBUILDER_SAM_POINTS_PER_SIDE` (default `24`) and
`SEGBUILDER_SAM_MAX_MASKS` (default `100`).

## Optional local paths

By default, data is stored in the project directory. You can override the paths
with `SEGBUILDER_DB_FILE`, `SEGBUILDER_STORAGE_DIR`, and `SEGBUILDER_LOG_DIR`.
