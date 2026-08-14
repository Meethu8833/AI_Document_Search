"""Resolution of the directory holding uploaded files and their catalog sidecars.

Both :class:`UploadService` and :class:`DocumentCatalogService` write into the
same directory — the document and its JSON metadata are stored side by side —
so the location is resolved in one place rather than duplicated in each.

The default stays ``backend/app/uploads/``, which is what a local checkout has
always used. On a host where the application directory is ephemeral (Render
rebuilds the filesystem on every deploy), ``UPLOAD_DIR`` points this at a
mounted persistent disk instead, so uploads survive a restart.
"""

import os
from pathlib import Path

# Resolved from this file, not the working directory, so uvicorn/pytest/scripts
# all agree on the location regardless of where they are invoked from.
DEFAULT_UPLOAD_DIR = Path(__file__).resolve().parent.parent / "uploads"

UPLOAD_DIR_ENV_VAR = "UPLOAD_DIR"


def resolve_upload_dir(override: Path | None = None) -> Path:
    """Return the directory uploads and catalog entries are stored in.

    Args:
        override: An explicit path, which wins over everything. Tests pass a
            ``tmp_path`` here; the environment is not consulted at all in that
            case, so a deployment-shaped env var cannot leak into a test.

    Returns:
        The resolved directory. It is not created here — callers do that, since
        only they know whether a missing directory is an error.
    """
    if override is not None:
        return override

    configured = os.getenv(UPLOAD_DIR_ENV_VAR)
    if configured:
        return Path(configured)

    return DEFAULT_UPLOAD_DIR
