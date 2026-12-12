"""Identity for external native build inputs.

The LSODA implementation is vendored and hashed in the artifact manifest.
It links only the system C runtime and math library.
"""

from __future__ import annotations


def native_build_identity() -> dict[str, object]:
    """Return external build inputs for the native LSODA library."""
    return {"files_sha256": {}, "loader_environment": {}}
