"""FADA common code: detection API, models, camera kit, authentication. Used by the client (station) and the server (central)."""

# The camera libraries
import os as _os

for _name in ("DEPTHAI_TELEMETRY", "RS2_RUM_CLOUD_ENABLED"):
    _os.environ.setdefault(_name, "0")
