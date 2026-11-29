"""Project paths and lightweight .env loader."""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load_env():
    """Load KEY=value lines from .env without overriding existing environment variables."""
    for candidate in (ROOT / ".env",):
        if not candidate.exists():
            continue
        for line in candidate.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), re.sub(r"\s+#.*$", "", value).strip().strip("'\""))
