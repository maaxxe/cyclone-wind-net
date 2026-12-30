from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = PROJECT_ROOT / "splits"
RUNS_DIR = PROJECT_ROOT / "runs"


def project_path(path: str | Path) -> Path:
    """Resolve a project-relative path while preserving absolute paths."""
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
