"""Portable project path discovery and result-directory initialization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_MARKERS = ("PROJECT.md", "PROJECT_LAYOUT.md")


class ProjectRootNotFoundError(RuntimeError):
    """Raised when a directory containing the project markers cannot be found."""


def find_project_root(start: Path | None = None) -> Path:
    """Find the project root without relying on a machine-specific path."""

    origin = (start or Path(__file__).resolve().parent).resolve()
    if origin.is_file():
        origin = origin.parent

    for candidate in (origin, *origin.parents):
        if all((candidate / marker).is_file() for marker in PROJECT_MARKERS):
            return candidate

    raise ProjectRootNotFoundError(
        f"Could not find a project root above {origin}; expected {PROJECT_MARKERS}."
    )


def resolve_project_path(value: str | Path, project_root: Path) -> Path:
    """Resolve a config path relative to the project root."""

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


@dataclass(frozen=True)
class ProjectPaths:
    """Canonical paths used by active code."""

    project_root: Path
    data_csv: Path
    results_dir: Path
    model_runs_dir: Path
    legacy_model_runs_dir: Path
    fen_search_dir: Path
    logs_dir: Path

    @property
    def output_directories(self) -> tuple[Path, ...]:
        return (
            self.results_dir,
            self.model_runs_dir,
            self.legacy_model_runs_dir,
            self.fen_search_dir,
            self.logs_dir,
        )

    def create_output_directories(self) -> None:
        """Create only the configured generated-output directories."""

        for directory in self.output_directories:
            directory.mkdir(parents=True, exist_ok=True)
