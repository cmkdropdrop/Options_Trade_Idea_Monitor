from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Paths:
    root: Path
    raw: Path
    processed: Path
    outputs: Path

    @classmethod
    def from_root(cls, root: Path) -> Paths:
        data = root / "data"
        return cls(
            root=root, raw=data / "raw", processed=data / "processed", outputs=root / "outputs"
        )

    def create(self) -> None:
        for path in (self.raw, self.processed, self.outputs):
            path.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class MonitorConfig:
    raw: dict[str, Any]
    paths: Paths

    @property
    def data(self) -> dict[str, Any]:
        return self.raw["data"]

    @property
    def universe(self) -> dict[str, Any]:
        return self.raw["universe"]

    @property
    def pricing(self) -> dict[str, Any]:
        return self.raw["pricing"]

    @property
    def surface(self) -> dict[str, Any]:
        return self.raw["surface"]

    @property
    def signals(self) -> dict[str, Any]:
        return self.raw["signals"]

    @property
    def forecast(self) -> dict[str, Any]:
        return self.raw["forecast"]

    @property
    def trade_ideas(self) -> dict[str, Any]:
        return self.raw["trade_ideas"]

    @property
    def candidate_assessment(self) -> dict[str, Any]:
        return self.raw["candidate_assessment"]

    @property
    def products(self) -> dict[str, dict[str, Any]]:
        return self.universe["products"]


def load_config(path: str | Path | None = None) -> MonitorConfig:
    source_root = Path(__file__).resolve().parents[2]
    if path:
        config_path = Path(path).resolve()
    else:
        candidates = [
            Path.cwd() / "config" / "default.yaml",
            source_root / "config" / "default.yaml",
        ]
        config_path = next(
            (candidate for candidate in candidates if candidate.exists()), candidates[-1]
        )
        config_path = config_path.resolve()
    project_root = (
        config_path.parent.parent if config_path.parent.name == "config" else Path.cwd().resolve()
    )
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a mapping in {config_path}")
    paths = Paths.from_root(project_root)
    paths.create()
    return MonitorConfig(raw=raw, paths=paths)
