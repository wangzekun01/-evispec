from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PathConfig:
    old_roots: list[str] = field(default_factory=list)
    old_benchmark_files: list[str] = field(default_factory=list)
    old_prediction_files: list[str] = field(default_factory=list)
    old_raw_ocr_files: list[str] = field(default_factory=list)
    old_base_ocr_files: list[str] = field(default_factory=list)
    old_recovered_ocr_files: list[str] = field(default_factory=list)
    old_metrics_files: list[str] = field(default_factory=list)
    new_output_dir: str = "outputs"


def _strip_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _simple_yaml_load(text: str) -> dict[str, Any]:
    data: dict[str, Any] = {}
    current_key: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        stripped = line.strip()
        if not raw_line.startswith((" ", "\t")) and ":" in stripped:
            key, value = stripped.split(":", 1)
            key = key.strip()
            value = value.strip()
            if value:
                data[key] = _strip_quotes(value)
                current_key = None
            else:
                data[key] = []
                current_key = key
            continue
        if current_key and stripped.startswith("-"):
            data.setdefault(current_key, []).append(_strip_quotes(stripped[1:].strip()))
    return data


def _load_yaml(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        payload = yaml.safe_load(text)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return _simple_yaml_load(text)


def _as_list(payload: dict[str, Any], key: str) -> list[str]:
    value = payload.get(key, [])
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if str(item)]
    return [str(value)] if str(value) else []


def load_path_config(path: str | Path) -> PathConfig:
    payload = _load_yaml(Path(path))
    return PathConfig(
        old_roots=_as_list(payload, "old_roots"),
        old_benchmark_files=_as_list(payload, "old_benchmark_files"),
        old_prediction_files=_as_list(payload, "old_prediction_files"),
        old_raw_ocr_files=_as_list(payload, "old_raw_ocr_files"),
        old_base_ocr_files=_as_list(payload, "old_base_ocr_files"),
        old_recovered_ocr_files=_as_list(payload, "old_recovered_ocr_files"),
        old_metrics_files=_as_list(payload, "old_metrics_files"),
        new_output_dir=str(payload.get("new_output_dir") or "outputs"),
    )


def first_existing(paths: list[str]) -> str | None:
    for item in paths:
        if Path(item).exists():
            return item
    return None
