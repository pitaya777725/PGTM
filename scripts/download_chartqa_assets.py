#!/usr/bin/env python
"""Download local assets for the ICME ChartQA PGTM experiment."""

from __future__ import annotations

import argparse
import json
import os
import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download


def write_manifest(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def download_model(args) -> Path:
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", str(args.timeout))
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", str(args.timeout))
    snapshot_download(
        repo_id=args.model_repo,
        local_dir=str(model_dir),
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.txt",
            "*.model",
            "merges.txt",
            "vocab.json",
            "LICENSE",
            "README.md",
            "chat_template.json",
            "preprocessor_config.json",
            "tokenizer*",
        ],
        ignore_patterns=["*.msgpack", "*.h5", "*.ot", "*.onnx"],
        resume_download=True,
        max_workers=args.max_workers,
    )
    return model_dir


def download_chartqa(args) -> Path:
    raw_dir = Path(args.chartqa_raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", str(args.timeout))
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", str(args.timeout))
    snapshot_download(
        repo_id=args.chartqa_repo,
        repo_type="dataset",
        local_dir=str(raw_dir),
        allow_patterns=["ChartQA Dataset.zip", "README.md"],
        resume_download=True,
        max_workers=args.max_workers,
    )
    return raw_dir


def extract_chartqa(raw_dir: Path, extract_dir: Path) -> Path:
    zip_path = raw_dir / "ChartQA Dataset.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Expected ChartQA zip at {zip_path}")
    extract_dir.mkdir(parents=True, exist_ok=True)
    marker = extract_dir / ".extract_complete"
    if marker.exists():
        return extract_dir
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_dir)
    marker.write_text("ok\n", encoding="utf-8")
    return extract_dir


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_repo", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--chartqa_repo", default="ahmed-masry/ChartQA")
    p.add_argument("--model_dir", default="models/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--chartqa_raw_dir", default="data/chartqa/raw_hf")
    p.add_argument("--chartqa_extract_dir", default="data/chartqa/full")
    p.add_argument("--skip_model", action="store_true")
    p.add_argument("--skip_chartqa", action="store_true")
    p.add_argument("--no_extract", action="store_true")
    p.add_argument("--max_workers", type=int, default=1)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--manifest", default="data/chartqa/download_manifest.json")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    manifest = {
        "model_repo": args.model_repo,
        "chartqa_repo": args.chartqa_repo,
        "model_dir": None,
        "chartqa_raw_dir": None,
        "chartqa_extract_dir": None,
    }
    if not args.skip_model:
        model_dir = download_model(args)
        manifest["model_dir"] = str(model_dir.resolve())
    if not args.skip_chartqa:
        raw_dir = download_chartqa(args)
        manifest["chartqa_raw_dir"] = str(raw_dir.resolve())
        if not args.no_extract:
            extract_dir = extract_chartqa(raw_dir, Path(args.chartqa_extract_dir))
            manifest["chartqa_extract_dir"] = str(extract_dir.resolve())
    write_manifest(Path(args.manifest), manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
