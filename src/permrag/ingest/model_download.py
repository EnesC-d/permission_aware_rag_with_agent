from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

from permrag.config import Settings, get_settings

BASE = "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/main"
FILES = ("tokenizer.json", "tokenizer_config.json", "config.json", "onnx/model.onnx")


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "permrag/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
        total = int(response.headers.get("Content-Length") or 0)
        tmp = destination.with_suffix(destination.suffix + ".part")
        downloaded = 0
        with open(tmp, "wb") as handle:
            while True:
                block = response.read(1024 * 256)
                if not block:
                    break
                handle.write(block)
                downloaded += len(block)
                if total:
                    pct = downloaded * 100 // total
                    print(f"\r  {destination.name}: {pct:3d}%", end="", flush=True)
        tmp.replace(destination)
    print(f"\r  {destination.name}: done ({destination.stat().st_size:,} bytes)")


def ensure_model(settings: Settings | None = None, *, force: bool = False) -> Path:
    settings = settings or get_settings()
    model_dir = settings.embedding_model_dir
    model_dir.mkdir(parents=True, exist_ok=True)
    for relative in FILES:
        target = model_dir / Path(relative).name
        if target.exists() and not force and target.stat().st_size > 0:
            continue
        print(f"Downloading {relative} ...")
        download_file(f"{BASE}/{relative}", target)
    return model_dir


def main() -> int:
    settings = get_settings()
    path = ensure_model(settings, force="--force" in sys.argv)
    print(f"Model ready: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
