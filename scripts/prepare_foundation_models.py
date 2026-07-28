#!/usr/bin/env python3
"""Cache the approved pretrained weights and write an auditable lock file."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path


DINO_REPO = "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"
DEPTH_REPO = "depth-anything/Depth-Anything-V2-Small-hf"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def files_with_hashes(root: Path, *, relative_to: Path | None = None) -> list[dict[str, object]]:
    relative_to = relative_to or root
    return [
        {"path": str(path.relative_to(relative_to)), "bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in sorted(root.rglob("*"))
        if path.is_file() and ".cache" not in path.parts
    ]


def snapshot(repo_id: str, destination: Path, *, revision: str, cache_root: Path) -> dict[str, object]:
    # Some Hugging Face repositories serve large files through Xet.  For this
    # small, auditable model cache, regular HTTP is more robust and avoids an
    # hf-xet hash parsing failure observed on macOS.  It must be set before
    # huggingface_hub is imported, because its runtime configuration is read
    # during import.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import GatedRepoError
    except ImportError as error:
        raise SystemExit(
            "Missing foundation runtime. Install it with: "
            ".venv/bin/python -m pip install -e '.[foundation]'"
        ) from error
    destination.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(repo_id=repo_id, revision=revision, local_dir=destination)
    except GatedRepoError as error:
        raise SystemExit(
            f"{repo_id} is gated. Open its Hugging Face page, accept the model terms, then "
            "run `.venv/bin/hf auth login` and retry this command."
        ) from error
    return {
        "repo_id": repo_id,
        "revision": revision,
        "files": files_with_hashes(destination, relative_to=cache_root),
    }


def prepare_raft(root: Path) -> dict[str, object]:
    os.environ["TORCH_HOME"] = str(root / "torch")
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

    weights = Raft_Small_Weights.DEFAULT
    raft_small(weights=weights, progress=True).eval()
    checkpoint_root = root / "torch" / "hub" / "checkpoints"
    files = list(checkpoint_root.glob("raft_small*.pth"))
    if len(files) != 1:
        raise RuntimeError(f"expected exactly one RAFT checkpoint under {checkpoint_root}, found {files}")
    checkpoint = files[0]
    target_dir = root / "raft-small"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / checkpoint.name
    if not target.exists():
        shutil.copy2(checkpoint, target)
    return {
        "torchvision_weight": str(weights),
        "files": [{"path": str(target.relative_to(root)), "bytes": target.stat().st_size, "sha256": sha256(target)}],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/pretrained/foundation"))
    parser.add_argument("--revision", default="main", help="Hugging Face revision to record")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("dino", "depth", "raft"),
        default=("dino", "depth", "raft"),
        help="subset to download; existing lock entries for omitted models are retained",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Do not override HF_HOME here.  The Hugging Face CLI stores the user's
    # access token there; changing it would make a gated download appear
    # unauthenticated.  snapshot_download(local_dir=...) already keeps the
    # repository files and metadata under this project.
    lock_path = root / "MODEL_LOCK.json"
    payload: dict[str, object] = {
        "created_at": datetime.now(UTC).isoformat(),
        "root": str(root),
        "models": {},
    }
    if lock_path.exists():
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
        if isinstance(existing.get("models"), dict):
            payload["models"] = existing["models"]
    models: dict[str, object] = payload["models"]  # type: ignore[assignment]
    if "dino" in args.models:
        models["dinov3_convnext_tiny"] = snapshot(
            DINO_REPO, root / "dinov3-convnext-tiny", revision=args.revision, cache_root=root
        )
    if "depth" in args.models:
        models["depth_anything_v2_small"] = snapshot(
            DEPTH_REPO, root / "depth-anything-v2-small", revision=args.revision, cache_root=root
        )
    if "raft" in args.models:
        models["raft_small"] = prepare_raft(root)
    lock_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
