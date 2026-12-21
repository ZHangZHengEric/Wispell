"""Migrate saved model metadata without loading or rewriting tensor files."""

import argparse
import json
import os
import tempfile
from pathlib import Path

TYPES = {
    "shiyan_moe": ("wispell_moe", "ShiyanMoeForCausalLM", "WispellMoeForCausalLM"),
    "shiyan2": ("wispell2", "Shiyan2PretrainModel", "Wispell2PretrainModel"),
}


def migrate(path: Path, apply: bool = False) -> bool:
    path = path.resolve(strict=True)
    original = path.read_bytes()
    config = json.loads(original)
    if config.get("model_type") not in TYPES:
        return False
    kind, old, new = TYPES[config["model_type"]]
    config["model_type"] = kind
    if "architectures" in config:
        config["architectures"] = [new if name == old else name for name in config["architectures"]]
    if not apply:
        return True
    backup = path.with_name("config.pre-wispell.json")
    if not backup.exists():
        with backup.open("xb") as out:
            out.write(original)
    if backup.read_bytes() != original:
        raise RuntimeError(f"Conflicting backup for {path}")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write((json.dumps(config, indent=2, ensure_ascii=False) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())
    try:
        tmp.chmod(path.stat().st_mode & 0o777)
        if path.read_bytes() != original:
            raise RuntimeError(f"Config changed during migration: {path}")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--apply", action="store_true", help="Write configs after backing up originals")
    args = parser.parse_args()
    for directory in args.directories:
        if migrate(directory / "config.json", args.apply):
            print("Migrated" if args.apply else "Would migrate", directory)
