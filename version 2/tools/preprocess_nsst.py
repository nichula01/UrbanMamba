import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

from utils.nsst_transform import compute_nsst27


def process_image(args: Tuple[Path, Path, Path, bool]) -> Tuple[Path, bool, str]:
    """Worker to compute NSST features and persist float16 npy.

    Returns a tuple of (image_path, success, error_message).
    """
    img_path, data_root, dest_root, overwrite = args
    rel_path = img_path.relative_to(data_root)
    dest_path = dest_root / rel_path.with_suffix(".npy")

    try:
        if dest_path.exists() and not overwrite:
            return img_path, True, "skipped"

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.open(img_path).convert("RGB")
        features = compute_nsst27(np.array(img, dtype=np.float32))
        np.save(dest_path, features.astype(np.float16))
        return img_path, True, "ok"
    except Exception as exc:  # pragma: no cover - defensive guard
        return img_path, False, str(exc)


def gather_images(data_root: Path, extensions: Iterable[str]) -> list[Path]:
    exts = {e.lower() for e in extensions}
    return [p for p in data_root.rglob("*") if p.suffix.lower() in exts]


def main():
    parser = argparse.ArgumentParser(description="Precompute NSST features to speed up training.")
    parser.add_argument("--data_root", type=Path, required=True, help="Root directory containing RGB images.")
    parser.add_argument("--dest_root", type=Path, required=True, help="Destination root to mirror npy outputs.")
    parser.add_argument("--num_workers", type=int, default=os.cpu_count() or 4, help="Parallel workers.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute and overwrite existing outputs.")
    args = parser.parse_args()

    img_paths = gather_images(args.data_root, extensions={".png", ".jpg", ".jpeg", ".tif", ".tiff"})
    if not img_paths:
        print(f"No images found under {args.data_root}")
        return

    tasks = [(p, args.data_root, args.dest_root, args.overwrite) for p in img_paths]
    errors = []

    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        futures = [executor.submit(process_image, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Precomputing NSST"):
            path, ok, msg = fut.result()
            if not ok and msg != "skipped":
                errors.append((path, msg))

    if errors:
        print(f"Completed with {len(errors)} errors:")
        for path, msg in errors[:10]:  # limit noisy output
            print(f"  {path}: {msg}")


if __name__ == "__main__":
    main()
