"""Fingerprint every official PAD-UFES-20 image (size + MD5) from the Mendeley zip.

The Stage 2 Kaggle job uses this list to prove that the images it finds (e.g. in a third-party
mirror) are byte-for-byte identical to the official ones. Nothing is extracted to disk.

Usage (from the `model/` folder):
    python src/make_pad_manifest.py
"""
import hashlib
import io
import zipfile
from pathlib import Path

import pandas as pd

MODEL_DIR = Path(__file__).resolve().parents[1]
PAD_ZIP = MODEL_DIR / "data" / "pad_ufes_20" / "zr7vgbcyr2-1.zip"
PAD_MANIFEST = MODEL_DIR / "splits" / "pad_ufes_20_manifest.csv"


def build_manifest(zip_path: Path = PAD_ZIP) -> pd.DataFrame:
    rows = []
    with zipfile.ZipFile(zip_path) as outer:
        for part in sorted(n for n in outer.namelist() if n.endswith(".zip")):
            with zipfile.ZipFile(io.BytesIO(outer.read(part))) as inner:  # one part (~1.2 GB) in memory at a time
                for info in inner.infolist():
                    if info.is_dir() or not info.filename.lower().endswith(".png"):
                        continue
                    data = inner.read(info)
                    rows.append({"img_id": Path(info.filename).name, "bytes": len(data), "md5": hashlib.md5(data).hexdigest()})
            print(f"{part}: {len(rows)} images so far", flush=True)
    return pd.DataFrame(rows).sort_values("img_id").reset_index(drop=True)


if __name__ == "__main__":
    manifest = build_manifest()
    PAD_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(PAD_MANIFEST, index=False)
    print(f"wrote {PAD_MANIFEST} ({len(manifest)} images, {manifest['bytes'].sum() / 1e9:.2f} GB)")
