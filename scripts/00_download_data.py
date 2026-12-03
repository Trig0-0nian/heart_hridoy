"""Step 0: download CirCor DigiScope v1.0.3 from PhysioNet and verify every file I use
(3,163 .wav files and training_data.csv) against PhysioNet's published SHA-256 checksums.

    python scripts/00_download_data.py                 # downloads to $HRIDOY_DATA_DIR (default /content/circor)
"""
import glob
import hashlib
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hridoy import config as C  # noqa: E402

target = Path(C.DATA_DIR)


def find_root():
    hits = glob.glob(str(target / "**" / "training_data.csv"), recursive=True)
    return Path(hits[0]).parent if hits else None


root = find_root()
if root is None:
    target.mkdir(parents=True, exist_ok=True)
    print("Downloading from the PhysioNet S3 mirror (no account needed) ...")
    subprocess.run(f"{sys.executable} -m pip -q install awscli && aws s3 sync --no-sign-request --only-show-errors "
                   f"s3://physionet-open/circor-heart-sound/{C.DATASET_VERSION}/ {target}", shell=True)
    root = find_root()
if root is None:
    print("S3 did not work; downloading the zip from physionet.org (about 450 MB) ...")
    z = target / "circor.zip"
    subprocess.run(["wget", "-q", "-O", str(z), f"https://physionet.org/content/circor-heart-sound/get-zip/{C.DATASET_VERSION}/"],
                   check=True)
    with zipfile.ZipFile(z) as fh:
        fh.extractall(target)
    root = find_root()
assert root is not None, "download failed"

# Checksums: PhysioNet's own SHA256SUMS.txt if it came with the download, else my committed copy of it.
sums = root / "SHA256SUMS.txt"
if not sums.exists():
    sums = ROOT / "splits" / "SHA256SUMS_circor_v1.0.3.txt"
checked, bad = 0, []
for line in open(sums):
    digest, rel = line.split(maxsplit=1)
    rel = rel.strip().lstrip("*")
    if not (rel.endswith(".wav") or rel == "training_data.csv"):
        continue
    p = root / rel
    if not p.exists():
        bad.append(rel + " (missing)")
        continue
    checked += 1
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        bad.append(rel)
print(f"verified {checked} files against {sums.name}; problems: {len(bad)}")
assert checked == C.EXPECTED_RECORDINGS + 1 and not bad, bad[:5]
if str(root) != C.DATA_DIR:
    print(f"NOTE: data is in {root}. Set HRIDOY_DATA_DIR={root} before the next steps.")
print("data ready:", root)
