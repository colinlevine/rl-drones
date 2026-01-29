#!/usr/bin/env python3
"""Download and extract drone racing datasets.

Downloads:
- EuRoC MAV sequences from ETH Research Collection (bulk packages)
- UZH-FPV sequences from UZH (with camera calibration files)
- TII-Racing dataset from GitHub (with gate labels)

Usage:
    python scripts/download_datasets.py
    python scripts/download_datasets.py --data-root ~/my_datasets
    python scripts/download_datasets.py --euroc-only
    python scripts/download_datasets.py --uzh-only
    python scripts/download_datasets.py --tii-racing  # TII-Racing dataset
    python scripts/download_datasets.py --calib-only  # Just calibration for existing sequences
"""

import argparse
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm


# TII-Racing dataset
TII_RACING_REPO = "https://github.com/tii-racing/drone-racing-dataset.git"


# EuRoC MAV dataset - distributed as bulk packages from ETH Research Collection
# https://www.research-collection.ethz.ch/handle/20.500.11850/690084
EUROC_PACKAGE = {
    "url": "https://www.research-collection.ethz.ch/bitstreams/02ecda9a-298f-498b-970c-b7c44334d880/download",
    "expected_size_mb": 5762.35,
    "sequences": ["V1_01_easy", "V1_02_medium", "V1_03_difficult"],
}

# UZH-FPV dataset URLs with expected file sizes
# All sequences with public ground truth from http://rpg.ifi.uzh.ch/uzh-fpv.html
UZH_FPV_SEQUENCES = {
    # Indoor Forward sequences
    "indoor_forward_3": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/indoor_forward_3_snapdragon_with_gt.zip",
        "expected_size_mb": 842.8,
        "calib_type": "indoor_forward",
    },
    "indoor_forward_5": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/indoor_forward_5_snapdragon_with_gt.zip",
        "expected_size_mb": 1331.2,  # 1.3GB
        "calib_type": "indoor_forward",
    },
    "indoor_forward_6": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/indoor_forward_6_snapdragon_with_gt.zip",
        "expected_size_mb": 605.3,
        "calib_type": "indoor_forward",
    },
    "indoor_forward_7": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/indoor_forward_7_snapdragon_with_gt.zip",
        "expected_size_mb": 964.1,
        "calib_type": "indoor_forward",
    },
    "indoor_forward_9": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/indoor_forward_9_snapdragon_with_gt.zip",
        "expected_size_mb": 627.0,
        "calib_type": "indoor_forward",
    },
    "indoor_forward_10": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/indoor_forward_10_snapdragon_with_gt.zip",
        "expected_size_mb": 678.7,
        "calib_type": "indoor_forward",
    },
    # Indoor 45 sequences
    "indoor_45_2": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/indoor_45_2_snapdragon_with_gt.zip",
        "expected_size_mb": 643.5,
        "calib_type": "indoor_45",
    },
    "indoor_45_4": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/indoor_45_4_snapdragon_with_gt.zip",
        "expected_size_mb": 607.8,
        "calib_type": "indoor_45",
    },
    "indoor_45_9": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/indoor_45_9_snapdragon_with_gt.zip",
        "expected_size_mb": 664.0,
        "calib_type": "indoor_45",
    },
    "indoor_45_12": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/indoor_45_12_snapdragon_with_gt.zip",
        "expected_size_mb": 648.6,
        "calib_type": "indoor_45",
    },
    "indoor_45_13": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/indoor_45_13_snapdragon_with_gt.zip",
        "expected_size_mb": 534.9,
        "calib_type": "indoor_45",
    },
    "indoor_45_14": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/indoor_45_14_snapdragon_with_gt.zip",
        "expected_size_mb": 543.8,
        "calib_type": "indoor_45",
    },
    # Outdoor Forward sequences
    "outdoor_forward_1": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/outdoor_forward_1_snapdragon_with_gt.zip",
        "expected_size_mb": 664.8,
        "calib_type": "outdoor_forward",
    },
    "outdoor_forward_3": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/outdoor_forward_3_snapdragon_with_gt.zip",
        "expected_size_mb": 1126.4,  # 1.1GB
        "calib_type": "outdoor_forward",
    },
    "outdoor_forward_5": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/outdoor_forward_5_snapdragon_with_gt.zip",
        "expected_size_mb": 729.6,
        "calib_type": "outdoor_forward",
    },
    # Outdoor 45 sequences
    "outdoor_45_1": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/outdoor_45_1_snapdragon_with_gt.zip",
        "expected_size_mb": 723.3,
        "calib_type": "outdoor_45",
    },
    "outdoor_45_2": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/outdoor_45_2_snapdragon_with_gt.zip",
        "expected_size_mb": 633.5,
        "calib_type": "outdoor_45",
    },
}

# UZH-FPV calibration files (camera intrinsics + camera-IMU extrinsics)
UZH_FPV_CALIBRATION = {
    "indoor_forward": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/calib/indoor_forward_calib_snapdragon.zip",
        "expected_size_mb": 4.1,
    },
    "indoor_45": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/calib/indoor_45_calib_snapdragon.zip",
        "expected_size_mb": 2.2,
    },
    "outdoor_forward": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/calib/outdoor_forward_calib_snapdragon.zip",
        "expected_size_mb": 5.3,
    },
    "outdoor_45": {
        "url": "http://rpg.ifi.uzh.ch/datasets/uzh-fpv/calib/outdoor_45_calib_snapdragon.zip",
        "expected_size_mb": 3.5,
    },
}


def validate_file_size(file_path: Path, expected_size_mb: float, tolerance: float = 0.02) -> bool:
    """Validate downloaded file size within tolerance (default 2%).

    Args:
        file_path: Path to the file to validate
        expected_size_mb: Expected file size in megabytes
        tolerance: Allowed tolerance as a fraction (0.02 = 2%)

    Returns:
        True if file size is within tolerance, False otherwise
    """
    if not file_path.exists():
        return False
    actual_size_mb = file_path.stat().st_size / (1024 * 1024)
    return abs(actual_size_mb - expected_size_mb) / expected_size_mb < tolerance


def download_file(
    url: str,
    dest_path: Path,
    expected_size_mb: Optional[float] = None,
    chunk_size: int = 8192,
) -> bool:
    """Download a file with progress bar.

    Args:
        url: URL to download
        dest_path: Destination file path
        expected_size_mb: Expected file size in MB for validation (optional)
        chunk_size: Download chunk size

    Returns:
        True if download successful, False otherwise
    """
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))

        dest_path.parent.mkdir(parents=True, exist_ok=True)

        with open(dest_path, "wb") as f:
            with tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                desc=dest_path.name,
            ) as pbar:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))

        # Verify file size if expected size provided
        if expected_size_mb is not None:
            if not validate_file_size(dest_path, expected_size_mb):
                actual_size_mb = dest_path.stat().st_size / (1024 * 1024)
                print(f"Warning: File size mismatch for {dest_path.name}")
                print(f"  Expected: {expected_size_mb:.1f} MB")
                print(f"  Actual: {actual_size_mb:.1f} MB")
                # Don't fail - size may vary slightly

        return True

    except requests.exceptions.RequestException as e:
        print(f"Error downloading {url}: {e}")
        return False


def extract_archive(archive_path: Path, dest_dir: Path) -> bool:
    """Extract zip archive.

    Args:
        archive_path: Path to archive file
        dest_dir: Destination directory

    Returns:
        True if extraction successful
    """
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)

        if archive_path.suffix == ".zip":
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(dest_dir)
        else:
            print(f"Unknown archive format: {archive_path}")
            return False

        return True

    except Exception as e:
        print(f"Error extracting {archive_path}: {e}")
        return False


def extract_to_sequence_dir(archive_path: Path, seq_dir: Path) -> bool:
    """Extract archive contents into a sequence directory.

    Handles both ZIPs with:
    - Files at root level (extracts directly to seq_dir)
    - Single top-level folder (moves folder contents to seq_dir)

    Args:
        archive_path: Path to the ZIP archive
        seq_dir: Destination sequence directory

    Returns:
        True if extraction successful
    """
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            # Extract to temp
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(temp_path)

            # Check what was extracted (ignore macOS metadata folders)
            items = [p for p in temp_path.iterdir() if not p.name.startswith("__MACOSX")]

            if len(items) == 1 and items[0].is_dir():
                # Single folder - move it to become seq_dir
                shutil.move(str(items[0]), str(seq_dir))
            else:
                # Multiple items at root - create seq_dir and move all
                seq_dir.mkdir(parents=True, exist_ok=True)
                for item in items:
                    shutil.move(str(item), str(seq_dir / item.name))

        return True

    except Exception as e:
        print(f"Error extracting {archive_path} to {seq_dir}: {e}")
        return False


def download_euroc(data_root: Path) -> None:
    """Download EuRoC MAV Vicon Room 1 sequences from bulk package.

    The EuRoC dataset is now distributed as bulk packages from ETH Research Collection.
    Each package contains multiple sequences as nested ZIP files.

    Args:
        data_root: Root data directory
    """
    euroc_dir = data_root / "euroc"
    euroc_dir.mkdir(parents=True, exist_ok=True)

    sequences = EUROC_PACKAGE["sequences"]

    # Check if all sequences already exist
    existing = [seq for seq in sequences if (euroc_dir / seq).exists()]
    if len(existing) == len(sequences):
        print("All EuRoC Vicon Room 1 sequences already exist, skipping download")
        return

    print("\nDownloading EuRoC Vicon Room 1 package...")
    print(f"Destination: {euroc_dir}")
    print(f"Sequences: {', '.join(sequences)}")
    print(f"Expected size: {EUROC_PACKAGE['expected_size_mb']:.0f} MB")

    # Download bulk package to temp directory
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        archive_name = "vicon_room1.zip"
        archive_path = temp_path / archive_name

        print(f"\nDownloading {archive_name}...")
        if not download_file(EUROC_PACKAGE["url"], archive_path, EUROC_PACKAGE["expected_size_mb"]):
            print("Failed to download package")
            return

        # Extract bulk package
        print(f"Extracting {archive_name}...")
        extract_dir = temp_path / "extracted"
        if not extract_archive(archive_path, extract_dir):
            print("Failed to extract package")
            return

        # Clean up bulk archive to free space
        archive_path.unlink()

        # Find and extract individual sequences
        # The bulk ZIP may contain nested ZIPs or folders for each sequence
        for seq_name in sequences:
            seq_dest = euroc_dir / seq_name
            if seq_dest.exists():
                print(f"Skipping {seq_name} (already exists)")
                continue

            # Look for the sequence ZIP in extracted content
            seq_zip = None
            for zip_file in extract_dir.rglob("*.zip"):
                if seq_name in zip_file.name:
                    seq_zip = zip_file
                    break

            if seq_zip is not None:
                print(f"Extracting {seq_name}...")
                if extract_to_sequence_dir(seq_zip, seq_dest):
                    print(f"Successfully extracted {seq_name}")
                else:
                    print(f"Failed to extract {seq_name}")
                continue

            # Try looking for a folder with the sequence data directly
            found = False
            for folder in extract_dir.rglob(seq_name):
                if folder.is_dir():
                    print(f"Moving {seq_name} to {seq_dest}...")
                    shutil.move(str(folder), str(seq_dest))
                    print(f"Successfully extracted {seq_name}")
                    found = True
                    break

            if not found:
                print(f"Warning: Could not find {seq_name} in package")

    print("\nEuRoC Vicon Room 1 download complete!")


def download_uzh_fpv(data_root: Path, sequences: Optional[list] = None) -> None:
    """Download UZH-FPV sequences.

    Args:
        data_root: Root data directory
        sequences: List of sequences to download (None = all)
    """
    uzh_dir = data_root / "uzh_fpv"
    uzh_dir.mkdir(parents=True, exist_ok=True)

    if sequences is None:
        sequences = list(UZH_FPV_SEQUENCES.keys())

    print("\nDownloading UZH-FPV sequences...")
    print(f"Destination: {uzh_dir}")

    for seq_name in sequences:
        if seq_name not in UZH_FPV_SEQUENCES:
            print(f"Unknown sequence: {seq_name}")
            continue

        seq_info = UZH_FPV_SEQUENCES[seq_name]
        seq_dir = uzh_dir / seq_name

        # Skip if already exists
        if seq_dir.exists():
            print(f"Skipping {seq_name} (already exists)")
            continue

        print(f"\nDownloading {seq_name} ({seq_info['expected_size_mb']:.0f} MB)...")
        archive_path = uzh_dir / f"{seq_name}.zip"

        # Download with file size validation
        if not download_file(seq_info["url"], archive_path, seq_info["expected_size_mb"]):
            continue

        # Extract to sequence-specific directory
        print(f"Extracting {seq_name}...")
        if extract_to_sequence_dir(archive_path, seq_dir):
            # Clean up archive
            archive_path.unlink()
            print(f"Successfully downloaded {seq_name}")
        else:
            print(f"Failed to extract {seq_name}")


def download_uzh_fpv_calibration(data_root: Path, sequences: Optional[list] = None) -> None:
    """Download UZH-FPV calibration files.

    Downloads camera intrinsics and camera-IMU extrinsics YAML files
    and copies them to each sequence directory.

    Args:
        data_root: Root data directory
        sequences: List of sequences to download calibration for (None = all existing)
    """
    uzh_dir = data_root / "uzh_fpv"
    if not uzh_dir.exists():
        print("UZH-FPV directory not found. Download sequences first.")
        return

    # Determine which sequences need calibration
    if sequences is None:
        # Find all existing sequence directories
        sequences = [
            d.name for d in uzh_dir.iterdir()
            if d.is_dir() and d.name in UZH_FPV_SEQUENCES
        ]

    if not sequences:
        print("No UZH-FPV sequences found to add calibration to.")
        return

    # Group sequences by calibration type
    calib_types_needed = set()
    seq_by_calib = {}
    for seq_name in sequences:
        if seq_name not in UZH_FPV_SEQUENCES:
            continue
        calib_type = UZH_FPV_SEQUENCES[seq_name]["calib_type"]
        calib_types_needed.add(calib_type)
        if calib_type not in seq_by_calib:
            seq_by_calib[calib_type] = []
        seq_by_calib[calib_type].append(seq_name)

    print("\nDownloading UZH-FPV calibration files...")
    print(f"Calibration types: {', '.join(calib_types_needed)}")

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

        for calib_type in calib_types_needed:
            calib_info = UZH_FPV_CALIBRATION[calib_type]
            archive_path = temp_path / f"{calib_type}_calib.zip"

            print(f"\nDownloading {calib_type} calibration...")
            if not download_file(calib_info["url"], archive_path, calib_info["expected_size_mb"]):
                print(f"Failed to download {calib_type} calibration")
                continue

            # Extract to temp
            extract_dir = temp_path / f"{calib_type}_extracted"
            if not extract_archive(archive_path, extract_dir):
                print(f"Failed to extract {calib_type} calibration")
                continue

            # Find the camchain YAML file (camera intrinsics)
            yaml_files = list(extract_dir.rglob("camchain*.yaml"))
            if not yaml_files:
                yaml_files = list(extract_dir.rglob("*.yaml"))

            if not yaml_files:
                print(f"No YAML calibration files found for {calib_type}")
                continue

            # Copy calibration to each sequence of this type
            for seq_name in seq_by_calib[calib_type]:
                seq_dir = uzh_dir / seq_name
                if not seq_dir.exists():
                    continue

                # Copy all YAML files to sequence directory
                for yaml_file in yaml_files:
                    dest = seq_dir / yaml_file.name
                    shutil.copy2(yaml_file, dest)
                    print(f"  Copied {yaml_file.name} to {seq_name}/")

    print("\nUZH-FPV calibration download complete!")


def download_tii_racing(data_root: Path) -> None:
    """Download TII-Racing dataset from GitHub.

    Clones the repository and runs the data_downloader.sh script to fetch
    the actual flight data.

    Args:
        data_root: Root data directory
    """
    tii_dir = data_root / "tii_racing"

    # Check if already exists
    if tii_dir.exists() and (tii_dir / "data").exists():
        print("TII-Racing dataset already exists, skipping download")
        return

    print("\nDownloading TII-Racing dataset...")
    print(f"Destination: {tii_dir}")
    print(f"Repository: {TII_RACING_REPO}")

    # Clone repository
    if not tii_dir.exists():
        print("\nCloning repository...")
        result = subprocess.run(
            ["git", "clone", TII_RACING_REPO, str(tii_dir)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(f"Failed to clone repository: {result.stderr}")
            return
        print("Repository cloned successfully")
    else:
        print("Repository already cloned")

    # Install requirements
    requirements_path = tii_dir / "requirements.txt"
    if requirements_path.exists():
        print("\nInstalling requirements...")
        subprocess.run(
            ["pip", "install", "-q", "-r", str(requirements_path)],
            capture_output=True,
        )

    # Run data downloader script
    downloader_script = tii_dir / "data_downloader.sh"
    if downloader_script.exists():
        print("\nRunning data downloader (this may take a while)...")
        print("Note: This downloads flight data from cloud storage")

        # Make script executable
        downloader_script.chmod(0o755)

        # Run from tii_dir
        result = subprocess.run(
            ["bash", str(downloader_script)],
            cwd=str(tii_dir),
            capture_output=False,  # Show output
        )
        if result.returncode != 0:
            print("Warning: data_downloader.sh may have encountered issues")
            print("You can run it manually from:", tii_dir)
    else:
        print(f"Warning: data_downloader.sh not found at {downloader_script}")
        print("You may need to download data manually")

    print("\nTII-Racing download complete!")
    print(f"Data location: {tii_dir}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Download drone racing datasets"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="./datasets",
        help="Root directory for datasets (relative to cwd or absolute)",
    )
    parser.add_argument(
        "--euroc-only",
        action="store_true",
        help="Only download EuRoC sequences",
    )
    parser.add_argument(
        "--uzh-only",
        action="store_true",
        help="Only download UZH-FPV sequences",
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=None,
        help="Specific UZH-FPV sequences to download",
    )
    parser.add_argument(
        "--calib-only",
        action="store_true",
        help="Only download calibration files (for existing UZH-FPV sequences)",
    )
    parser.add_argument(
        "--tii-racing",
        action="store_true",
        help="Download TII-Racing dataset (with gate labels)",
    )

    args = parser.parse_args()

    data_root = Path(args.data_root).expanduser().resolve()
    print(f"Data root: {data_root}")

    if args.calib_only:
        download_uzh_fpv_calibration(data_root, args.sequences)
    elif args.euroc_only:
        download_euroc(data_root)
    elif args.uzh_only:
        download_uzh_fpv(data_root, args.sequences)
        download_uzh_fpv_calibration(data_root, args.sequences)
    elif args.tii_racing:
        download_tii_racing(data_root)
    else:
        download_euroc(data_root)
        download_uzh_fpv(data_root, args.sequences)
        download_uzh_fpv_calibration(data_root, args.sequences)
        download_tii_racing(data_root)

    print("\nDownload complete!")
    print(f"Data saved to: {data_root}")


if __name__ == "__main__":
    main()
