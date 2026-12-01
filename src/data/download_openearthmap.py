import os
import sys
import argparse
import urllib.request
import zipfile
import tarfile
from tqdm import tqdm


ZENODO_OPENEARTHMAP_URL = (
    "https://zenodo.org/api/records/7223446/files/OpenEarthMap.zip/content"
)


class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url: str, output_path: str):
    """Downloads a file from a URL with a visual progress bar."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    print(f"Downloading: {url} -> {output_path}")
    with DownloadProgressBar(
        unit="B", unit_scale=True, miniters=1, desc=os.path.basename(output_path)
    ) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)
    print(f"Download complete: {output_path}")


def extract_archive(archive_path: str, target_dir: str):
    """Extracts a zip or tar archive into target_dir."""
    print(f"Extracting {archive_path} into {target_dir}...")
    os.makedirs(target_dir, exist_ok=True)

    if archive_path.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(target_dir)
    elif archive_path.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(target_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")

    print(f"Extraction finished successfully into: {target_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Download and extract OpenEarthMap dataset for Point-Supervised Segmentation"
    )
    parser.add_argument(
        "--url",
        type=str,
        default=ZENODO_OPENEARTHMAP_URL,
        help="Direct HTTP/HTTPS URL to download OpenEarthMap zip/tar archive (default: Zenodo record)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/OpenEarthMap",
        help="Target folder to extract dataset into",
    )
    parser.add_argument(
        "--archive_path",
        type=str,
        default="data/OpenEarthMap.zip",
        help="Path where downloaded archive will be saved",
    )
    parser.add_argument(
        "--extract_only",
        action="store_true",
        help="Skip download and extract existing archive at --archive_path",
    )

    args = parser.parse_args()

    if not args.extract_only:
        if not os.path.exists(args.archive_path):
            download_file(args.url, args.archive_path)
        else:
            print(f"Archive already exists at '{args.archive_path}'. Skipping download.")

    if os.path.exists(args.archive_path):
        extract_archive(args.archive_path, args.output_dir)
        print(f"\nOpenEarthMap is ready at '{args.output_dir}'!")
    else:
        print(f"Error: Archive not found at '{args.archive_path}'", file=sys.stderr)


if __name__ == "__main__":
    main()
