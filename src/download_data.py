"""Fetch the raw dataset reproducibly.

Usage:  python -m src.download_data
If config.DATA_URL is empty the script just checks the file is already in data/raw/.
"""
import urllib.request
from .config import DATA_URL, RAW_PATH


def ensure_data():
    if RAW_PATH.exists():
        return RAW_PATH
    if not DATA_URL:
        raise FileNotFoundError(
            f"{RAW_PATH} is missing and config.DATA_URL is empty. "
            "Set DATA_URL to the dataset's direct download link."
        )
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DATA_URL, RAW_PATH)
    return RAW_PATH


if __name__ == "__main__":
    print("Data ready at", ensure_data())
