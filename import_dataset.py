from io import BytesIO
from pathlib import Path
import re
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd


DATASET_URL = (
    "https://phm-datasets.s3.amazonaws.com/NASA/"
    "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
)
DATA_DIR = Path(__file__).resolve().parent / "data" / "CMAPSSData"
DATA_COLUMNS = [
    "unit_number",
    "time_in_cycles",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
    *[f"sensor_{number}" for number in range(1, 22)],
]
DATA_FILE_PATTERN = re.compile(r"(?:train|test|RUL)_FD00[1-4]\.txt$")


def download_dataset() -> None:
    """Download and extract the NASA CMAPSS text files if they are missing."""
    expected_files = {
        f"{prefix}_FD00{set_number}.txt"
        for set_number in range(1, 5)
        for prefix in ("train", "test", "RUL")
    }
    if expected_files.issubset({path.name for path in DATA_DIR.glob("*.txt")}):
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = DATA_DIR.parent / "cmapss_download.zip"
    try:
        urlretrieve(DATASET_URL, archive_path)
        with ZipFile(archive_path) as outer_archive:
            nested_archive_name = next(
                name
                for name in outer_archive.namelist()
                if Path(name).name == "CMAPSSData.zip"
            )
            with ZipFile(BytesIO(outer_archive.read(nested_archive_name))) as archive:
                for name in archive.namelist():
                    filename = Path(name).name
                    if DATA_FILE_PATTERN.fullmatch(filename):
                        (DATA_DIR / filename).write_bytes(archive.read(name))
    finally:
        archive_path.unlink(missing_ok=True)

    missing_files = expected_files - {path.name for path in DATA_DIR.glob("*.txt")}
    if missing_files:
        raise RuntimeError(f"Dataset archive is missing files: {sorted(missing_files)}")


def load_dataset(dataset: str = "FD001") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return the training, test, and RUL dataframes for FD001-FD004."""
    if dataset not in {"FD001", "FD002", "FD003", "FD004"}:
        raise ValueError("dataset must be one of FD001, FD002, FD003, or FD004")

    download_dataset()
    train = pd.read_csv(
        DATA_DIR / f"train_{dataset}.txt",
        sep=r"\s+",
        header=None,
        names=DATA_COLUMNS,
    )
    test = pd.read_csv(
        DATA_DIR / f"test_{dataset}.txt",
        sep=r"\s+",
        header=None,
        names=DATA_COLUMNS,
    )
    rul = pd.read_csv(DATA_DIR / f"RUL_{dataset}.txt", sep=r"\s+", header=None, names=["RUL"])
    return train, test, rul


if __name__ == "__main__":
    train_data, test_data, rul_data = load_dataset("FD001")
    print(f"FD001 training data: {train_data.shape}")
    print(f"FD001 test data: {test_data.shape}")
    print(f"FD001 RUL data: {rul_data.shape}")
    print(train_data.head())
