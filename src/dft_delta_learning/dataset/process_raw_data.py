"""Utilities to convert raw QM9 data into training-ready formats."""

import os
import zipfile

import polars as pl
from ase.db import connect
from ase.io import read

# TODO: Make these configurable
RAW_DATA_DIR = "raw_data"
PROCESSED_DATA_DIR = "data"


def get_failed_indices() -> set[int]:
    """Load indices that failed preprocessing from the raw data directory.

    Returns:
        Set of molecule indices to skip.
    """
    with open(f"{RAW_DATA_DIR}/failed_indices.dat", "r") as f:
        failed_indices = {int(line.strip()) for line in f}
    return failed_indices


def build_molecule_database() -> None:
    """Create an ASE database from raw XYZ files, skipping failures."""
    failed_indices = get_failed_indices()
    with zipfile.ZipFile(f"{RAW_DATA_DIR}/xyzfiles.zip", "r") as z:
        z.extractall(path=f"{RAW_DATA_DIR}")

    # create an ASE database from the extracted xyz files
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    database_path = os.path.join(PROCESSED_DATA_DIR, "molecules.db")
    xyz_dir = os.path.join(RAW_DATA_DIR, "xyzfiles")

    with connect(database_path, append=False) as db:
        for file in sorted(os.listdir(xyz_dir)):
            if not file.endswith(".xyz"):
                continue

            index = int(file.split("_")[1].split(".")[0].lstrip("0") or "0")
            if index in failed_indices:
                print(f"Skipping index {index} due to failed processing.")
                continue

            atoms = read(os.path.join(xyz_dir, file))
            db.write(atoms, index=index)


def compress_data() -> None:
    """Convert raw CSV labels into a compressed parquet file."""
    # compress the processed data and move it to the data directory
    df = pl.read_csv(f"{RAW_DATA_DIR}/molecules_qm9.csv")
    df.write_parquet(f"{PROCESSED_DATA_DIR}/atomization.parquet")


def process_raw_data() -> None:
    """Run the full raw data processing pipeline."""
    # unzip all the data from the raw_data directory
    print("=" * 50)
    print("Building molecule database from XYZ files...")

    build_molecule_database()

    print("Done building molecule database.")
    print("=" * 50)

    print("Compressing atomization data")
    compress_data()
    print("Done compressing atomization data.")


if __name__ == "__main__":
    process_raw_data()
