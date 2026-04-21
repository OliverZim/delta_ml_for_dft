import polars as pl
import os
import zipfile
from ase.db import connect
from ase.io import read

RAW_DATA_DIR = "raw_data"
PROCESSED_DATA_DIR = "data"


def get_failed_indices() -> list[int]:
    with open(f"{RAW_DATA_DIR}/failed_indices.dat", "r") as f:
        failed_indices = [int(line.strip()) for line in f]
    return failed_indices


def build_molecule_database():
    failed_indices = get_failed_indices()
    with zipfile.ZipFile(f"{RAW_DATA_DIR}/xyzfiles.zip", "r") as z:
        z.extractall(path=f"{RAW_DATA_DIR}")

    # create an ase database from the extracted xyz files
    databse_path = os.path.join(PROCESSED_DATA_DIR, "molecules.db")
    db = connect(databse_path)
    for file in os.listdir(f"{RAW_DATA_DIR}/xyzfiles"):
        if file.endswith(".xyz"):
            index = int(file.split("_")[1].split(".")[0].lstrip("0") or "0")
            if index in failed_indices:
                print(f"Skipping index {index} due to failed processing.")
                continue
            atoms = read(os.path.join(f"{RAW_DATA_DIR}/xyzfiles", file))
            db.write(atoms, index=index)


def compress_data():
    # compress the processed data and move it to the data directory
    df = pl.read_csv(f"{RAW_DATA_DIR}/molecules_qm9.csv")
    df.write_parquet(f"{PROCESSED_DATA_DIR}/atomization.parquet")


if __name__ == "__main__":
    # unzip all the data from the raw_data directory
    print("=" * 50)
    print("Building molecule database from XYZ files...")

    build_molecule_database()

    print("Done building molecule database.")
    print("=" * 50)

    print("Compressing atomization data")
    compress_data()
    print("Done compressing atomization data.")
