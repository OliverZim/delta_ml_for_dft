import polars as pl
import os
import zipfile

RAW_DATA_DIR = "raw_data"
PROCESSED_DATA_DIR = "data"


def unzip_csvs(zipped_dir, target_dir):
    # Create the output folder if it doesn't exist
    os.makedirs(target_dir, exist_ok=True)

    with zipfile.ZipFile(zipped_dir, "r") as z:
        # Filter the list of files inside the zip
        csv_files = [f for f in z.namelist() if f.endswith(".csv")]
        for file in csv_files:
            z.extract(file, path=target_dir)


if __name__ == "__main__":
    # unzip all the data from the raw_data directory
    print("=" * 50)
    print("Unzipping the datasets...")
    unzip_csvs(f"{RAW_DATA_DIR}/SZ.zip", f"{RAW_DATA_DIR}")
    unzip_csvs(f"{RAW_DATA_DIR}/DZP.zip", f"{RAW_DATA_DIR}")
    unzip_csvs(f"{RAW_DATA_DIR}/TZP.zip", f"{RAW_DATA_DIR}")
    unzip_csvs(f"{RAW_DATA_DIR}/XTB.zip", f"{RAW_DATA_DIR}")
    with zipfile.ZipFile(f"{RAW_DATA_DIR}/xyzfiles.zip", "r") as z:
        z.extractall(path=f"{PROCESSED_DATA_DIR}")

    # load the relevant data
    df_sz = pl.read_csv(f"{RAW_DATA_DIR}/SZ/molecules/molecules.csv")
    df_dzp = pl.read_csv(f"{RAW_DATA_DIR}/DZP/molecules/molecules.csv")
    df_tzp = pl.read_csv(f"{RAW_DATA_DIR}/TZP/molecules/molecules.csv")
    df_xtb = pl.read_csv(f"{RAW_DATA_DIR}/XTB/molecules/molecules.csv")
    df_tzp_with_bond = pl.read_csv(f"{RAW_DATA_DIR}/molecules_bonds_tzp_energies.csv")

    # extract meta data from tzp_with_bonds dataset
    print("=" * 50)
    print("Extracting meta data")
    meta_cols = [
        "index",
        "smiles",
        "chemformula",
        "C_s_C",
        "C_d_C",
        "C_t_C",
        "C_C_A",
        "C_s_H",
        "C_s_O",
        "C_d_O",
        "C_t_O",
        "C_O_A",
        "C_s_N",
        "C_d_N",
        "C_t_N",
        "C_N_A",
        "C_s_F",
        "O_s_O",
        "O_d_O",
        "O_O_A",
        "O_s_H",
        "O_s_N",
        "O_d_N",
        "O_t_N",
        "O_N_A",
        "O_s_F",
        "N_s_N",
        "N_d_N",
        "N_t_N",
        "N_N_A",
        "N_s_H",
        "N_s_F",
        "F_s_H",
    ]

    df_meta = df_tzp_with_bond.select(meta_cols)

    # load the error indices
    with open(f"{RAW_DATA_DIR}/failed_indices.dat", "r") as f:
        error_ids = [int(line.strip()) for line in f.readlines() if line.strip()]

    # remove the erroneous rows from all datasets (df_tzp_with_bonds does not contain them)
    print("=" * 50)
    print(f"Removing {len(error_ids)} erroneous rows from the datasets...")

    shape_before = df_sz.shape
    df_sz = df_sz.filter(~pl.col("index").is_in(error_ids))
    shape_after = df_sz.shape
    print(
        f"TZP Data: before removal: df_sz shape: {shape_before}, after removal: df_sz shape: {shape_after}, removed {shape_before[0] - shape_after[0]} rows."
    )

    shape_before = df_dzp.shape
    df_dzp = df_dzp.filter(~pl.col("index").is_in(error_ids))
    shape_after = df_dzp.shape
    print(
        f"TZP Data: before removal: df_dzp shape: {shape_before}, after removal: df_dzp shape: {shape_after}, removed {shape_before[0] - shape_after[0]} rows."
    )

    shape_before = df_tzp.shape
    df_tzp = df_tzp.filter(~pl.col("index").is_in(error_ids))
    shape_after = df_tzp.shape
    print(
        f"TZP Data: before removal: df_tzp shape: {shape_before}, after removal: df_tzp shape: {shape_after}, removed {shape_before[0] - shape_after[0]} rows."
    )

    shape_before = df_xtb.shape
    df_xtb = df_xtb.filter(~pl.col("index").is_in(error_ids))
    shape_after = df_xtb.shape
    print(
        f"XTB Data: before removal: df_xtb shape: {shape_before}, after removal: df_xtb shape: {shape_after}, removed {shape_before[0] - shape_after[0]} rows."
    )

    # add G4MP2 energies to df_tzp
    print("=" * 50)
    print("Adding G4MP2 energies to the TZP dataset...")
    df_tzp = df_tzp.join(
        df_tzp_with_bond.select(["index", "G4MP2"]),
        on="index",
        how="left",
    )

    # save the cleaned datasets
    print("=" * 50)
    os.makedirs("data/", exist_ok=True)
    df_meta.write_parquet("data/meta.parquet")
    df_sz.write_parquet("data/sz.parquet")
    df_dzp.write_parquet("data/dzp.parquet")
    df_tzp.write_parquet("data/tzp.parquet")
    df_xtb.write_parquet("data/xtb.parquet")
    print("Data processing complete. Cleaned datasets saved to the 'data/' directory.")
