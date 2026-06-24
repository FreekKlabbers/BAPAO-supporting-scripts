import os
import re

import pandas as pd

# Set up your paths
DATA_FOLDER = r"data\raw_data"
output_folder = "data"
# Replace with the actual name of your massive CSV file
INPUT_FILE = "Arts_2019_raw.csv"
path = os.path.join(DATA_FOLDER, INPUT_FILE)

# Ensure the output directory exists
os.makedirs(output_folder, exist_ok=True)

# Read the CSV without headers so we can parse the metadata in row 3 (index 2)
df = pd.read_csv(path, header=None)


# Helper function to extract material and time to build the filename
def clean_metadata(meta_str):
    if pd.isna(meta_str):
        return "Unknown", "Unknown"

    # Cleans the formatting (e.g., changes "Al\-(2)O\-(3) 120 s" to "Al2O3 120 s")
    clean_str = re.sub(r"\\-\((\d+)\)", r"\1", str(meta_str))

    # Split into material and time
    parts = clean_str.strip().split(" ")
    material = parts[0]
    time = "".join(parts[1:])  # Combines the number and 's' (e.g., "120s")

    return material, time


# Iterate through column pairs (0, 2, 4, 6...)
for i in range(0, df.shape[1], 2):
    # Extract the metadata from the 3rd row (index 2)
    meta_str = df.iloc[2, i + 1]
    print(meta_str)

    # Skip if this column block is empty
    if pd.isna(meta_str):
        continue

    material, time = clean_metadata(meta_str)

    # Extract the actual data starting from the 4th row (index 3)
    profile = df.iloc[3:, i : i + 2].copy()
    profile.columns = ["Distance", "Normalized signal"]

    # Convert strings like '--' to NaN, then drop the NaNs
    profile["Distance"] = pd.to_numeric(profile["Distance"], errors="coerce")
    profile["Normalized signal"] = pd.to_numeric(
        profile["Normalized signal"], errors="coerce"
    )
    profile = profile.dropna(how="any")

    # Drop all negative distance values
    profile = profile[profile["Distance"] >= 0]

    # Normalize the distance by 500
    profile["Distance"] = profile["Distance"] / 500

    # Construct the output filename
    output_filename = f"{material}_arts_{time}.csv"
    output_path = os.path.join(output_folder, output_filename)

    # Save the cleaned dataframe to CSV without the index
    profile.to_csv(output_path, index=False)
    print(f"Saved: {output_filename} ({len(profile)} rows)")

print("Data extraction complete!")
