import argparse
from pathlib import Path

import pandas as pd


TARGET_COLUMNS = ["precip", "temp", "tempM", "tempN", "ET0", "flow"]


def compute_descriptive_stats(input_csv: str = "data.csv", output_csv: str = "descriptive_stats.csv") -> None:
    """Compute descriptive statistics for selected columns and save to CSV.

    Parameters
    ----------
    input_csv : str
        Path to the input CSV file containing the data.
    output_csv : str
        Path to the output CSV file for saving statistics.
    """
    df = pd.read_csv(input_csv)

    # Ensure columns exist and coerce to numeric (non-numeric becomes NaN)
    available_cols = [c for c in TARGET_COLUMNS if c in df.columns]
    if not available_cols:
        raise ValueError("None of the target columns are present in the input CSV.")

    for col in available_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    stats = df[available_cols].describe()
    stats.to_csv(output_csv)


def main():
    parser = argparse.ArgumentParser(description="Compute descriptive statistics and save to CSV.")
    script_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--input",
        default=script_dir / "data.csv",
        help="Input CSV path (default: data.csv beside this script)",
    )
    parser.add_argument(
        "--output",
        default=script_dir / "descriptive_stats.csv",
        help="Output CSV path (default: descriptive_stats.csv beside this script)",
    )
    args = parser.parse_args()

    compute_descriptive_stats(args.input, args.output)


if __name__ == "__main__":
    main()
