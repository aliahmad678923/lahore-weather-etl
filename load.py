"""Step 3 - LOAD: save the clean data into a SQLite database and a CSV file."""

import sqlite3
from pathlib import Path

# Both files are created right next to this script
DATABASE_FILE = Path(__file__).parent / "lahore_weather.db"
CSV_FILE = Path(__file__).parent / "lahore_weather.csv"
TABLE_NAME = "daily_weather"


def load(df):
    df = df.copy()
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")  # store dates as plain text, e.g. 2020-01-31

    connection = sqlite3.connect(DATABASE_FILE)
    # "replace" means running the pipeline again gives a fresh table, not duplicate rows
    df.to_sql(TABLE_NAME, connection, if_exists="replace", index=False)

    # Quick check that everything made it in
    row_count = connection.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}").fetchone()[0]
    connection.close()

    print(f"Loaded {row_count} rows into {DATABASE_FILE.name} (table: {TABLE_NAME})")

    # Save the same clean data as a CSV file, which opens in Excel
    df.to_csv(CSV_FILE, index=False)
    print(f"Saved {len(df)} rows to {CSV_FILE.name}")
