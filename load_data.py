import os
import glob
import pandas as pd


class StockDataLoader:
    def __init__(self, filename: str, data_dir: str = "data"):
        path_in_dir = os.path.join(data_dir, filename)
        if os.path.exists(filename):
            self.filepath = filename
        elif os.path.exists(path_in_dir):
            self.filepath = path_in_dir
        else:
            # Fall back to first available CSV in data_dir
            csvs = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
            if not csvs:
                raise FileNotFoundError(f"'{filename}' not found and no CSVs in '{data_dir}/'")
            self.filepath = csvs[0]
            print(f"[load_data] '{filename}' not found — loading '{self.filepath}' instead.")

    def run(self) -> pd.DataFrame:
        df = pd.read_csv(self.filepath)
        df.columns = df.columns.str.strip()
        df["Date"] = pd.to_datetime(df["Date"], utc=True)
        df = df.sort_values("Date").reset_index(drop=True)
        return df