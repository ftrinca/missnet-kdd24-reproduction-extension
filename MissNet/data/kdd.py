import os
import numpy as np
from collections import defaultdict
from conversion import convert


def make_dir(path):
    os.makedirs(path, exist_ok=True)


def _sanitize_name(s: str):
    """Convert pollutant or station names into safe lowercase folder names."""
    return s.lower().replace(" ", "_").replace("/", "_")


def ensure_numeric_matrix(X_path):
    """
    conversion.py needs at least one NaN to avoid a plot crash.
    """
    X = np.loadtxt(X_path)
    if np.isnan(X).sum() == 0:
        X[0, 0] = np.nan
        print(f"[INFO] Injected safe NaN into {X_path}")
        np.savetxt(X_path, X, fmt="%.6f")


def build_kdd_data(
    tsf_filename="kdd_cup_2018_dataset_without_missing_values.tsf",
    cities=("Beijing", "London")
):
    """
    Build datasets grouped by pollutant:
    - One folder per (city, pollutant)
    - Rows: time
    - Columns: stations having that pollutant
    - Only stations belonging to the intersection across pollutants

    """

    base_root = "./original"
    kdd_root = os.path.join(base_root, "kdd")
    tsf_path = os.path.join(kdd_root, tsf_filename)

    if not os.path.isfile(tsf_path):
        raise FileNotFoundError(f"Missing TSF file: {tsf_path}")

    # city -> pollutant -> station -> array
    data_dict = {city: defaultdict(dict) for city in cities}

    # -----------------------
    # Parse TSF
    # -----------------------
    with open(tsf_path, "r") as f:
        for line in f:
            line = line.strip()
            if (not line) or line.startswith("#") or line.startswith("@"):
                continue

            parts = line.split(":")
            if len(parts) < 6:
                continue

            _, city, station, pollutant, start_time = parts[:5]
            values_str = ":".join(parts[5:])
            if city not in cities:
                continue

            vals = np.array(
                [float(v) for v in values_str.split(",") if v != ""],
                float
            )

            data_dict[city][pollutant][station] = vals

    # -----------------------
    # Build per city / per pollutant dataset
    # -----------------------
    for city in cities:

        pollutant_to_stations = {
            p: list(st_dict.keys())
            for p, st_dict in data_dict[city].items()
        }

        # Stations that appear in every pollutant
        all_pollutants = list(data_dict[city].keys())
        if len(all_pollutants) == 0:
            print(f"[WARNING] No pollutants found for {city}.")
            continue

        intersection_stations = set(pollutant_to_stations[all_pollutants[0]])
        for p in all_pollutants:
            intersection_stations &= set(pollutant_to_stations[p])

        intersection_stations = sorted(intersection_stations)
        if len(intersection_stations) == 0:
            print(f"[WARNING] No common stations across pollutants in {city}.")
            continue

        print(f"[INFO] {city}: stations kept (intersection) = {intersection_stations}")

        # For each pollutant, build matrix (T, D)
        for pollutant in all_pollutants:
            station_series = []
            for station in intersection_stations:
                arr = data_dict[city][pollutant][station]
                station_series.append(arr)

            # time alignment: truncate to minimum length
            T_min = min(len(a) for a in station_series)
            X = np.stack([a[:T_min] for a in station_series], axis=1)

            # Save in ./original/kdd/<city>/<pollutant>/data.txt
            city_folder = _sanitize_name(city)
            pollutant_folder = _sanitize_name(pollutant)
            out_dir = os.path.join(kdd_root, city_folder, pollutant_folder)
            make_dir(out_dir)

            out_path = os.path.join(out_dir, "data.txt")
            np.savetxt(out_path, X, fmt="%.6f")
            print(f"[KDD] Saved {out_path} shape={X.shape} (pollutant={pollutant})")


def convert_kdd():
    """
    After build_kdd_data(), discover all:
        ./original/kdd/<city>/<pollutant>/data.txt
    and call convert() for each MRTe value.
    """

    max_missing_len = 0.05
    min_missing_len = 0.0
    missing_rate_train = 0.1
    mrte_list = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8]

    kdd_root = "./original/kdd"
    dataset_names = []

    # Discover directories
    for city in sorted(os.listdir(kdd_root)):
        city_dir = os.path.join(kdd_root, city)
        if not os.path.isdir(city_dir):
            continue

        for pollutant in sorted(os.listdir(city_dir)):
            pollutant_dir = os.path.join(city_dir, pollutant)
            if not os.path.isdir(pollutant_dir):
                continue

            data_path = os.path.join(pollutant_dir, "data.txt")
            if os.path.isfile(data_path):
                ensure_numeric_matrix(data_path)
                dataset_names.append(os.path.join("kdd", city, pollutant))

    if len(dataset_names) == 0:
        print("[WARNING] No KDD datasets found after preprocessing.")
        return

    # Run conversion
    for mrte in mrte_list:
        for ds_name in dataset_names:
            print(f"\n=== {ds_name}, MRTe={mrte} ===")
            convert(
                ds_name,
                max_missing_len=max_missing_len,
                min_missing_len=min_missing_len,
                missing_rate_test=mrte,
                missing_rate_train=missing_rate_train
            )


if __name__ == "__main__":
    build_kdd_data()
    convert_kdd()
