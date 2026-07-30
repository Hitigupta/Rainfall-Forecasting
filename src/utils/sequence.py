import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class RainfallSequenceStore:
    """
    Stores station-level arrays once in memory.

    The train, validation and test datasets reuse this store,
    preventing three complete copies of the feature data.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        feature_columns: list[str]
    ):
        self.feature_columns = feature_columns

        self.station_ids = []
        self.station_features = []
        self.station_targets = []
        self.station_years = []
        self.station_dates = []

        df = (
            df.sort_values(["FID", "Date"])
            .reset_index(drop=True)
        )

        for fid, station_df in df.groupby(
            "FID",
            sort=True
        ):
            station_df = (
                station_df.sort_values("Date")
                .reset_index(drop=True)
            )

            features = station_df[
                feature_columns
            ].to_numpy(dtype=np.float32)

            targets = station_df[
                "is_rainy"
            ].to_numpy(dtype=np.float32)

            dates = pd.to_datetime(
                station_df["Date"]
            ).to_numpy(dtype="datetime64[ns]")

            years = pd.DatetimeIndex(
                station_df["Date"]
            ).year.to_numpy(dtype=np.int16)

            self.station_ids.append(fid)
            self.station_features.append(features)
            self.station_targets.append(targets)
            self.station_dates.append(dates)
            self.station_years.append(years)


class RainfallPeriodSequenceDataset(Dataset):
    """
    Memory-safe sequence dataset for a selected target-year period.

    Input:
        previous `window_size` rows ending on day t

    Target:
        is_rainy on day t+1

    Validation and test sequences may use historical context from
    the immediately preceding period, but their target dates remain
    strictly inside their assigned period.
    """

    def __init__(
        self,
        store: RainfallSequenceStore,
        window_size: int,
        target_start_year: int | None = None,
        target_end_year: int | None = None
    ):
        self.store = store
        self.window_size = window_size
        self.target_start_year = target_start_year
        self.target_end_year = target_end_year

        self.station_target_indices = []
        self.sequence_counts = []

        for years in self.store.station_years:
            all_indices = np.arange(
                len(years),
                dtype=np.int64
            )

            valid_mask = all_indices >= window_size

            if target_start_year is not None:
                valid_mask &= years >= target_start_year

            if target_end_year is not None:
                valid_mask &= years <= target_end_year

            target_indices = all_indices[valid_mask]

            self.station_target_indices.append(
                target_indices
            )

            self.sequence_counts.append(
                len(target_indices)
            )

        self.cumulative_counts = np.cumsum(
            self.sequence_counts,
            dtype=np.int64
        )

        if len(self.cumulative_counts) == 0:
            raise ValueError(
                "No stations were found in the sequence store."
            )

        if self.cumulative_counts[-1] == 0:
            raise ValueError(
                "No valid sequences were found for this period."
            )

    def __len__(self) -> int:
        return int(self.cumulative_counts[-1])

    def __getitem__(self, index: int):
        index = int(index)

        station_index = int(
            np.searchsorted(
                self.cumulative_counts,
                index,
                side="right"
            )
        )

        previous_count = 0

        if station_index > 0:
            previous_count = int(
                self.cumulative_counts[
                    station_index - 1
                ]
            )

        local_index = index - previous_count

        target_index = int(
            self.station_target_indices[
                station_index
            ][local_index]
        )

        sequence_start = (
            target_index - self.window_size
        )

        sequence_end = target_index

        features = self.store.station_features[
            station_index
        ]

        targets = self.store.station_targets[
            station_index
        ]

        x = features[
            sequence_start:sequence_end
        ]

        y = targets[target_index]

        return (
            torch.from_numpy(x),
            torch.tensor(
                y,
                dtype=torch.float32
            )
        )

    def get_targets(self) -> np.ndarray:
        target_parts = []

        for station_index, target_indices in enumerate(
            self.station_target_indices
        ):
            station_targets = (
                self.store.station_targets[
                    station_index
                ][target_indices]
            )

            target_parts.append(station_targets)

        return np.concatenate(
            target_parts
        ).astype(np.float32)

    def get_target_fids(self) -> np.ndarray:
        fid_parts = []

        for station_index, target_indices in enumerate(
            self.station_target_indices
        ):
            fid = self.store.station_ids[
                station_index
            ]

            fid_parts.append(
                np.full(
                    len(target_indices),
                    fid
                )
            )

        return np.concatenate(fid_parts)

    def get_target_dates(self) -> np.ndarray:
        date_parts = []

        for station_index, target_indices in enumerate(
            self.station_target_indices
        ):
            dates = (
                self.store.station_dates[
                    station_index
                ][target_indices]
            )

            date_parts.append(dates)

        return np.concatenate(date_parts)