import numpy as np
import torch
from torch.utils.data import Dataset


def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculates distance between two lat/lon points in kilometers.
    """

    radius = 6371.0

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )

    c = 2 * np.arcsin(np.sqrt(a))

    return radius * c


def build_distance_adjacency(df):
    """
    Builds a distance-aware adjacency matrix using station Lat/Lon.

    Nodes = rainfall stations
    Edge weight = exp(-distance / sigma)
    """

    station_info = (
        df[["FID", "Lat", "Lon"]]
        .drop_duplicates("FID")
        .sort_values("FID")
        .reset_index(drop=True)
    )

    station_ids = station_info["FID"].tolist()
    coords = station_info[["Lat", "Lon"]].values

    num_nodes = len(station_ids)

    distance_matrix = np.zeros(
        (num_nodes, num_nodes),
        dtype=np.float32
    )

    for i in range(num_nodes):
        for j in range(num_nodes):
            distance_matrix[i, j] = haversine_distance(
                coords[i, 0],
                coords[i, 1],
                coords[j, 0],
                coords[j, 1]
            )

    non_zero_distances = distance_matrix[distance_matrix > 0]

    if len(non_zero_distances) == 0:
        sigma = 1.0
    else:
        sigma = np.mean(non_zero_distances)

    adjacency = np.exp(
        -distance_matrix / sigma
    ).astype(np.float32)

    # Add self-loops
    adjacency = adjacency + np.eye(
        num_nodes,
        dtype=np.float32
    )

    # Symmetric normalization: D^(-1/2) A D^(-1/2)
    degree = np.sum(adjacency, axis=1)

    degree_inv_sqrt = np.power(
        degree,
        -0.5
    )

    degree_inv_sqrt[np.isinf(degree_inv_sqrt)] = 0.0

    degree_matrix_inv_sqrt = np.diag(
        degree_inv_sqrt
    ).astype(np.float32)

    normalized_adjacency = (
        degree_matrix_inv_sqrt
        @ adjacency
        @ degree_matrix_inv_sqrt
    ).astype(np.float32)

    return normalized_adjacency, station_ids


class GraphRainfallSequenceDataset(Dataset):
    """
    Memory-safe graph sequence dataset.

    Each sample:
        X = last 30 days for all stations
        y = next-day rainy label for all stations

    X shape:
        window_size, num_stations, num_features

    y shape:
        num_stations
    """

    def __init__(
        self,
        df,
        feature_columns,
        station_ids,
        window_size=30
    ):
        self.window_size = window_size
        self.feature_columns = feature_columns
        self.station_ids = station_ids
        self.num_nodes = len(station_ids)

        df = df.copy()
        df["Date"] = np.array(df["Date"], dtype="datetime64[ns]")

        df = df[df["FID"].isin(station_ids)]

        df = df.sort_values(
            ["Date", "FID"]
        )

        features_list = []
        targets_list = []
        valid_dates = []

        for date, group in df.groupby("Date", sort=True):
            group = group.drop_duplicates("FID")

            if group["FID"].nunique() != self.num_nodes:
                continue

            group = (
                group.set_index("FID")
                .loc[station_ids]
                .reset_index()
            )

            features = group[feature_columns].to_numpy(
                dtype=np.float32
            )

            targets = group["is_rainy"].to_numpy(
                dtype=np.float32
            )

            features_list.append(features)
            targets_list.append(targets)
            valid_dates.append(date)

        self.features = np.stack(
            features_list,
            axis=0
        ).astype(np.float32)

        self.targets = np.stack(
            targets_list,
            axis=0
        ).astype(np.float32)

        self.valid_dates = valid_dates

    def __len__(self):
        return len(self.features) - self.window_size

    def __getitem__(self, index):
        X = self.features[
            index:index + self.window_size
        ]

        y = self.targets[
            index + self.window_size
        ]

        return torch.from_numpy(X), torch.from_numpy(y)

    def get_targets_flat(self):
        return self.targets[
            self.window_size:
        ].reshape(-1).astype(np.float32)