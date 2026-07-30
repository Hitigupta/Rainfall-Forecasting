import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.models.base_model import BaseModel


class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x

        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dilation,
        dropout_rate
    ):
        super(TemporalBlock, self).__init__()

        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation
        )

        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout_rate)

        self.conv2 = nn.Conv1d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation
        )

        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout_rate)

        self.downsample = None

        if in_channels != out_channels:
            self.downsample = nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1
            )

        self.final_relu = nn.ReLU()

    def forward(self, x):
        out = self.conv1(x)
        out = self.chomp1(out)
        out = self.relu1(out)
        out = self.dropout1(out)

        out = self.conv2(out)
        out = self.chomp2(out)
        out = self.relu2(out)
        out = self.dropout2(out)

        residual = x

        if self.downsample is not None:
            residual = self.downsample(x)

        return self.final_relu(out + residual)


class GraphConvolution(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim
    ):
        super(GraphConvolution, self).__init__()

        self.linear = nn.Linear(
            input_dim,
            output_dim
        )

    def forward(self, x, adjacency):
        """
        x shape:
            batch, num_nodes, input_dim

        adjacency shape:
            num_nodes, num_nodes
        """

        support = self.linear(x)

        out = torch.einsum(
            "ij,bjf->bif",
            adjacency,
            support
        )

        return out


class TCNGCNNetwork(nn.Module):
    def __init__(
        self,
        input_size,
        adjacency_matrix,
        tcn_channels=None,
        kernel_size=3,
        tcn_dropout=0.2,
        gcn_hidden_size=64,
        dense_dropout=0.3
    ):
        super(TCNGCNNetwork, self).__init__()

        if tcn_channels is None:
            tcn_channels = [32, 64, 64]

        self.register_buffer(
            "adjacency",
            torch.tensor(
                adjacency_matrix,
                dtype=torch.float32
            )
        )

        tcn_layers = []
        in_channels = input_size

        for i, out_channels in enumerate(tcn_channels):
            dilation = 2 ** i

            tcn_layers.append(
                TemporalBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout_rate=tcn_dropout
                )
            )

            in_channels = out_channels

        self.tcn = nn.Sequential(*tcn_layers)

        tcn_output_size = tcn_channels[-1]

        self.gcn1 = GraphConvolution(
            tcn_output_size,
            gcn_hidden_size
        )

        self.gcn2 = GraphConvolution(
            gcn_hidden_size,
            gcn_hidden_size
        )

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dense_dropout)

        self.fc1 = nn.Linear(
            tcn_output_size + gcn_hidden_size,
            64
        )

        self.fc2 = nn.Linear(
            64,
            1
        )

    def forward(self, x):
        """
        x shape:
            batch, window_size, num_nodes, num_features
        """

        batch_size, window_size, num_nodes, num_features = x.shape

        # Convert to:
        # batch*num_nodes, num_features, window_size
        x_tcn = (
            x.permute(0, 2, 3, 1)
            .contiguous()
            .view(batch_size * num_nodes, num_features, window_size)
        )

        tcn_out = self.tcn(x_tcn)

        # Last timestep representation from TCN
        temporal_features = tcn_out[:, :, -1]

        # Convert back:
        # batch, num_nodes, tcn_channels
        temporal_features = temporal_features.view(
            batch_size,
            num_nodes,
            -1
        )

        spatial_features = self.gcn1(
            temporal_features,
            self.adjacency
        )

        spatial_features = self.relu(spatial_features)
        spatial_features = self.dropout(spatial_features)

        spatial_features = self.gcn2(
            spatial_features,
            self.adjacency
        )

        spatial_features = self.relu(spatial_features)

        combined = torch.cat(
            [temporal_features, spatial_features],
            dim=-1
        )

        out = self.dropout(combined)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)

        # batch, num_nodes
        out = out.squeeze(-1)

        return out


class TCNGCNModel(BaseModel):
    def __init__(
        self,
        input_size,
        adjacency_matrix,
        learning_rate=0.001,
        batch_size=64,
        epochs=20,
        patience=3
    ):
        np.random.seed(42)
        torch.manual_seed(42)

        self.input_size = input_size
        self.adjacency_matrix = adjacency_matrix
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("Using device:", self.device)

        self.model = TCNGCNNetwork(
            input_size=input_size,
            adjacency_matrix=adjacency_matrix,
            tcn_channels=[32, 64, 64],
            kernel_size=3,
            tcn_dropout=0.2,
            gcn_hidden_size=64,
            dense_dropout=0.3
        ).to(self.device)

        self.criterion = nn.BCEWithLogitsLoss()

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )

    def fit_loader(self, train_loader, val_loader=None):
        best_val_loss = float("inf")
        best_model_state = None
        patience_counter = 0

        for epoch in range(self.epochs):
            self.model.train()

            train_loss = 0.0

            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                self.optimizer.zero_grad()

                outputs = self.model(batch_X)

                loss = self.criterion(
                    outputs,
                    batch_y
                )

                loss.backward()

                self.optimizer.step()

                train_loss += loss.item()

            avg_train_loss = train_loss / len(train_loader)

            if val_loader is not None:
                val_loss = self._validation_loss_loader(
                    val_loader
                )

                print(
                    f"Epoch [{epoch + 1}/{self.epochs}] "
                    f"Train Loss: {avg_train_loss:.4f} "
                    f"Val Loss: {val_loss:.4f}"
                )

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = copy.deepcopy(
                        self.model.state_dict()
                    )
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= self.patience:
                    print("Early stopping triggered.")
                    break

            else:
                print(
                    f"Epoch [{epoch + 1}/{self.epochs}] "
                    f"Train Loss: {avg_train_loss:.4f}"
                )

        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

    def _validation_loss_loader(self, val_loader):
        self.model.eval()

        total_loss = 0.0

        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                outputs = self.model(batch_X)

                loss = self.criterion(
                    outputs,
                    batch_y
                )

                total_loss += loss.item()

        return total_loss / len(val_loader)

    def predict_proba_loader(self, data_loader):
        self.model.eval()

        probabilities = []

        with torch.no_grad():
            for batch_X, _ in data_loader:
                batch_X = batch_X.to(self.device)

                logits = self.model(batch_X)
                probs = torch.sigmoid(logits)

                probabilities.extend(
                    probs.cpu().numpy().reshape(-1)
                )

        probabilities = np.array(
            probabilities,
            dtype=np.float32
        )

        return np.column_stack(
            [1 - probabilities, probabilities]
        )

    def predict_loader(self, data_loader):
        probabilities = self.predict_proba_loader(
            data_loader
        )[:, 1]

        return (probabilities >= 0.5).astype(int)

    def fit(self, X, y, X_val=None, y_val=None):
        X_tensor = torch.from_numpy(X).float()
        y_tensor = torch.from_numpy(y).float()

        train_dataset = TensorDataset(
            X_tensor,
            y_tensor
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )

        val_loader = None

        if X_val is not None and y_val is not None:
            X_val_tensor = torch.from_numpy(X_val).float()
            y_val_tensor = torch.from_numpy(y_val).float()

            val_dataset = TensorDataset(
                X_val_tensor,
                y_val_tensor
            )

            val_loader = DataLoader(
                val_dataset,
                batch_size=self.batch_size,
                shuffle=False
            )

        self.fit_loader(
            train_loader,
            val_loader
        )

    def predict_proba(self, X):
        self.model.eval()

        X_tensor = torch.from_numpy(X).float()

        loader = DataLoader(
            X_tensor,
            batch_size=self.batch_size,
            shuffle=False
        )

        probabilities = []

        with torch.no_grad():
            for batch_X in loader:
                batch_X = batch_X.to(self.device)

                logits = self.model(batch_X)
                probs = torch.sigmoid(logits)

                probabilities.extend(
                    probs.cpu().numpy().reshape(-1)
                )

        probabilities = np.array(
            probabilities,
            dtype=np.float32
        )

        return np.column_stack(
            [1 - probabilities, probabilities]
        )

    def predict(self, X):
        probabilities = self.predict_proba(X)[:, 1]

        return (probabilities >= 0.5).astype(int)

    def save(self, path):
        torch.save(
            self.model.state_dict(),
            path
        )