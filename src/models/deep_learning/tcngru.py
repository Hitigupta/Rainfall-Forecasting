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


class TCNGRUNetwork(nn.Module):
    def __init__(
        self,
        input_size,
        tcn_channels=None,
        kernel_size=3,
        tcn_dropout=0.2,
        gru_hidden_size=96,
        gru_layers=1,
        dense_dropout=0.3
    ):
        super(TCNGRUNetwork, self).__init__()

        if tcn_channels is None:
            tcn_channels = [32, 64, 64]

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

        self.gru = nn.GRU(
            input_size=tcn_channels[-1],
            hidden_size=gru_hidden_size,
            num_layers=gru_layers,
            batch_first=True
        )

        self.dropout = nn.Dropout(dense_dropout)

        self.fc1 = nn.Linear(gru_hidden_size, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # x: batch, sequence_length, features
        x = x.permute(0, 2, 1)

        # TCN output: batch, channels, sequence_length
        tcn_out = self.tcn(x)

        # GRU input: batch, sequence_length, channels
        tcn_out = tcn_out.permute(0, 2, 1)

        gru_out, _ = self.gru(tcn_out)

        out = gru_out[:, -1, :]

        out = self.dropout(out)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)

        return out


class TCNGRUModel(BaseModel):
    def __init__(
        self,
        input_size,
        learning_rate=0.001,
        batch_size=64,
        epochs=20,
        patience=3
    ):
        np.random.seed(42)
        torch.manual_seed(42)

        self.input_size = input_size
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("Using device:", self.device)

        self.model = TCNGRUNetwork(
            input_size=input_size,
            tcn_channels=[32, 64, 64],
            kernel_size=3,
            tcn_dropout=0.2,
            gru_hidden_size=96,
            gru_layers=1,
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
                batch_y = batch_y.to(self.device).view(-1, 1)

                self.optimizer.zero_grad()

                outputs = self.model(batch_X)

                loss = self.criterion(outputs, batch_y)

                loss.backward()

                self.optimizer.step()

                train_loss += loss.item()

            avg_train_loss = train_loss / len(train_loader)

            if val_loader is not None:
                val_loss = self._validation_loss_loader(val_loader)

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
                batch_y = batch_y.to(self.device).view(-1, 1)

                outputs = self.model(batch_X)

                loss = self.criterion(outputs, batch_y)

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
                    probs.cpu().numpy().flatten()
                )

        probabilities = np.array(probabilities)

        return np.column_stack(
            [1 - probabilities, probabilities]
        )

    def predict_loader(self, data_loader):
        probabilities = self.predict_proba_loader(data_loader)[:, 1]

        return (probabilities >= 0.5).astype(int)

    def fit(self, X, y, X_val=None, y_val=None):
        X_tensor = torch.from_numpy(X).float()
        y_tensor = torch.from_numpy(y).float().view(-1, 1)

        train_dataset = TensorDataset(X_tensor, y_tensor)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )

        val_loader = None

        if X_val is not None and y_val is not None:
            X_val_tensor = torch.from_numpy(X_val).float()
            y_val_tensor = torch.from_numpy(y_val).float().view(-1, 1)

            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

            val_loader = DataLoader(
                val_dataset,
                batch_size=self.batch_size,
                shuffle=False
            )

        self.fit_loader(train_loader, val_loader)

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
                    probs.cpu().numpy().flatten()
                )

        probabilities = np.array(probabilities)

        return np.column_stack(
            [1 - probabilities, probabilities]
        )

    def predict(self, X):
        probabilities = self.predict_proba(X)[:, 1]

        return (probabilities >= 0.5).astype(int)

    def save(self, path):
        torch.save(self.model.state_dict(), path)