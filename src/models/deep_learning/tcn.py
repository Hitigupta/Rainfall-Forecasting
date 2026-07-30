import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.models.base_model import BaseModel


class Chomp1d(nn.Module):
    """
    Removes extra padding from causal convolution.
    """

    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x

        return x[:, :, :-self.chomp_size].contiguous()


class TCNResidualBlock(nn.Module):
    """
    TCN residual block with causal dilated convolutions.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dilation,
        dropout
    ):
        super(TCNResidualBlock, self).__init__()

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
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation
        )

        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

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


class TCNNetwork(nn.Module):
    """
    TCN Architecture:

    Input Sequence
    -> Residual Block, dilation = 1
    -> Residual Block, dilation = 2
    -> Residual Block, dilation = 4
    -> Global Representation
    -> Dense
    -> Output
    """

    def __init__(
        self,
        input_size,
        channels=[32, 64, 64],
        kernel_size=3,
        dropout_rate=0.2
    ):
        super(TCNNetwork, self).__init__()

        self.block1 = TCNResidualBlock(
            in_channels=input_size,
            out_channels=channels[0],
            kernel_size=kernel_size,
            dilation=1,
            dropout=dropout_rate
        )

        self.block2 = TCNResidualBlock(
            in_channels=channels[0],
            out_channels=channels[1],
            kernel_size=kernel_size,
            dilation=2,
            dropout=dropout_rate
        )

        self.block3 = TCNResidualBlock(
            in_channels=channels[1],
            out_channels=channels[2],
            kernel_size=kernel_size,
            dilation=4,
            dropout=dropout_rate
        )

        self.fc1 = nn.Linear(channels[2], 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        # Input shape: (batch, time_steps, features)
        # Conv1d expects: (batch, features, time_steps)

        x = x.permute(0, 2, 1)

        out = self.block1(x)
        out = self.block2(out)
        out = self.block3(out)

        # Global representation for prediction at Rainy(t+1)
        out = out[:, :, -1]

        out = self.fc1(out)
        out = self.relu(out)

        out = self.fc2(out)

        return out


class TCNModel(BaseModel):
    def __init__(
        self,
        input_size,
        learning_rate=0.001,
        dropout_rate=0.2,
        batch_size=256,
        epochs=20,
        patience=3
    ):
        np.random.seed(42)
        torch.manual_seed(42)

        self.input_size = input_size
        self.learning_rate = learning_rate
        self.dropout_rate = dropout_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("Using device:", self.device)

        self.model = TCNNetwork(
            input_size=input_size,
            channels=[32, 64, 64],
            kernel_size=3,
            dropout_rate=dropout_rate
        ).to(self.device)

        self.criterion = nn.BCEWithLogitsLoss()

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )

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

                loss = self.criterion(outputs, batch_y)

                loss.backward()

                self.optimizer.step()

                train_loss += loss.item()

            avg_train_loss = train_loss / len(train_loader)

            if val_loader is not None:
                val_loss = self._validation_loss(val_loader)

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

    def _validation_loss(self, val_loader):
        self.model.eval()

        total_loss = 0.0

        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                outputs = self.model(batch_X)

                loss = self.criterion(outputs, batch_y)

                total_loss += loss.item()

        return total_loss / len(val_loader)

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