"""Hybrid ensemble model."""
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
    TCN residual block using causal dilated convolution.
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

        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation
        )

        self.chomp = Chomp1d(padding)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        self.downsample = None

        if in_channels != out_channels:
            self.downsample = nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1
            )

        self.final_relu = nn.ReLU()

    def forward(self, x):
        out = self.conv(x)
        out = self.chomp(out)
        out = self.relu(out)
        out = self.dropout(out)

        residual = x

        if self.downsample is not None:
            residual = self.downsample(x)

        return self.final_relu(out + residual)


class HybridTCNLSTMNetwork(nn.Module):
    """
    Hybrid model architecture:

    Input sequence
    -> Attention Block
    -> LSTM Stack
    -> Fusion of LSTM and TCN
    -> Dense Layers
    -> Output
    """

    def __init__(
        self,
        input_size,
        tcn_channels=[64, 128, 128, 256, 256],
        tcn_kernel_size=3,
        tcn_dilations=[1, 2, 4, 8, 16],
        tcn_dropout=0.2,
        attention_heads=4,
        attention_dropout=0.1,
        attention_dim=64,
        lstm1_hidden=128,
        lstm1_layers=2,
        lstm2_hidden=64,
        lstm_dropout=0.3
    ):
        super(HybridTCNLSTMNetwork, self).__init__()

        # ----------------------------------
        # Attention branch
        # ----------------------------------

        self.input_projection = nn.Linear(
            input_size,
            attention_dim
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=attention_dim,
            num_heads=attention_heads,
            dropout=attention_dropout,
            batch_first=True
        )

        self.attention_norm = nn.LayerNorm(attention_dim)

        # ----------------------------------
        # LSTM stack after attention
        # ----------------------------------

        self.lstm1 = nn.LSTM(
            input_size=attention_dim,
            hidden_size=lstm1_hidden,
            num_layers=lstm1_layers,
            dropout=lstm_dropout,
            batch_first=True
        )

        self.lstm2 = nn.LSTM(
            input_size=lstm1_hidden,
            hidden_size=lstm2_hidden,
            num_layers=1,
            batch_first=True
        )

        self.lstm_dropout = nn.Dropout(lstm_dropout)

        # ----------------------------------
        # TCN branch
        # ----------------------------------

        tcn_blocks = []

        for i in range(len(tcn_channels)):
            in_channels = input_size if i == 0 else tcn_channels[i - 1]
            out_channels = tcn_channels[i]

            tcn_blocks.append(
                TCNResidualBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=tcn_kernel_size,
                    dilation=tcn_dilations[i],
                    dropout=tcn_dropout
                )
            )

        self.tcn_network = nn.Sequential(*tcn_blocks)

        # ----------------------------------
        # Fusion + dense layers
        # ----------------------------------

        fusion_input_dim = lstm2_hidden + tcn_channels[-1]

        self.fusion_layer = nn.Linear(
            fusion_input_dim,
            256
        )

        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)

        self.relu = nn.ReLU()
        self.final_dropout = nn.Dropout(lstm_dropout)

    def forward(self, x):
        # x shape: (batch, time_steps, features)

        # ----------------------------------
        # Attention + LSTM branch
        # ----------------------------------

        attention_input = self.input_projection(x)

        attention_output, _ = self.attention(
            attention_input,
            attention_input,
            attention_input
        )

        attention_output = self.attention_norm(
            attention_output + attention_input
        )

        lstm_out, _ = self.lstm1(attention_output)
        lstm_out = self.lstm_dropout(lstm_out)

        lstm_out, _ = self.lstm2(lstm_out)

        lstm_representation = lstm_out[:, -1, :]

        # ----------------------------------
        # TCN branch
        # ----------------------------------

        tcn_input = x.permute(0, 2, 1)

        tcn_out = self.tcn_network(tcn_input)

        tcn_representation = tcn_out[:, :, -1]

        # ----------------------------------
        # Fusion
        # ----------------------------------

        fused = torch.cat(
            [lstm_representation, tcn_representation],
            dim=1
        )

        out = self.fusion_layer(fused)
        out = self.relu(out)
        out = self.final_dropout(out)

        out = self.fc1(out)
        out = self.relu(out)

        out = self.fc2(out)
        out = self.relu(out)

        out = self.fc3(out)

        return out


class HybridTCNLSTMModel(BaseModel):
    def __init__(
        self,
        input_size,
        learning_rate=0.001,
        batch_size=256,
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

        self.model = HybridTCNLSTMNetwork(
            input_size=input_size,
            tcn_channels=[64, 128, 128, 256, 256],
            tcn_kernel_size=3,
            tcn_dilations=[1, 2, 4, 8, 16],
            tcn_dropout=0.2,
            attention_heads=4,
            attention_dropout=0.1,
            attention_dim=64,
            lstm1_hidden=128,
            lstm1_layers=2,
            lstm2_hidden=64,
            lstm_dropout=0.3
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