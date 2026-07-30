import copy
import random

import numpy as np
import torch
import torch.nn as nn


class Chomp1d(nn.Module):
    """
    Remove right-side padding so the convolution remains causal.
    """

    def __init__(self, chomp_size):
        super().__init__()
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
        super().__init__()

        padding = (kernel_size - 1) * dilation

        self.network = nn.Sequential(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                dilation=dilation,
                padding=padding
            ),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Conv1d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                dilation=dilation,
                padding=padding
            ),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

        if in_channels == out_channels:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1
            )

        self.output_activation = nn.ReLU()

    def forward(self, x):
        temporal_output = self.network(x)
        residual_output = self.residual(x)

        return self.output_activation(
            temporal_output + residual_output
        )


class TCNNetwork(nn.Module):
    def __init__(
        self,
        input_size,
        channels=None,
        kernel_size=3,
        dropout_rate=0.2
    ):
        super().__init__()

        if channels is None:
            channels = [32, 64, 64]

        blocks = []
        in_channels = input_size

        for block_index, out_channels in enumerate(channels):
            dilation = 2 ** block_index

            blocks.append(
                TemporalBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout_rate=dropout_rate
                )
            )

            in_channels = out_channels

        self.tcn = nn.Sequential(*blocks)

        self.classifier = nn.Linear(
            channels[-1],
            1
        )

    def forward(self, x):
        # Input:
        # batch, sequence_length, input_features

        x = x.permute(0, 2, 1)

        temporal_output = self.tcn(x)

        # Representation at the final sequence timestep.
        final_representation = temporal_output[:, :, -1]

        logits = self.classifier(
            final_representation
        )

        return logits


class TCN01mmModel:
    def __init__(
        self,
        input_size,
        learning_rate=0.001,
        epochs=20,
        patience=3
    ):
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)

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
            dropout_rate=0.2
        ).to(self.device)

        self.criterion = nn.BCEWithLogitsLoss()

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )

    def _calculate_validation_loss(self, val_loader):
        self.model.eval()

        total_loss = 0.0

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(
                    self.device,
                    dtype=torch.float32
                )

                batch_y = batch_y.to(
                    self.device,
                    dtype=torch.float32
                ).view(-1, 1)

                logits = self.model(batch_x)

                loss = self.criterion(
                    logits,
                    batch_y
                )

                total_loss += loss.item()

        return total_loss / len(val_loader)

    def fit_loader(self, train_loader, val_loader):
        best_validation_loss = float("inf")
        best_model_state = None
        patience_counter = 0

        for epoch in range(1, self.epochs + 1):
            self.model.train()

            total_training_loss = 0.0

            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(
                    self.device,
                    dtype=torch.float32
                )

                batch_y = batch_y.to(
                    self.device,
                    dtype=torch.float32
                ).view(-1, 1)

                self.optimizer.zero_grad()

                logits = self.model(batch_x)

                loss = self.criterion(
                    logits,
                    batch_y
                )

                loss.backward()

                self.optimizer.step()

                total_training_loss += loss.item()

            training_loss = (
                total_training_loss / len(train_loader)
            )

            validation_loss = self._calculate_validation_loss(
                val_loader
            )

            print(
                f"Epoch [{epoch}/{self.epochs}] "
                f"Train Loss: {training_loss:.4f} "
                f"Val Loss: {validation_loss:.4f}"
            )

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss

                best_model_state = copy.deepcopy(
                    self.model.state_dict()
                )

                patience_counter = 0

            else:
                patience_counter += 1

            if patience_counter >= self.patience:
                print("Early stopping triggered.")
                break

        if best_model_state is not None:
            self.model.load_state_dict(
                best_model_state
            )

            print(
                "Best validation checkpoint restored. "
                f"Best Val Loss: {best_validation_loss:.4f}"
            )

    def predict_proba_loader(self, data_loader):
        self.model.eval()

        probabilities = []

        with torch.no_grad():
            for batch_x, _ in data_loader:
                batch_x = batch_x.to(
                    self.device,
                    dtype=torch.float32
                )

                logits = self.model(batch_x)

                batch_probabilities = torch.sigmoid(
                    logits
                )

                probabilities.extend(
                    batch_probabilities
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )

        probabilities = np.asarray(
            probabilities,
            dtype=np.float32
        )

        return np.column_stack(
            [
                1.0 - probabilities,
                probabilities
            ]
        )

    def save(self, path):
        torch.save(
            self.model.state_dict(),
            path
        )