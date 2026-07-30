import copy
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from src.models.base_model import BaseModel


class Chomp1d(nn.Module):
    """
    Removes the extra values added by causal padding.
    """

    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x

        return x[:, :, :-self.chomp_size].contiguous()


class ImprovedTemporalBlock(nn.Module):
    """
    Residual causal temporal convolution block.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout_rate: float
    ):
        super().__init__()

        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding
        )

        self.chomp1 = Chomp1d(padding)
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.activation1 = nn.GELU()
        self.dropout1 = nn.Dropout(dropout_rate)

        self.conv2 = nn.Conv1d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding
        )

        self.chomp2 = Chomp1d(padding)
        self.norm2 = nn.BatchNorm1d(out_channels)
        self.activation2 = nn.GELU()
        self.dropout2 = nn.Dropout(dropout_rate)

        if in_channels != out_channels:
            self.residual_projection = nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1
            )
        else:
            self.residual_projection = nn.Identity()

        self.final_activation = nn.GELU()

    def forward(self, x):
        residual = self.residual_projection(x)

        out = self.conv1(x)
        out = self.chomp1(out)
        out = self.norm1(out)
        out = self.activation1(out)
        out = self.dropout1(out)

        out = self.conv2(out)
        out = self.chomp2(out)
        out = self.norm2(out)
        out = self.activation2(out)
        out = self.dropout2(out)

        out = out + residual

        return self.final_activation(out)


class ImprovedTCNNetwork(nn.Module):
    """
    Improved causal TCN for next-day binary rainfall prediction.

    Input shape:
        batch_size, sequence_length, input_features

    Output shape:
        batch_size, 1
    """

    def __init__(
        self,
        input_size: int,
        channels=None,
        dilations=None,
        kernel_size: int = 3,
        dropout_rate: float = 0.2
    ):
        super().__init__()

        if channels is None:
            channels = [64, 128, 128, 128]

        if dilations is None:
            dilations = [1, 2, 4, 8]

        if len(channels) != len(dilations):
            raise ValueError(
                "channels and dilations must have the same length."
            )

        blocks = []
        current_input_channels = input_size

        for output_channels, dilation in zip(
            channels,
            dilations
        ):
            blocks.append(
                ImprovedTemporalBlock(
                    in_channels=current_input_channels,
                    out_channels=output_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout_rate=dropout_rate
                )
            )

            current_input_channels = output_channels

        self.tcn = nn.Sequential(*blocks)

        final_channels = channels[-1]

        # Last temporal state + average temporal state
        combined_feature_size = final_channels * 2

        self.classifier = nn.Sequential(
            nn.LayerNorm(combined_feature_size),

            nn.Linear(
                combined_feature_size,
                128
            ),

            nn.GELU(),
            nn.Dropout(0.3),

            nn.Linear(
                128,
                64
            ),

            nn.GELU(),
            nn.Dropout(0.2),

            nn.Linear(
                64,
                1
            )
        )

    def forward(self, x):
        # Original:
        # batch, time, features

        # Conv1D requires:
        # batch, features, time
        x = x.permute(0, 2, 1)

        temporal_output = self.tcn(x)

        # Representation of the latest day
        last_state = temporal_output[:, :, -1]

        # Representation of the entire sequence
        average_state = temporal_output.mean(dim=2)

        combined_state = torch.cat(
            [last_state, average_state],
            dim=1
        )

        logits = self.classifier(combined_state)

        return logits


class ImprovedTCNModel(BaseModel):
    """
    Wrapper for training, predicting and saving ImprovedTCNNetwork.
    """

    def __init__(
        self,
        input_size: int,
        learning_rate: float = 0.0005,
        weight_decay: float = 0.0001,
        epochs: int = 30,
        patience: int = 5
    ):
        np.random.seed(42)
        torch.manual_seed(42)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)

        self.input_size = input_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.patience = patience

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print("Using device:", self.device)

        self.model = ImprovedTCNNetwork(
            input_size=input_size,
            channels=[64, 128, 128, 128],
            dilations=[1, 2, 4, 8],
            kernel_size=3,
            dropout_rate=0.2
        ).to(self.device)

        self.criterion = nn.BCEWithLogitsLoss()

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        self.scheduler = (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=0.5,
                patience=2,
                threshold=0.0001,
                min_lr=0.00001
            )
        )

        self.training_history = []

    def fit_loader(
        self,
        train_loader,
        validation_loader
    ):
        """
        Trains the model using PyTorch DataLoaders.
        """

        best_validation_loss = float("inf")
        best_model_state = None
        early_stopping_counter = 0

        for epoch in range(1, self.epochs + 1):
            self.model.train()

            total_train_loss = 0.0

            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(
                    self.device,
                    non_blocking=True
                )

                batch_y = (
                    batch_y.to(
                        self.device,
                        non_blocking=True
                    )
                    .view(-1, 1)
                )

                self.optimizer.zero_grad(
                    set_to_none=True
                )

                logits = self.model(batch_x)

                loss = self.criterion(
                    logits,
                    batch_y
                )

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=1.0
                )

                self.optimizer.step()

                total_train_loss += loss.item()

            average_train_loss = (
                total_train_loss
                /
                max(len(train_loader), 1)
            )

            validation_loss = (
                self._calculate_validation_loss(
                    validation_loader
                )
            )

            self.scheduler.step(validation_loss)

            current_learning_rate = (
                self.optimizer.param_groups[0]["lr"]
            )

            history_row = {
                "epoch": epoch,
                "train_loss": average_train_loss,
                "validation_loss": validation_loss,
                "learning_rate": current_learning_rate
            }

            self.training_history.append(history_row)

            print(
                f"Epoch [{epoch}/{self.epochs}] "
                f"Train Loss: {average_train_loss:.5f} "
                f"Val Loss: {validation_loss:.5f} "
                f"LR: {current_learning_rate:.7f}"
            )

            if validation_loss < (
                best_validation_loss - 0.0001
            ):
                best_validation_loss = validation_loss

                best_model_state = copy.deepcopy(
                    self.model.state_dict()
                )

                early_stopping_counter = 0

            else:
                early_stopping_counter += 1

            if early_stopping_counter >= self.patience:
                print(
                    "Early stopping triggered. "
                    f"Best validation loss: "
                    f"{best_validation_loss:.5f}"
                )

                break

        if best_model_state is None:
            raise RuntimeError(
                "Training finished without saving a checkpoint."
            )

        self.model.load_state_dict(best_model_state)

        return self

    def _calculate_validation_loss(
        self,
        validation_loader
    ) -> float:
        """
        Calculates validation BCE loss.
        """

        self.model.eval()

        total_validation_loss = 0.0

        with torch.no_grad():
            for batch_x, batch_y in validation_loader:
                batch_x = batch_x.to(
                    self.device,
                    non_blocking=True
                )

                batch_y = (
                    batch_y.to(
                        self.device,
                        non_blocking=True
                    )
                    .view(-1, 1)
                )

                logits = self.model(batch_x)

                loss = self.criterion(
                    logits,
                    batch_y
                )

                total_validation_loss += loss.item()

        average_validation_loss = (
            total_validation_loss
            /
            max(len(validation_loader), 1)
        )

        return average_validation_loss

    def predict_proba_loader(
        self,
        data_loader
    ) -> np.ndarray:
        """
        Returns probabilities for DataLoader data.

        Output:
            column 0 = probability of no rain
            column 1 = probability of rain
        """

        self.model.eval()

        probability_parts = []

        with torch.no_grad():
            for batch_x, _ in data_loader:
                batch_x = batch_x.to(
                    self.device,
                    non_blocking=True
                )

                logits = self.model(batch_x)

                positive_probabilities = torch.sigmoid(
                    logits
                )

                probability_parts.append(
                    positive_probabilities
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )

        positive_probabilities = np.concatenate(
            probability_parts
        ).astype(np.float32)

        negative_probabilities = (
            1.0 - positive_probabilities
        )

        return np.column_stack(
            [
                negative_probabilities,
                positive_probabilities
            ]
        )

    def predict_loader(
        self,
        data_loader,
        threshold: float = 0.5
    ) -> np.ndarray:
        """
        Returns binary predictions for DataLoader data.
        """

        positive_probabilities = (
            self.predict_proba_loader(
                data_loader
            )[:, 1]
        )

        predictions = (
            positive_probabilities >= threshold
        ).astype(np.int8)

        return predictions

    def fit(
        self,
        X,
        y,
        X_val=None,
        y_val=None,
        batch_size: int = 64
    ):
        """
        Required by BaseModel.

        This wrapper accepts NumPy arrays and internally creates
        DataLoaders. The main pipeline uses fit_loader().
        """

        if X_val is None or y_val is None:
            raise ValueError(
                "X_val and y_val are required for "
                "validation-based training."
            )

        X_tensor = torch.as_tensor(
            X,
            dtype=torch.float32
        )

        y_tensor = torch.as_tensor(
            y,
            dtype=torch.float32
        )

        X_val_tensor = torch.as_tensor(
            X_val,
            dtype=torch.float32
        )

        y_val_tensor = torch.as_tensor(
            y_val,
            dtype=torch.float32
        )

        train_dataset = TensorDataset(
            X_tensor,
            y_tensor
        )

        validation_dataset = TensorDataset(
            X_val_tensor,
            y_val_tensor
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0
        )

        validation_loader = DataLoader(
            validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )

        return self.fit_loader(
            train_loader,
            validation_loader
        )

    def predict_proba(
        self,
        X,
        batch_size: int = 256
    ) -> np.ndarray:
        """
        Returns class probabilities for NumPy-array input.
        """

        X_tensor = torch.as_tensor(
            X,
            dtype=torch.float32
        )

        dummy_targets = torch.zeros(
            len(X_tensor),
            dtype=torch.float32
        )

        dataset = TensorDataset(
            X_tensor,
            dummy_targets
        )

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )

        return self.predict_proba_loader(loader)

    def predict(
        self,
        X,
        threshold: float = 0.5,
        batch_size: int = 256
    ) -> np.ndarray:
        """
        Required by BaseModel.

        Returns binary predictions for NumPy-array input.
        """

        positive_probabilities = (
            self.predict_proba(
                X,
                batch_size=batch_size
            )[:, 1]
        )

        predictions = (
            positive_probabilities >= threshold
        ).astype(np.int8)

        return predictions

    def save(
        self,
        path: str,
        feature_columns=None,
        window_size: int = 60,
        threshold: float = 0.5
    ):
        """
        Saves the model checkpoint and experiment information.
        """

        if feature_columns is None:
            feature_columns = []

        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "input_size": self.input_size,
                "feature_columns": feature_columns,
                "window_size": window_size,
                "threshold": threshold,
                "learning_rate": self.learning_rate,
                "weight_decay": self.weight_decay
            },
            path
        )