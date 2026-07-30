import copy
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from src.models.base_model import BaseModel


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float
    ):
        super().__init__()

        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation
        )
        self.chomp1 = Chomp1d(padding)
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation
        )
        self.chomp2 = Chomp1d(padding)
        self.norm2 = nn.BatchNorm1d(out_channels)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)

        if in_channels != out_channels:
            self.downsample = nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=1
            )
        else:
            self.downsample = nn.Identity()

        self.final_act = nn.GELU()

    def forward(self, x):
        residual = self.downsample(x)

        out = self.conv1(x)
        out = self.chomp1(out)
        out = self.norm1(out)
        out = self.act1(out)
        out = self.drop1(out)

        out = self.conv2(out)
        out = self.chomp2(out)
        out = self.norm2(out)
        out = self.act2(out)
        out = self.drop2(out)

        return self.final_act(out + residual)


class CompactGatedTCNGRUNetwork(nn.Module):
    """
    Compact hybrid model:

    Input sequence
    → TCN branch
    → GRU branch
    → learned gate
    → fused prediction

    The TCN and GRU branches also have auxiliary heads during training.
    Final evaluation uses only the fused output.
    """

    def __init__(
        self,
        input_size: int,
        tcn_channels=None,
        gru_hidden_size: int = 64,
        representation_size: int = 64,
        kernel_size: int = 3,
        dropout: float = 0.35
    ):
        super().__init__()

        if tcn_channels is None:
            tcn_channels = [32, 64, 64]

        dilations = [1, 2, 4]

        tcn_blocks = []
        current_channels = input_size

        for output_channels, dilation in zip(
            tcn_channels,
            dilations
        ):
            tcn_blocks.append(
                TemporalBlock(
                    in_channels=current_channels,
                    out_channels=output_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout
                )
            )
            current_channels = output_channels

        self.tcn = nn.Sequential(*tcn_blocks)

        self.tcn_projection = nn.Sequential(
            nn.LayerNorm(tcn_channels[-1] * 2),
            nn.Linear(tcn_channels[-1] * 2, representation_size),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=gru_hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False
        )

        self.gru_projection = nn.Sequential(
            nn.LayerNorm(gru_hidden_size),
            nn.Linear(gru_hidden_size, representation_size),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.gate_network = nn.Sequential(
            nn.Linear(representation_size * 2, representation_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(representation_size, representation_size),
            nn.Sigmoid()
        )

        self.fusion_classifier = nn.Sequential(
            nn.LayerNorm(representation_size),
            nn.Linear(representation_size, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

        self.tcn_head = nn.Linear(representation_size, 1)
        self.gru_head = nn.Linear(representation_size, 1)

    def forward(self, x):
        # x shape: batch, time, features

        # TCN branch
        tcn_input = x.permute(0, 2, 1)
        tcn_output = self.tcn(tcn_input)

        tcn_last = tcn_output[:, :, -1]
        tcn_mean = tcn_output.mean(dim=2)

        tcn_representation = self.tcn_projection(
            torch.cat([tcn_last, tcn_mean], dim=1)
        )

        # GRU branch
        gru_output, gru_hidden = self.gru(x)
        gru_last = gru_hidden[-1]

        gru_representation = self.gru_projection(gru_last)

        # Gated fusion
        combined = torch.cat(
            [tcn_representation, gru_representation],
            dim=1
        )

        gate = self.gate_network(combined)

        fused_representation = (
            gate * tcn_representation
            + (1.0 - gate) * gru_representation
        )

        fused_logits = self.fusion_classifier(fused_representation)
        tcn_logits = self.tcn_head(tcn_representation)
        gru_logits = self.gru_head(gru_representation)

        return fused_logits, tcn_logits, gru_logits


class CompactGatedTCNGRUModel(BaseModel):
    def __init__(
        self,
        input_size: int,
        learning_rate: float = 0.0003,
        weight_decay: float = 0.0003,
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
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("Using device:", self.device)

        self.model = CompactGatedTCNGRUNetwork(
            input_size=input_size,
            tcn_channels=[32, 64, 64],
            gru_hidden_size=64,
            representation_size=64,
            kernel_size=3,
            dropout=0.35
        ).to(self.device)

        self.criterion = nn.BCEWithLogitsLoss()

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=2,
            threshold=0.0001,
            min_lr=0.00001
        )

        self.training_history = []

    def fit_loader(self, train_loader, validation_loader):
        best_validation_loss = float("inf")
        best_model_state = None
        early_stopping_counter = 0

        for epoch in range(1, self.epochs + 1):
            self.model.train()

            total_train_loss = 0.0

            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device, non_blocking=True)

                batch_y = (
                    batch_y.to(self.device, non_blocking=True)
                    .view(-1, 1)
                )

                self.optimizer.zero_grad(set_to_none=True)

                fused_logits, tcn_logits, gru_logits = self.model(batch_x)

                fused_loss = self.criterion(fused_logits, batch_y)
                tcn_loss = self.criterion(tcn_logits, batch_y)
                gru_loss = self.criterion(gru_logits, batch_y)

                loss = (
                    0.80 * fused_loss
                    + 0.10 * tcn_loss
                    + 0.10 * gru_loss
                )

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=1.0
                )

                self.optimizer.step()

                total_train_loss += loss.item()

            average_train_loss = total_train_loss / max(len(train_loader), 1)

            validation_loss = self._calculate_validation_loss(
                validation_loader
            )

            self.scheduler.step(validation_loss)

            current_lr = self.optimizer.param_groups[0]["lr"]

            self.training_history.append(
                {
                    "epoch": epoch,
                    "train_loss": average_train_loss,
                    "validation_loss": validation_loss,
                    "learning_rate": current_lr
                }
            )

            print(
                f"Epoch [{epoch}/{self.epochs}] "
                f"Train Loss: {average_train_loss:.5f} "
                f"Val Loss: {validation_loss:.5f} "
                f"LR: {current_lr:.7f}"
            )

            if validation_loss < best_validation_loss - 0.0001:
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
                    f"Best validation loss: {best_validation_loss:.5f}"
                )
                break

        if best_model_state is None:
            raise RuntimeError(
                "Training finished without saving a best checkpoint."
            )

        self.model.load_state_dict(best_model_state)

        return self

    def _calculate_validation_loss(self, validation_loader):
        self.model.eval()

        total_validation_loss = 0.0

        with torch.no_grad():
            for batch_x, batch_y in validation_loader:
                batch_x = batch_x.to(self.device, non_blocking=True)

                batch_y = (
                    batch_y.to(self.device, non_blocking=True)
                    .view(-1, 1)
                )

                fused_logits, tcn_logits, gru_logits = self.model(batch_x)

                fused_loss = self.criterion(fused_logits, batch_y)
                tcn_loss = self.criterion(tcn_logits, batch_y)
                gru_loss = self.criterion(gru_logits, batch_y)

                loss = (
                    0.80 * fused_loss
                    + 0.10 * tcn_loss
                    + 0.10 * gru_loss
                )

                total_validation_loss += loss.item()

        return total_validation_loss / max(len(validation_loader), 1)

    def predict_proba_loader(self, data_loader):
        self.model.eval()

        probability_parts = []

        with torch.no_grad():
            for batch_x, _ in data_loader:
                batch_x = batch_x.to(self.device, non_blocking=True)

                fused_logits, _, _ = self.model(batch_x)

                positive_probabilities = torch.sigmoid(fused_logits)

                probability_parts.append(
                    positive_probabilities
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )

        positive_probabilities = np.concatenate(
            probability_parts
        ).astype(np.float32)

        negative_probabilities = 1.0 - positive_probabilities

        return np.column_stack(
            [negative_probabilities, positive_probabilities]
        )

    def predict_loader(self, data_loader, threshold: float = 0.5):
        probabilities = self.predict_proba_loader(data_loader)[:, 1]

        return (probabilities >= threshold).astype(np.int8)

    def fit(
        self,
        X,
        y,
        X_val=None,
        y_val=None,
        batch_size: int = 128
    ):
        if X_val is None or y_val is None:
            raise ValueError(
                "X_val and y_val are required for validation training."
            )

        X_tensor = torch.as_tensor(X, dtype=torch.float32)
        y_tensor = torch.as_tensor(y, dtype=torch.float32)

        X_val_tensor = torch.as_tensor(X_val, dtype=torch.float32)
        y_val_tensor = torch.as_tensor(y_val, dtype=torch.float32)

        train_dataset = TensorDataset(X_tensor, y_tensor)
        validation_dataset = TensorDataset(X_val_tensor, y_val_tensor)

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

        return self.fit_loader(train_loader, validation_loader)

    def predict_proba(self, X, batch_size: int = 256):
        X_tensor = torch.as_tensor(X, dtype=torch.float32)

        dummy_targets = torch.zeros(
            len(X_tensor),
            dtype=torch.float32
        )

        dataset = TensorDataset(X_tensor, dummy_targets)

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
    ):
        probabilities = self.predict_proba(
            X,
            batch_size=batch_size
        )[:, 1]

        return (probabilities >= threshold).astype(np.int8)

    def save(
        self,
        path: str,
        feature_columns=None,
        window_size: int = 30,
        threshold: float = 0.5
    ):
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