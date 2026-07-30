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
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation
        )

        self.chomp1 = Chomp1d(padding)
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation
        )

        self.chomp2 = Chomp1d(padding)
        self.norm2 = nn.BatchNorm1d(out_channels)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)

        if in_channels != out_channels:
            self.residual_projection = nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1
            )
        else:
            self.residual_projection = nn.Identity()

        self.final_act = nn.GELU()

    def forward(self, x):
        residual = self.residual_projection(x)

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


class AttentionPooling(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()

        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, sequence_output):
        # sequence_output: batch, time, hidden

        attention_scores = self.attention(sequence_output)
        attention_weights = torch.softmax(attention_scores, dim=1)

        context = torch.sum(
            attention_weights * sequence_output,
            dim=1
        )

        return context


class StackedTCNGRUNetwork(nn.Module):
    """
    Stacked hybrid:

    Input sequence
    -> TCN extracts local rainfall-pattern features
    -> GRU reads TCN temporal features
    -> attention pooling + final hidden state
    -> binary rainfall prediction
    """

    def __init__(
        self,
        input_size: int,
        tcn_channels=None,
        gru_hidden_size: int = 64,
        kernel_size: int = 3,
        dropout: float = 0.35
    ):
        super().__init__()

        if tcn_channels is None:
            tcn_channels = [32, 64, 64]

        dilations = [1, 2, 4]

        if len(tcn_channels) != len(dilations):
            raise ValueError(
                "tcn_channels and dilations must have same length."
            )

        blocks = []
        current_channels = input_size

        for output_channels, dilation in zip(tcn_channels, dilations):
            blocks.append(
                TemporalBlock(
                    in_channels=current_channels,
                    out_channels=output_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout
                )
            )

            current_channels = output_channels

        self.tcn = nn.Sequential(*blocks)

        self.gru = nn.GRU(
            input_size=tcn_channels[-1],
            hidden_size=gru_hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False
        )

        self.attention_pooling = AttentionPooling(
            hidden_size=gru_hidden_size
        )

        combined_size = gru_hidden_size * 2

        self.classifier = nn.Sequential(
            nn.LayerNorm(combined_size),
            nn.Linear(combined_size, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

        # Auxiliary TCN head encourages the TCN block itself
        # to learn useful rainfall features.
        self.tcn_auxiliary_head = nn.Sequential(
            nn.LayerNorm(tcn_channels[-1]),
            nn.Linear(tcn_channels[-1], 1)
        )

    def forward(self, x):
        # x: batch, time, features

        tcn_input = x.permute(0, 2, 1)

        tcn_output = self.tcn(tcn_input)
        # tcn_output: batch, channels, time

        tcn_sequence = tcn_output.permute(0, 2, 1)
        # tcn_sequence: batch, time, channels

        gru_output, gru_hidden = self.gru(tcn_sequence)

        gru_last = gru_hidden[-1]
        gru_attention_context = self.attention_pooling(gru_output)

        combined = torch.cat(
            [gru_last, gru_attention_context],
            dim=1
        )

        final_logits = self.classifier(combined)

        tcn_last = tcn_sequence[:, -1, :]
        tcn_auxiliary_logits = self.tcn_auxiliary_head(tcn_last)

        return final_logits, tcn_auxiliary_logits


class StackedTCNGRUModel(BaseModel):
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

        self.model = StackedTCNGRUNetwork(
            input_size=input_size,
            tcn_channels=[32, 64, 64],
            gru_hidden_size=64,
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

                final_logits, tcn_auxiliary_logits = self.model(batch_x)

                final_loss = self.criterion(final_logits, batch_y)
                auxiliary_loss = self.criterion(
                    tcn_auxiliary_logits,
                    batch_y
                )

                loss = (
                    0.85 * final_loss
                    + 0.15 * auxiliary_loss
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
                "Training finished without saving best checkpoint."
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

                final_logits, tcn_auxiliary_logits = self.model(batch_x)

                final_loss = self.criterion(final_logits, batch_y)
                auxiliary_loss = self.criterion(
                    tcn_auxiliary_logits,
                    batch_y
                )

                loss = (
                    0.85 * final_loss
                    + 0.15 * auxiliary_loss
                )

                total_validation_loss += loss.item()

        return total_validation_loss / max(len(validation_loader), 1)

    def predict_proba_loader(self, data_loader):
        self.model.eval()

        probability_parts = []

        with torch.no_grad():
            for batch_x, _ in data_loader:
                batch_x = batch_x.to(self.device, non_blocking=True)

                final_logits, _ = self.model(batch_x)

                positive_probabilities = torch.sigmoid(final_logits)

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
        window_size: int = 60,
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