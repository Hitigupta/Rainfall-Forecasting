import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.models.base_model import BaseModel


class GRUNetwork(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size=128,
        num_layers=2,
        dropout_rate=0.3
    ):
        super(GRUNetwork, self).__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout_rate,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout_rate)

        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        out, _ = self.gru(x)

        # Last timestep
        out = out[:, -1, :]

        out = self.dropout(out)

        out = self.fc1(out)
        out = self.relu(out)

        out = self.fc2(out)

        return out


class GRUModel(BaseModel):
    def __init__(
        self,
        input_size,
        learning_rate=0.001,
        hidden_size=128,
        num_layers=2,
        dropout_rate=0.3,
        batch_size=256,
        epochs=20,
        patience=3
    ):
        np.random.seed(42)
        torch.manual_seed(42)

        self.input_size = input_size
        self.learning_rate = learning_rate
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_rate = dropout_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("Using device:", self.device)

        self.model = GRUNetwork(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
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

            val_dataset = TensorDataset(
                X_val_tensor,
                y_val_tensor
            )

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