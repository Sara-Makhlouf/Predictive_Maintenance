
import torch
import torch.nn as nn
from copy import deepcopy
import numpy as np

def train_ft_transformer(
    model,
    train_loader,
    val_loader,
    y_train,
    epochs=100,
    learning_rate=0.001,
    patience=10
):

    y_train = torch.tensor(
     np.asarray(y_train),
     dtype=torch.float32
)
    num_positive = (y_train == 1).sum()
    num_negative = (y_train == 0).sum()

    pos_weight = (
        num_negative.float() / num_positive.float()
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    history = {
        "train_loss": [],
        "val_loss": []
    }

    best_val_loss = float("inf")
    best_weights = deepcopy(model.state_dict())
    patience_counter = 0

    for epoch in range(epochs):

        model.train()
        train_loss = 0.0

        for X, y in train_loader:

            X = X.float()
            y = y.float().view(-1, 1)

            optimizer.zero_grad()

            outputs = model(X)

            loss = criterion(outputs, y)

            loss.backward()

            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0

        with torch.no_grad():

            for X, y in val_loader:

                X = X.float()
                y = y.float().view(-1, 1)

                outputs = model(X)

                loss = criterion(outputs, y)

                val_loss += loss.item()

        val_loss /= len(val_loader)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Validation Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_weights = deepcopy(model.state_dict())
            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= patience:

            print("Early Stopping")
            break

    model.load_state_dict(best_weights)

    return model, history
