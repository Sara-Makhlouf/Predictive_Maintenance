
import torch
import torch.nn as nn
import copy


def train_model(
    model,
    train_loader,
    val_loader,
    y_train,
    epochs,
    learning_rate,
    patience=10
):

    y_train = torch.tensor(y_train.to_numpy(), dtype=torch.float32)

    num_positive = (y_train == 1).sum()
    num_negative = (y_train == 0).sum()

    if num_positive == 0 or num_negative == 0:
        raise ValueError("Training data must contain both classes.")

    pos_weight = num_negative / num_positive

    pos_weight = torch.tensor(
        [pos_weight.item()],
        dtype=torch.float32
    )

    loss_function = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    best_val_loss = float("inf")
    best_model_weights = None

    patience_counter = 0

    history = {
        "train_loss": [],
        "val_loss": []
    }

    for epoch in range(epochs):

        model.train()

        total_train_loss = 0.0

        for X_batch, y_batch in train_loader:

            outputs = model(X_batch)

            loss = loss_function(outputs, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_train_loss += (
                loss.item() * X_batch.size(0)
            )

        average_train_loss = (
            total_train_loss / len(train_loader.dataset)
        )

        model.eval()

        total_val_loss = 0.0

        with torch.no_grad():

            for X_batch, y_batch in val_loader:

                outputs = model(X_batch)

                loss = loss_function(outputs, y_batch)

                total_val_loss += (
                    loss.item() * X_batch.size(0)
                )

        average_val_loss = (
            total_val_loss / len(val_loader.dataset)
        )

        history["train_loss"].append(average_train_loss)
        history["val_loss"].append(average_val_loss)

        if average_val_loss < best_val_loss:

            best_val_loss = average_val_loss

            best_model_weights = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:
            patience_counter += 1

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {average_train_loss:.4f} "
            f"Validation Loss: {average_val_loss:.4f}"
        )

        if patience_counter >= patience:

            print(
                f"Early stopping triggered at epoch {epoch + 1}"
            )

            break

    if best_model_weights is not None:

        model.load_state_dict(best_model_weights)

    print(f"\nBest Validation Loss: {best_val_loss:.4f}")

    return model, history
