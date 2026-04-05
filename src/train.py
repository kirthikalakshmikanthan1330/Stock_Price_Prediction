from src.model import get_callbacks


def train_model(model, X, y, epochs=50, batch_size=32, validation_split=0.1):
    """
    Train the LSTM model with validation split, early stopping, and LR scheduling.
    Returns trained model and training history.
    """
    callbacks = get_callbacks()
    history = model.fit(
        X, y,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=callbacks,
        verbose=1
    )
    return model, history
