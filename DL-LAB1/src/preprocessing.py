
from sklearn.model_selection import train_test_split

from src.config import CONFIG


def split_data(X, y):

    test_size = CONFIG["data"]["test_size"]
    validation_size = CONFIG["data"]["validation_size"]
    random_state = CONFIG["data"]["random_state"]

    # Split into 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    # Split training data into training and validation
    X_train_prune, X_val, y_train_prune, y_val = train_test_split(
        X_train,
        y_train,
        test_size=validation_size,
        random_state=random_state,
        stratify=y_train
    )

    print("\n========== DATA SPLITTING ==========")

    print("Training samples:", len(X_train_prune))
    print("Validation samples:", len(X_val))
    print("Testing samples:", len(X_test))

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        X_train_prune,
        X_val,
        y_train_prune,
        y_val
    )
