
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.config import CONFIG


def evaluate_model(model, X_test, y_test):

    # Predict test data
    predictions = model.predict(X_test)

    average_method = CONFIG["evaluation"]["average"]

    print("\n========== FINAL TEST RESULTS ==========")

    print("Test Accuracy:",
          accuracy_score(y_test, predictions))

    print("Test Precision:",
          precision_score(
              y_test,
              predictions,
              average=average_method
          ))

    print("Test Recall:",
          recall_score(
              y_test,
              predictions,
              average=average_method
          ))

    print("Test F1 Score:",
          f1_score(
              y_test,
              predictions,
              average=average_method
          ))

    print("Tree Depth:", model.get_depth())

    print("Number of Leaves:", model.get_n_leaves())
