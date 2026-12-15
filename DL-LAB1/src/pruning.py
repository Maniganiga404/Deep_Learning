
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

from src.config import CONFIG


def post_pruning(X_train, y_train, X_val, y_val):

    random_state = CONFIG["data"]["random_state"]

    # Build unpruned tree
    unpruned_tree = DecisionTreeClassifier(
        random_state=random_state
    )

    unpruned_tree.fit(X_train, y_train)

    # Find possible alpha values
    path = unpruned_tree.cost_complexity_pruning_path(
        X_train,
        y_train
    )

    alphas = path.ccp_alphas

    print("\nNUMBER OF ALPHAS:", len(alphas))

    results = []

    # Try different alpha values
    for alpha in alphas:

        tree = DecisionTreeClassifier(
            ccp_alpha=alpha,
            random_state=random_state
        )

        tree.fit(X_train, y_train)

        train_pred = tree.predict(X_train)
        val_pred = tree.predict(X_val)

        results.append({

            "ALPHA": alpha,

            "DEPTH": tree.get_depth(),

            "LEAVES": tree.get_n_leaves(),

            "TRAIN_ACCURACY":
                accuracy_score(y_train, train_pred),

            "VALIDATION_ACCURACY":
                accuracy_score(y_val, val_pred)
        })

    # Convert results into DataFrame
    results_df = pd.DataFrame(results)

    print("\n========== POST PRUNING RESULTS ==========")
    print(results_df.to_string(index=False))

    # Find best alpha
    best_row = results_df.loc[
        results_df["VALIDATION_ACCURACY"].idxmax()
    ]

    best_alpha = best_row["ALPHA"]

    print("\nBEST ALPHA:", best_alpha)

    print("BEST VALIDATION ACCURACY:",
          best_row["VALIDATION_ACCURACY"])

    # Create final pruned tree
    final_tree = DecisionTreeClassifier(
        ccp_alpha=best_alpha,
        random_state=random_state
    )

    return final_tree, results_df, best_alpha
