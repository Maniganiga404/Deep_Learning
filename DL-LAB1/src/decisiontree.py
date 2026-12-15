
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

from src.config import CONFIG


# ==========================================
# UNPRUNED DECISION TREE
# ==========================================

def train_unpruned_tree(X_train, y_train, X_val, y_val):

    tree = DecisionTreeClassifier(
        random_state=CONFIG["data"]["random_state"]
    )

    tree.fit(X_train, y_train)

    train_pred = tree.predict(X_train)
    val_pred = tree.predict(X_val)

    print("\n========== UNPRUNED TREE ==========")

    print("Training Accuracy:",
          accuracy_score(y_train, train_pred))

    print("Validation Accuracy:",
          accuracy_score(y_val, val_pred))

    print("Depth:", tree.get_depth())
    print("Leaves:", tree.get_n_leaves())

    return tree


# ==========================================
# PRE-PRUNED DECISION TREE
# ==========================================

def train_prepruned_tree(X_train, y_train, X_val, y_val):

    tree = DecisionTreeClassifier(
        max_depth=CONFIG["pre_pruning"]["max_depth"],
        min_samples_split=CONFIG["pre_pruning"]["min_samples_split"],
        min_samples_leaf=CONFIG["pre_pruning"]["min_samples_leaf"],
        random_state=CONFIG["data"]["random_state"]
    )

    tree.fit(X_train, y_train)

    train_pred = tree.predict(X_train)
    val_pred = tree.predict(X_val)

    print("\n========== PRE-PRUNED TREE ==========")

    print("Training Accuracy:",
          accuracy_score(y_train, train_pred))

    print("Validation Accuracy:",
          accuracy_score(y_val, val_pred))

    print("Depth:", tree.get_depth())
    print("Leaves:", tree.get_n_leaves())

    return tree
