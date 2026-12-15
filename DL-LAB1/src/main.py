
import yaml
from pathlib import Path

# Import functions from other Python files
from src.data import load_dataset
from src.preprocessing import split_data
from src.decisiontree import (
    train_unpruned_tree,
    train_prepruned_tree
)
from src.pruning import post_pruning
from src.evaluation import evaluate_model
from src.visualization import visualize_tree


# ==========================================
# 1. LOAD YAML CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

CONFIG_PATH = BASE_DIR / "configs" / "lab1.yaml"

with open(CONFIG_PATH, "r") as file:
    config = yaml.safe_load(file)

print("\nConfiguration loaded successfully!")


# ==========================================
# 2. LOAD DATASET
# ==========================================

X, y, data = load_dataset()


# ==========================================
# 3. PREPROCESSING AND DATA SPLITTING
# ==========================================

(
    X_train,
    X_test,
    y_train,
    y_test,
    X_train_prune,
    X_val,
    y_train_prune,
    y_val
) = split_data(X, y, config)


# ==========================================
# 4. TRAIN UNPRUNED DECISION TREE
# ==========================================

unpruned_tree = train_unpruned_tree(
    X_train_prune,
    y_train_prune,
    X_val,
    y_val,
    config
)


# ==========================================
# 5. TRAIN PRE-PRUNED DECISION TREE
# ==========================================

prepruned_tree = train_prepruned_tree(
    X_train_prune,
    y_train_prune,
    X_val,
    y_val,
    config
)


# ==========================================
# 6. POST-PRUNING
# ==========================================

final_tree, results_df, best_alpha = post_pruning(
    X_train_prune,
    y_train_prune,
    X_val,
    y_val,
    config
)

# Train final tree using the complete training data
final_tree.fit(X_train, y_train)


# ==========================================
# 7. SAVE POST-PRUNING RESULTS
# ==========================================

results_dir = BASE_DIR / "results"
results_dir.mkdir(parents=True, exist_ok=True)

results_path = results_dir / "pruning_results.csv"

results_df.to_csv(results_path, index=False)

print("\nPruning results saved successfully!")
print("File location:", results_path)


# ==========================================
# 8. EVALUATE FINAL MODEL
# ==========================================

evaluate_model(
    final_tree,
    X_test,
    y_test,
    config
)


# ==========================================
# 9. VISUALIZE DECISION TREES
# ==========================================

visualize_tree(
    unpruned_tree,
    X.columns,
    data.target_names,
    "Unpruned Decision Tree",
    config
)

visualize_tree(
    prepruned_tree,
    X.columns,
    data.target_names,
    "Pre-Pruned Decision Tree",
    config
)

visualize_tree(
    final_tree,
    X.columns,
    data.target_names,
    "Post-Pruned Decision Tree",
    config
)


# ==========================================
# 10. EXPERIMENT COMPLETED
# ==========================================

print("\n===================================")
print("LAB 1 EXPERIMENT COMPLETED!")
print("===================================")
