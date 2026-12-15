
import matplotlib.pyplot as plt

from sklearn.tree import plot_tree

from src.config import CONFIG


def visualize_tree(model, feature_names, class_names, title):

    width = CONFIG["visualization"]["figure_width"]
    height = CONFIG["visualization"]["figure_height"]

    plt.figure(figsize=(width, height))

    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True
    )

    plt.title(title)

    plt.tight_layout()

    plt.show()
