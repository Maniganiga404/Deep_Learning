
from sklearn.datasets import load_breast_cancer


def load_dataset():

    # Load dataset
    data = load_breast_cancer(as_frame=True)

    X = data.data
    y = data.target

    print("\n========== DATASET HEAD ==========")
    print(data.frame.head())

    print("\n========== DATASET SHAPE ==========")
    print(data.frame.shape)

    print("\n========== MISSING VALUES ==========")
    print(data.frame.isnull().sum().sum())

    return X, y, data
