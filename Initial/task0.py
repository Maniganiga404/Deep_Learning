from data import generate_linear_data
from visual import plot_2d_data

def main():
    # Generate linear data
    X, y = generate_linear_data(n=100)

    # Plot the generated data
    plot_2d_data(X, y, title="Generated Linear Data")

if  __name__ == "__main__":
    main()