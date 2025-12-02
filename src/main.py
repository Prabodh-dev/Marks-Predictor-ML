import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt


def load_data():
    """
    Load the student scores dataset from the data folder.
    """
    script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(script_dir, "data", "student_scores.csv")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    df = pd.read_csv(data_path)
    return df


def train_model(df: pd.DataFrame):
    """
    Train a simple Linear Regression model on Hours -> Marks.
    Returns the trained model and train/test splits.
    """
    X = df[["Hours"]]   # input feature (2D)
    y = df["Marks"]     # target (1D)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
        # 20% test data, 80% train data
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


def evaluate_model(model, X_test, y_test):
    """
    Print predictions vs actual values and model score.
    """
    y_pred = model.predict(X_test)

    print("=== Evaluation on Test Set ===")
    print("X_test (Hours):")
    print(X_test.values.flatten())
    print("\nActual Marks: ")
    print(y_test.values)
    print("\nPredicted Marks: ")
    print(y_pred)

    score = model.score(X_test, y_test)  # R^2 score
    print(f"\nR^2 Score (model performance): {score:.4f}")


def plot_regression_line(df: pd.DataFrame, model):
    """
    Plot the original data points and the regression line.
    """
    X = df[["Hours"]]
    y = df["Marks"]

    plt.scatter(X, y, label="Actual data")
    plt.plot(X, model.predict(X), color="red", label="Regression line")
    plt.xlabel("Hours Studied")
    plt.ylabel("Marks Scored")
    plt.title("Hours vs Marks - Linear Regression")
    plt.legend()
    plt.grid(True)
    plt.show()


def interactive_prediction(model):
    """
    Ask user for hours and print predicted marks.
    """
    while True:
        raw = input("\nEnter study hours (or 'q' to quit): ")
        if raw.lower() == "q":
            print("Exiting prediction mode.")
            break

        try:
            hours = float(raw)
            predicted_marks = model.predict([[hours]])[0]
            print(f"Predicted Marks for {hours} hours: {predicted_marks:.2f}")
        except ValueError:
            print("Please enter a valid number for hours.")


def main():
    print("=== Marks Predictor AI (Linear Regression) ===")

    # 1. Load data
    df = load_data()
    print("\nDataset preview:")
    print(df.head())

    # 2. Train model
    model, X_train, X_test, y_train, y_test = train_model(df)

    # 3. Evaluate model
    evaluate_model(model, X_test, y_test)

    # 4. Visualize regression line
    plot_regression_line(df, model)

    # 5. Interactive prediction
    interactive_prediction(model)


if __name__ == "__main__":
    main()
