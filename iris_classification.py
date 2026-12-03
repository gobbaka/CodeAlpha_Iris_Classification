"""
Iris Flower Classification using Machine Learning
CodeAlpha Data Science Internship - Task
"""

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def main():
    os.makedirs("images", exist_ok=True)

    # 1. Load dataset and drop non-predictive Id column
    df = pd.read_csv("Iris.csv")
    if "Id" in df.columns:
        df = df.drop("Id", axis=1)

    print("Dataset Shape:", df.shape)
    print("Missing Values:\n", df.isnull().sum())

    # 2. Exploratory Data Analysis (EDA)
    plt.figure(figsize=(7, 5))
    sns.heatmap(df.drop("Species", axis=1).corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("images/heatmap.png", dpi=150)
    plt.close()

    pair = sns.pairplot(df, hue="Species", diag_kind="kde")
    pair.fig.suptitle("Iris Features Pairplot", y=1.02)
    pair.savefig("images/pairplot.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.histplot(df["SepalLengthCm"], bins=15, kde=True)
    plt.title("Sepal Length Distribution")
    plt.tight_layout()
    plt.savefig("images/histogram.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.boxplot(x="Species", y="PetalLengthCm", data=df)
    plt.title("Petal Length Distribution by Species")
    plt.tight_layout()
    plt.savefig("images/boxplot.png", dpi=150)
    plt.close()

    # 3. Feature Selection & Train-Test Split
    X = df.drop("Species", axis=1)
    y = df["Species"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Model Training
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    # 5. Model Evaluation
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # 6. Confusion Matrix Plot
    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=1,
        linecolor="black",
    )
    plt.title("Iris Flower Classification - Confusion Matrix")
    plt.xlabel("Predicted Species")
    plt.ylabel("Actual Species")
    plt.tight_layout()
    plt.savefig("images/confusion_matrix.png", dpi=150)
    plt.close()

    # 7. Save Model & Sample Prediction
    joblib.dump(model, "iris_model.pkl")
    sample = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=X.columns)
    pred_species = model.predict(sample)[0]
    print(f"Sample Prediction ([5.1, 3.5, 1.4, 0.2]): {pred_species}")


if __name__ == "__main__":
    main()
