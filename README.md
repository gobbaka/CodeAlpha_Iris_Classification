# Iris Flower Classification using Machine Learning

This project classifies Iris flowers into **Setosa**, **Versicolor**, and **Virginica** using **Logistic Regression** based on sepal and petal measurements (built for the **CodeAlpha Data Science Internship**).

## Repository Contents
- `iris_classification.py` — Clean, end-to-end Python script for EDA, training, evaluation, and saving plots/model
- `Iris_Classification.ipynb` — Jupyter Notebook version of the workflow
- `Iris.csv` — Iris dataset (150 records)
- `images/` — Exploratory and evaluation visualizations
- `requirements.txt` — Python dependencies
- `.gitignore` — Standard Python/Jupyter ignore rules

## Dataset & Preprocessing
- **Rows:** 150 | **Features:** `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm` (non-predictive `Id` column dropped) | **Target:** `Species`
- **Train/Test Split:** 80% / 20% stratified (`random_state=42`)
- **Algorithm:** Logistic Regression (`scikit-learn`)

## Visualizations
| Correlation Heatmap | Confusion Matrix |
| :---: | :---: |
| ![Correlation Heatmap](images/heatmap.png) | ![Confusion Matrix](images/confusion_matrix.png) |

| Pairplot | Boxplot |
| :---: | :---: |
| ![Pairplot](images/pairplot.png) | ![Boxplot](images/boxplot.png) |

## How to Run
```bash
pip install -r requirements.txt
python iris_classification.py
```
