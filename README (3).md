# CodeAlpha_IrisFlowerClassification

**CodeAlpha Data Science Internship - Task 1: Iris Flower Classification**

Classify Iris flowers into **setosa**, **versicolor** and **virginica** from four measurements: sepal length, sepal width, petal length and petal width.

**Author:** Minahil Fatima | [GitHub](https://github.com/minahilfatima-ds) | [LinkedIn](https://linkedin.com/in/minahil-fatima-420ab842a)

## Dataset
`Iris.csv` - 150 samples, 4 numeric features, 3 balanced classes (50 each). No missing values; 3 duplicate rows were removed.

## Approach
1. Load and inspect the data
2. Exploratory data analysis (pairplot, boxplots, correlation heatmap)
3. Stratified 80/20 train/test split
4. Compare 5 models with 5-fold cross-validation: Logistic Regression, KNN, Decision Tree, Random Forest, SVM
5. Tune the best candidates (SVM, KNN) with GridSearchCV
6. Evaluate the final model on the held-out test set
7. Predict species for new measurements

## Results
| Model | CV accuracy |
|---|---|
| SVM (RBF) | 96.6% |
| Logistic Regression | 95.7% |
| Random Forest | 95.7% |
| KNN | 94.8% |
| Decision Tree | 94.0% |

- **Final model:** tuned SVM (RBF kernel, C=10, gamma=0.01), CV accuracy 98.3%
- **Test accuracy:** 96.7% (29 of 30 correct)
- Setosa is classified perfectly; the only error was one versicolor predicted as virginica
- Most important features: petal length and petal width

## Files
| File | Description |
|---|---|
| `Iris_Classification.ipynb` | Full project as a Jupyter notebook |
| `iris_classification.py` | Same project as a Python script |
| `Iris.csv` | Dataset |
| `plots/` | Saved graphs |
| `requirements.txt` | Required libraries |

## How to run
```bash
pip install -r requirements.txt
jupyter notebook Iris_Classification.ipynb
```
Or run the script: `python iris_classification.py`
