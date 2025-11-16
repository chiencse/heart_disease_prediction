# Heart Disease EDA & Prediction Using Classification Algorithms
### Ho Chi Minh University Of Technology - Data Mining
This project performs Exploratory Data Analysis (EDA) and multiple machine learning classification models to predict the likelihood of heart disease using the UCI Heart Disease dataset.
It includes data preprocessing, univariate and multivariate analysis, model training, evaluation, and comparison across algorithms.

Colab Notebook (Full Code & Visualizations):
[https://colab.research.google.com/drive/1yMC1HqstHEfzqteEkNayKmQka2Yp8uyU](https://colab.research.google.com/drive/1yMC1HqstHEfzqteEkNayKmQka2Yp8uyU)

---

## Overview

The project follows a complete workflow for a machine learning classification task:

1. Load and clean the dataset
2. Handle missing values/Outliter
3. Perform descriptive statistical analysis
4. Conduct visualization-based EDA
5. Encode features
6. Train three classification models
7. Evaluate performance with multiple metrics
8. Compare the models and visualize results

This project aims to understand the data, identify important features, and select a suitable model for predicting heart disease risk.

---

## Dataset

The dataset includes common medical diagnostic features such as:

- Age
- Sex
- Chest pain type (cp)
- Resting blood pressure (trestbps)
- Cholesterol level
- Fasting blood sugar (fbs)
- Resting ECG results (restecg)
- Maximum heart rate achieved (thalach)
- Exercise-induced angina (exang)
- ST depression (oldpeak)
- Slope of ST segment
- Number of major vessels (ca)
- Thalassemia type

Target variable:

- `num` (0 = no heart disease, 1 = disease present)

---

## Exploratory Data Analysis (EDA)

The notebook includes the following analyses:

### Univariate Analysis

- Distribution of numeric features
- Count plots for categorical variables
- Outlier detection using boxplots

### Correlation Analysis

- Heatmap of correlations
- Identification of highly correlated features

### Relationship Analysis

- Pairplots
- Scatterplots of key variables
- Target distribution and class balance

EDA helps determine which features are most strongly related to heart disease.

---

## Data Preprocessing

### Label Encoding

Used for categorical features such as:

- cp
- thal
- slope
- ca

Label encoding is necessary because tree-based models require numerical inputs.

### Feature Scaling

Only applied to models sensitive to data magnitude (Logistic Regression).

### Train/Test Split

Data split into 80% training and 20% testing.

---

## Machine Learning Models

Three models were trained and compared:

1. Random Forest Classifier
2. Logistic Regression
3. Decision Tree Classifier

Below is a summary of why each model was used and its configuration.

---

## Decision Tree Classifier

### Why use Decision Tree:

- Easy to interpret and visualize
- Captures non-linear relationships
- Requires no scaling
- Automatically selects important features
- Fast to train and serves as a strong baseline

### Model Configuration:

```
DecisionTreeClassifier(
    criterion="entropy",
    max_depth=5,
    min_samples_split=8,
    min_samples_leaf=4,
    random_state=42
)
```

Explanation:

- criterion="entropy": Uses Information Gain for better class separation
- max_depth=5: Prevents overfitting
- min_samples_split=8: Splits only when enough samples are available
- min_samples_leaf=4: Reduces noise from very small leaf nodes
- random_state=42: Ensures reproducibility

---

## Random Forest Classifier

### Why use Random Forest:

- Reduces overfitting compared to a single Decision Tree
- Handles non-linear relationships
- Works well with mixed feature types
- Provides feature importance

### Main hyperparameters used:

- n_estimators=200
- criterion="entropy"
- max_depth=6
- min_samples_split=8
- min_samples_leaf=3
- max_features="sqrt"

---

## Logistic Regression (Binary Classification)

### Why use Logistic Regression:

- Strong baseline for binary classification
- Works well with linear relationships
- Outputs interpretable coefficients
- Good for probability-based predictions

### Model Configuration:

```
LogisticRegression(
    multi_class="auto",
    solver="lbfgs",
    max_iter=1000,
    random_state=42
)
```

Explanation:

- multi_class="auto": Automatically uses sigmoid for binary tasks
- solver="lbfgs": Stable and fast for binary classification
- max_iter=1000: Ensures convergence
- random_state=42: Reproducibility

---

## Evaluation Metrics

Each model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Classification report
- Confusion matrix
- Feature importance (tree-based models)

A combined bar chart compares the performance of all three models side-by-side.

---

## Final Comparison

A visualization compares the accuracy of all models:

- Random Forest
- Logistic Regression
- Decision Tree

This helps identify the best-performing algorithm for this dataset.

---

## Conclusion

- Exploratory analysis showed key predictive variables such as oldpeak, thalach, cp, ca, and thal.
- Tree-based models captured non-linear interactions effectively.
- Random Forest generally achieved the best overall accuracy and stability.
- Logistic Regression performed well after scaling, offering interpretability.
- Decision Tree provided transparency and served as a good baseline model.

---
