# Data-classification-using-AI

# PROJECT : DATA CLASSIFICATION USING AI

# Objective

The objective of this project is to build a machine learning classification model that can predict the class of data based on its features. The project demonstrates the basic workflow of supervised learning, including data loading, preprocessing, model training, testing, and evaluation.

# Introduction

Artificial Intelligence enables computers to learn patterns from data and make intelligent decisions. Classification is one of the most widely used supervised learning techniques where the model predicts a category or label for new data.

In this project, the Iris Flower Dataset is used to classify flowers into three species:

* Setosa
* Versicolor
* Virginica

# Tools and Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib

# Dataset Description

The Iris dataset contains 150 samples of iris flowers. Each flower has the following features:

* Sepal Length
* Sepal Width
* Petal Length
* Petal Width

Target Variable:

* Flower Species

# Methodology

## Step 1: Import Libraries

Required Python libraries are imported.

## Step 2: Load Dataset

The Iris dataset is loaded using Scikit-learn.

## Step 3: Split Dataset

The dataset is divided into:

* Training Data (80%)
* Testing Data (20%)

## Step 4: Train Model

A Decision Tree Classifier is used for training.

## Step 5: Make Predictions

The trained model predicts the species of flowers in the test dataset.

## Step 6: Evaluate Model

Accuracy score is calculated to measure model performance.

# Python Source Code

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

iris = load_iris()

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
```

#  Output

```text
Accuracy: 1.0
```

(The accuracy may vary slightly on different runs.)

#  Result

The Decision Tree Classification model was successfully trained and tested on the Iris dataset. The model achieved high accuracy in predicting flower species, demonstrating the effectiveness of supervised learning techniques.

# Applications

* Medical diagnosis
* Email spam detection
* Image recognition
* Customer segmentation
* Fraud detection

# Conclusion

This project successfully demonstrated the implementation of a classification model using Artificial Intelligence. The model learned patterns from the training data and accurately classified unseen data. The project enhanced understanding of supervised learning, data handling, model training, and evaluation techniques.

---

Project Status: Completed Successfully ✅
