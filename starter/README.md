

# Fashion Forward Forecasting: Predicting Product Recommendations

## Project Overview

This project was completed as part of the Udacity Data Scientist Nanodegree.

The goal of this project is to build a machine learning pipeline capable of predicting whether a customer would recommend a clothing product based on review information, customer demographics, and product metadata.

The dataset contains customer reviews from a women's clothing retailer. The target variable is **Recommended IND**, which indicates whether the customer recommended the product.

The project demonstrates:

* Data exploration and preprocessing
* Natural Language Processing (NLP)
* Feature engineering
* Scikit-learn pipelines
* Hyperparameter tuning using GridSearchCV
* Model evaluation using multiple performance metrics
***

## Dataset

The dataset used in this project is:

```text
data/reviews.csv
```

The dataset contains:

* Review Text
* Title
* Age
* Clothing ID
* Positive Feedback Count
* Division Name
* Department Name
* Class Name
* Recommended IND (target variable)

The target variable is:

```text
Recommended IND
```

where:

* 1 = Recommended
* 0 = Not Recommended

***

## Project Structure

```text
starter/
│
├── data/
│   └── reviews.csv
│
├── starter.ipynb
│
└── README.md
```

***

## Pipeline Design

The machine learning pipeline combines preprocessing and model training into a single workflow.

### Numerical Features

```text
Clothing ID
Age
Positive Feedback Count
```

Processing steps:

* Median Imputation
* Standard Scaling

### Categorical Features

```text
Division Name
Department Name
Class Name
```

Processing steps:

* Most Frequent Imputation
* One-Hot Encoding

### Text Features

```text
Review Text
```

Processing steps:

* TF-IDF Vectorization
* English stopword removal
* Lowercase normalization

### Classification Model

```text
Logistic Regression
```

The preprocessing and model training steps were combined using:

```python
ColumnTransformer
Pipeline
```

***

## Model Evaluation

The model was evaluated on a held-out test dataset.

### Baseline Model Performance

| Metric    | Score |
| --------- | ----- |
| Accuracy  | 0.88  |
| Precision | 0.90  |
| Recall    | 0.96  |
| F1 Score  | 0.93  |

Classification report:

```text
              precision    recall  f1-score

0             0.74       0.49      0.59
1             0.90       0.96      0.93
```

The model performs very well when identifying recommended products and demonstrates strong overall predictive performance.

***

## Hyperparameter Tuning

GridSearchCV was used to optimize model performance.

Parameters tested:

```python
{
    "classifier__C": [0.1, 1, 10]
}
```

Best parameter:

```python
{'classifier__C': 1}
```

Best cross-validation F1 score:

```text
0.9288
```

***

## Libraries Used

```text
pandas
numpy
scikit-learn
spacy
matplotlib
```

***

## Running the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch:

```bash
jupyter notebook
```

Open:

```text
starter.ipynb
```

Run all cells sequentially.

***

## Results

The final pipeline successfully:

* Processes text, categorical, and numerical features
* Performs NLP feature extraction using TF-IDF
* Trains a recommendation prediction model
* Evaluates model performance using multiple metrics
* Uses GridSearchCV for model optimization

***

