# Fashion Forward Forecasting: Product Recommendation Prediction

## Project Overview

This project was completed as part of the Udacity Data Scientist Nanodegree.

The objective is to build a machine learning pipeline that predicts whether a customer would recommend a clothing product based on customer reviews, demographic information, and product metadata.

The project demonstrates:

- Data exploration and preprocessing
- Natural Language Processing (NLP)
- Feature engineering using TF-IDF
- Scikit-learn pipelines
- Hyperparameter tuning using GridSearchCV
- Model evaluation using classification metrics

## Repository Structure

```text
dsnd-pipelines-project/
│
├── README.md
├── starter/
│   ├── starter.ipynb
│   ├── README.md
│   └── data/
│       └── reviews.csv
```

## Dataset

The dataset contains:

- Clothing ID
- Age
- Title
- Review Text
- Positive Feedback Count
- Division Name
- Department Name
- Class Name
- Recommended IND (Target Variable)

Target Variable:

- 1 = Recommended
- 0 = Not Recommended

## Machine Learning Pipeline

### Numerical Features

- Clothing ID
- Age
- Positive Feedback Count

Processing:

- Median Imputation
- Standard Scaling

### Categorical Features

- Division Name
- Department Name
- Class Name

Processing:

- Most Frequent Imputation
- One-Hot Encoding

### Text Features

- Review Text

Processing:

- TF-IDF Vectorization
- Lowercase Normalization
- English Stopword Removal

### Model

- Logistic Regression

## Model Evaluation

Performance on the test dataset:

| Metric | Score |
|----------|----------|
| Accuracy | 0.88 |
| Precision | 0.90 |
| Recall | 0.96 |
| F1 Score | 0.93 |

The model performs well at identifying recommended products while maintaining strong overall classification performance.

## Hyperparameter Tuning

GridSearchCV was used for model optimization.

Best parameter:

```python
{'classifier__C': 1}
```

Best cross-validation F1 score:

```text
0.9288
```

## Libraries Used

- pandas
- numpy
- scikit-learn
- spacy
- matplotlib

## Running the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook and open:

```text
starter/starter.ipynb
```

Run all cells sequentially.

## Results

The final solution:

- Handles numerical, categorical, and text data
- Uses NLP feature extraction with TF-IDF
- Trains a recommendation prediction model
- Evaluates model performance using multiple metrics
- Uses GridSearchCV for hyperparameter optimization