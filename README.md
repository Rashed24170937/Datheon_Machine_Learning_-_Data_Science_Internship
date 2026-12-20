# Datheon Machine Learning & Data Science Internship

This repository has my submissions for the Datheon Machine Learning & Data Science Internship. I completed all four tasks as Jupyter notebooks (run in Google Colab).

| # | Task | Type | Notebook |
|---|------|------|----------|
| 1 | Iris Multi-Class Classification | Classification | `Task_1_Iris_Multi_Class_Classification.ipynb` |
| 2 | California Housing Price Prediction (OLS, Ridge, Lasso) | Regression | `Task_2_California_Housing_Price_Regression.ipynb` |
| 3 | Predictive Customer Churn Classifier (Random Forest & XGBoost) | Imbalanced classification | `Task_3_Churn_Classifier.ipynb` |
| 4 | NLP Sentiment Classification (TF-IDF) | Text classification | `Task_4_Sentiment_NLP.ipynb` |

## Repository structure

```
.
├── data/
│   ├── Task_1_Dataset_file.csv
│   ├── Task_2_Dataset_file.csv
│   ├── Task_3_Dataset_file.csv
│   └── Task_4_Dataset_file.csv
├── README.md
├── Task_1_Iris_Multi_Class_Classification.ipynb
├── Task_2_California_Housing_Price_Regression.ipynb
├── Task_3_Churn_Classifier.ipynb
└── Task_4_Sentiment_NLP.ipynb
├── requirements.txt
```

---

## Task 1 - Iris Multi-Class Classification

Classifying iris flowers into three species (*setosa*, *versicolor*, *virginica*) from four measurements, using Logistic Regression and a Decision Tree.

**Data:** 150 flowers, 50 per species. Features: `sepal_length`, `sepal_width`, `petal_length`, `petal_width` (cm). Target: `species`.

**Workflow**
1. Load the data with Pandas
2. Explore it with a Seaborn pairplot
3. Stratified 80/20 train/test split
4. Scale features with `StandardScaler` inside a pipeline
5. Train Logistic Regression and Decision Tree (max depth 3)
6. Evaluate with accuracy, precision, recall, F1 and 5-fold cross-validation
7. Plot confusion matrix heatmaps and decision boundaries

**Results**

| Model | Accuracy | Precision | Recall | F1 | CV accuracy |
|---|---|---|---|---|---|
| Logistic Regression | 0.933 | 0.933 | 0.933 | 0.933 | 0.958 |
| Decision Tree | 0.967 | 0.970 | 0.967 | 0.967 | 0.958 |

Precision, recall and F1 are macro averages.

**Observations**
- *Setosa* is separated perfectly by both models.
- All errors are between *versicolor* and *virginica*, which overlap.
- The test accuracy gap is a single flower and cross-validation is tied, so neither model is clearly better.
- The dataset is small and clean, so real-world data would likely be harder.

---

## Task 2 - California Housing Price Prediction (OLS, Ridge, Lasso)

Predicting the median house value of California districts with linear regression, and comparing whether regularisation improves on ordinary least squares.

**Data:** 20,640 districts, 10 columns (1990 census). Target: `median_house_value`. Inputs include location, housing age, rooms, bedrooms, population, households, median income and `ocean_proximity`. Only `total_bedrooms` has missing values (207).

**Workflow**
1. Load and explore the data
2. Add ratio features (rooms and population per household, bedrooms per room) and income interaction features
3. Split into 80% training and 20% test data
4. Check correlation (heatmap) and multicollinearity (VIF)
5. Median imputation, standard scaling and one-hot encoding inside a pipeline
6. Fit OLS, and tune Ridge and Lasso with `GridSearchCV` (5-fold)
7. Compare models and analyse residuals

**Results**

| Model | CV RMSE | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| OLS | 67,675 | 68,845 | 49,459 | 0.638 |
| Ridge (L2) | 67,659 | 68,944 | 49,427 | 0.637 |
| Lasso (L1) | 67,661 | 68,937 | 49,427 | 0.637 |

Best alpha: Ridge 38.57, Lasso 100.

**Observations**
- The three models perform almost the same, so there is no clear winner.
- Median income is the strongest predictor.
- Regularisation shrank the unstable `ISLAND` coefficient (only 5 rows); Lasso removed it.

**Limitations**
- House values are capped at 500,001, so errors are much larger for expensive districts.
- Ridge gives a few negative predictions.
- Residual spread is uneven, so linear model assumptions are only partly met.
- The data is from 1990 and does not reflect current prices.

**Future work:** log-transform the target, treat capped rows separately, and compare with tree-based models.

---

## Task 3 - Predictive Customer Churn Classifier (Random Forest & XGBoost)

Predicting which telecom customers will churn. Only about 26% of customers churn (1,869 of 7,043), so the data is imbalanced.

**Workflow**
1. Convert `TotalCharges` to numeric. The 11 blank values all belong to customers with `tenure = 0`, so they are filled with 0
2. Drop `customerID` and encode the target (Yes = 1, No = 0)
3. Stratified 80/20 train/test split (before balancing, to avoid leakage)
4. One-hot encode the categorical columns with `OneHotEncoder`
5. Balance the classes with **SMOTE**, applied only on training data inside an `imblearn` pipeline. Class weighting (`class_weight='balanced'` / `scale_pos_weight`) is compared as a second option
6. Train a Random Forest and an XGBoost classifier with 5-fold stratified cross-validation
7. Evaluate on the test set with ROC-AUC (target > 0.80), plot the ROC curve and confusion matrices, and show the top 10 feature importances

**Results**

| Model | CV ROC-AUC | Test ROC-AUC (SMOTE) | Test ROC-AUC (class weight) | Test accuracy | Churn recall |
|-------|-----------|----------------------|-----------------------------|---------------|--------------|
| Random Forest | 0.8404 | 0.8366 | 0.8392 | 0.7835 | 0.5936 |
| XGBoost | 0.8435 | 0.8428 | 0.8413 | 0.8020 | 0.5722 |

Both models pass the ROC-AUC > 0.80 target.

**Observations**
- XGBoost has a slightly higher ROC-AUC and accuracy, while Random Forest catches slightly more churners (higher churn recall).
- SMOTE and class weighting give almost the same ROC-AUC, so either balancing method works well here.
- Recall for the churn class is still only about 57-59%, so a lower decision threshold could be used if missing a churner is costly.

**Notes**
- With this imbalance a model that always predicts "no churn" would still get about 73% accuracy, so ROC-AUC and churn recall are used instead of accuracy.
- SMOTE is used on one-hot encoded data; `SMOTENC` could handle the categorical columns more properly.

---

## Task 4 - NLP Sentiment Classification on Customer Reviews (TF-IDF)

Classifying customer reviews as positive or negative with Multinomial Naive Bayes, compared against Logistic Regression.

**Data:** 10 reviews (5 positive, 4 negative, 1 neutral). The neutral review is dropped because the task needs positive vs. negative, leaving 9 reviews.

**Workflow**
1. Clean the text: lowercase, remove HTML tags and punctuation, remove stopwords, lemmatize (NLTK). Negation words like "not" are kept because they change the sentiment
2. Stratified train/test split, with the vectorizer fitted on the training part only
3. TF-IDF features with `TfidfVectorizer(max_features=5000)`
4. Train Multinomial Naive Bayes and Logistic Regression
5. Compare them with a test split and 3-fold cross-validation
6. `predict_sentiment()` and `interactive_tester()` functions for testing custom sentences

**Results**

| Model | Test accuracy (single split) | CV accuracy (mean) | CV accuracy (std) |
|-------|------------------------------|--------------------|-------------------|
| Multinomial Naive Bayes | 0.667 | 0.444 | 0.157 |
| Logistic Regression | 0.667 | 0.333 | 0.000 |

**Live test examples** (from `interactive_tester()`)

| Review | Naive Bayes | Logistic Regression |
|--------|-------------|---------------------|
| Great product, works perfectly and easy to use | positive (0.665) | positive (0.609) |
| Terrible quality, not worth the money | negative (0.567) | negative (0.502) |

**Notes**
- With only 9 usable reviews (3 in the test split), these accuracy numbers are very noisy and the cross-validation scores are low. They show the limit of the tiny dataset, not of the method. Both models still classify clear positive and negative sentences correctly in the live tests, but with low confidence.
- The dataset is very small, so accuracy values vary a lot between splits. The same pipeline works on a bigger dataset (IMDB, Amazon reviews) by changing the CSV path.
- Possible improvements: bigrams with `ngram_range=(1, 2)`, tuning Naive Bayes `alpha`, and adding the neutral class back for 3-way classification.

---

## How to run

1. Open a notebook in Google Colab or Jupyter
2. Upload the matching CSV from the `data/` folder next to the notebook (in Colab: Files panel, then Upload). Make sure the file name in the `read_csv` line matches
3. Install the libraries if needed (Colab already has most of them): `pip install -r requirements.txt`
4. Choose **Run all**

## Tools
Python, Pandas, NumPy, scikit-learn, imbalanced-learn (SMOTE), XGBoost, NLTK, statsmodels, Seaborn, Matplotlib

## Author
**RASHED AL HASAN**,
Computer Science & Technology, Undergraduate, Hangzhou Dianzi University

GitHub: https://github.com/Rashed24170937

Linkedin: www.linkedin.com/in/rashedalhasan24170937
