# Project Report: Predicting Sales from Advertising Spend using Linear Regression

## 1. Abstract

A multiple linear regression model predicts product sales from TV, Radio and Newspaper advertising spend across 200 markets. On a held-out 20% test set it reaches an RMSE of 2.098 (MSE 4.402) and an R² of 0.860. Radio and TV spend drive sales; Newspaper spend has almost no effect. The model is wrapped in a Gradio web app for interactive predictions.

## 2. Introduction and objective

Businesses need to know how advertising budgets relate to sales. This project asks how much of the variation in sales can be explained by spend on three channels, and builds a model that predicts sales for any spend combination. It also teaches the standard workflow: load data, split, train, test and deploy.

## 3. Dataset

- **File:** `Advertising.csv`, 200 rows, 4 usable columns
- **Features:** `TV`, `Radio`, `Newspaper` (spend)
- **Target:** `Sales`
- **Dropped:** `Unnamed: 0` (row index)
- **Quality:** no missing values (`df.isnull().sum()` is 0 for every column)

| Variable | Mean | Min | Max | Correlation with Sales |
|---|---|---|---|---|
| TV | 147.04 | 0.7 | 296.4 | 0.78 |
| Radio | 23.26 | 0.0 | 49.6 | 0.58 |
| Newspaper | 30.55 | 0.3 | 114.0 | 0.23 |
| Sales | 14.02 | 1.6 | 27.0 | 1.00 |

## 4. Methodology

1. **Features and target:** `X = df.drop(columns=["Sales"])`, `Y = df["Sales"]`.
2. **Split:** `train_test_split(X, Y, test_size=0.2, random_state=0)` gives 160 training and 40 test rows. (A markdown note in the notebook says 140 training samples; the printed shapes show 160.)
3. **Model:** ordinary least squares, `LinearRegression()`. The model has the form y = m₁·TV + m₂·Radio + m₃·Newspaper + c.
4. **Training:** `fit(x_train, y_train)`.
5. **Evaluation:** `predict(x_test)` and mean squared error, then its square root as the error in Sales units.
6. **Deployment:** a Gradio interface with three number inputs and one numeric output, shareable by a temporary public link on Colab.

## 5. Results

**Learned parameters**

| Term | Value |
|---|---|
| Intercept (c) | 2.9949 |
| TV | 0.04458 |
| Radio | 0.19650 |
| Newspaper | −0.00278 |

**Test performance (40 unseen rows)**

| Metric | Value |
|---|---|
| MSE | 4.4021 |
| RMSE | 2.0981 |
| MAE | 1.3618 |
| R² | 0.8601 |

Training R² is 0.907, a modest gap to the test score, so overfitting is mild.

**Worked example.** For the first row (TV 230.1, Radio 37.8, Newspaper 69.2) the equation gives about 20.49 against an actual 22.1. For row 3 (TV 17.2, Radio 45.9, Newspaper 69.3) the model predicts 12.59 against an actual 9.3.

**Interpretation.** One extra unit of Radio spend is associated with about 0.197 more sales, against 0.045 for TV, holding the other channels fixed. Newspaper's coefficient is essentially zero, so cutting it is unlikely to hurt predicted sales. On average, predictions are about 1.4 sales units off (MAE), with larger errors on a few rows (RMSE 2.1).

## 6. Limitations

1. Small dataset (200 rows) and a single random split; results vary with the split.
2. Linear model only; advertising channels often interact (for example TV and Radio together), which this model cannot capture.
3. No feature scaling, outlier analysis or residual diagnostics.
4. The associations are not proof of causation.
5. Predictions outside the training spend ranges are unreliable.

## 7. Future work

1. Use k-fold cross-validation for a more stable score.
2. Add interaction terms (TV × Radio) and compare with polynomial features.
3. Try Ridge, Lasso, Random Forest and XGBoost.
4. Plot residuals and check the linearity and constant-variance assumptions.
5. Add charts of spend against sales to the notebook and the app.
6. Deploy permanently on Hugging Face Spaces with `gradio deploy`.

## 8. Conclusion

A simple linear model explains about 86% of the variance in sales on unseen data, with an average error of about 1.4 units. TV and especially Radio spending are the useful predictors, and Newspaper adds little. The Gradio app turns the model into a tool anyone can use without code.

## 9. Tools

Python, pandas, NumPy, scikit-learn, seaborn, matplotlib, Gradio, Jupyter / Google Colab.
