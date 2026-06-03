# House Price Prediction using Linear Regression

## Objective

Implement and understand **Simple Linear Regression** and **Multiple Linear Regression** using Python and Scikit-learn. The project demonstrates data preprocessing, model training, evaluation, and interpretation of regression coefficients.

---

## Tools & Libraries Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn

Install dependencies:

```bash
pip install pandas numpy matplotlib scikit-learn
```

---

## Dataset

Dataset: House Price Prediction Dataset

Features used:

* Area
* Bedrooms
* Bathrooms
* Stories
* Parking
* Main Road
* Guest Room
* Basement
* Air Conditioning
* Preferred Area
* Furnishing Status

Target Variable:

* Price

---

## Project Workflow

### 1. Import Required Libraries

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
```

---

### 2. Load and Preprocess Dataset

```python
df = pd.read_csv("Housing.csv")

# Convert categorical variables into numerical format
df = pd.get_dummies(df, drop_first=True)

df.head()
```

---

### 3. Simple Linear Regression

Using only **Area** as the independent variable.

```python
X = df[['area']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
```

---

### 4. Make Predictions

```python
y_pred = model.predict(X_test)
```

---

### 5. Evaluate Model

```python
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("R² Score:", r2)
```

#### Evaluation Metrics

* **MAE (Mean Absolute Error):** Average prediction error.
* **MSE (Mean Squared Error):** Penalizes larger errors.
* **R² Score:** Measures how well the model explains variance in the target variable.

---

### 6. Plot Regression Line

```python
plt.scatter(X_test, y_test, color='blue')
plt.plot(X_test, y_pred, color='red')
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Simple Linear Regression")
plt.show()
```

---

## Multiple Linear Regression

Using all available features.

### Feature Selection

```python
X = df.drop("price", axis=1)
y = df["price"]
```

### Train-Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

### Train Model

```python
model = LinearRegression()
model.fit(X_train, y_train)
```

### Predictions

```python
y_pred = model.predict(X_test)
```

### Evaluation

```python
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))
```

---

## Coefficient Interpretation

```python
coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print(coefficients)
```

Interpretation:

* Positive coefficient → Increase in feature increases house price.
* Negative coefficient → Increase in feature decreases house price.
* Larger absolute value → Stronger impact on house price.

Example:

If coefficient of `area` is 350:

> For every 1-unit increase in area, the house price increases by approximately 350 units, keeping other features constant.

---

## Results

The model was evaluated using:

* Mean Absolute Error (MAE)
* Mean Squared Error (MSE)
* R² Score

A higher R² score indicates better prediction performance.

---

## What I Learned

* Difference between Simple and Multiple Linear Regression.
* Data preprocessing using Pandas.
* Splitting data into training and testing sets.
* Training regression models using Scikit-learn.
* Evaluating models with MAE, MSE, and R².
* Visualizing regression results.
* Interpreting regression coefficients.

---

## Interview Questions

### 1. What assumptions does Linear Regression make?

1. Linear relationship between features and target.
2. Independence of observations.
3. Homoscedasticity (constant variance of errors).
4. No multicollinearity among independent variables.
5. Errors are normally distributed.

---



---

## Conclusion

This project successfully demonstrates both Simple and Multiple Linear Regression techniques for predicting house prices. The implementation covers data preprocessing, model training, evaluation, visualization, and interpretation, providing a strong foundation for understanding regression-based machine learning models.
