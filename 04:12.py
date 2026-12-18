import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---- Load data (change the file name to yours) ----
df = pd.read_csv("Salary_Data.csv")     # in VS Code, keep the CSV in the same folder

# ---- Explore ----
print(df.head())
print("\nShape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

# ---- Scatter plot and correlation ----
plt.scatter(df['YearsExperience'], df['Salary'])
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.title('Experience vs Salary')
plt.show()

correlation = df['YearsExperience'].corr(df['Salary'])
print("Correlation Coefficient:", correlation)

# ---- Split ----
X = df[['YearsExperience']]
y = df['Salary']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Training Data:", len(X_train))
print("Testing Data:", len(X_test))

# ---- Train ----
model = LinearRegression()
model.fit(X_train, y_train)
print("Model Training Completed")

slope = model.coef_[0]
intercept = model.intercept_
print("Slope:", slope)
print("Intercept:", intercept)
print(f"Regression Equation: Salary = {slope:.2f} * Experience + {intercept:.2f}")

# ---- Predict and evaluate ----
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nMAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2  :", r2)

# Training vs testing R2 (checks for over/underfitting)
print("Train R2:", model.score(X_train, y_train))
print("Test R2 :", model.score(X_test, y_test))

# ---- Regression line plot ----
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, model.predict(X), color='red', label='Regression Line')   # full line, sorted automatically
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.title('Linear Regression')
plt.legend()
plt.show()

# ---- Predict for a new value ----
new_exp = pd.DataFrame({'YearsExperience': [5]})
print("Predicted salary for 5 years:", model.predict(new_exp)[0])