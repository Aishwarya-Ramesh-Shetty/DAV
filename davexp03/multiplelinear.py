import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Sample dataset
data = {
    'YearsExperience': [1, 2, 3, 4, 5],
    'Age': [22, 25, 28, 30, 35],
    'Salary': [30000, 35000, 40000, 45000, 50000]
}

df = pd.DataFrame(data)
X = df[['YearsExperience', 'Age']]
y = df['Salary']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("Predicted Salary:", predictions)
print("Regression Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
