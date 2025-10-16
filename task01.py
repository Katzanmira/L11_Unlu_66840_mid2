import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

ID_UN = 66840
i_UN = 1 + (ID_UN % 7)
sum_digits_UN = sum(int(d) for d in str(ID_UN))
start_index_UN = 123 + (ID_UN % 100)
num_rows_UN = sum_digits_UN
seed_UN = 40

print("ID:", ID_UN)
print("i:", i_UN)
print("Sum of digits:", sum_digits_UN)

filename = "mid2_data_t1_G7.csv"
data = pd.read_csv(filename)

Xi_UN = data[f"X{i_UN}"].iloc[start_index_UN:start_index_UN + num_rows_UN].reset_index(drop=True)
Yi_UN = data[f"Y{i_UN}"].iloc[start_index_UN:start_index_UN + num_rows_UN].reset_index(drop=True)

print("First 3 Xi:", Xi_UN.head(3).tolist())
print("Sum Xi:", Xi_UN.sum())
print("First 3 Yi:", Yi_UN.head(3).tolist())
print("Sum Yi:", Yi_UN.sum())

plt.scatter(Xi_UN, Yi_UN, label="Data Points")
plt.xlabel("Xi")
plt.ylabel("Yi")
plt.title("Linear Regression")

model = LinearRegression()
model.fit(Xi_UN.values.reshape(-1, 1), Yi_UN.values)

print("Intercept:", model.intercept_)
print("Coefficient:", model.coef_[0])
print("R^2 Score:", model.score(Xi_UN.values.reshape(-1, 1), Yi_UN.values))

x_vals = np.linspace(Xi_UN.min(), Xi_UN.max(), 100)
y_vals = model.predict(x_vals.reshape(-1, 1))
plt.plot(x_vals, y_vals, color='green', label="Regression Line")

np.random.seed(seed_UN)
new_Xi_UN = np.random.uniform(Xi_UN.min(), Xi_UN.max(), 5 + (ID_UN % 2))
new_Yi_UN = model.predict(new_Xi_UN.reshape(-1, 1))
print("New Xi values:", new_Xi_UN.tolist())
print("New Yi values:", new_Yi_UN.tolist())

plt.scatter(new_Xi_UN, new_Yi_UN, color='red', label='New Predictions')
plt.legend()
plt.grid(True)
plt.show()
