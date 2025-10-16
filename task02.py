import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from mpl_toolkits.mplot3d import Axes3D

ID_UN = 66840
i_UN = 1 + (ID_UN % 7)
sum_digits_UN = sum(int(d) for d in str(ID_UN))
start_index_UN = 324 + (ID_UN % 100)
num_rows_UN = sum_digits_UN
seed_UN = 40

print("ID:", ID_UN)
print("i:", i_UN)
print("Sum of digits:", sum_digits_UN)

filename = "mid2_data_t2_G7.csv"
data = pd.read_csv(filename)

Xi_UN = data[f"X{i_UN}"].iloc[start_index_UN:start_index_UN + num_rows_UN].reset_index(drop=True)
Zi_UN = data[f"Z{i_UN}"].iloc[start_index_UN:start_index_UN + num_rows_UN].reset_index(drop=True)
Yi_UN = data[f"Y{i_UN}"].iloc[start_index_UN:start_index_UN + num_rows_UN].reset_index(drop=True)

print("First 3 Xi:", Xi_UN.head(3).tolist())
print("Sum Xi:", Xi_UN.sum())
print("First 3 Zi:", Zi_UN.head(3).tolist())
print("Sum Zi:", Zi_UN.sum())
print("First 3 Yi:", Yi_UN.head(3).tolist())
print("Sum Yi:", Yi_UN.sum())

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(Xi_UN, Zi_UN, Yi_UN, label='Data Points')
ax.set_xlabel('Xi')
ax.set_ylabel('Zi')
ax.set_zlabel('Yi')
ax.set_title('3D Linear Regression')

X_input_UN = np.column_stack((Xi_UN, Zi_UN))
model = LinearRegression()
model.fit(X_input_UN, Yi_UN)

print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)

x_surf, z_surf = np.meshgrid(np.linspace(Xi_UN.min(), Xi_UN.max(), 20),
                              np.linspace(Zi_UN.min(), Zi_UN.max(), 20))
y_surf = model.predict(np.column_stack((x_surf.ravel(), z_surf.ravel()))).reshape(x_surf.shape)
ax.plot_surface(x_surf, z_surf, y_surf, alpha=0.5, color='pink')

np.random.seed(seed_UN)
num_new = 5 + (ID_UN % 2)
new_Xi_UN = np.random.uniform(Xi_UN.min(), Xi_UN.max(), num_new)
new_Zi_UN = np.random.uniform(Zi_UN.min(), Zi_UN.max(), num_new)
new_Yi_UN = model.predict(np.column_stack((new_Xi_UN, new_Zi_UN)))

print("New Xi:", new_Xi_UN.tolist())
print("New Zi:", new_Zi_UN.tolist())
print("New Yi:", new_Yi_UN.tolist())

ax.scatter(new_Xi_UN, new_Zi_UN, new_Yi_UN, color='purple', label='New Predictions')
ax.legend()
plt.show()
