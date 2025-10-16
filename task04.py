import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

ID_UN = 66840
i_UN = 1 + (ID_UN % 7)
j_UN = 1 + ((1 + ID_UN) % 7)
sum_digits_UN = sum(int(d) for d in str(ID_UN))
start_index_UN = 546 + (ID_UN % 100)
first_digit_UN = 6
last_digit_UN = 0
a_UN = 1 + first_digit_UN / 10
b_UN = 1 + last_digit_UN / 10

print("ID:", ID_UN)
print("i:", i_UN)
print("j:", j_UN)
print("Sum of digits:", sum_digits_UN)

filename = "mid2_data_t4_G7.csv"
data = pd.read_csv(filename)

Xi_UN = data[f"X{i_UN}"].iloc[start_index_UN:start_index_UN + sum_digits_UN].reset_index(drop=True)
Xj_UN = data[f"X{j_UN}"].iloc[start_index_UN:start_index_UN + sum_digits_UN].reset_index(drop=True)

print("First 3 Xi:", Xi_UN.head(3).tolist())
print("Sum Xi:", Xi_UN.sum())
print("First 3 Xj:", Xj_UN.head(3).tolist())
print("Sum Xj:", Xj_UN.sum())

def f_UN(x, z):
    return np.cos(np.sqrt(np.abs(a_UN * x - b_UN * z) + np.abs(a_UN * z - b_UN * x)))

Z_UN = f_UN(Xi_UN, Xj_UN)

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot_trisurf(Xi_UN, Xj_UN, Z_UN, cmap='viridis', edgecolor='none')

ax.set_xlabel("Xi")
ax.set_ylabel("Xj")
ax.set_zlabel("f(Xi, Xj)")
ax.set_title("Function Surface")
plt.show()
