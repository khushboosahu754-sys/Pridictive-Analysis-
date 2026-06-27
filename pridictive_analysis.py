import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

# Historical Sales Data
data = {
    'Month': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    'Sales': [12000, 15000, 17000, 16000, 21000, 24000,
              26000, 28000, 30000, 32000, 35000, 38000]
}

df = pd.DataFrame(data)

# Prepare Data
X = df[['Month']]
y = df['Sales']

# Train Model
model = LinearRegression()
model.fit(X, y)

# Predict Next 3 Months
future_months = np.array([[13], [14], [15]])
predictions = model.predict(future_months)

print("Sales Forecast")
print("-" * 30)

for month, sale in zip([13, 14, 15], predictions):
    print(f"Month {month}: ₹{sale:.2f}")

# Plot Graph
plt.figure(figsize=(8, 5))
plt.scatter(df['Month'], df['Sales'], label='Actual Sales')
plt.plot(df['Month'], model.predict(X), label='Trend Line')

plt.scatter(
    [13, 14, 15],
    predictions,
    label='Predicted Sales'
)

plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Predictive Analytics Using Historical Data")
plt.legend()
plt.grid(True)

plt.show()

print("\nModel Accuracy (R² Score):")
print(round(model.score(X, y), 2))
