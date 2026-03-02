import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load data
df = pd.read_csv("sales.csv")

# Data cleaning
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date")

# Feature engineering
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["time_index"] = np.arange(len(df))

X = df[["time_index"]]
y = df["sales"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Predictions on historical data
df["predicted"] = model.predict(X)

# Evaluation
mae = mean_absolute_error(y, df["predicted"])
mse = mean_squared_error(y, df["predicted"])

print("Model Evaluation")
print("MAE:", mae)
print("MSE:", mse)

# Future forecasting (next 6 months)
future_periods = 6
future_index = np.arange(len(df), len(df) + future_periods).reshape(-1,1)
future_predictions = model.predict(future_index)

print("\nFuture Sales Forecast:")
for i, value in enumerate(future_predictions):
    print("Month", i+1, "Forecast:", round(value,2))

# Visualization
plt.figure()
plt.plot(df["date"], df["sales"])
plt.plot(df["date"], df["predicted"])
plt.title("Sales Forecast Model")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.savefig("forecast.png")
plt.show()
