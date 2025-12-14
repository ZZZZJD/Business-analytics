import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import statsmodels.api as sm


path = "412JourneyDataExtract15Jan2025-31Jan2025.csv"  # adjust if needed
df = pd.read_csv(path)


start_col = None
for c in ["Start date", "Start Date", "start_date", "StartDate"]:
    if c in df.columns:
        start_col = c
        break
if start_col is None:
    raise ValueError(f"Couldn't find Start date column. Available columns: {df.columns.tolist()}")

df[start_col] = pd.to_datetime(df[start_col], errors="coerce")
df = df.dropna(subset=[start_col]).copy()


df["start_hour_ts"] = df[start_col].dt.floor("H")
hourly = df.groupby("start_hour_ts").size().reset_index(name="trips")

# Features
hourly["hour"] = hourly["start_hour_ts"].dt.hour
hourly["date"] = hourly["start_hour_ts"].dt.date
hourly["dow"] = hourly["start_hour_ts"].dt.dayofweek
hourly["is_weekend"] = (hourly["dow"] >= 5).astype(int)
hourly["is_weekday"] = (hourly["dow"] < 5).astype(int)



print("Hourly rows:", len(hourly))
print(hourly.head())


hourly = hourly.sort_values("start_hour_ts").reset_index(drop=True)
split_idx = int(len(hourly) * 0.8)
train = hourly.iloc[:split_idx].copy()
test = hourly.iloc[split_idx:].copy()


model = smf.ols("trips ~ C(hour) + is_weekend", data=train).fit()

print(model.summary())

# Predictions
train["pred"] = model.predict(train)
test["pred"] = model.predict(test)

# Metrics
def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

train_rmse = rmse(train["trips"], train["pred"])
test_rmse = rmse(test["trips"], test["pred"])
print(f"Train RMSE: {train_rmse:.2f}")
print(f"Test RMSE:  {test_rmse:.2f}")



plt.figure(figsize=(10,4))
plt.plot(test["start_hour_ts"], test["trips"], label="Actual")
plt.plot(test["start_hour_ts"], test["pred"], label="Predicted")
plt.xlabel("Start hour timestamp")
plt.ylabel("Trips per hour")
plt.title("Actual vs Predicted hourly trips (test period)")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

hour_profile = hourly.copy()
hour_profile["pred_all"] = model.predict(hour_profile)

actual_by_hour = hour_profile.groupby("hour")["trips"].mean()
pred_by_hour = hour_profile.groupby("hour")["pred_all"].mean()

plt.figure(figsize=(8,4))
plt.plot(actual_by_hour.index, actual_by_hour.values, marker="o", label="Mean Actual")
plt.plot(pred_by_hour.index, pred_by_hour.values, marker="o", label="Mean Predicted")
plt.xlabel("Hour of day")
plt.ylabel("Mean trips per hour")
plt.title("Estimated demand pattern by hour (peaks = highest points)")
plt.legend()
plt.xticks(range(0,24))
plt.tight_layout()
plt.show()


train["resid"] = train["trips"] - train["pred"]
plt.figure(figsize=(6,4))
plt.scatter(train["pred"], train["resid"], alpha=0.6)
plt.axhline(0)
plt.xlabel("Fitted values")
plt.ylabel("Residuals")
plt.title("Residuals vs Fitted (train)")
plt.tight_layout()
plt.show()


plt.figure(figsize=(6,4))
sm.qqplot(train["resid"], line="45", fit=True)
plt.title("Q-Q plot of residuals (train)")
plt.tight_layout()
plt.show()


peak_rank = pred_by_hour.sort_values(ascending=False)
print("\nTop 5 peak hours (highest predicted mean trips/hour):")
print(peak_rank.head(5))

print("\nBottom 5 hours (lowest predicted mean trips/hour):")
print(peak_rank.tail(5))
