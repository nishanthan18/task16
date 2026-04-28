import pandas as pd
from sklearn.preprocessing import StandardScaler

data = {
    "Age": [22, 25, 30, 35, 28, 40, 45, 50, 38, 32],
    "Experience": [1, 3, 5, 10, 4, 12, 15, 20, 8, 6],
    "Salary": [25000, 30000, 50000, 80000, 45000, 90000, 120000, 150000, 70000, 60000],
    "Projects": [1, 2, 3, 5, 2, 6, 7, 8, 4, 3],
    "Performance_Score": [60, 65, 70, 85, 75, 88, 92, 95, 80, 78]
}

df = pd.DataFrame(data)

print("Original Data:\n", df)

features = df[["Age", "Experience", "Salary", "Projects", "Performance_Score"]]

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

scaled_df = pd.DataFrame(scaled_features, columns=features.columns)

print("\nScaled Data:\n", scaled_df)