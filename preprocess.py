
import pandas as pd

# Load dataset
df = pd.read_csv("data/customer_churn.csv")

# Convert TotalCharges into numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check missing values after conversion
print("Missing values after conversion:")
print(df.isnull().sum())

# Remove customer ID
df.drop("customerID", axis=1, inplace=True)

# Remove rows with missing TotalCharges
df.dropna(inplace=True)

# Save cleaned dataset
df.to_csv("data/cleaned_churn.csv", index=False)

print("\nCleaned dataset shape:", df.shape)

print("\nData types:")
print(df.dtypes)

print("\nChurn distribution:")
print(df["Churn"].value_counts())

print("\nCleaned dataset saved successfully!")
