
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("data/cleaned_churn.csv")

# 1. Churn distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.savefig("data/churn_distribution.png")
plt.show()

# 2. Churn by contract
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Churn by Contract Type")
plt.xticks(rotation=15)
plt.savefig("data/churn_by_contract.png")
plt.show()

# 3. Monthly charges vs churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Churn")
plt.savefig("data/monthly_charges.png")
plt.show()

# 4. Tenure vs churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="tenure")
plt.title("Customer Tenure vs Churn")
plt.savefig("data/tenure_churn.png")
plt.show()

print("EDA completed successfully!")
print("\nChurn percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)
