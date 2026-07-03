import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_style("whitegrid")

# Load cleaned dataset
df = pd.read_csv("outputs/cleaned_data/cleaned_online_retail.csv")

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Dataset Summary
print("\nDataset Shape:", df.shape)

print("\nSummary Statistics:")
print(df.describe())

print("\nUnique Customers:", df["CustomerID"].nunique())
print("Unique Products:", df["Description"].nunique())
print("Countries:", df["Country"].nunique())

# Transaction Volume by Country

country_sales = df["Country"].value_counts().head(10)

plt.figure(figsize=(10,6))
sns.barplot(x=country_sales.values, y=country_sales.index)

plt.title("Top 10 Countries by Number of Transactions")
plt.xlabel("Transactions")
plt.ylabel("Country")

plt.tight_layout()

plt.savefig("outputs/plots/top_countries.png")
plt.show()

# -----------------------------
# Top 10 Selling Products
# -----------------------------

top_products = (
    df.groupby("Description")["Quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12,6))
sns.barplot(
    x=top_products.values,
    y=top_products.index
)

plt.title("Top 10 Best Selling Products")
plt.xlabel("Quantity Sold")
plt.ylabel("Product")

plt.tight_layout()

plt.savefig("outputs/plots/top_products.png")
plt.show()

# -----------------------------
# Monthly Sales Trend
# -----------------------------

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)

monthly_sales = (
    df.groupby("Month")["TotalAmount"]
    .sum()
)

plt.figure(figsize=(12,6))
monthly_sales.plot(marker="o")

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("outputs/plots/monthly_sales.png")
plt.show()

# -----------------------------
# Transaction Amount Distribution
# -----------------------------

plt.figure(figsize=(10,6))

sns.histplot(
    df["TotalAmount"],
    bins=50,
    kde=True
)

plt.title("Transaction Amount Distribution")

plt.tight_layout()

plt.savefig("outputs/plots/transaction_distribution.png")
plt.show()

# -----------------------------
# Top Customers
# -----------------------------

top_customers = (
    df.groupby("CustomerID")["TotalAmount"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12,6))

sns.barplot(
    x=top_customers.values,
    y=top_customers.index.astype(str)
)

plt.title("Top 10 Customers by Spending")
plt.xlabel("Total Spending")
plt.ylabel("Customer ID")

plt.tight_layout()

plt.savefig("outputs/plots/top_customers.png")
plt.show()

