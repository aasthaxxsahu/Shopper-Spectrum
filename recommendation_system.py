import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib

# Load cleaned dataset
df = pd.read_csv("outputs/cleaned_data/cleaned_online_retail.csv")
customer_product = pd.pivot_table(
    df,
    index="CustomerID",
    columns="Description",
    values="Quantity",
    aggfunc="sum",
    fill_value=0
)

print(customer_product.shape)
product_matrix = customer_product.T
cosine_sim = cosine_similarity(product_matrix)

similarity_df = pd.DataFrame(
    cosine_sim,
    index=product_matrix.index,
    columns=product_matrix.index
)

print(similarity_df.head())

joblib.dump(cosine_sim, "models/cosine_sim.pkl")
joblib.dump(product_matrix.index.tolist(), "models/products_list.pkl")
print("Recommendation models saved successfully.")


def recommend_products(product_name, top_n=5):

    if product_name not in similarity_df.index:
        return ["Product not found"]

    recommendations = (
        similarity_df[product_name]
        .sort_values(ascending=False)
        .iloc[1:top_n+1]
    )

    return recommendations.index.tolist()
if __name__ == "__main__":

    product = input("Enter Product Name: ")

    recommendations = recommend_products(product)

    print("\nRecommended Products:\n")

    for i, item in enumerate(recommendations, start=1):
        print(f"{i}. {item}")

    print("\nRecommendation System completed successfully.")
    
