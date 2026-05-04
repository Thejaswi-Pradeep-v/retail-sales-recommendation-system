from src.load_data import load_data
from src.preprocess import preprocess
from src.eda import perform_eda
from src.database import store_in_db
from src.train_model import train_model
from src.recommend import recommend_products

def main():
    print("🚀 Starting Retail ML Pipeline...\n")

    # Step 1: Load data
    train_df, test_df = load_data()

    # Step 2: Preprocess
    train_df, test_df = preprocess(train_df, test_df)

    print("\nColumns after preprocessing:")
    print(train_df.columns)

    # Step 3: EDA
    perform_eda(train_df)

    # Step 4: Store in DB
    store_in_db(train_df)

    # Step 5: Train model
    model = train_model(train_df)

    # Step 6: Recommendation
    from src.recommend import build_feature_matrix
    from sklearn.metrics.pairwise import cosine_similarity
    feature_matrix = build_feature_matrix(train_df.copy())
    sim_matrix = cosine_similarity(feature_matrix)
    recommend_products(train_df, train_df.iloc[0]["product_id"], sim_matrix)

    print("\n🎉 Pipeline Completed!")

if __name__ == "__main__":
    main()