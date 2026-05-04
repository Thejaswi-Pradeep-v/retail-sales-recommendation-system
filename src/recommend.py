import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import streamlit as st


def build_feature_matrix(df):

    df["effective_price"] = df["price"] * (1 - df["discount_percent"] / 100)

    numeric_features = df[["price", "discount_percent", "effective_price"]]

    scaler = StandardScaler()
    numeric_scaled = scaler.fit_transform(numeric_features)
    numeric_df = pd.DataFrame(numeric_scaled)

    category_encoded = pd.get_dummies(df["category"], prefix="cat")

    tfidf = TfidfVectorizer()
    text_features = tfidf.fit_transform(df["product_name"])
    text_df = pd.DataFrame(text_features.toarray())

    feature_matrix = pd.concat(
        [
            numeric_df.reset_index(drop=True),
            category_encoded.reset_index(drop=True),
            text_df.reset_index(drop=True)
        ],
        axis=1
    )

    return feature_matrix

def recommend_products(df, product_id, similarity_matrix, top_n=5):

    import numpy as np
    if product_id not in df["product_id"].values:
        return {"error": "Product not found"}

    # Guarantee scalar positional index
    index = np.where(df["product_id"] == product_id)[0][0]

    target_row = df.iloc[index]
    target_category = target_row["category"]
    target_price = float(target_row["price"])
    target_discount = float(target_row["discount_percent"])
    min_price = target_price * 0.8
    max_price = target_price * 1.2

    sim_scores = similarity_matrix[index]
    if getattr(sim_scores, "ndim", 1) > 1:
        sim_scores = sim_scores.flatten()

    scores = list(enumerate(sim_scores))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    results = []
    seen_products = set([product_id])
    
    def get_reasons(row):
        reasons = []
        if row["category"] == target_category:
            reasons.append("✔ Same category")
        if min_price <= float(row["price"]) <= max_price:
            reasons.append("✔ Similar price")
        if abs(float(row["discount_percent"]) - target_discount) <= 5.0:
            reasons.append("✔ Similar discount")
        if not reasons:
            reasons.append("✔ Strong overall similarity")
        return reasons

    # Pass 1: Same category AND similar price (±20%)
    for i, score in scores:
        row = df.iloc[i]
        p_id = row["product_id"]
        
        if p_id not in seen_products:
            if row["category"] == target_category and (min_price <= float(row["price"]) <= max_price):
                seen_products.add(p_id)
                results.append({
                    "product_id": p_id,
                    "product_name": row["product_name"],
                    "price": float(row["price"]),
                    "category": row["category"],
                    "similarity": round(float(score), 3),
                    "reasons": get_reasons(row),
                    "image_url": row["image_url"]
                })
                
        if len(results) == top_n:
            break

    # Pass 2: Same category (relax price constraint)
    if len(results) < top_n:
        for i, score in scores:
            row = df.iloc[i]
            p_id = row["product_id"]
            
            if p_id not in seen_products:
                if row["category"] == target_category:
                    seen_products.add(p_id)
                    results.append({
                        "product_id": p_id,
                        "product_name": row["product_name"],
                        "price": float(row["price"]),
                        "category": row["category"],
                        "similarity": round(float(score), 3),
                        "reasons": get_reasons(row),
                        "image_url": row["image_url"]
                    })
                    
            if len(results) == top_n:
                break

    # Pass 3: Any category (relax all constraints)
    if len(results) < top_n:
        for i, score in scores:
            row = df.iloc[i]
            p_id = row["product_id"]
            
            if p_id not in seen_products:
                seen_products.add(p_id)
                results.append({
                    "product_id": p_id,
                    "product_name": row["product_name"],
                    "price": float(row["price"]),
                    "category": row["category"],
                    "similarity": round(float(score), 3),
                    "reasons": get_reasons(row),
                    "image_url": row["image_url"]
                })
                
            if len(results) == top_n:
                break

    return results

def recommend_by_category(df, category, top_n=5):
    if category not in df["category"].values:
        return {"error": "Category not found"}

    cat_df = df[df["category"] == category]
    
    # Sort by a metric to show "top" items if possible
    if "revenue" in cat_df.columns:
        cat_df = cat_df.sort_values(by="revenue", ascending=False)
    elif "units_sold" in cat_df.columns:
        cat_df = cat_df.sort_values(by="units_sold", ascending=False)

    results = []
    seen_products = set()

    for _, row in cat_df.iterrows():
        p_id = row["product_id"]
        
        if p_id not in seen_products:
            seen_products.add(p_id)
            results.append({
                "product_id": p_id,
                "product_name": row["product_name"],
                "price": float(row["price"]),
                "category": row["category"],
                "similarity": "N/A (Category Top Pick)",
                "image_url": row["image_url"]
            })
            
        if len(results) == top_n:
            break

    return results