import numpy as np
import random

def preprocess(train_df, test_df):

    # =========================
    # Rename columns
    # =========================
    train_df = train_df.rename(columns={
        "ProductID": "product_id",
        "MRP": "price",
        "OutletSales": "revenue",
        "ProductType": "product_type"
    })

    test_df = test_df.rename(columns={
        "ProductID": "product_id",
        "MRP": "price",
        "ProductType": "product_type"
    })

    # =========================
    # Use real category
    # =========================
    train_df["category"] = train_df["product_type"]
    test_df["category"] = test_df["product_type"]

    # =========================
    # Handle missing values
    # =========================
    train_num_cols = train_df.select_dtypes(include=np.number).columns
    test_num_cols = test_df.select_dtypes(include=np.number).columns

    train_df[train_num_cols] = train_df[train_num_cols].fillna(train_df[train_num_cols].mean())
    test_df[test_num_cols] = test_df[test_num_cols].fillna(test_df[test_num_cols].mean())

    train_cat_cols = train_df.select_dtypes(exclude=np.number).columns
    test_cat_cols = test_df.select_dtypes(exclude=np.number).columns

    for col in train_cat_cols:
        train_df[col].fillna(train_df[col].mode()[0], inplace=True)

    for col in test_cat_cols:
        test_df[col].fillna(test_df[col].mode()[0], inplace=True)

    # =========================
    # Remove duplicates
    # =========================
    train_df.drop_duplicates(inplace=True)

    # =========================
    # Feature engineering
    # =========================
    for df in [train_df, test_df]:
        df["discount_percent"] = np.random.randint(5, 30, len(df))
        df["units_sold"] = np.random.randint(10, 100, len(df))

    # =========================
    # REALISTIC PRODUCT NAMES
    # =========================
    import hashlib
    def generate_name(product_id, category):
        hash_val = int(hashlib.md5(str(product_id).encode('utf-8')).hexdigest(), 16)
        
        category_mapping = {
            "Dairy": ["Milk", "Cheese", "Butter", "Yogurt", "Cream", "Ice Cream"],
            "Soft Drinks": ["Cola", "Lemon Soda", "Energy Drink", "Sparkling Water", "Juice"],
            "Meat": ["Chicken", "Beef", "Pork", "Turkey", "Lamb"],
            "Fruits and Vegetables": ["Apple", "Banana", "Tomato", "Potato", "Spinach", "Carrot", "Orange"],
            "Household": ["Detergent", "Soap", "Paper Towels", "Cleaner", "Trash Bags"],
            "Baking Goods": ["Flour", "Sugar", "Baking Powder", "Vanilla Extract", "Yeast"],
            "Snack Foods": ["Potato Chips", "Pretzels", "Cookies", "Crackers", "Popcorn"],
            "Frozen Foods": ["Frozen Pizza", "Frozen Veggies", "Frozen Waffles", "Fish Sticks", "Frozen Meals"],
            "Breakfast": ["Cereal", "Oatmeal", "Pancake Mix", "Granola", "Muffin"],
            "Health and Hygiene": ["Toothpaste", "Shampoo", "Bandages", "Lotion", "Deodorant"],
            "Hard Drinks": ["Beer", "Wine", "Vodka", "Whiskey", "Rum"],
            "Canned": ["Canned Soup", "Canned Beans", "Canned Corn", "Canned Tuna", "Canned Tomatoes"],
            "Breads": ["White Bread", "Wheat Bread", "Bagels", "Croissants", "Buns"],
            "Starchy Foods": ["Rice", "Pasta", "Noodles", "Quinoa", "Oats"],
            "Seafood": ["Salmon", "Shrimp", "Tuna", "Crab", "Lobster"],
        }
        items = category_mapping.get(category, ["Generic Item", "Utility", "Miscellaneous"])
        return items[hash_val % len(items)]

    emoji_map = {
        "Milk": "🥛", "Cheese": "🧀", "Butter": "🧈", "Yogurt": "🥣", "Cream": "🧁", "Ice Cream": "🍦",
        "Cola": "🥤", "Lemon Soda": "🍋", "Energy Drink": "⚡", "Sparkling Water": "🫧", "Juice": "🧃",
        "Chicken": "🍗", "Beef": "🥩", "Pork": "🥓", "Turkey": "🦃", "Lamb": "🍖",
        "Apple": "🍎", "Banana": "🍌", "Tomato": "🍅", "Potato": "🥔", "Spinach": "🥬", "Carrot": "🥕", "Orange": "🍊",
        "Detergent": "🧼", "Soap": "🧼", "Paper Towels": "🧻", "Cleaner": "🧽", "Trash Bags": "🗑️",
        "Flour": "🌾", "Sugar": "🧂", "Baking Powder": "🥄", "Vanilla Extract": "🍾", "Yeast": "🍞",
        "Potato Chips": "🍟", "Pretzels": "🥨", "Cookies": "🍪", "Crackers": "🍘", "Popcorn": "🍿",
        "Frozen Pizza": "🍕", "Frozen Veggies": "🥦", "Frozen Waffles": "🧇", "Fish Sticks": "🍤", "Frozen Meals": "🍱",
        "Cereal": "🥣", "Oatmeal": "🥣", "Pancake Mix": "🥞", "Granola": "🌾", "Muffin": "🧁",
        "Toothpaste": "🪥", "Shampoo": "🧴", "Bandages": "🩹", "Lotion": "🧴", "Deodorant": "🧼",
        "Beer": "🍺", "Wine": "🍷", "Vodka": "🍸", "Whiskey": "🥃", "Rum": "🍹",
        "Canned Soup": "🥫", "Canned Beans": "🥫", "Canned Corn": "🌽", "Canned Tuna": "🐟", "Canned Tomatoes": "🍅",
        "White Bread": "🍞", "Wheat Bread": "🥖", "Bagels": "🥯", "Croissants": "🥐", "Buns": "🍔",
        "Rice": "🍚", "Pasta": "🍝", "Noodles": "🍜", "Quinoa": "🌾", "Oats": "🥣",
        "Salmon": "🐟", "Shrimp": "🍤", "Tuna": "🐡", "Crab": "🦀", "Lobster": "🦞"
    }

    for df in [train_df, test_df]:
        import base64
        def get_url(row):
            item = generate_name(row['product_id'], row['category'])
            emoji = emoji_map.get(item, "🛒")
            
            # Create a beautiful SVG placeholder
            svg = f"""
            <svg width="400" height="300" xmlns="http://www.w3.org/2000/svg">
                <rect width="400" height="300" fill="#2a2a35" />
                <text x="50%" y="45%" font-size="100" text-anchor="middle" dominant-baseline="middle">{emoji}</text>
            </svg>
            """
            b64_svg = base64.b64encode(svg.encode('utf-8')).decode('utf-8')
            return f"data:image/svg+xml;base64,{b64_svg}"

        df["product_name"] = df.apply(
            lambda x: f"{x['product_id']} - {generate_name(x['product_id'], x['category'])}", axis=1
        )
        
        # STEP 1: Add Image URLs using offline SVGs
        df["image_url"] = df.apply(get_url, axis=1)

    return train_df, test_df