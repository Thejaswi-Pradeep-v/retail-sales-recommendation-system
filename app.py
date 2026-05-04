import streamlit as st
import pandas as pd
import pickle
import random

from src.load_data import load_data
from src.preprocess import preprocess
from src.recommend import recommend_products, recommend_by_category, build_feature_matrix
from sklearn.metrics.pairwise import cosine_similarity

@st.cache_data
def get_data():
    # Force cache clear to load SVG emoji graphics!
    t_df, te_df = load_data()
    return preprocess(t_df, te_df)

@st.cache_resource
def get_model():
    with open("models/model.pkl", "rb") as f:
        return pickle.load(f)

# Load data and model (Cached)
train_df, test_df = get_data()
model = get_model()

# =========================
# Session State & Auth
# =========================
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'username' not in st.session_state:
    st.session_state.username = ""
if 'last_viewed_product' not in st.session_state:
    st.session_state.last_viewed_product = None

if 'cart' not in st.session_state:
    st.session_state.cart = {}

USERS = {"user1": "1234", "admin": "admin"}

if not st.session_state.logged_in:
    st.markdown("<h1 style='text-align: center; margin-top: 50px;'>🔒 Retail Store Login</h1>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style='background: #1e1e24; padding: 30px; border-radius: 15px; border: 1px solid #333; box-shadow: 0 4px 15px rgba(0,0,0,0.5);'>
            <h3 style='text-align: center; color: #ff9900; margin-bottom: 20px;'>Welcome Back</h3>
        """, unsafe_allow_html=True)
        
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        
        if st.button("Login", use_container_width=True):
            if username in USERS and USERS[username] == password:
                st.session_state.logged_in = True
                st.session_state.username = username
                st.rerun()
            else:
                st.error("Invalid username or password")
                
        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; color: #666; margin-top: 15px;'>Try: user1 / 1234</p>", unsafe_allow_html=True)
        
    st.stop()

@st.cache_resource
def get_similarity_matrix_cached(_df):
    feature_matrix = build_feature_matrix(_df.copy())
    return cosine_similarity(feature_matrix)

sim_matrix = get_similarity_matrix_cached(train_df)

st.markdown("""
<style>
.amazon-navbar {
    background-color: #131921;
    color: white;
    padding: 12px 20px;
    display: flex;
    align-items: center;
    border-radius: 8px;
    margin-bottom: 25px;
    box-shadow: 0 4px 10px rgba(0,0,0,0.4);
    font-family: 'Inter', sans-serif;
}
.amazon-logo {
    font-size: 2.2rem;
    font-weight: 800;
    margin-right: auto;
    display: flex;
    align-items: center;
    gap: 8px;
    letter-spacing: -0.5px;
}
.amazon-logo span {
    color: #ff9900;
}
.nav-links {
    display: flex;
    gap: 25px;
    margin-left: 25px;
    font-size: 0.95rem;
    align-items: center;
}
.nav-link-item {
    cursor: pointer;
    transition: color 0.2s;
}
.nav-link-item:hover {
    color: #ff9900;
}
</style>
""", unsafe_allow_html=True)
# =========================
# Helper: Render Product Card
# =========================
def render_product_card(r, reasons=None):
    reasons_html = ""
    if reasons:
        reasons_list = "".join([f"<div class='reason-item'>{reason}</div>" for reason in reasons])
        # Notice: No leading indentation for the HTML string to prevent Markdown code block rendering!
        reasons_html = f"""
<div class='product-reasons'>
    <div class='reason-title'>Recommended because:</div>
    {reasons_list}
</div>
"""
    html = f"""
<div class="product-card" style="margin-bottom: 0px;">
<img src="{r['image_url']}" alt="{r['product_name']}" class="product-image">
<div class="product-content">
<div class="product-header">
<h3 class="product-title">✨ {r['product_name']}</h3>
<span class="product-price">₹{r['price']}</span>
</div>
<div class="product-details">
<span>📦 Category: <b>{r['category']}</b></span>
</div>
{reasons_html}
</div>
</div>
"""
    st.markdown(html, unsafe_allow_html=True)
    
    # Add to Cart Button immediately below the card
    if st.button("Add to Cart 🛒", key=f"add_btn_{r['product_id']}", use_container_width=True):
        pid = r['product_id']
        if pid in st.session_state.cart:
            st.session_state.cart[pid]['qty'] += 1
        else:
            st.session_state.cart[pid] = {
                'name': r['product_name'], 
                'price': float(r['price']), 
                'image': r['image_url'], 
                'qty': 1
            }
        st.toast(f"✅ Added {r['product_name']} to cart!")

col_space, col_logout = st.columns([9, 1])
with col_logout:
    if st.button("Logout", help="Click to log out"):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.rerun()

st.markdown(f"""
<div class="amazon-navbar">
    <div class="amazon-logo">
        🛒 <span>MyRetail</span>
    </div>
    <div class="nav-links">
        <div class="nav-link-item" style="color:#ff9900;">👋 Welcome, {st.session_state.username.capitalize()}</div>
        <div class="nav-link-item">📦 Orders</div>
        <div class="nav-link-item"><b>🛒 Cart ({sum(item['qty'] for item in st.session_state.cart.values())})</b></div>
    </div>
</div>
""", unsafe_allow_html=True)

# =========================
# BIG Title & Real Search
# =========================
st.markdown("<h1 style='text-align: center; font-size: 3rem; margin-bottom: 0px;'>🛒 Retail Product Explorer</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #888; font-size: 1.2rem; margin-bottom: 30px;'>Discover trending items and get AI-powered recommendations</p>", unsafe_allow_html=True)

search_query = st.text_input("Search", placeholder="🔍 Search for any product by name...", label_visibility="collapsed")

# =========================
# Sidebar Filters
# =========================
st.sidebar.header("🔍 Store Filters")
st.sidebar.markdown("Use these filters to narrow down the **Trending Products** and **Visual Insights**.")

all_categories = ["All Categories"] + list(train_df["category"].unique())
selected_category = st.sidebar.selectbox("Category", all_categories)

min_p = float(train_df["price"].min())
max_p = float(train_df["price"].max())
price_range = st.sidebar.slider("Price Range (₹)", min_value=min_p, max_value=max_p, value=(min_p, max_p))

# Apply global filters
filtered_df = train_df.copy()

if search_query:
    filtered_df = filtered_df[filtered_df["product_name"].str.contains(search_query, case=False, na=False)]

if selected_category != "All Categories":
    filtered_df = filtered_df[filtered_df["category"] == selected_category]
filtered_df = filtered_df[(filtered_df["price"] >= price_range[0]) & (filtered_df["price"] <= price_range[1])]

tab1, tab2, tab3, tab4 = st.tabs(["📊 Visual Insights", "📈 Predict Revenue", "🤝 Product Recommendation", "🛒 My Cart"])

with tab1:
    st.header("📊 Visual Insights Dashboard")
    
    if len(filtered_df) == 0:
        st.warning("No data matches your current sidebar filters.")
    else:
        st.subheader("Top Selling Categories (by Revenue)")
        category_revenue = filtered_df.groupby("category")["revenue"].sum().sort_values(ascending=False)
        st.bar_chart(category_revenue)
        
        col1, col2 = st.columns(2)
        
        # Sample data to prevent massive UI lag from serializing 8500 points on every click
        sample_df = filtered_df.sample(min(1000, len(filtered_df)), random_state=42)
    
    with col1:
        st.subheader("Price vs Sales (Units)")
        st.scatter_chart(sample_df, x="price", y="units_sold")
        
    with col2:
        st.subheader("Discount vs Revenue")
        st.scatter_chart(sample_df, x="discount_percent", y="revenue")

with tab2:
    # =========================
    # Prediction
    # =========================
    st.header("📈 Predict Revenue")
    
    price = st.number_input("Price", value=100.0)
    discount = st.slider("Discount %", 0, 50, 10)
    units = st.number_input("Units Sold", value=20)
    
    if st.button("Predict Revenue"):
        data = pd.DataFrame(
            [[price, discount, units]],
            columns=["price", "discount_percent", "units_sold"]
        )
    
        prediction = model.predict(data)
        st.success(f"Predicted Revenue: {prediction[0]:.2f}")

with tab3:
    # =========================
    # =========================
    # Recommendation
    # =========================
    st.header("🤝 Product Recommendation")
    
    st.markdown("""
    <style>
    .product-card {
        background: linear-gradient(145deg, #1e1e24, #2a2a35);
        border-radius: 15px;
        padding: 0;
        margin-bottom: 20px;
        color: white;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        border: 1px solid rgba(255,255,255,0.05);
        overflow: hidden;
        display: flex;
        flex-direction: column;
    }
    .product-image {
        width: 100%;
        height: 200px;
        object-fit: cover;
        border-bottom: 2px solid rgba(255,255,255,0.05);
    }
    .product-content {
        padding: 20px;
    }
    .product-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.4);
        border: 1px solid rgba(255,255,255,0.2);
    }
    .product-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px solid rgba(255,255,255,0.1);
        padding-bottom: 10px;
        margin-bottom: 15px;
    }
    .product-title {
        font-size: 1.3rem;
        font-weight: 600;
        margin: 0;
        color: #f0f0f0;
    }
    .product-price {
        font-size: 1.2rem;
        font-weight: bold;
        color: #4CAF50;
        background: rgba(76, 175, 80, 0.1);
        padding: 5px 12px;
        border-radius: 8px;
    }
    .product-details {
        display: flex;
        gap: 20px;
        font-size: 0.95rem;
        color: #bbb;
        margin-bottom: 15px;
    }
    .product-reasons {
        background: rgba(255,255,255,0.03);
        padding: 12px 15px;
        border-radius: 10px;
        border-left: 3px solid #4CAF50;
    }
    .reason-title {
        font-size: 0.9rem;
        color: #ddd;
        margin-bottom: 8px;
        font-weight: 500;
    }
    .reason-item {
        font-size: 0.85rem;
        color: #81c784;
        margin-bottom: 4px;
        display: flex;
        align-items: center;
    }
    </style>
    """, unsafe_allow_html=True)
    
    rec_mode = st.radio("Recommendation Mode", ["🔥 Browse / Trending", "🌟 Recommended for You", "By Category", "By Similar Product"])
    
    if rec_mode == "🌟 Recommended for You":
        st.subheader(f"🌟 Personalized Picks for {st.session_state.username.capitalize()}")
        
        if st.session_state.last_viewed_product is None:
            st.info("Browse products in the 'By Similar Product' tab to get your personalized recommendations!")
        else:
            st.markdown("<p style='color:#bbb;'>Based on your recently viewed items...</p>", unsafe_allow_html=True)
            results = recommend_products(train_df, st.session_state.last_viewed_product, sim_matrix)
            
            if type(results) == dict and "error" in results:
                st.error(results["error"])
            else:
                for r in results:
                    reasons = r.get("reasons", None)
                    render_product_card(r, reasons)
                    
    elif rec_mode == "🔥 Browse / Trending":
        st.subheader("🔥 Top Trending Products")
        
        # Calculate top trending products based on popularity (units sold) to ensure a diverse range of prices
        trending_df = filtered_df.sort_values(by=["units_sold", "revenue"], ascending=[False, False]).drop_duplicates(subset=["product_name"]).head(10)
        
        if len(trending_df) == 0:
            st.warning("No products match your current sidebar filters.")

        
        for _, r in trending_df.iterrows():
            render_product_card(r)
            
    elif rec_mode == "By Category":
        category = st.selectbox("Select Category", train_df["category"].unique())
        
        if st.button("Recommend Top Products"):
            results = recommend_by_category(train_df, category)
            
            if type(results) == dict and "error" in results:
                st.error(results["error"])
            else:
                st.subheader(f"🛍️ Top Products in {category}")
                for r in results:
                    render_product_card(r)
    
    elif rec_mode == "By Similar Product":
        product_name = st.selectbox("Select Product", train_df["product_name"].unique())
        
        product_id = train_df[
            train_df["product_name"] == product_name
        ]["product_id"].values[0]
        
        # Store user activity for personalization!
        st.session_state.last_viewed_product = product_id
        
        if st.button("Recommend Similar Products"):
            results = recommend_products(train_df, product_id, sim_matrix)
        
            if type(results) == dict and "error" in results:
                st.error(results["error"])
            else:
                st.subheader("🛍️ Similar Products")
        
                for r in results:
                    reasons = r.get("reasons", None)
                    render_product_card(r, reasons)

with tab4:
    # =========================
    # My Cart
    # =========================
    st.header("🛒 Shopping Cart")
    
    if not st.session_state.cart:
        st.info("Your cart is empty. Start adding some products!")
        st.markdown("<h3 style='text-align: center; color: #555; margin-top: 50px;'>🛍️</h3>", unsafe_allow_html=True)
    else:
        total_price = 0
        for pid, item in list(st.session_state.cart.items()):
            subtotal = item['price'] * item['qty']
            total_price += subtotal
            
            col1, col2, col3 = st.columns([1, 3, 1])
            with col1:
                st.markdown(f"<img src='{item['image']}' style='width: 100%; border-radius: 8px;'>", unsafe_allow_html=True)
            with col2:
                st.subheader(item['name'])
                st.write(f"Price: ₹{item['price']}")
                
                # Quantity controls
                new_qty = st.number_input("Quantity", min_value=0, value=item['qty'], key=f"qty_{pid}")
                if new_qty != item['qty']:
                    if new_qty == 0:
                        del st.session_state.cart[pid]
                        st.rerun()
                    else:
                        st.session_state.cart[pid]['qty'] = new_qty
                        st.rerun()
            with col3:
                st.markdown(f"<h3 style='text-align:right; color:#ff9900;'>₹{subtotal:.2f}</h3>", unsafe_allow_html=True)
                
            st.markdown("<hr>", unsafe_allow_html=True)
            
        st.markdown(f"<h2 style='text-align: right;'>Total: <span style='color:#4CAF50;'>₹{total_price:.2f}</span></h2>", unsafe_allow_html=True)
        
        if st.button("Proceed to Checkout 💳", use_container_width=True):
            st.balloons()
            st.success("🎉 Purchase successful! Thank you for shopping with MyRetail.")
            st.session_state.cart = {}
            st.rerun()