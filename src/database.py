import sqlite3

def store_in_db(df):
    conn = sqlite3.connect("db/retail.db")

    df.to_sql("products", conn, if_exists="replace", index=False)

    print("\n✅ Data stored in database!")

    conn.close()