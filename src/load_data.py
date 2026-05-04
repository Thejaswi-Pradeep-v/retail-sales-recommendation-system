import pandas as pd

def load_data():
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")

    print("Train Data Preview:")
    print(train_df.head())

    return train_df, test_df