import matplotlib.pyplot as plt
import seaborn as sns

def perform_eda(df):

    df.hist(figsize=(10, 8))
    plt.show()

    sns.heatmap(df.corr(numeric_only=True), annot=True)
    plt.title("Correlation Heatmap")
    plt.show()

    df.groupby("category")["revenue"].sum().plot(kind="bar")
    plt.title("Revenue by Category")
    plt.show()