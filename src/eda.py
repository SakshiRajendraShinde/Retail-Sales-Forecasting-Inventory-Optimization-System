import matplotlib.pyplot as plt

def plot_sales_trend(df):
    sales = df.groupby("date")["qty_sold"].sum()

    plt.figure()
    plt.plot(sales)
    plt.title("Total Sales Over Time")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.savefig("outputs/sales_trend.png")
    plt.show()


def plot_item_sales(df):
    item_sales = df.groupby("item_id")["qty_sold"].sum()

    plt.figure()
    item_sales.plot(kind="bar")
    plt.title("Sales by Item")
    plt.savefig("outputs/item_sales.png")
    plt.show()