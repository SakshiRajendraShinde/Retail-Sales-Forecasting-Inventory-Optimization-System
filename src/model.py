from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

def train_model(df):
    X = df.drop(["qty_sold", "date"], axis=1)
    y = df["qty_sold"]

    X_train, X_test, y_train, y_test = train_test_split(X, y)

    model = RandomForestRegressor(n_estimators=100)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    print("MAE:", mean_absolute_error(y_test, pred))

    return model, X_test, y_test, pred