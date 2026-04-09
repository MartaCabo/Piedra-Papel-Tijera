from sklearn.model_selection import train_test_split

def split_data(X, y, test_size=0.1):
    return train_test_split(X, y, test_size=test_size, random_state=42)


def normalize_data(X_train, X_val):
    X_train = X_train.astype("float32") / 255.0
    X_val   = X_val.astype("float32") / 255.0
    return X_train, X_val