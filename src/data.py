import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

def load_data(path='data/salary_data.csv'):
    df = pd.read_csv(path)
    return df

def preprocess(df, categorical_cols=None, test_size=0.2, random_state=42):
    X = df.drop(columns=['salary'])
    y = df['salary']

    # Initialize encoder safely for all sklearn versions
    try:
        enc = OneHotEncoder(sparse_output=False, drop='first')  # Newer sklearn (>=1.2)
    except TypeError:
        enc = OneHotEncoder(sparse=False, drop='first')  # Older sklearn (<1.2)

    if categorical_cols:
        cat = enc.fit_transform(X[categorical_cols])
        cat_cols = enc.get_feature_names_out(categorical_cols)
        X_num = X.drop(columns=categorical_cols).reset_index(drop=True)
        X = pd.concat([X_num, pd.DataFrame(cat, columns=cat_cols)], axis=1)
    else:
        X = X.reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, enc
