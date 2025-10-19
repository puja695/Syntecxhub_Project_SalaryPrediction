import pandas as pd
from sklearn.linear_model import LinearRegression
from data import load_data, preprocess
from utils import save_model, evaluate_model

def main():
    df = load_data()

    print("Training single feature model (experience only)...")
    model1 = LinearRegression()
    model1.fit(df[['experience']], df['salary'])
    metrics1 = evaluate_model(model1, df[['experience']], df['salary'])
    print("Single feature (experience) metrics:", metrics1)

    print("Training multi feature model (experience + test_score + degree)...")
    features = ['experience', 'test_score']
    categorical_cols = ['degree']
    X_train, X_test, y_train, y_test, enc = preprocess(df, categorical_cols=categorical_cols)
    model2 = LinearRegression()
    model2.fit(X_train, y_train)
    metrics2 = evaluate_model(model2, X_test, y_test)
    print("Multi feature model metrics:", metrics2)

    if metrics2['RMSE'] < metrics1['RMSE']:
        print("Multi feature model is better. Saving model2...")
        save_model(model2)
    else:
        print("Single feature model is better. Saving model1...")
        save_model(model1)

if __name__ == '__main__':
    main()
