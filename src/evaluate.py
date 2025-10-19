from data import load_data, preprocess
from utils import load_model, evaluate_model

def main():
    df = load_data()
    categorical_cols = ['degree']
    X_train, X_test, y_train, y_test, enc = preprocess(df, categorical_cols=categorical_cols)
    model = load_model()
    metrics = evaluate_model(model, X_test, y_test)
    print("Loaded model performance on test set:", metrics)

if __name__ == '__main__':
    main()
