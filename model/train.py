import argparse
import os

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from model.features import build_feature_matrix


def parse_args():
    parser = argparse.ArgumentParser(description='Train fingerprint-based bot detector model')
    parser.add_argument('--data', required=True, help='CSV 파일 또는 CSV 디렉터리 경로')
    parser.add_argument('--output', default='model/model.joblib', help='저장할 모델 파일 경로')
    parser.add_argument('--test-size', type=float, default=0.25, help='테스트 세트 비율')
    parser.add_argument('--random-state', type=int, default=42, help='랜덤 시드')
    return parser.parse_args()


def ensure_directory(path: str) -> None:
    directory = os.path.dirname(path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)


def main() -> None:
    args = parse_args()
    print(f'Loading data from: {args.data}')
    X, y = build_feature_matrix(args.data)

    print('Splitting dataset...')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y)

    print('Training RandomForest classifier...')
    model = RandomForestClassifier(n_estimators=100, random_state=args.random_state)
    model.fit(X_train, y_train)

    print('Evaluating model on test set...')
    y_pred = model.predict(X_test)
    print('Classification report:')
    print(classification_report(y_test, y_pred, digits=4))
    print('Confusion matrix:')
    print(confusion_matrix(y_test, y_pred))

    ensure_directory(args.output)
    joblib.dump(model, args.output)
    print(f'Model saved to: {args.output}')


if __name__ == '__main__':
    main()
