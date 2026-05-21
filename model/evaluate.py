import argparse

import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from model.features import build_feature_matrix


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate saved bot detector model')
    parser.add_argument('--model', required=True, help='저장된 모델 파일 경로')
    parser.add_argument('--data', required=True, help='평가할 CSV 파일 또는 디렉터리 경로')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = joblib.load(args.model)
    X, y = build_feature_matrix(args.data)

    y_pred = model.predict(X)
    print('Accuracy:', accuracy_score(y, y_pred))
    print('Classification report:')
    print(classification_report(y, y_pred, digits=4))
    print('Confusion matrix:')
    print(confusion_matrix(y, y_pred))


if __name__ == '__main__':
    main()
