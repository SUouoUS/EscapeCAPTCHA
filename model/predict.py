import argparse

import joblib
from model.features import build_feature_matrix


def parse_args():
    parser = argparse.ArgumentParser(description='Predict bot/user label for new fingerprint sessions')
    parser.add_argument('--model', required=True, help='저장된 모델 파일 경로')
    parser.add_argument('--data', required=True, help='예측할 CSV 파일 또는 디렉터리 경로')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = joblib.load(args.model)
    X, y = build_feature_matrix(args.data)
    y_pred = model.predict(X)

    print('session_id,true_label,prediction')
    for session_id, true_label, pred in zip(X.index, y, y_pred):
        print(f'{session_id},{true_label},{pred}')

    print('\nPrediction completed.')


if __name__ == '__main__':
    main()
