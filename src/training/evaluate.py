"""
모델 평가 모듈
- SageMaker Processing Step에서 실행
- AUC, F1, Accuracy, Precision, Recall 등 성능 지표 산출
- evaluation.json 생성 → SageMaker Condition Step에서 품질 게이트로 사용
"""

import os
import json
import logging
import argparse
import pandas as pd
import numpy as np
import joblib
import tarfile
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RecommendationModelEvaluator:
    """추천 모델 평가기"""

    def __init__(self):
        self.metrics = {}
        self.confusion_mat = None

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray = None,
    ) -> dict:
        """전체 평가 수행"""
        self.metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        }

        if y_prob is not None:
            try:
                self.metrics["auc"] = float(roc_auc_score(y_true, y_prob))
            except ValueError:
                self.metrics["auc"] = 0.0
            try:
                self.metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
            except ValueError:
                self.metrics["pr_auc"] = 0.0

        self.confusion_mat = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = self.confusion_mat.ravel()
        self.metrics["true_positives"] = int(tp)
        self.metrics["true_negatives"] = int(tn)
        self.metrics["false_positives"] = int(fp)
        self.metrics["false_negatives"] = int(fn)

        logger.info(f"평가 결과: {self.metrics}")
        return self.metrics

    def generate_report(self, y_true, y_pred) -> str:
        return classification_report(y_true, y_pred, zero_division=0)

    def save_evaluation(self, output_dir: str, dataset_s3_path: str = "", model_s3_path: str = ""):
        """
        SageMaker Model Registry에서 사용할 형식으로 evaluation.json 저장
        + 데이터셋 S3 경로 연결 (추적성 확보)
        """
        os.makedirs(output_dir, exist_ok=True)

        # SageMaker Model Registry 형식의 평가 보고서
        evaluation_report = {
            "recommendation_metrics": {
                "accuracy": {"value": self.metrics.get("accuracy", 0)},
                "f1_score": {"value": self.metrics.get("f1_score", 0)},
                "auc": {"value": self.metrics.get("auc", 0)},
                "precision": {"value": self.metrics.get("precision", 0)},
                "recall": {"value": self.metrics.get("recall", 0)},
                "pr_auc": {"value": self.metrics.get("pr_auc", 0)},
            },
            # ★ 추적성 확보: 학습에 사용된 데이터셋과 모델 아티팩트 경로 기록
            "lineage": {
                "dataset_s3_path": dataset_s3_path,
                "model_s3_path": model_s3_path,
            },
        }

        eval_path = os.path.join(output_dir, "evaluation.json")
        with open(eval_path, "w") as f:
            json.dump(evaluation_report, f, indent=2, ensure_ascii=False)

        logger.info(f"평가 보고서 저장: {eval_path}")
        return evaluation_report


def run_evaluation(args):
    """
    SageMaker Processing Step 메인 함수
    """
    # 테스트 데이터 로드
    import glob
    test_dir = args.test_dir

    test_path = os.path.join(test_dir, "test.csv")
    if os.path.exists(test_path):
        test_df = pd.read_csv(test_path)
    else:
        csv_files = glob.glob(os.path.join(test_dir, "*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"테스트 데이터셋을 찾을 수 없습니다: {test_dir}")
        
        logger.info(f"테스트 CSV 파일 {len(csv_files)}개 발견")
        test_df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    
    logger.info(f"테스트 데이터 로드: {test_df.shape}")

    feature_columns = [c for c in test_df.columns if c != "label"]
    X_test = test_df[feature_columns]
    y_test = test_df["label"]

    # 모델 압축 해제 및 로드
    model_tar_path = os.path.join(args.model_dir, "model.tar.gz")

    # 해당 경로에 model.tar.gz가 있는지 확인
    if os.path.exists(model_tar_path):
        logger.info(f"모델 압축 파일 발견: {model_tar_path}. 압축 해제를 시작합니다.")
        with tarfile.open(model_tar_path) as tar:
            tar.extractall(path=args.model_dir)
        logger.info("모델 압축 해제 완료.")
    else:
        # 만약 압축 파일이 없다면 현재 디렉토리에 어떤 파일들이 있는지 로그를 남겨야 추적이 가능함
        logger.error(f"모델 압축 파일을 찾을 수 없습니다: {model_tar_path}")
        logger.info(f"현재 모델 디렉토리 파일 목록: {os.listdir(args.model_dir)}")

    model_full_path = os.path.join(args.model_dir, "model.joblib")
    if not os.path.exists(model_full_path):
        raise FileNotFoundError(f"최종 모델 파일을 찾을 수 없습니다: {model_full_path}")

    model_data = joblib.load(model_full_path)
    model = model_data["model"]


    # 예측
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # 평가
    evaluator = RecommendationModelEvaluator()
    metrics = evaluator.evaluate(y_test.values, y_pred, y_prob)

    # 분류 리포트 출력
    report = evaluator.generate_report(y_test.values, y_pred)
    logger.info(f"\n분류 리포트:\n{report}")

    # 평가 보고서 저장 (추적성 포함)
    evaluator.save_evaluation(
        output_dir=args.output_dir,
        dataset_s3_path=args.dataset_s3_path,
        model_s3_path=args.model_s3_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", type=str,
                        default="/opt/ml/processing/test")
    parser.add_argument("--model-dir", type=str,
                        default="/opt/ml/processing/model")
    parser.add_argument("--output-dir", type=str,
                        default="/opt/ml/processing/evaluation")
    # 추적성을 위한 S3 경로 인자
    parser.add_argument("--dataset-s3-path", type=str, default="")
    parser.add_argument("--model-s3-path", type=str, default="")
    args = parser.parse_args()

    run_evaluation(args)
