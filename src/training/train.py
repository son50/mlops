"""
모델 학습 모듈
- SageMaker Training Job에서 실행
- RandomForest / GradientBoosting 기반 추천 분류 모델
- 학습 완료 후 모델 아티팩트를 /opt/ml/model 에 저장
"""

import os
import json
import logging
import argparse
import tarfile
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.utils.class_weight import compute_class_weight

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RecommendationModelTrainer:
    """상품 추천 분류 모델 학습기"""

    AVAILABLE_MODELS = {
        "random_forest": RandomForestClassifier,
        "gradient_boosting": GradientBoostingClassifier,
    }

    DEFAULT_PARAMS = {
        "random_forest": {
            "n_estimators": 100,
            "max_depth": 8,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1,
        },
        "gradient_boosting": {
            "n_estimators": 100,
            "max_depth": 5,
            "learning_rate": 0.1,
            "min_samples_split": 5,
            "random_state": 42,
        },
    }

    def __init__(self, model_type: str = "random_forest", params: dict = None):
        if model_type not in self.AVAILABLE_MODELS:
            raise ValueError(f"지원하지 않는 모델: {model_type}")

        self.model_type = model_type
        self.params = params or self.DEFAULT_PARAMS[model_type]
        self.model = None
        self.cv_scores = {}
        self.feature_importances = None

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> dict:
        """모델 학습"""
        logger.info(f"모델 학습 시작: {self.model_type}")
        logger.info(f"학습 데이터: {X_train.shape}, 긍정 비율: {y_train.mean():.4f}")

        model_class = self.AVAILABLE_MODELS[self.model_type]
        self.model = model_class(**self.params)
        self.model.fit(X_train, y_train)

        # Cross-validation
        cv_scores = cross_val_score(
            self.model, X_train, y_train, cv=5, scoring="roc_auc"
        )
        self.cv_scores = {
            "cv_auc_mean": float(cv_scores.mean()),
            "cv_auc_std": float(cv_scores.std()),
        }

        # 피처 중요도
        if hasattr(self.model, "feature_importances_"):
            self.feature_importances = dict(
                zip(X_train.columns.tolist(), self.model.feature_importances_.tolist())
            )

        logger.info(f"학습 완료. CV AUC: {self.cv_scores['cv_auc_mean']:.4f} "
                     f"(±{self.cv_scores['cv_auc_std']:.4f})")
        return self.cv_scores

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("학습된 모델이 없습니다")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("학습된 모델이 없습니다")
        return self.model.predict_proba(X)

    def save(self, model_dir: str):
        """모델 저장 (SageMaker 형식)"""
        os.makedirs(model_dir, exist_ok=True)

        model_data = {
            "model": self.model,
            "model_type": self.model_type,
            "params": self.params,
            "cv_scores": self.cv_scores,
            "feature_importances": self.feature_importances,
        }
        joblib.dump(model_data, os.path.join(model_dir, "model.joblib"))
        logger.info(f"모델 저장 완료: {model_dir}")

    @classmethod
    def load(cls, model_dir: str) -> "RecommendationModelTrainer":
        """모델 로드"""
        data = joblib.load(os.path.join(model_dir, "model.joblib"))
        trainer = cls(model_type=data["model_type"], params=data["params"])
        trainer.model = data["model"]
        trainer.cv_scores = data["cv_scores"]
        trainer.feature_importances = data["feature_importances"]
        return trainer


def train_sagemaker(args):
    """
    SageMaker Training Job 메인 함수
    SageMaker는 다음 디렉토리 규약을 따름:
    - /opt/ml/input/data/{channel_name}/ : 입력 데이터
    - /opt/ml/model/ : 학습된 모델 저장
    - /opt/ml/output/ : 실패 시 로그
    """
    # 데이터 로드
    import glob
    train_dir = args.train_dir
    
    # train.csv 파일이 있으면 직접 로드
    train_path = os.path.join(train_dir, "train.csv")
    if os.path.exists(train_path):
        train_df = pd.read_csv(train_path)
        logger.info(f"학습 데이터 로드 (단일 파일): {train_df.shape}")
    else:
        # 디렉토리 내 모든 CSV 파일 읽기 (Spark 출력 대응)
        csv_files = glob.glob(os.path.join(train_dir, "*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"학습 데이터를 찾을 수 없습니다: {train_dir}")
        
        logger.info(f"CSV 파일 {len(csv_files)}개 발견: {csv_files}")
        train_df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
        logger.info(f"학습 데이터 로드 (병합): {train_df.shape}")

    # 피처/타겟 분리
    feature_columns = [c for c in train_df.columns if c != "label"]
    X_train = train_df[feature_columns]
    y_train = train_df["label"]

    # 모델 학습
    trainer = RecommendationModelTrainer(
        model_type=args.model_type,
        params={
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth,
            "random_state": 42,
            **({"class_weight": "balanced", "n_jobs": -1} if args.model_type == "random_forest" else {}),
            **({"learning_rate": args.learning_rate} if args.model_type == "gradient_boosting" else {}),
        },
    )

    cv_scores = trainer.train(X_train, y_train)

    # 모델 저장
    trainer.save(args.model_dir)

    # 피처 중요도 저장
    if trainer.feature_importances:
        importance_path = os.path.join(args.model_dir, "feature_importances.json")
        with open(importance_path, "w") as f:
            json.dump(trainer.feature_importances, f, indent=2, ensure_ascii=False)

    # 학습 메트릭 저장 (SageMaker에서 CloudWatch로 전송)
    metrics = {
        "cv_auc_mean": cv_scores["cv_auc_mean"],
        "cv_auc_std": cv_scores["cv_auc_std"],
    }
    metrics_path = os.path.join(args.model_dir, "training_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"학습 완료. 메트릭: {metrics}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # SageMaker 하이퍼파라미터
    parser.add_argument("--model-type", type=str, default="random_forest")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.1)

    # SageMaker 환경 변수 기반 경로
    parser.add_argument("--train-dir", type=str,
                        default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    parser.add_argument("--model-dir", type=str,
                        default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))

    args = parser.parse_args()
    train_sagemaker(args)
