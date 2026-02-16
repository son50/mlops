"""
데이터 전처리 모듈
- CSV 데이터 로드 및 병합
- 피처 엔지니어링 (퍼스널컬러 매칭, 피부타입 매칭 등)
- 학습용 데이터셋 생성 (긍정/부정 상호작용 기반)
"""

import os
import json
import logging
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Any
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================
# 퍼스널컬러 매칭 매트릭스
# 사용자의 퍼스널컬러와 상품의 target_tone 간 유사도
# ============================================================
TONE_MATCH_MAP = {
    # (user_personal_color, product_target_tone) → match_score (0~1)
    ("봄 웜톤", "봄 웜톤"): 1.0,
    ("봄 웜톤", "봄 웜톤 (라이트)"): 0.9,
    ("봄 웜톤", "봄 웜톤 (소프트)"): 0.85,
    ("봄 웜톤", "봄 웜톤 (브라이트)"): 0.8,
    ("봄 웜톤", "가을 웜톤"): 0.5,
    ("봄 웜톤", "가을 웜톤 (뮤트)"): 0.45,
    ("봄 웜톤", "가을 웜톤 (딥)"): 0.3,
    ("봄 웜톤", "가을 웜톤 (라이트)"): 0.55,
    ("봄 웜톤", "여름 쿨톤"): 0.2,
    ("봄 웜톤", "여름 쿨톤 (뮤트)"): 0.2,
    ("봄 웜톤", "여름 쿨톤 (라이트)"): 0.25,
    ("봄 웜톤", "여름 쿨톤 (로즈)"): 0.15,
    ("봄 웜톤", "겨울 쿨톤"): 0.1,
    ("봄 웜톤", "겨울 쿨톤 (브라이트)"): 0.15,
    ("봄 웜톤", "겨울 쿨톤 (그레이시)"): 0.1,

    ("가을 웜톤", "가을 웜톤"): 1.0,
    ("가을 웜톤", "가을 웜톤 (뮤트)"): 0.9,
    ("가을 웜톤", "가을 웜톤 (딥)"): 0.85,
    ("가을 웜톤", "가을 웜톤 (라이트)"): 0.8,
    ("가을 웜톤", "봄 웜톤"): 0.5,
    ("가을 웜톤", "봄 웜톤 (라이트)"): 0.45,
    ("가을 웜톤", "봄 웜톤 (소프트)"): 0.5,
    ("가을 웜톤", "봄 웜톤 (브라이트)"): 0.4,
    ("가을 웜톤", "여름 쿨톤"): 0.15,
    ("가을 웜톤", "여름 쿨톤 (뮤트)"): 0.2,
    ("가을 웜톤", "여름 쿨톤 (라이트)"): 0.15,
    ("가을 웜톤", "여름 쿨톤 (로즈)"): 0.1,
    ("가을 웜톤", "겨울 쿨톤"): 0.1,
    ("가을 웜톤", "겨울 쿨톤 (브라이트)"): 0.1,
    ("가을 웜톤", "겨울 쿨톤 (그레이시)"): 0.15,

    ("여름 쿨톤", "여름 쿨톤"): 1.0,
    ("여름 쿨톤", "여름 쿨톤 (뮤트)"): 0.9,
    ("여름 쿨톤", "여름 쿨톤 (라이트)"): 0.85,
    ("여름 쿨톤", "여름 쿨톤 (로즈)"): 0.85,
    ("여름 쿨톤", "겨울 쿨톤"): 0.5,
    ("여름 쿨톤", "겨울 쿨톤 (브라이트)"): 0.45,
    ("여름 쿨톤", "겨울 쿨톤 (그레이시)"): 0.5,
    ("여름 쿨톤", "봄 웜톤"): 0.15,
    ("여름 쿨톤", "봄 웜톤 (라이트)"): 0.2,
    ("여름 쿨톤", "봄 웜톤 (소프트)"): 0.2,
    ("여름 쿨톤", "봄 웜톤 (브라이트)"): 0.1,
    ("여름 쿨톤", "가을 웜톤"): 0.1,
    ("여름 쿨톤", "가을 웜톤 (뮤트)"): 0.15,
    ("여름 쿨톤", "가을 웜톤 (딥)"): 0.1,
    ("여름 쿨톤", "가을 웜톤 (라이트)"): 0.15,

    ("겨울 쿨톤", "겨울 쿨톤"): 1.0,
    ("겨울 쿨톤", "겨울 쿨톤 (브라이트)"): 0.9,
    ("겨울 쿨톤", "겨울 쿨톤 (그레이시)"): 0.85,
    ("겨울 쿨톤", "여름 쿨톤"): 0.5,
    ("겨울 쿨톤", "여름 쿨톤 (뮤트)"): 0.45,
    ("겨울 쿨톤", "여름 쿨톤 (라이트)"): 0.4,
    ("겨울 쿨톤", "여름 쿨톤 (로즈)"): 0.5,
    ("겨울 쿨톤", "봄 웜톤"): 0.1,
    ("겨울 쿨톤", "봄 웜톤 (라이트)"): 0.1,
    ("겨울 쿨톤", "봄 웜톤 (소프트)"): 0.1,
    ("겨울 쿨톤", "봄 웜톤 (브라이트)"): 0.15,
    ("겨울 쿨톤", "가을 웜톤"): 0.1,
    ("겨울 쿨톤", "가을 웜톤 (뮤트)"): 0.1,
    ("겨울 쿨톤", "가을 웜톤 (딥)"): 0.15,
    ("겨울 쿨톤", "가을 웜톤 (라이트)"): 0.1,
}


def get_tone_match_score(user_tone: str, product_tone: str) -> float:
    """사용자 퍼스널컬러와 상품 타겟톤 간의 매칭 점수 반환"""
    if pd.isna(user_tone) or pd.isna(product_tone):
        return 0.3  # 기본값

    # 정확한 매칭 시도
    key = (user_tone, product_tone)
    if key in TONE_MATCH_MAP:
        return TONE_MATCH_MAP[key]

    # 큰 카테고리 비교 (웜톤 vs 쿨톤)
    user_warm = "웜톤" in user_tone
    product_warm = "웜톤" in product_tone
    if user_warm == product_warm:
        return 0.6  # 같은 대분류
    return 0.2  # 다른 대분류


def load_raw_data(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """CSV 원본 데이터 로드"""
    products = pd.read_csv(os.path.join(data_dir, "products.csv"), encoding="utf-8")
    users = pd.read_csv(os.path.join(data_dir, "users.csv"), encoding="utf-8")
    reviews = pd.read_csv(os.path.join(data_dir, "product_reviews.csv"), encoding="utf-8")
    purchases = pd.read_csv(os.path.join(data_dir, "purchase_history.csv"), encoding="utf-8")

    logger.info(f"데이터 로드 완료 - products: {len(products)}, users: {len(users)}, "
                f"reviews: {len(reviews)}, purchases: {len(purchases)}")
    return products, users, reviews, purchases


def compute_review_features(reviews: pd.DataFrame) -> pd.DataFrame:
    """리뷰 데이터에서 상품별 피처 집계"""
    review_agg = reviews.groupby("product_id").agg(
        product_avg_review_score=("rating", "mean"),
        product_review_count=("rating", "count"),
        product_positive_ratio=("rating", lambda x: (x >= 4).mean()),
    ).reset_index()
    return review_agg


def compute_user_features(purchases: pd.DataFrame) -> pd.DataFrame:
    """구매 이력에서 사용자별 피처 집계"""
    user_agg = purchases.groupby("user_id").agg(
        user_purchase_count=("product_id", "count"),
        user_unique_products=("product_id", "nunique"),
    ).reset_index()
    return user_agg


def build_interaction_dataset(
    products: pd.DataFrame,
    users: pd.DataFrame,
    reviews: pd.DataFrame,
    purchases: pd.DataFrame,
) -> pd.DataFrame:
    """
    긍정/부정 인터랙션 데이터셋 구축
    - 긍정(label=1): 실제 구매 + 높은 리뷰(4점 이상)
    - 부정(label=0): 구매하지 않은 상품 중 랜덤 네거티브 샘플링
    """
    # 긍정 인터랙션: 구매 기록 기반
    positive = purchases[["user_id", "product_id"]].drop_duplicates()
    positive["label"] = 1

    # 리뷰 기반 가중치 추가
    review_scores = reviews.groupby(["user_id", "product_id"])["rating"].max().reset_index()
    positive = positive.merge(review_scores, on=["user_id", "product_id"], how="left")
    positive["rating"] = positive["rating"].fillna(4.0)  # 구매했지만 리뷰 안 쓴 경우

    # 낮은 리뷰(1~2점)는 부정으로 전환
    low_rating_mask = positive["rating"] <= 2
    positive.loc[low_rating_mask, "label"] = 0

    # 네거티브 샘플링: 각 사용자별 구매하지 않은 상품 중 랜덤 선택
    all_products = set(products["product_id"].unique())
    negatives = []

    for user_id in users["user_id"].unique():
        user_purchased = set(positive[positive["user_id"] == user_id]["product_id"])
        not_purchased = list(all_products - user_purchased)

        # 구매하지 않은 상품 중 최대 5개 네거티브 샘플
        n_neg = min(len(not_purchased), 5)
        if n_neg > 0:
            neg_samples = np.random.choice(not_purchased, size=n_neg, replace=False)
            for prod_id in neg_samples:
                negatives.append({
                    "user_id": user_id,
                    "product_id": prod_id,
                    "label": 0,
                    "rating": 0.0,
                })

    negative_df = pd.DataFrame(negatives)
    interactions = pd.concat([positive, negative_df], ignore_index=True)

    logger.info(f"인터랙션 데이터셋 생성 - 긍정: {(interactions['label'] == 1).sum()}, "
                f"부정: {(interactions['label'] == 0).sum()}")
    return interactions


def engineer_features(
    interactions: pd.DataFrame,
    products: pd.DataFrame,
    users: pd.DataFrame,
    reviews: pd.DataFrame,
    purchases: pd.DataFrame,
) -> pd.DataFrame:
    """피처 엔지니어링 - 사용자/상품 특성 결합"""

    # 리뷰·구매 집계 피처
    review_feats = compute_review_features(reviews)
    user_feats = compute_user_features(purchases)

    # 사용자 정보 결합
    df = interactions.merge(users, on="user_id", how="left")
    # 상품 정보 결합
    df = df.merge(products, on="product_id", how="left")
    # 리뷰 집계 결합
    df = df.merge(review_feats, on="product_id", how="left")
    # 사용자 구매 집계 결합
    df = df.merge(user_feats, on="user_id", how="left")

    # 결측치 처리
    df["product_avg_review_score"] = df["product_avg_review_score"].fillna(3.5)
    df["product_review_count"] = df["product_review_count"].fillna(0)
    df["product_positive_ratio"] = df["product_positive_ratio"].fillna(0.5)
    df["user_purchase_count"] = df["user_purchase_count"].fillna(0)
    df["user_unique_products"] = df["user_unique_products"].fillna(0)
    df["average_rating"] = df["average_rating"].fillna(4.0)

    # 톤 매칭 점수
    df["tone_match_score"] = df.apply(
        lambda row: get_tone_match_score(row.get("personal_color", ""), row.get("target_tone", "")),
        axis=1,
    )

    # 피부타입 매칭 (All은 모든 피부타입에 적합)
    df["skin_type_match"] = df.apply(
        lambda row: 1.0 if row.get("skin_type_y") == "All" or row.get("skin_type_x") == row.get("skin_type_y") else 0.0,
        axis=1,
    )

    # 카테고리 인코딩
    label_encoders = {}
    for col in ["skin_type_x", "personal_color", "skin_concern_x", "category", "target_tone"]:
        le = LabelEncoder()
        df[f"{col}_encoded"] = le.fit_transform(df[col].astype(str).fillna("unknown"))
        label_encoders[col] = le

    # 인코딩된 컬럼명 정리
    df = df.rename(columns={
        "skin_type_x_encoded": "skin_type_encoded",
        "personal_color_encoded": "personal_color_encoded",
        "skin_concern_x_encoded": "skin_concern_encoded",
    })

    return df, label_encoders


def prepare_train_test(
    df: pd.DataFrame,
    feature_columns: list,
    target_column: str = "label",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """학습/테스트 데이터 분할"""

    X = df[feature_columns].copy()
    y = df[target_column].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    logger.info(f"학습 데이터: {X_train.shape}, 테스트 데이터: {X_test.shape}")
    logger.info(f"학습 label 분포: {y_train.value_counts().to_dict()}")
    return X_train, X_test, y_train, y_test


def run_preprocessing(input_dir: str, output_dir: str) -> Dict[str, Any]:
    """
    전처리 파이프라인 전체 실행
    SageMaker Processing Step에서 호출됨
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. 원본 데이터 로드
    products, users, reviews, purchases = load_raw_data(input_dir)

    # 2. 인터랙션 데이터셋 구축
    interactions = build_interaction_dataset(products, users, reviews, purchases)

    # 3. 피처 엔지니어링
    df, label_encoders = engineer_features(interactions, products, users, reviews, purchases)

    # 4. 피처 컬럼 정의
    feature_columns = [
        "skin_type_encoded",
        "personal_color_encoded",
        "skin_concern_encoded",
        "category_encoded",
        "target_tone_encoded",
        "average_rating",
        "user_purchase_count",
        "product_avg_review_score",
        "product_review_count",
        "tone_match_score",
        "skin_type_match",
    ]

    # 5. 학습/테스트 분할
    X_train, X_test, y_train, y_test = prepare_train_test(df, feature_columns)

    # 6. 저장
    train_df = X_train.copy()
    train_df["label"] = y_train.values
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)

    test_df = X_test.copy()
    test_df["label"] = y_test.values
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)

    # 레이블 인코더 저장 (추론 시 필요)
    joblib.dump(label_encoders, os.path.join(output_dir, "label_encoders.joblib"))

    # 원본 데이터도 저장 (추론 시 상품 정보 참조용)
    products.to_csv(os.path.join(output_dir, "products_ref.csv"), index=False)
    users.to_csv(os.path.join(output_dir, "users_ref.csv"), index=False)

    # 리뷰 요약 저장 (챗봇에서 추천 근거로 사용)
    review_summary = reviews.groupby("product_id").agg(
        avg_rating=("rating", "mean"),
        review_count=("rating", "count"),
        positive_count=("rating", lambda x: (x >= 4).sum()),
        negative_count=("rating", lambda x: (x <= 2).sum()),
        sample_positive_review=("review_content", lambda x: x[reviews.loc[x.index, "rating"] >= 4].iloc[0] if (reviews.loc[x.index, "rating"] >= 4).any() else ""),
        sample_negative_review=("review_content", lambda x: x[reviews.loc[x.index, "rating"] <= 2].iloc[0] if (reviews.loc[x.index, "rating"] <= 2).any() else ""),
    ).reset_index()
    review_summary.to_csv(os.path.join(output_dir, "review_summary.csv"), index=False)

    # 메타데이터 저장
    metadata = {
        "feature_columns": feature_columns,
        "total_interactions": len(df),
        "positive_count": int((df["label"] == 1).sum()),
        "negative_count": int((df["label"] == 0).sum()),
        "n_users": int(df["user_id"].nunique()),
        "n_products": int(df["product_id"].nunique()),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info(f"전처리 완료. 출력 디렉토리: {output_dir}")
    logger.info(f"메타데이터: {metadata}")
    return metadata


if __name__ == "__main__":
    """SageMaker Processing Job에서 직접 실행 시"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=str, default="/opt/ml/processing/input")
    parser.add_argument("--output-dir", type=str, default="/opt/ml/processing/output")
    args = parser.parse_args()

    run_preprocessing(args.input_dir, args.output_dir)
