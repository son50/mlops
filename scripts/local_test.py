#!/usr/bin/env python
"""
로컬 테스트 스크립트
SageMaker 없이 로컬에서 전처리 → 학습 → 평가 → 추천 테스트
"""

import sys
import os
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    # ############ [수정 필요] 원본 CSV 데이터 경로 ############
    raw_data_dir = os.getenv("RAW_DATA_DIR", "data/raw")  # ############ CSV 파일들이 있는 디렉토리 ############
    processed_dir = "data/processed"
    model_dir = "models"

    os.makedirs(raw_data_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # CSV 파일 확인
    required_files = ["products.csv", "users.csv", "product_reviews.csv", "purchase_history.csv"]
    for f in required_files:
        if not os.path.exists(os.path.join(raw_data_dir, f)):
            print(f"ERROR: {raw_data_dir}/{f} 파일이 없습니다.")
            print(f"CSV 파일을 {raw_data_dir}/ 디렉토리에 넣어주세요.")
            return

    # ============================
    # 1. 전처리
    # ============================
    print("=" * 60)
    print("1. 데이터 전처리")
    print("=" * 60)
    from src.data.preprocessing import run_preprocessing

    metadata = run_preprocessing(input_dir=raw_data_dir, output_dir=processed_dir)
    print(f"\n전처리 결과: {json.dumps(metadata, indent=2, ensure_ascii=False)}")

    # ============================
    # 2. 학습
    # ============================
    print("\n" + "=" * 60)
    print("2. 모델 학습")
    print("=" * 60)
    import pandas as pd
    from src.training.train import RecommendationModelTrainer

    train_df = pd.read_csv(os.path.join(processed_dir, "train.csv"))
    feature_columns = [c for c in train_df.columns if c != "label"]
    X_train = train_df[feature_columns]
    y_train = train_df["label"]

    trainer = RecommendationModelTrainer(model_type="random_forest")
    cv_scores = trainer.train(X_train, y_train)
    trainer.save(model_dir)
    print(f"\n학습 결과: CV AUC = {cv_scores['cv_auc_mean']:.4f}")

    # ============================
    # 3. 평가
    # ============================
    print("\n" + "=" * 60)
    print("3. 모델 평가")
    print("=" * 60)
    from src.training.evaluate import RecommendationModelEvaluator
    import numpy as np

    test_df = pd.read_csv(os.path.join(processed_dir, "test.csv"))
    X_test = test_df[feature_columns]
    y_test = test_df["label"]

    y_pred = trainer.predict(X_test)
    y_prob = trainer.predict_proba(X_test)[:, 1]

    evaluator = RecommendationModelEvaluator()
    metrics = evaluator.evaluate(y_test.values, y_pred, y_prob)
    print(f"\n평가 결과:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    evaluator.save_evaluation(output_dir=model_dir, dataset_s3_path="local_test")

    # ============================
    # 4. 추천 테스트
    # ============================
    print("\n" + "=" * 60)
    print("4. 추천 테스트")
    print("=" * 60)
    from src.inference.recommend import RecommendationEngine

    engine = RecommendationEngine(model_dir=model_dir, data_dir=processed_dir)

    test_instructions = [
        "나는 쿨톤이야 틴트 추천해줘",
        "나는 가을 웜톤인데 틴트 추천해줘",
        "봄 웜톤 틴트 추천해줘",
        "겨울 쿨톤 틴트 추천",
    ]

    for instruction in test_instructions:
        print(f"\n💬 \"{instruction}\"")
        print("-" * 50)
        results = engine.recommend(instruction, top_k=3)
        for i, rec in enumerate(results, 1):
            reasons = rec["recommendation_reasons"]
            tone = reasons["tone_match"]
            review = reasons["review_summary"]
            print(f"  {i}. {rec['product_name']}")
            print(f"     추천 점수: {rec['recommendation_score']:.4f}")
            print(f"     타겟톤: {rec['target_tone']}")
            print(f"     톤매칭: {tone['score']} ({tone['description']})")
            if review.get("review_count", 0) > 0:
                print(f"     리뷰: 평점 {review['avg_rating']}, {review['review_count']}건, "
                      f"긍정률 {review.get('positive_ratio', 0)}%")

    print("\n" + "=" * 60)
    print("로컬 테스트 완료!")
    print("=" * 60)


if __name__ == "__main__":
    main()
