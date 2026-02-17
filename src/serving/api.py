"""
FastAPI 챗봇 API (Bedrock + OpenSearch + ML 모델 랭킹)

변경 사항:
- RecommendationEngine 초기화: model_dir + endpoint_name 전달
- Step 5: Bedrock 리랭킹 → ML 모델 predict_proba 랭킹
"""

import os
import json
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import (
    MODEL_DIR,
    SAGEMAKER_ENDPOINT_NAME,
)

app = FastAPI(
    title="올리브영 추천 챗봇 API (Bedrock + OpenSearch + ML 모델)",
    description="Bedrock 파싱/임베딩 + OpenSearch 검색 + ML 모델 랭킹 기반 상품 추천",
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    instruction: str
    user_id: Optional[str] = None
    top_k: int = 3


class ChatResponse(BaseModel):
    instruction: str
    parsed_conditions: Dict[str, Any]
    recommendations: List[Dict[str, Any]]
    response_message: str
    timestamp: str


recommendation_engine = None


@app.on_event("startup")
async def startup_event():
    global recommendation_engine
    try:
        from src.inference.recommend import RecommendationEngine
        recommendation_engine = RecommendationEngine(
            model_dir=MODEL_DIR,
            endpoint_name=SAGEMAKER_ENDPOINT_NAME,
        )
        logger.info("추천 엔진 초기화 완료 (Bedrock + OpenSearch + ML 모델)")
    except Exception as e:
        logger.warning(f"추천 엔진 초기화 실패: {e}")


@app.get("/health")
async def health():
    result = {
        "status": "healthy",
        "engine_loaded": recommendation_engine is not None,
        "timestamp": datetime.now().isoformat(),
        "backend": "bedrock+opensearch+ml_model",
    }
    if recommendation_engine:
        try:
            info = recommendation_engine.opensearch.client.info()
            result["opensearch"] = "connected"
        except Exception as e:
            result["opensearch"] = f"error: {str(e)[:100]}"
        # ML 모델 상태
        ranker = recommendation_engine.ranker
        if ranker.sm_runtime and ranker.endpoint_name:
            result["ml_ranker"] = f"sagemaker_endpoint: {ranker.endpoint_name}"
        elif ranker.model is not None:
            result["ml_ranker"] = "local_joblib_model"
        else:
            result["ml_ranker"] = "fallback_scoring"
    return result


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if recommendation_engine is None:
        raise HTTPException(status_code=503, detail="추천 엔진이 초기화되지 않았습니다.")

    try:
        parsed = recommendation_engine.bedrock.parse_instruction(request.instruction)
        recommendations = recommendation_engine.recommend(
            instruction=request.instruction,
            user_id=request.user_id,
            top_k=request.top_k,
            parsed=parsed,
        )
        response_message = _generate_response_message(parsed, recommendations)

        return ChatResponse(
            instruction=request.instruction,
            parsed_conditions=parsed,
            recommendations=recommendations,
            response_message=response_message,
            timestamp=datetime.now().isoformat(),
        )
    except Exception as e:
        logger.error(f"추천 오류: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/products/{product_id}/review-stats")
async def get_review_stats(product_id: str):
    if recommendation_engine is None:
        raise HTTPException(status_code=503, detail="엔진 미초기화")

    stats = recommendation_engine.opensearch.get_review_stats([product_id])
    review = stats.get(product_id)
    if not review:
        raise HTTPException(status_code=404, detail="리뷰 데이터 없음")

    positive = review.get("positive_count", 0)
    negative = review.get("negative_count", 0)
    total = review.get("review_count", 0)
    neutral = max(total - positive - negative, 0)

    return {
        "product_id": product_id,
        "chart_data": {
            "rating_distribution": {
                "긍정 (4-5점)": positive,
                "보통 (3점)": neutral,
                "부정 (1-2점)": negative,
            },
            "average_rating": review.get("avg_rating", 0),
            "total_reviews": total,
        },
    }


@app.get("/model/info")
async def model_info():
    if recommendation_engine is None:
        return {"loaded": False}

    ranker = recommendation_engine.ranker
    ranker_info = {}
    if ranker.sm_runtime and ranker.endpoint_name:
        ranker_info = {"type": "sagemaker_endpoint", "endpoint": ranker.endpoint_name}
    elif ranker.model is not None:
        ranker_info = {"type": "local_joblib", "model_class": type(ranker.model).__name__}
    else:
        ranker_info = {"type": "fallback_scoring"}

    return {
        "loaded": True,
        "backend": "bedrock+opensearch+ml_model",
        "bedrock_model": recommendation_engine.bedrock.model_id,
        "opensearch_endpoint": recommendation_engine.opensearch.endpoint,
        "ml_ranker": ranker_info,
    }


def _generate_response_message(parsed: dict, recommendations: list) -> str:
    conditions = []
    if parsed.get("skin_type"):
        conditions.append(f"{parsed['skin_type']} 피부")
    if parsed.get("personal_color"):
        conditions.append(f"{parsed['personal_color']}")
    if parsed.get("skin_concern"):
        conditions.append(f"{parsed['skin_concern']} 고민")
    if parsed.get("category"):
        conditions.append(f"{parsed['category']} 카테고리")

    cond_text = ", ".join(conditions) if conditions else "맞춤"

    if not recommendations:
        return f"{cond_text} 조건에 맞는 추천 상품을 찾지 못했어요. 다른 조건으로 다시 검색해보세요!"

    msg = f"{cond_text} 조건으로 {len(recommendations)}개 상품을 추천해드려요!\n\n"

    for i, rec in enumerate(recommendations, 1):
        reasons = rec.get("recommendation_reasons", {})
        tone = reasons.get("tone_match", {})
        review = reasons.get("review_summary", {})

        msg += f" {i}. {rec['product_name']}\n"
        msg += f"    추천 점수: {rec.get('recommendation_score', 0):.4f}\n"
        msg += f"    평균 평점: {rec.get('average_rating', 'N/A')}\n"
        msg += f"    {tone.get('description', '')}"
        msg += f" (매칭 점수: {tone.get('score', 0)})\n"

        if review.get("review_count", 0) > 0:
            msg += f"    리뷰 {review['review_count']}건 중 {review.get('positive_ratio', 0)}% 긍정\n"

        msg += f"    특징: {reasons.get('key_feature', '')}\n\n"

    return msg


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.serving.api:app", host="0.0.0.0", port=8000, reload=True)