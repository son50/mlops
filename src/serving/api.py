"""
FastAPI 챗봇 API (Bedrock + OpenSearch 버전)

변경 사항 (기존 대비):
- RecommendationEngine 초기화: model_dir/data_dir → 파라미터 없음 (Bedrock/OpenSearch 자동 연결)
- 헬스 체크: OpenSearch/Bedrock 연결 상태 포함
- 리뷰 통계: CSV → OpenSearch 집계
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

app = FastAPI(
    title="올리브영 추천 챗봇 API (Bedrock + OpenSearch)",
    description="Bedrock Claude LLM + OpenSearch 하이브리드 검색 기반 상품 추천",
    version="2.0.0",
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
        recommendation_engine = RecommendationEngine()
        logger.info("추천 엔진 초기화 완료 (Bedrock + OpenSearch)")
    except Exception as e:
        logger.warning(f"추천 엔진 초기화 실패: {e}")


@app.get("/health")
async def health():
    """헬스 체크 (OpenSearch/Bedrock 연결 상태 포함)"""
    result = {
        "status": "healthy",
        "engine_loaded": recommendation_engine is not None,
        "timestamp": datetime.now().isoformat(),
        "backend": "bedrock+opensearch",
    }
    if recommendation_engine:
        try:
            info = recommendation_engine.opensearch.client.info()
            result["opensearch"] = "connected"
        except Exception as e:
            result["opensearch"] = f"error: {str(e)[:100]}"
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
            parsed=parsed,  # ← parsed 결과 전달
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
    """특정 상품 리뷰 통계 (OpenSearch 집계)"""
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
    """현재 엔진 정보"""
    if recommendation_engine is None:
        return {"loaded": False}
    return {
        "loaded": True,
        "backend": "bedrock+opensearch",
        "bedrock_model": recommendation_engine.bedrock.model_id,
        "opensearch_endpoint": recommendation_engine.opensearch.endpoint,
    }


def _generate_response_message(parsed: dict, recommendations: list) -> str:
    """추천 결과를 자연어 응답 메시지로 변환"""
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
        ai_reason = reasons.get("ai_reason", "")

        msg += f" {i}. {rec['product_name']}\n"
        msg += f"    평균 평점: {rec.get('average_rating', 'N/A')}\n"
        msg += f"    {tone.get('description', '')}"
        msg += f" (매칭 점수: {tone.get('score', 0)})\n"

        if ai_reason:
            msg += f"    AI 추천 이유: {ai_reason}\n"

        if review.get("review_count", 0) > 0:
            msg += f"    리뷰 {review['review_count']}건 중 {review.get('positive_ratio', 0)}% 긍정\n"

        msg += f"    특징: {reasons.get('key_feature', '')}\n\n"

    return msg


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.serving.api:app", host="0.0.0.0", port=8000, reload=True)
