"""
추천 엔진 모듈 (Bedrock + OpenSearch 버전)

변경 사항 (기존 대비):
- joblib 로컬 모델 → Amazon Bedrock (Claude) LLM 기반 추론
- CSV 참조 데이터 → Amazon OpenSearch 검색 (키워드 + 벡터 하이브리드)
- 단일 프로세스 → 대용량 트래픽 대응 (비동기 + 커넥션 풀링)

아키텍처 흐름:
1. 인스트럭션 파싱 (Bedrock Claude로 구조화)
2. OpenSearch 후보 상품 검색 (하이브리드: BM25 + kNN 벡터)
3. OpenSearch 리뷰 통계 집계
4. Bedrock Claude 기반 최종 랭킹 + 추천 근거 생성
"""

import os
import json
import logging
import hashlib
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from functools import lru_cache

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import boto3
    from botocore.config import Config as BotoConfig

    HAS_BOTO3 = True
except ImportError:
    HAS_BOTO3 = False
    logger.warning("boto3 미설치 - AWS 서비스 연동 불가")

try:
    from opensearchpy import OpenSearch, RequestsHttpConnection
    from requests_aws4auth import AWS4Auth

    HAS_OPENSEARCH = True
except ImportError:
    HAS_OPENSEARCH = False
    logger.warning("opensearch-py 미설치 - OpenSearch 연동 불가")

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))
from config import (
    AWS_REGION,
    BEDROCK_MODEL_ID,
    BEDROCK_EMBEDDING_MODEL_ID,
    BEDROCK_MAX_TOKENS,
    BEDROCK_TEMPERATURE,
    OPENSEARCH_ENDPOINT,
    OPENSEARCH_INDEX_PRODUCTS,
    OPENSEARCH_INDEX_REVIEWS,
    OPENSEARCH_INDEX_EMBEDDINGS,
    OPENSEARCH_USERNAME,
    OPENSEARCH_PASSWORD,
    OPENSEARCH_USE_IAM_AUTH,
    OPENSEARCH_CANDIDATE_SIZE,
    BEDROCK_RERANK_BATCH_SIZE,
    RECOMMENDATION_TOP_K,
)


# ============================================================
# 퍼스널컬러 매칭 (기존 로직 유지)
# ============================================================
TONE_MATCH_MAP = {
    ("봄 웜톤", "봄 웜톤"): 1.0,
    ("봄 웜톤", "가을 웜톤"): 0.5,
    ("봄 웜톤", "여름 쿨톤"): 0.2,
    ("봄 웜톤", "겨울 쿨톤"): 0.1,
    ("가을 웜톤", "가을 웜톤"): 1.0,
    ("가을 웜톤", "봄 웜톤"): 0.5,
    ("가을 웜톤", "여름 쿨톤"): 0.15,
    ("가을 웜톤", "겨울 쿨톤"): 0.1,
    ("여름 쿨톤", "여름 쿨톤"): 1.0,
    ("여름 쿨톤", "겨울 쿨톤"): 0.5,
    ("여름 쿨톤", "봄 웜톤"): 0.15,
    ("여름 쿨톤", "가을 웜톤"): 0.1,
    ("겨울 쿨톤", "겨울 쿨톤"): 1.0,
    ("겨울 쿨톤", "여름 쿨톤"): 0.5,
    ("겨울 쿨톤", "봄 웜톤"): 0.1,
    ("겨울 쿨톤", "가을 웜톤"): 0.1,
}


def get_tone_match_score(user_tone: str, product_tone: str) -> float:
    """사용자 퍼스널컬러와 상품 타겟톤 간의 매칭 점수"""
    if not user_tone or not product_tone:
        return 0.3
    key = (user_tone, product_tone)
    if key in TONE_MATCH_MAP:
        return TONE_MATCH_MAP[key]
    user_warm = "웜톤" in user_tone
    product_warm = "웜톤" in product_tone
    return 0.6 if user_warm == product_warm else 0.2


# ============================================================
# OpenSearch 클라이언트
# ============================================================
class OpenSearchClient:
    """OpenSearch 연결 관리 및 검색/집계 쿼리"""

    def __init__(self):
        if not HAS_OPENSEARCH:
            raise ImportError("opensearch-py, requests-aws4auth 패키지가 필요합니다.")

        self.endpoint = OPENSEARCH_ENDPOINT
        self.client = self._create_client()
        logger.info(f"OpenSearch 클라이언트 초기화: {self.endpoint}")

    def _create_client(self) -> OpenSearch:
        """IAM 인증 또는 기본 인증으로 OpenSearch 클라이언트 생성"""
        host = self.endpoint.replace("https://", "").replace("http://", "")

        if OPENSEARCH_USE_IAM_AUTH:
            credentials = boto3.Session().get_credentials()
            aws_auth = AWS4Auth(
                credentials.access_key,
                credentials.secret_key,
                AWS_REGION,
                "es",
                session_token=credentials.token,
            )
            return OpenSearch(
                hosts=[{"host": host, "port": 443}],
                http_auth=aws_auth,
                use_ssl=True,
                verify_certs=True,
                connection_class=RequestsHttpConnection,
                pool_maxsize=50,  # 대용량 트래픽 대응
                timeout=30,
                max_retries=3,
                retry_on_timeout=True,
            )
        else:
            return OpenSearch(
                hosts=[{"host": host, "port": 443}],
                http_auth=(OPENSEARCH_USERNAME, OPENSEARCH_PASSWORD),
                use_ssl=True,
                verify_certs=True,
                connection_class=RequestsHttpConnection,
                pool_maxsize=50,
                timeout=30,
            )

    def search_products_hybrid(
        self,
        query_text: str,
        query_vector: Optional[List[float]] = None,
        filters: Optional[Dict] = None,
        size: int = OPENSEARCH_CANDIDATE_SIZE,
    ) -> List[Dict]:
        """
        하이브리드 검색: BM25 키워드 + kNN 벡터 (RRF 결합)

        Parameters
        ----------
        query_text : str
            키워드 검색어 (예: "쿨톤 틴트")
        query_vector : list[float], optional
            Bedrock 임베딩 벡터 (768 or 1024 dim)
        filters : dict, optional
            필터 조건 (예: {"category": "틴트", "target_tone_group": "쿨톤"})
        size : int
            반환할 후보 상품 수
        """
        must_clauses = []
        filter_clauses = []

        # BM25 키워드 검색
        must_clauses.append({
            "multi_match": {
                "query": query_text,
                "fields": [
                    "product_name^3",
                    "category^2",
                    "target_tone^2",
                    "ingredients_feature",
                    "description",
                ],
                "type": "best_fields",
                "fuzziness": "AUTO",
            }
        })

        # 필터 조건
        if filters:
            if filters.get("category"):
                filter_clauses.append({"term": {"category.keyword": filters["category"]}})
            if filters.get("target_tone_group"):
                filter_clauses.append(
                    {"wildcard": {"target_tone.keyword": f"*{filters['target_tone_group']}*"}}
                )
            if filters.get("skin_type"):
                filter_clauses.append({
                    "bool": {
                        "should": [
                            {"term": {"skin_type.keyword": filters["skin_type"]}},
                            {"term": {"skin_type.keyword": "All"}},
                        ]
                    }
                })

        # 기본 BM25 쿼리
        body = {
            "size": size,
            "query": {
                "bool": {
                    "must": must_clauses,
                    "filter": filter_clauses,
                }
            },
            "_source": [
                "product_id", "product_name", "category", "target_tone",
                "ingredients_feature", "average_rating", "main_color_hex",
                "skin_type", "description", "price",
            ],
        }

        # kNN 벡터 검색이 가능하면 하이브리드로 전환
        if query_vector:
            body = {
                "size": size,
                "query": {
                    "hybrid": {
                        "queries": [
                            {
                                "bool": {
                                    "must": must_clauses,
                                    "filter": filter_clauses,
                                }
                            },
                            {
                                "knn": {
                                    "embedding": {
                                        "vector": query_vector,
                                        "k": size,
                                    }
                                }
                            },
                        ]
                    }
                },
                "_source": body["_source"],
            }

        try:
            response = self.client.search(
                index=OPENSEARCH_INDEX_PRODUCTS,
                body=body,
            )
            hits = response.get("hits", {}).get("hits", [])
            return [
                {**hit["_source"], "_score": hit["_score"]}
                for hit in hits
            ]
        except Exception as e:
            logger.error(f"OpenSearch 상품 검색 실패: {e}")
            # 하이브리드 실패 시 BM25 폴백
            if query_vector:
                logger.info("kNN 실패 → BM25 폴백 검색")
                return self.search_products_hybrid(query_text, None, filters, size)
            return []

    def get_review_stats(self, product_ids: List[str]) -> Dict[str, Dict]:
        """
        상품 ID 목록에 대한 리뷰 통계 집계 (OpenSearch Aggregation)

        대용량 트래픽 환경에서 DB 직접 쿼리 대신 OpenSearch 집계 활용
        """
        if not product_ids:
            return {}

        body = {
            "size": 0,
            "query": {
                "terms": {"product_id.keyword": product_ids}
            },
            "aggs": {
                "by_product": {
                    "terms": {
                        "field": "product_id.keyword",
                        "size": len(product_ids),
                    },
                    "aggs": {
                        "avg_rating": {"avg": {"field": "rating"}},
                        "review_count": {"value_count": {"field": "review_id"}},
                        "positive": {
                            "filter": {"range": {"rating": {"gte": 4}}}
                        },
                        "negative": {
                            "filter": {"range": {"rating": {"lte": 2}}}
                        },
                        "top_positive_review": {
                            "top_hits": {
                                "sort": [{"rating": {"order": "desc"}}],
                                "size": 1,
                                "_source": ["review_text"],
                            }
                        },
                        "top_negative_review": {
                            "top_hits": {
                                "sort": [{"rating": {"order": "asc"}}],
                                "size": 1,
                                "_source": ["review_text"],
                            }
                        },
                    },
                }
            },
        }

        try:
            response = self.client.search(
                index=OPENSEARCH_INDEX_REVIEWS,
                body=body,
            )
            buckets = response["aggregations"]["by_product"]["buckets"]
            result = {}
            for bucket in buckets:
                pid = bucket["key"]
                review_count = bucket["review_count"]["value"]
                positive_count = bucket["positive"]["doc_count"]
                negative_count = bucket["negative"]["doc_count"]

                top_pos = bucket["top_positive_review"]["hits"]["hits"]
                top_neg = bucket["top_negative_review"]["hits"]["hits"]

                result[pid] = {
                    "avg_rating": round(bucket["avg_rating"]["value"] or 0, 1),
                    "review_count": int(review_count),
                    "positive_count": int(positive_count),
                    "negative_count": int(negative_count),
                    "positive_ratio": round(
                        positive_count / max(review_count, 1) * 100, 1
                    ),
                    "sample_positive_review": (
                        top_pos[0]["_source"]["review_text"][:100] if top_pos else ""
                    ),
                    "sample_negative_review": (
                        top_neg[0]["_source"]["review_text"][:100] if top_neg else ""
                    ),
                }
            return result
        except Exception as e:
            logger.error(f"OpenSearch 리뷰 집계 실패: {e}")
            return {}

    def get_user_profile(self, user_id: str) -> Optional[Dict]:
        """OpenSearch에서 사용자 프로필 조회"""
        try:
            response = self.client.get(
                index="users",
                id=user_id,
            )
            return response["_source"]
        except Exception:
            return None


# ============================================================
# Bedrock 클라이언트
# ============================================================
class BedrockClient:
    """Amazon Bedrock 연동 (Claude LLM + Titan Embedding)"""

    def __init__(self):
        if not HAS_BOTO3:
            raise ImportError("boto3 패키지가 필요합니다.")

        # 대용량 트래픽 대응: retry + timeout 설정
        boto_config = BotoConfig(
            region_name=AWS_REGION,
            retries={"max_attempts": 3, "mode": "adaptive"},
            read_timeout=60,
            connect_timeout=10,
            max_pool_connections=50,
        )

        self.bedrock_runtime = boto3.client(
            "bedrock-runtime",
            config=boto_config,
        )
        self.model_id = BEDROCK_MODEL_ID
        self.embedding_model_id = BEDROCK_EMBEDDING_MODEL_ID
        logger.info(f"Bedrock 클라이언트 초기화: model={self.model_id}")

    def parse_instruction(self, instruction: str) -> Dict[str, Optional[str]]:
        """
        Bedrock Claude를 사용한 인스트럭션 파싱 (기존 키워드 기반 → LLM 기반)

        기존 방식: 정규식/키워드 매칭 → 한계: 새로운 표현 대응 불가
        새 방식: Bedrock Claude가 자연어를 구조화된 JSON으로 변환
        """
        system_prompt = """당신은 올리브영 화장품 추천 챗봇의 인스트럭션 파서입니다.
사용자의 자연어 메시지에서 다음 조건을 추출하여 JSON으로 반환하세요.

추출 항목:
- skin_type: 건성, 지성, 수부지(수분부족지성/복합성), 중성 중 하나 (없으면 null)
- personal_color: "봄 웜톤", "가을 웜톤", "여름 쿨톤", "겨울 쿨톤" 중 하나 (없으면 null)
- skin_concern: 여드름, 미백, 잡티, 탄력, 모공 등 (없으면 null)
- category: 틴트, 크림, 로션, 세럼, 에센스, 클렌저, 선크림 등 (없으면 null)
- mood: 사용자가 원하는 분위기/느낌 (MLBB, 데일리, 글로시 등, 없으면 null)

반드시 JSON만 반환하세요. 다른 텍스트 없이 JSON만 출력하세요."""

        try:
            response = self.bedrock_runtime.invoke_model(
                modelId=self.model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 256,
                    "temperature": 0.0,
                    "system": system_prompt,
                    "messages": [
                        {"role": "user", "content": instruction}
                    ],
                }),
            )
            result = json.loads(response["body"].read())
            text = result["content"][0]["text"]

            # JSON 파싱 (```json ... ``` 제거)
            cleaned = text.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0]
            parsed = json.loads(cleaned)

            logger.info(f"Bedrock 인스트럭션 파싱: '{instruction}' → {parsed}")
            return parsed

        except Exception as e:
            logger.warning(f"Bedrock 파싱 실패, 폴백 사용: {e}")
            return self._fallback_parse(instruction)

    def _fallback_parse(self, instruction: str) -> Dict[str, Optional[str]]:
        """Bedrock 호출 실패 시 기존 키워드 기반 폴백 파서"""
        from src.inference._keyword_parser import parse_user_instruction_keyword

        return parse_user_instruction_keyword(instruction)

    def get_embedding(self, text: str) -> List[float]:
        """Bedrock Titan Embedding으로 텍스트 벡터화"""
        try:
            response = self.bedrock_runtime.invoke_model(
                modelId=self.embedding_model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps({
                    "inputText": text[:8000],  # Titan 입력 제한
                }),
            )
            result = json.loads(response["body"].read())
            return result["embedding"]
        except Exception as e:
            logger.error(f"Bedrock 임베딩 실패: {e}")
            return []

    def rerank_and_explain(
        self,
        instruction: str,
        user_info: Dict,
        candidates: List[Dict],
        review_stats: Dict[str, Dict],
        top_k: int = RECOMMENDATION_TOP_K,
    ) -> List[Dict]:
        """
        Bedrock Claude를 사용한 최종 랭킹 + 추천 근거 생성

        기존: model.predict_proba() → 구매 확률 점수
        변경: Bedrock Claude가 후보 상품 목록을 보고 최적 상품 선정 + 이유 생성
        """
        # 후보 상품 정보 정리
        candidates_text = ""
        for i, c in enumerate(candidates[:BEDROCK_RERANK_BATCH_SIZE]):
            pid = c.get("product_id", "")
            review = review_stats.get(pid, {})
            tone_score = get_tone_match_score(
                user_info.get("personal_color", ""),
                c.get("target_tone", ""),
            )
            candidates_text += f"""
상품 {i + 1}:
- product_id: {pid}
- 상품명: {c.get('product_name', '')}
- 카테고리: {c.get('category', '')}
- 타겟톤: {c.get('target_tone', '')}
- 평균 평점: {c.get('average_rating', 'N/A')}
- 톤매칭 점수: {tone_score:.2f}
- 성분 특징: {c.get('ingredients_feature', '')}
- 리뷰 수: {review.get('review_count', 0)}건
- 긍정률: {review.get('positive_ratio', 0)}%
- 긍정 리뷰 예시: {review.get('sample_positive_review', '')[:50]}
"""

        system_prompt = """당신은 올리브영 화장품 추천 전문가입니다.
사용자 요청과 프로필을 분석하여 가장 적합한 상품을 추천하세요.

반드시 아래 JSON 형식으로만 응답하세요:
{
  "recommendations": [
    {
      "product_id": "...",
      "rank": 1,
      "recommendation_score": 0.95,
      "reason_summary": "추천 이유 요약 (1-2문장)",
      "tone_match_comment": "퍼스널컬러 관련 코멘트",
      "review_highlight": "리뷰 기반 하이라이트"
    }
  ]
}"""

        user_prompt = f"""사용자 요청: "{instruction}"

사용자 프로필:
- 피부타입: {user_info.get('skin_type', '정보 없음')}
- 퍼스널컬러: {user_info.get('personal_color', '정보 없음')}
- 피부 고민: {user_info.get('skin_concern', '정보 없음')}

후보 상품 목록:
{candidates_text}

위 후보 중 상위 {top_k}개를 추천하고, 각각의 추천 이유를 설명하세요."""

        try:
            response = self.bedrock_runtime.invoke_model(
                modelId=self.model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": BEDROCK_MAX_TOKENS,
                    "temperature": BEDROCK_TEMPERATURE,
                    "system": system_prompt,
                    "messages": [
                        {"role": "user", "content": user_prompt}
                    ],
                }),
            )
            result = json.loads(response["body"].read())
            text = result["content"][0]["text"]

            cleaned = text.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0]
            ranked = json.loads(cleaned)

            return ranked.get("recommendations", [])[:top_k]

        except Exception as e:
            logger.error(f"Bedrock 리랭킹 실패, 점수 기반 폴백: {e}")
            return self._fallback_rank(candidates, user_info, review_stats, top_k)

    def _fallback_rank(
        self,
        candidates: List[Dict],
        user_info: Dict,
        review_stats: Dict,
        top_k: int,
    ) -> List[Dict]:
        """Bedrock 실패 시 톤매칭 + 평점 기반 폴백 랭킹"""
        scored = []
        for c in candidates:
            pid = c.get("product_id", "")
            tone_score = get_tone_match_score(
                user_info.get("personal_color", ""),
                c.get("target_tone", ""),
            )
            review = review_stats.get(pid, {})
            rating = c.get("average_rating", 3.5)
            positive_ratio = review.get("positive_ratio", 50) / 100

            # 가중 평균 점수
            score = tone_score * 0.4 + (rating / 5) * 0.3 + positive_ratio * 0.3
            scored.append({
                "product_id": pid,
                "rank": 0,
                "recommendation_score": round(score, 4),
                "reason_summary": f"톤매칭 {tone_score:.0%}, 평점 {rating}",
                "tone_match_comment": (
                    "퍼스널컬러 매칭 최적" if tone_score >= 0.8
                    else "퍼스널컬러 매칭 양호" if tone_score >= 0.5
                    else "퍼스널컬러 매칭 보통"
                ),
                "review_highlight": f"리뷰 {review.get('review_count', 0)}건, 긍정률 {review.get('positive_ratio', 0)}%",
            })

        scored.sort(key=lambda x: x["recommendation_score"], reverse=True)
        for i, s in enumerate(scored[:top_k]):
            s["rank"] = i + 1
        return scored[:top_k]


# ============================================================
# 추천 엔진 (메인 오케스트레이터)
# ============================================================
class RecommendationEngine:
    """
    Bedrock + OpenSearch 기반 상품 추천 엔진

    기존 대비 변경점:
    - __init__: joblib 모델 로드 → Bedrock/OpenSearch 클라이언트 초기화
    - recommend(): 로컬 모델 추론 → OpenSearch 검색 + Bedrock 리랭킹
    - 대용량 트래픽: 커넥션 풀링, 타임아웃, 폴백 전략 내장
    """

    def __init__(self):
        """
        기존 파라미터 (model_dir, data_dir) 제거
        → Bedrock/OpenSearch 클라이언트만 초기화
        """
        self.bedrock = BedrockClient()
        self.opensearch = OpenSearchClient()
        logger.info("추천 엔진 초기화 완료 (Bedrock + OpenSearch)")

    def recommend(
        self,
        instruction: str,
        user_id: Optional[str] = None,
        top_k: int = RECOMMENDATION_TOP_K,
        parsed: Optional[Dict] = None,
    ) -> List[Dict[str, Any]]:
        """
        사용자 인스트럭션 기반 상품 추천

        흐름:
        1. Bedrock Claude → 인스트럭션 파싱 (구조화)
        2. Bedrock Titan → 쿼리 임베딩 생성
        3. OpenSearch → 하이브리드 검색 (BM25 + kNN)
        4. OpenSearch → 리뷰 통계 집계
        5. Bedrock Claude → 최종 리랭킹 + 추천 근거 생성
        """
        # 1. 인스트럭션 파싱 (Bedrock LLM)
        if parsed is None:
            parsed = self.bedrock.parse_instruction(instruction)

        # 2. 사용자 정보 보강
        user_info = self._get_user_info(user_id, parsed)

        # 3. 검색 쿼리 구성
        search_query = self._build_search_query(instruction, parsed)

        # 4. 쿼리 임베딩 생성 (벡터 검색용)
        query_vector = self.bedrock.get_embedding(search_query)

        # 5. OpenSearch 하이브리드 검색
        filters = {
            "category": parsed.get("category"),
            "target_tone_group": (
                "웜톤" if parsed.get("personal_color") and "웜톤" in parsed["personal_color"]
                else "쿨톤" if parsed.get("personal_color") and "쿨톤" in parsed["personal_color"]
                else None
            ),
            "skin_type": parsed.get("skin_type"),
        }
        # None 필터 제거
        filters = {k: v for k, v in filters.items() if v}

        candidates = self.opensearch.search_products_hybrid(
            query_text=search_query,
            query_vector=query_vector if query_vector else None,
            filters=filters,
            size=OPENSEARCH_CANDIDATE_SIZE,
        )

        if not candidates:
            logger.info("검색 결과 없음 → 필터 완화 재검색")
            candidates = self.opensearch.search_products_hybrid(
                query_text=search_query,
                size=OPENSEARCH_CANDIDATE_SIZE,
            )

        if not candidates:
            return []

        # 6. 리뷰 통계 집계
        product_ids = [c["product_id"] for c in candidates]
        review_stats = self.opensearch.get_review_stats(product_ids)

        # 7. Bedrock 리랭킹 + 추천 근거 생성
        ranked = self.bedrock.rerank_and_explain(
            instruction=instruction,
            user_info=user_info,
            candidates=candidates,
            review_stats=review_stats,
            top_k=top_k,
        )

        # 8. 최종 결과 조합
        results = self._build_results(ranked, candidates, review_stats, user_info)
        return results

    def _get_user_info(self, user_id: Optional[str], parsed: Dict) -> Dict:
        """사용자 정보 조합 (OpenSearch 프로필 + 파싱 결과)"""
        user_info = {
            "skin_type": parsed.get("skin_type"),
            "personal_color": parsed.get("personal_color"),
            "skin_concern": parsed.get("skin_concern"),
            "purchase_count": 0,
        }

        if user_id:
            profile = self.opensearch.get_user_profile(user_id)
            if profile:
                user_info["skin_type"] = user_info["skin_type"] or profile.get("skin_type")
                user_info["personal_color"] = user_info["personal_color"] or profile.get("personal_color")
                user_info["skin_concern"] = user_info["skin_concern"] or profile.get("skin_concern")
                user_info["purchase_count"] = profile.get("purchase_count", 0)

        return user_info

    def _build_search_query(self, instruction: str, parsed: Dict) -> str:
        """OpenSearch 검색용 쿼리 문자열 구성"""
        parts = []
        if parsed.get("personal_color"):
            parts.append(parsed["personal_color"])
        if parsed.get("category"):
            parts.append(parsed["category"])
        if parsed.get("skin_type"):
            parts.append(parsed["skin_type"])
        if parsed.get("skin_concern"):
            parts.append(parsed["skin_concern"])
        if parsed.get("mood"):
            parts.append(parsed["mood"])

        return " ".join(parts) if parts else instruction

    def _build_results(
        self,
        ranked: List[Dict],
        candidates: List[Dict],
        review_stats: Dict,
        user_info: Dict,
    ) -> List[Dict]:
        """최종 추천 결과 조합"""
        # 후보를 product_id로 인덱싱
        candidate_map = {c["product_id"]: c for c in candidates}

        results = []
        for rec in ranked:
            pid = rec.get("product_id", "")
            product = candidate_map.get(pid, {})
            review = review_stats.get(pid, {})

            tone_score = get_tone_match_score(
                user_info.get("personal_color", ""),
                product.get("target_tone", ""),
            )

            results.append({
                "product_id": pid,
                "product_name": product.get("product_name", ""),
                "category": product.get("category", ""),
                "target_tone": product.get("target_tone", ""),
                "ingredients_feature": product.get("ingredients_feature", ""),
                "recommendation_score": rec.get("recommendation_score", 0),
                "average_rating": product.get("average_rating", 0),
                "main_color_hex": product.get("main_color_hex", ""),
                "recommendation_reasons": {
                    "tone_match": {
                        "score": round(tone_score, 2),
                        "description": rec.get("tone_match_comment", ""),
                    },
                    "review_summary": review,
                    "key_feature": product.get("ingredients_feature", ""),
                    "ai_reason": rec.get("reason_summary", ""),
                    "review_highlight": rec.get("review_highlight", ""),
                },
            })

        return results


# ============================================================
# 하위 호환: parse_user_instruction (api.py에서 직접 호출)
# ============================================================
_bedrock_client = None


def parse_user_instruction(instruction: str) -> Dict[str, Optional[str]]:
    """하위 호환 함수 - api.py에서 직접 호출용"""
    global _bedrock_client
    try:
        if _bedrock_client is None:
            _bedrock_client = BedrockClient()
        return _bedrock_client.parse_instruction(instruction)
    except Exception:
        from src.inference._keyword_parser import parse_user_instruction_keyword
        return parse_user_instruction_keyword(instruction)
