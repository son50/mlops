"""
추천 엔진 모듈 (Bedrock + OpenSearch + ML 모델 랭킹)

아키텍처 흐름:
1. Bedrock Claude → 인스트럭션 파싱 (자연어 → 구조화 JSON)
2. Bedrock Titan → 쿼리 임베딩 생성 (벡터 검색용)
3. OpenSearch → 후보 상품 검색 (BM25 + kNN 하이브리드)
4. OpenSearch → 리뷰 통계 집계
5. ML 모델 (SageMaker Endpoint / 로컬 joblib) → predict_proba 기반 최종 랭킹
"""

import os
import json
import logging
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd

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

try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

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
    RECOMMENDATION_TOP_K,
)


# ============================================================
# 퍼스널컬러 매칭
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
        host = self.endpoint.replace("https://", "").replace("http://", "")
        if OPENSEARCH_USE_IAM_AUTH:
            credentials = boto3.Session().get_credentials()
            aws_auth = AWS4Auth(
                credentials.access_key, credentials.secret_key,
                AWS_REGION, "es", session_token=credentials.token,
            )
            return OpenSearch(
                hosts=[{"host": host, "port": 443}],
                http_auth=aws_auth, use_ssl=True, verify_certs=True,
                connection_class=RequestsHttpConnection,
                pool_maxsize=50, timeout=30, max_retries=3, retry_on_timeout=True,
            )
        else:
            return OpenSearch(
                hosts=[{"host": host, "port": 443}],
                http_auth=(OPENSEARCH_USERNAME, OPENSEARCH_PASSWORD),
                use_ssl=True, verify_certs=True,
                connection_class=RequestsHttpConnection,
                pool_maxsize=50, timeout=30,
            )

    def search_products_hybrid(
        self, query_text: str, query_vector: Optional[List[float]] = None,
        filters: Optional[Dict] = None, size: int = OPENSEARCH_CANDIDATE_SIZE,
    ) -> List[Dict]:
        """하이브리드 검색: BM25 + kNN"""
        must_clauses = [{
            "multi_match": {
                "query": query_text,
                "fields": ["product_name^3", "category^2", "target_tone^2",
                           "ingredients_feature", "description"],
                "type": "best_fields", "fuzziness": "AUTO",
            }
        }]
        filter_clauses = []
        if filters:
            if filters.get("category"):
                filter_clauses.append({"term": {"category.keyword": filters["category"]}})
            if filters.get("target_tone_group"):
                filter_clauses.append(
                    {"wildcard": {"target_tone.keyword": f"*{filters['target_tone_group']}*"}}
                )
            if filters.get("skin_type"):
                filter_clauses.append({
                    "bool": {"should": [
                        {"term": {"skin_type.keyword": filters["skin_type"]}},
                        {"term": {"skin_type.keyword": "All"}},
                    ]}
                })

        body = {
            "size": size,
            "query": {"bool": {"must": must_clauses, "filter": filter_clauses}},
            "_source": [
                "product_id", "product_name", "category", "target_tone",
                "ingredients_feature", "average_rating", "main_color_hex",
                "skin_type", "description", "price",
            ],
        }

        if query_vector:
            body = {
                "size": size,
                "query": {
                    "hybrid": {
                        "queries": [
                            {"bool": {"must": must_clauses, "filter": filter_clauses}},
                            {"knn": {"embedding": {"vector": query_vector, "k": size}}},
                        ]
                    }
                },
                "_source": body["_source"],
            }

        try:
            response = self.client.search(index=OPENSEARCH_INDEX_PRODUCTS, body=body)
            hits = response.get("hits", {}).get("hits", [])
            return [{**hit["_source"], "_score": hit["_score"]} for hit in hits]
        except Exception as e:
            logger.error(f"OpenSearch 상품 검색 실패: {e}")
            if query_vector:
                logger.info("kNN 실패 → BM25 폴백")
                return self.search_products_hybrid(query_text, None, filters, size)
            return []

    def get_review_stats(self, product_ids: List[str]) -> Dict[str, Dict]:
        """리뷰 통계 집계 (OpenSearch Aggregation)"""
        if not product_ids:
            return {}
        body = {
            "size": 0,
            "query": {"terms": {"product_id.keyword": product_ids}},
            "aggs": {
                "by_product": {
                    "terms": {"field": "product_id.keyword", "size": len(product_ids)},
                    "aggs": {
                        "avg_rating": {"avg": {"field": "rating"}},
                        "review_count": {"value_count": {"field": "review_id"}},
                        "positive": {"filter": {"range": {"rating": {"gte": 4}}}},
                        "negative": {"filter": {"range": {"rating": {"lte": 2}}}},
                        "top_positive_review": {
                            "top_hits": {"sort": [{"rating": {"order": "desc"}}],
                                         "size": 1, "_source": ["review_content"]}
                        },
                        "top_negative_review": {
                            "top_hits": {"sort": [{"rating": {"order": "asc"}}],
                                         "size": 1, "_source": ["review_content"]}
                        },
                    },
                }
            },
        }
        try:
            response = self.client.search(index=OPENSEARCH_INDEX_REVIEWS, body=body)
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
                    "positive_ratio": round(positive_count / max(review_count, 1) * 100, 1),
                    "sample_positive_review": (
                        top_pos[0]["_source"]["review_content"][:100] if top_pos else ""
                    ),
                    "sample_negative_review": (
                        top_neg[0]["_source"]["review_content"][:100] if top_neg else ""
                    ),
                }
            return result
        except Exception as e:
            logger.error(f"OpenSearch 리뷰 집계 실패: {e}")
            return {}

    def get_user_profile(self, user_id: str) -> Optional[Dict]:
        try:
            response = self.client.get(index="users", id=user_id)
            return response["_source"]
        except Exception:
            return None


# ============================================================
# Bedrock 클라이언트 (파싱 + 임베딩만 담당, 리랭킹 X)
# ============================================================
class BedrockClient:
    """Amazon Bedrock 연동 (Claude 파싱 + Titan 임베딩)"""

    def __init__(self):
        if not HAS_BOTO3:
            raise ImportError("boto3 패키지가 필요합니다.")
        boto_config = BotoConfig(
            region_name=AWS_REGION,
            retries={"max_attempts": 3, "mode": "adaptive"},
            read_timeout=60, connect_timeout=10, max_pool_connections=50,
        )
        self.bedrock_runtime = boto3.client("bedrock-runtime", config=boto_config)
        self.model_id = BEDROCK_MODEL_ID
        self.embedding_model_id = BEDROCK_EMBEDDING_MODEL_ID
        logger.info(f"Bedrock 클라이언트 초기화: model={self.model_id}")

    def parse_instruction(self, instruction: str) -> Dict[str, Optional[str]]:
        """Bedrock Claude로 인스트럭션 파싱"""
        system_prompt = """당신은 올리브영 화장품 추천 챗봇의 인스트럭션 파서입니다.
사용자의 자연어 메시지에서 다음 조건을 추출하여 JSON으로 반환하세요.

추출 항목:
- skin_type: 건성, 지성, 수부지(수분부족지성/복합성), 중성 중 하나 (없으면 null)
- personal_color: "봄 웜톤", "가을 웜톤", "여름 쿨톤", "겨울 쿨톤" 중 하나 (없으면 null)
- skin_concern: 여드름, 미백, 잡티, 탄력, 모공 등 (없으면 null)
- category: 틴트, 크림, 로션, 세럼, 에센스, 클렌저, 선크림 등 (없으면 null)
- mood: 사용자가 원하는 분위기/느낌 (MLBB, 데일리, 글로시 등, 없으면 null)

반드시 JSON만 반환하세요."""

        try:
            response = self.bedrock_runtime.invoke_model(
                modelId=self.model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 256, "temperature": 0.0,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": instruction}],
                }),
            )
            result = json.loads(response["body"].read())
            text = result["content"][0]["text"]
            cleaned = text.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0]
            parsed = json.loads(cleaned)
            logger.info(f"Bedrock 파싱: '{instruction}' → {parsed}")
            return parsed
        except Exception as e:
            logger.warning(f"Bedrock 파싱 실패, 폴백: {e}")
            from src.inference._keyword_parser import parse_user_instruction_keyword
            return parse_user_instruction_keyword(instruction)

    def get_embedding(self, text: str) -> List[float]:
        """Bedrock Titan Embedding으로 텍스트 벡터화"""
        try:
            response = self.bedrock_runtime.invoke_model(
                modelId=self.embedding_model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps({"inputText": text[:8000]}),
            )
            result = json.loads(response["body"].read())
            return result["embedding"]
        except Exception as e:
            logger.error(f"Bedrock 임베딩 실패: {e}")
            return []


# ============================================================
# ML 모델 랭커 (SageMaker Endpoint 또는 로컬 joblib)
# ============================================================
class MLModelRanker:
    """
    학습된 ML 모델(RandomForest/GradientBoosting)로 후보 상품 랭킹

    SageMaker Endpoint가 있으면 실시간 추론 호출,
    없으면 로컬 joblib 모델을 로드하여 predict_proba() 수행
    """

    def __init__(self, model_dir: str = None, endpoint_name: str = None):
        self.model = None
        self.endpoint_name = endpoint_name
        self.sm_runtime = None
        self.label_encoders = None

        # 1순위: SageMaker Endpoint
        if endpoint_name and HAS_BOTO3:
            try:
                self.sm_runtime = boto3.client("sagemaker-runtime", region_name=AWS_REGION)
                logger.info(f"ML 랭커: SageMaker Endpoint 모드 ({endpoint_name})")
                return
            except Exception as e:
                logger.warning(f"SageMaker Endpoint 연결 실패: {e}")

        # 2순위: 로컬 joblib 모델
        if model_dir and HAS_JOBLIB:
            model_path = os.path.join(model_dir, "model.joblib")
            if os.path.exists(model_path):
                model_data = joblib.load(model_path)
                self.model = model_data["model"]
                logger.info(f"ML 랭커: 로컬 모델 로드 ({model_path})")

            encoder_path = os.path.join(model_dir, "label_encoders.joblib")
            if os.path.exists(encoder_path):
                self.label_encoders = joblib.load(encoder_path)
                logger.info("레이블 인코더 로드 완료")

        if self.model is None and self.sm_runtime is None:
            logger.warning("ML 랭커: 모델 없음 - 폴백 점수 기반 랭킹 사용")

    def rank_candidates(
        self,
        candidates: List[Dict],
        user_info: Dict,
        review_stats: Dict[str, Dict],
        top_k: int = RECOMMENDATION_TOP_K,
    ) -> List[Dict]:
        """
        후보 상품에 대해 ML 모델로 구매 확률 예측 → 점수 기반 랭킹

        Parameters
        ----------
        candidates : 후보 상품 리스트 (OpenSearch 검색 결과)
        user_info : 사용자 프로필 (skin_type, personal_color 등)
        review_stats : 상품별 리뷰 통계
        top_k : 최종 반환할 상품 수
        """
        if not candidates:
            return []

        # 피처 DataFrame 구성 (학습 시 사용한 피처와 동일)
        features_df = self._build_features(candidates, user_info, review_stats)

        # ML 모델 추론
        if self.sm_runtime and self.endpoint_name:
            scores = self._predict_via_endpoint(features_df)
        elif self.model is not None:
            scores = self._predict_local(features_df)
        else:
            scores = self._fallback_scores(candidates, user_info, review_stats)

        # 점수 기반 정렬
        scored_candidates = []
        for i, candidate in enumerate(candidates):
            if i < len(scores):
                scored_candidates.append({
                    "product_id": candidate.get("product_id", ""),
                    "recommendation_score": float(scores[i]),
                    "rank": 0,
                })

        scored_candidates.sort(key=lambda x: x["recommendation_score"], reverse=True)
        for rank, item in enumerate(scored_candidates[:top_k]):
            item["rank"] = rank + 1

        return scored_candidates[:top_k]

    def _build_features(
        self, candidates: List[Dict], user_info: Dict, review_stats: Dict
    ) -> pd.DataFrame:
        """후보 상품들에 대한 피처 DataFrame 생성 (학습 데이터와 동일한 컬럼)"""
        rows = []
        for c in candidates:
            pid = c.get("product_id", "")
            review = review_stats.get(pid, {})

            tone_score = get_tone_match_score(
                user_info.get("personal_color", ""),
                c.get("target_tone", ""),
            )

            skin_type_match = 1.0 if (
                c.get("skin_type") == "All" or
                user_info.get("skin_type") == c.get("skin_type")
            ) else 0.0

            row = {
                "skin_type_encoded": self._encode_or_default("skin_type_x", user_info.get("skin_type", ""), 0),
                "personal_color_encoded": self._encode_or_default("personal_color", user_info.get("personal_color", ""), 0),
                "skin_concern_encoded": self._encode_or_default("skin_concern_x", user_info.get("skin_concern", ""), 0),
                "category_encoded": self._encode_or_default("category", c.get("category", ""), 0),
                "target_tone_encoded": self._encode_or_default("target_tone", c.get("target_tone", ""), 0),
                "average_rating": float(c.get("average_rating", 4.0) or 4.0),
                "user_purchase_count": int(user_info.get("purchase_count", 0)),
                "product_avg_review_score": float(review.get("avg_rating", 3.5)),
                "product_review_count": int(review.get("review_count", 0)),
                "tone_match_score": tone_score,
                "skin_type_match": skin_type_match,
            }
            rows.append(row)

        return pd.DataFrame(rows)

    def _encode_or_default(self, encoder_name: str, value: str, default: int = 0) -> int:
        """레이블 인코더로 변환, 없으면 기본값"""
        if self.label_encoders and encoder_name in self.label_encoders:
            le = self.label_encoders[encoder_name]
            try:
                return int(le.transform([value])[0])
            except (ValueError, KeyError):
                return default
        return default

    def _predict_local(self, features_df: pd.DataFrame) -> np.ndarray:
        """로컬 모델로 predict_proba"""
        try:
            probas = self.model.predict_proba(features_df)
            return probas[:, 1]  # 긍정(구매) 확률
        except Exception as e:
            logger.error(f"로컬 모델 추론 실패: {e}")
            return np.full(len(features_df), 0.5)

    def _predict_via_endpoint(self, features_df: pd.DataFrame) -> np.ndarray:
        """SageMaker Endpoint로 실시간 추론"""
        try:
            csv_payload = features_df.to_csv(index=False, header=False)
            response = self.sm_runtime.invoke_endpoint(
                EndpointName=self.endpoint_name,
                ContentType="text/csv",
                Body=csv_payload,
            )
            result = json.loads(response["Body"].read().decode("utf-8"))
            # SageMaker SKLearn 컨테이너는 predict_proba 결과를 반환
            if isinstance(result, list):
                return np.array([r[1] if isinstance(r, list) else r for r in result])
            return np.array(result)
        except Exception as e:
            logger.error(f"SageMaker Endpoint 추론 실패: {e}")
            return np.full(len(features_df), 0.5)

    def _fallback_scores(
        self, candidates: List[Dict], user_info: Dict, review_stats: Dict
    ) -> np.ndarray:
        """ML 모델 없을 때 폴백: 톤매칭 + 평점 기반 점수"""
        scores = []
        for c in candidates:
            pid = c.get("product_id", "")
            tone_score = get_tone_match_score(
                user_info.get("personal_color", ""), c.get("target_tone", ""),
            )
            review = review_stats.get(pid, {})
            rating = float(c.get("average_rating", 3.5) or 3.5)
            positive_ratio = review.get("positive_ratio", 50) / 100
            score = tone_score * 0.4 + (rating / 5) * 0.3 + positive_ratio * 0.3
            scores.append(score)
        return np.array(scores)


# ============================================================
# 추천 엔진 (메인 오케스트레이터)
# ============================================================
class RecommendationEngine:
    """
    Bedrock(파싱/임베딩) + OpenSearch(검색) + ML 모델(랭킹) 추천 엔진

    흐름:
    1. Bedrock Claude → 인스트럭션 파싱
    2. Bedrock Titan → 쿼리 임베딩
    3. OpenSearch → 하이브리드 검색 (후보 상품)
    4. OpenSearch → 리뷰 통계 집계
    5. ML 모델 → predict_proba() 기반 최종 랭킹
    """

    def __init__(
        self,
        model_dir: str = None,
        data_dir: str = None,
        endpoint_name: str = None,
    ):
        """
        Parameters
        ----------
        model_dir : 로컬 모델 디렉토리 (model.joblib, label_encoders.joblib)
        data_dir : 참조 데이터 디렉토리 (products_ref.csv 등, 옵션)
        endpoint_name : SageMaker Endpoint 이름 (있으면 Endpoint 우선 사용)
        """
        self.bedrock = BedrockClient()
        self.opensearch = OpenSearchClient()
        self.ranker = MLModelRanker(model_dir=model_dir, endpoint_name=endpoint_name)
        logger.info("추천 엔진 초기화 완료 (Bedrock + OpenSearch + ML 모델)")

    def recommend(
        self,
        instruction: str,
        user_id: Optional[str] = None,
        top_k: int = RECOMMENDATION_TOP_K,
        parsed: Optional[Dict] = None,
    ) -> List[Dict[str, Any]]:
        """
        사용자 인스트럭션 기반 상품 추천

        1. Bedrock Claude → 인스트럭션 파싱
        2. Bedrock Titan → 쿼리 임베딩
        3. OpenSearch → 하이브리드 검색 (후보 상품)
        4. OpenSearch → 리뷰 통계 집계
        5. ML 모델 → predict_proba 기반 최종 랭킹
        """
        # 1. 인스트럭션 파싱
        if parsed is None:
            parsed = self.bedrock.parse_instruction(instruction)

        # 2. 사용자 정보 보강
        user_info = self._get_user_info(user_id, parsed)

        # 3. 검색 쿼리 구성 + 임베딩
        search_query = self._build_search_query(instruction, parsed)
        query_vector = self.bedrock.get_embedding(search_query)

        # 4. OpenSearch 하이브리드 검색
        filters = {
            "category": parsed.get("category"),
            "target_tone_group": (
                "웜톤" if parsed.get("personal_color") and "웜톤" in parsed["personal_color"]
                else "쿨톤" if parsed.get("personal_color") and "쿨톤" in parsed["personal_color"]
                else None
            ),
            "skin_type": parsed.get("skin_type"),
        }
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
                query_text=search_query, size=OPENSEARCH_CANDIDATE_SIZE,
            )
        if not candidates:
            return []

        # 5. 리뷰 통계 집계
        product_ids = [c["product_id"] for c in candidates]
        review_stats = self.opensearch.get_review_stats(product_ids)

        # 6. ★ ML 모델로 최종 랭킹 (predict_proba)
        ranked = self.ranker.rank_candidates(
            candidates=candidates,
            user_info=user_info,
            review_stats=review_stats,
            top_k=top_k,
        )

        # 7. 최종 결과 조합
        return self._build_results(ranked, candidates, review_stats, user_info)

    def _get_user_info(self, user_id: Optional[str], parsed: Dict) -> Dict:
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
        self, ranked: List[Dict], candidates: List[Dict],
        review_stats: Dict, user_info: Dict,
    ) -> List[Dict]:
        candidate_map = {c["product_id"]: c for c in candidates}
        results = []
        seen_ids = set()
        for rec in ranked:
            pid = rec.get("product_id", "")
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            product = candidate_map.get(pid, {})
            review = review_stats.get(pid, {})
            tone_score = get_tone_match_score(
                user_info.get("personal_color", ""), product.get("target_tone", ""),
            )

            # 톤매칭 설명
            if tone_score >= 0.8:
                tone_desc = "퍼스널컬러 매칭 최적"
            elif tone_score >= 0.5:
                tone_desc = "퍼스널컬러 매칭 양호"
            else:
                tone_desc = "퍼스널컬러 매칭 보통"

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
                        "description": tone_desc,
                    },
                    "review_summary": review,
                    "key_feature": product.get("ingredients_feature", ""),
                },
            })
        return results


# ============================================================
# 하위 호환 함수
# ============================================================
_bedrock_client = None

def parse_user_instruction(instruction: str) -> Dict[str, Optional[str]]:
    global _bedrock_client
    try:
        if _bedrock_client is None:
            _bedrock_client = BedrockClient()
        return _bedrock_client.parse_instruction(instruction)
    except Exception:
        from src.inference._keyword_parser import parse_user_instruction_keyword
        return parse_user_instruction_keyword(instruction)