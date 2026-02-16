"""
올리브영 추천 챗봇 - MLOps 설정 (Bedrock + OpenSearch + Glue/Spark)
"""

import os

# ============================================================
# ############ [수정 필요] AWS 기본 설정 ############
# ============================================================
AWS_REGION = os.getenv("AWS_REGION", "ap-northeast-2")
AWS_ACCOUNT_ID = os.getenv("AWS_ACCOUNT_ID", "843499162538")
SAGEMAKER_ROLE_ARN = os.getenv(
    "SAGEMAKER_ROLE_ARN",
    f"arn:aws:iam::{AWS_ACCOUNT_ID}:role/SageMaker-ExecutionRole-OliveYoung",
)

# ============================================================
# ############ [수정 필요] S3 버킷 설정 ############
# ============================================================
S3_BUCKET_OPERATIONAL = os.getenv("S3_BUCKET_OPERATIONAL", "oy-back-up-dump")
S3_PREFIX_OPERATIONAL = "db-dump/"

S3_BUCKET_TRAINING = os.getenv("S3_BUCKET_TRAINING", "oy-mlops")
S3_PREFIX_TRAINING = "recommendation/"
S3_PREFIX_RAW = f"{S3_PREFIX_TRAINING}raw/"
S3_PREFIX_PROCESSED = f"{S3_PREFIX_TRAINING}processed/"

S3_BUCKET_MODEL = os.getenv("S3_BUCKET_MODEL", "oy-mlops")
S3_PREFIX_MODEL = "recommendation-model/"

# ============================================================
# ############ [수정 필요] Amazon Bedrock 설정 ############
# ============================================================
BEDROCK_MODEL_ID = os.getenv(
    "BEDROCK_MODEL_ID",
    "anthropic.claude-sonnet-4-20250514-v1:0",  # ############ 사용할 Bedrock 모델 ID ############
)
BEDROCK_EMBEDDING_MODEL_ID = os.getenv(
    "BEDROCK_EMBEDDING_MODEL_ID",
    "amazon.titan-embed-text-v2:0",  # ############ 임베딩 모델 ID ############
)
BEDROCK_MAX_TOKENS = int(os.getenv("BEDROCK_MAX_TOKENS", "2048"))
BEDROCK_TEMPERATURE = float(os.getenv("BEDROCK_TEMPERATURE", "0.3"))

# ============================================================
# ############ [수정 필요] Amazon OpenSearch 설정 ############
# ============================================================
OPENSEARCH_ENDPOINT = os.getenv(
    "OPENSEARCH_ENDPOINT",
    "https://oy-recommendation.ap-northeast-2.es.amazonaws.com",  # ############ OpenSearch 도메인 엔드포인트 ############
)
OPENSEARCH_INDEX_PRODUCTS = os.getenv("OPENSEARCH_INDEX_PRODUCTS", "products")
OPENSEARCH_INDEX_REVIEWS = os.getenv("OPENSEARCH_INDEX_REVIEWS", "reviews")
OPENSEARCH_INDEX_EMBEDDINGS = os.getenv("OPENSEARCH_INDEX_EMBEDDINGS", "product-embeddings")
OPENSEARCH_USERNAME = os.getenv("OPENSEARCH_USERNAME", "admin")  # ############ OpenSearch 인증 정보 ############
OPENSEARCH_PASSWORD = os.getenv("OPENSEARCH_PASSWORD", "")  # ############ OpenSearch 비밀번호 ############
OPENSEARCH_USE_IAM_AUTH = os.getenv("OPENSEARCH_USE_IAM_AUTH", "true").lower() == "true"

# ============================================================
# ############ [수정 필요] AWS Glue 설정 ############
# ============================================================
GLUE_JOB_NAME_PREPROCESS = os.getenv("GLUE_JOB_NAME_PREPROCESS", "oy-recommendation-preprocess")
GLUE_JOB_NAME_INDEXING = os.getenv("GLUE_JOB_NAME_INDEXING", "oy-recommendation-indexing")
GLUE_DATABASE_NAME = os.getenv("GLUE_DATABASE_NAME", "oliveyoung_ml")
GLUE_CRAWLER_NAME = os.getenv("GLUE_CRAWLER_NAME", "oy-recommendation-crawler")
GLUE_IAM_ROLE = os.getenv(
    "GLUE_IAM_ROLE",
    f"arn:aws:iam::{AWS_ACCOUNT_ID}:role/Glue-ExecutionRole-OliveYoung",  # ############ Glue Role ARN ############
)
GLUE_WORKER_TYPE = os.getenv("GLUE_WORKER_TYPE", "G.1X")  # G.1X, G.2X, G.4X, G.8X
GLUE_NUMBER_OF_WORKERS = int(os.getenv("GLUE_NUMBER_OF_WORKERS", "10"))
GLUE_SPARK_UI_S3 = f"s3://{S3_BUCKET_TRAINING}/glue-spark-ui/"
GLUE_TEMP_DIR = f"s3://{S3_BUCKET_TRAINING}/glue-temp/"
GLUE_SCRIPT_LOCATION = f"s3://{S3_BUCKET_TRAINING}/glue-scripts/"

# ============================================================
# SageMaker Pipeline 설정
# ============================================================
PIPELINE_NAME = "oliveyoung-recommendation-pipeline"
MODEL_PACKAGE_GROUP_NAME = "oliveyoung-recommendation-models"
MODEL_APPROVAL_STATUS = "PendingManualApproval"

# ============================================================
# 학습 설정
# ============================================================
TRAINING_INSTANCE_TYPE = "ml.m5.xlarge"
TRAINING_INSTANCE_COUNT = 1
INFERENCE_INSTANCE_TYPE = "ml.m5.large"
INFERENCE_INSTANCE_COUNT = 1

# ============================================================
# 모델 성능 임계값 (Quality Gate)
# ============================================================
MIN_AUC_SCORE = 0.60
MIN_F1_SCORE = 0.50
MIN_ACCURACY = 0.60

# ============================================================
# 데이터 동기화 설정
# ============================================================
SYNC_SCHEDULE_CRON = "cron(0 3 ? * MON *)"  # 매주 월요일 새벽 3시

# ============================================================
# A/B 테스트 설정
# ============================================================
AB_TEST_CONFIG = {
    "champion_weight": 80,
    "challenger_weight": 20,
    "endpoint_name": "oy-recommendation-ab-endpoint",
    "champion_variant_name": "Champion",
    "challenger_variant_name": "Challenger",
}

# ============================================================
# 추천 설정
# ============================================================
RECOMMENDATION_TOP_K = 3
OPENSEARCH_CANDIDATE_SIZE = 50  # OpenSearch에서 후보군으로 가져올 상품 수
BEDROCK_RERANK_BATCH_SIZE = 10  # Bedrock reranking 시 한 번에 보낼 상품 수
