"""
AWS Glue Job 관리자

Glue Job 생성, 실행, 모니터링을 위한 유틸리티.
SageMaker Pipeline의 ProcessingStep 대신 Glue Job을 사용하여
대용량 데이터 전처리 및 OpenSearch 인덱싱을 수행합니다.

사용법:
    python -m src.pipeline.glue_job_manager --action create
    python -m src.pipeline.glue_job_manager --action run
    python -m src.pipeline.glue_job_manager --action status --job-run-id jr_xxx
"""

import os
import sys
import json
import time
import logging
import argparse
from pathlib import Path
from typing import Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import boto3
    HAS_BOTO3 = True
except ImportError:
    HAS_BOTO3 = False

sys.path.append(str(Path(__file__).parent.parent.parent))
from config import (
    AWS_REGION,
    S3_BUCKET_TRAINING,
    S3_PREFIX_RAW,
    S3_PREFIX_PROCESSED,
    OPENSEARCH_ENDPOINT,
    OPENSEARCH_INDEX_PRODUCTS,
    OPENSEARCH_INDEX_REVIEWS,
    GLUE_JOB_NAME_PREPROCESS,
    GLUE_JOB_NAME_INDEXING,
    GLUE_DATABASE_NAME,
    GLUE_IAM_ROLE,
    GLUE_WORKER_TYPE,
    GLUE_NUMBER_OF_WORKERS,
    GLUE_SPARK_UI_S3,
    GLUE_TEMP_DIR,
    GLUE_SCRIPT_LOCATION,
    OPENSEARCH_USE_IAM_AUTH,
    OPENSEARCH_USERNAME,
    OPENSEARCH_PASSWORD,
)


class GlueJobManager:
    """AWS Glue Job 생성 및 실행 관리"""

    def __init__(self, region: str = AWS_REGION):
        if not HAS_BOTO3:
            raise ImportError("boto3 패키지가 필요합니다.")
        self.glue = boto3.client("glue", region_name=region)
        self.s3 = boto3.client("s3", region_name=region)
        self.region = region

    def upload_script(self, local_path: str, s3_key: str) -> str:
        """Glue 스크립트를 S3에 업로드"""
        s3_uri = f"s3://{S3_BUCKET_TRAINING}/{s3_key}"
        self.s3.upload_file(local_path, S3_BUCKET_TRAINING, s3_key)
        logger.info(f"스크립트 업로드: {local_path} → {s3_uri}")
        return s3_uri

    def create_preprocess_job(self) -> Dict:
        """
        전처리 + OpenSearch 인덱싱 Glue Job 생성

        Worker 스케일링 가이드:
        - G.1X (4 vCPU, 16GB): 상품 ~10만, 리뷰 ~100만
        - G.2X (8 vCPU, 32GB): 상품 ~50만, 리뷰 ~500만
        - G.4X (16 vCPU, 64GB): 상품 ~100만, 리뷰 ~1000만+
        """
        # 스크립트 업로드
        script_path = str(Path(__file__).parent / "glue_preprocess_job.py")
        script_s3_uri = self.upload_script(
            script_path,
            f"glue-scripts/{GLUE_JOB_NAME_PREPROCESS}.py",
        )

        job_config = {
            "Name": GLUE_JOB_NAME_PREPROCESS,
            "Description": "올리브영 추천 시스템 - 데이터 전처리 + OpenSearch 인덱싱 (Spark)",
            "Role": GLUE_IAM_ROLE,
            "Command": {
                "Name": "glueetl",
                "ScriptLocation": script_s3_uri,
                "PythonVersion": "3",
            },
            "GlueVersion": "4.0",  # Spark 3.3, Python 3.10
            "WorkerType": GLUE_WORKER_TYPE,
            "NumberOfWorkers": GLUE_NUMBER_OF_WORKERS,
            "Timeout": 120,  # 분 단위
            "MaxRetries": 1,
            "DefaultArguments": {
                "--job-language": "python",
                "--job-bookmark-option": "job-bookmark-enable",  # 증분 처리
                "--enable-metrics": "true",
                "--enable-spark-ui": "true",
                "--spark-event-logs-path": GLUE_SPARK_UI_S3,
                "--TempDir": GLUE_TEMP_DIR,
                "--enable-continuous-cloudwatch-log": "true",
                "--enable-auto-scaling": "true",  # 워커 오토스케일링
                # 추가 Python 라이브러리
                "--additional-python-modules": "opensearch-py==2.4.2,requests-aws4auth==1.2.3",
                # Job 파라미터
                "--S3_INPUT_PATH": f"s3://{S3_BUCKET_TRAINING}/{S3_PREFIX_RAW}",
                "--S3_OUTPUT_PATH": f"s3://{S3_BUCKET_TRAINING}/{S3_PREFIX_PROCESSED}",
                "--OPENSEARCH_ENDPOINT": OPENSEARCH_ENDPOINT,
                "--OPENSEARCH_INDEX_PRODUCTS": OPENSEARCH_INDEX_PRODUCTS,
                "--OPENSEARCH_INDEX_REVIEWS": OPENSEARCH_INDEX_REVIEWS,
                "--OPENSEARCH_REGION": self.region,
                # glue_job_manager.py — DefaultArguments에 추가
                "--OPENSEARCH_USE_IAM_AUTH": str(OPENSEARCH_USE_IAM_AUTH),
                "--OPENSEARCH_USERNAME": OPENSEARCH_USERNAME,
                "--OPENSEARCH_PASSWORD": OPENSEARCH_PASSWORD,
            },
            "Tags": {
                "Project": "oliveyoung-recommendation",
                "Environment": os.getenv("ENVIRONMENT", "dev"),
            },
        }

        try:
            # 기존 Job 삭제 후 재생성
            try:
                self.glue.delete_job(JobName=GLUE_JOB_NAME_PREPROCESS)
                logger.info(f"기존 Job 삭제: {GLUE_JOB_NAME_PREPROCESS}")
            except self.glue.exceptions.EntityNotFoundException:
                pass

            response = self.glue.create_job(**job_config)
            logger.info(f"Glue Job 생성 완료: {response['Name']}")
            return response
        except Exception as e:
            logger.error(f"Glue Job 생성 실패: {e}")
            raise

    def run_job(
        self,
        job_name: str = GLUE_JOB_NAME_PREPROCESS,
        extra_args: Optional[Dict] = None,
    ) -> str:
        """Glue Job 실행"""
        arguments = {}
        if extra_args:
            arguments.update(extra_args)

        response = self.glue.start_job_run(
            JobName=job_name,
            Arguments=arguments,
        )
        run_id = response["JobRunId"]
        logger.info(f"Glue Job 실행: {job_name}, RunId={run_id}")
        return run_id

    def get_job_status(self, job_name: str, run_id: str) -> Dict:
        """Job 실행 상태 조회"""
        response = self.glue.get_job_run(
            JobName=job_name,
            RunId=run_id,
        )
        run = response["JobRun"]
        return {
            "job_name": job_name,
            "run_id": run_id,
            "state": run["JobRunState"],
            "started": str(run.get("StartedOn", "")),
            "completed": str(run.get("CompletedOn", "")),
            "execution_time": run.get("ExecutionTime", 0),
            "error_message": run.get("ErrorMessage", ""),
            "dpu_seconds": run.get("DPUSeconds", 0),
        }

    def wait_for_completion(
        self,
        job_name: str,
        run_id: str,
        poll_interval: int = 30,
        timeout: int = 7200,
    ) -> Dict:
        """Job 완료까지 대기"""
        elapsed = 0
        while elapsed < timeout:
            status = self.get_job_status(job_name, run_id)
            state = status["state"]

            if state in ("SUCCEEDED",):
                logger.info(f"Job 성공: {run_id} (소요: {status['execution_time']}s)")
                return status
            elif state in ("FAILED", "STOPPED", "ERROR", "TIMEOUT"):
                logger.error(f"Job 실패: {state} - {status['error_message']}")
                return status

            logger.info(f"Job 실행중: {state} ({elapsed}s 경과)")
            time.sleep(poll_interval)
            elapsed += poll_interval

        logger.error(f"Job 타임아웃: {timeout}s 초과")
        return {"state": "TIMEOUT", "run_id": run_id}

    def create_opensearch_index_mappings(self) -> Dict:
        """
        OpenSearch 인덱스 매핑 생성

        이 함수는 Glue Job 실행 전에 한 번 실행하여
        OpenSearch 인덱스 스키마를 사전 정의합니다.
        """
        from opensearchpy import OpenSearch, RequestsHttpConnection

        host = OPENSEARCH_ENDPOINT.replace("https://", "").replace("http://", "")
        
        if OPENSEARCH_USE_IAM_AUTH:
            from requests_aws4auth import AWS4Auth
            credentials = boto3.Session().get_credentials()
            aws_auth = AWS4Auth(
                credentials.access_key,
                credentials.secret_key,
                self.region,
                "es",
                session_token=credentials.token,
            )
            http_auth = aws_auth
        else:
            http_auth = (OPENSEARCH_USERNAME, OPENSEARCH_PASSWORD)
            
        client = OpenSearch(
            hosts=[{"host": host, "port": 443}],
            http_auth=http_auth,
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
        )








        # 상품 인덱스 (하이브리드 검색 지원)
        products_mapping = {
            "settings": {
                "index": {
                    "number_of_shards": 5,      # 대용량 트래픽 대응
                    "number_of_replicas": 2,     # 고가용성
                    "refresh_interval": "5s",
                    "knn": True,                 # kNN 벡터 검색 활성화
                },
                "analysis": {
                    "analyzer": {
                        "korean_analyzer": {
                            "type": "custom",
                            "tokenizer": "nori_tokenizer",
                            "filter": ["lowercase", "nori_part_of_speech"],
                        }
                    }
                },
            },
            "mappings": {
                "properties": {
                    "product_id": {"type": "keyword"},
                    "product_name": {"type": "text", "analyzer": "korean_analyzer"},
                    "category": {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
                    "target_tone": {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
                    "skin_type": {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
                    "ingredients_feature": {"type": "text", "analyzer": "korean_analyzer"},
                    "description": {"type": "text", "analyzer": "korean_analyzer"},
                    "average_rating": {"type": "float"},
                    "main_color_hex": {"type": "keyword"},
                    "price": {"type": "integer"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": 1024,       # Titan Embedding V2 차원
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "faiss",
                            "parameters": {
                                "ef_construction": 256,
                                "m": 48,
                            },
                        },
                    },
                }
            },
        }

        # 리뷰 인덱스
        reviews_mapping = {
            "settings": {
                "index": {
                    "number_of_shards": 10,
                    "number_of_replicas": 1,
                },
                "analysis": {
                    "analyzer": {
                        "korean_analyzer": {
                            "type": "custom",
                            "tokenizer": "nori_tokenizer",
                            "filter": ["lowercase", "nori_part_of_speech"],
                        }
                    }
                },
            },
            "mappings": {
                "properties": {
                    "review_id": {"type": "keyword"},
                    "product_id": {"type": "keyword"},
                    "user_id": {"type": "keyword"},
                    "rating": {"type": "float"},
                    "review_text": {"type": "text", "analyzer": "korean_analyzer"},
                    "created_at": {"type": "date"},
                }
            },
        }

        # 사용자 인덱스
        users_mapping = {
            "settings": {
                "index": {
                    "number_of_shards": 3,
                    "number_of_replicas": 1,
                },
            },
            "mappings": {
                "properties": {
                    "user_id": {"type": "keyword"},
                    "skin_type": {"type": "keyword"},
                    "personal_color": {"type": "keyword"},
                    "skin_concern": {"type": "keyword"},
                    "purchase_count": {"type": "integer"},
                }
            },
        }

        results = {}
        for index_name, mapping in [
            (OPENSEARCH_INDEX_PRODUCTS, products_mapping),
            (OPENSEARCH_INDEX_REVIEWS, reviews_mapping),
            ("users", users_mapping),
        ]:
            try:
                if client.indices.exists(index=index_name):
                    client.indices.delete(index=index_name)
                    logger.info(f"기존 인덱스 삭제: {index_name}")

                response = client.indices.create(index=index_name, body=mapping)
                results[index_name] = "created"
                logger.info(f"인덱스 생성: {index_name}")
            except Exception as e:
                results[index_name] = f"error: {e}"
                logger.error(f"인덱스 생성 실패: {index_name} - {e}")

        return results


# ============================================================
# CLI
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Glue Job 관리")
    parser.add_argument("--action", choices=["create", "run", "status", "init-opensearch"], required=True)
    parser.add_argument("--job-run-id", type=str, default=None)
    parser.add_argument("--wait", action="store_true", help="Job 완료까지 대기")
    args = parser.parse_args()

    manager = GlueJobManager()

    if args.action == "create":
        manager.create_preprocess_job()

    elif args.action == "run":
        run_id = manager.run_job()
        if args.wait:
            manager.wait_for_completion(GLUE_JOB_NAME_PREPROCESS, run_id)

    elif args.action == "status":
        if not args.job_run_id:
            print("--job-run-id 필요")
            sys.exit(1)
        status = manager.get_job_status(GLUE_JOB_NAME_PREPROCESS, args.job_run_id)
        print(json.dumps(status, indent=2, default=str))

    elif args.action == "init-opensearch":
        results = manager.create_opensearch_index_mappings()
        print(json.dumps(results, indent=2))
