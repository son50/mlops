"""
S3 데이터 동기화 모듈
- 운영 DB 백업 S3 → 학습용 S3로 주간 데이터 동기화
- PostgreSQL 덤프 데이터에서 새로운 데이터만 가져오기
- SageMaker Pipeline의 첫 번째 스텝으로 실행
"""

import os
import json
import logging
import argparse
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# boto3는 SageMaker 환경에서 사용 가능
try:
    import boto3
    from botocore.exceptions import ClientError
    HAS_BOTO3 = True
except ImportError:
    HAS_BOTO3 = False
    logger.warning("boto3 not available. S3 operations will be skipped.")


class S3DataSyncer:
    """
    운영 DB 백업 S3에서 학습용 S3로 주간 데이터 동기화

    흐름:
    1. 운영 DB(PostgreSQL) → pg_dump → S3_OPERATIONAL (DBA가 관리)
    2. S3_OPERATIONAL → (이 모듈) → S3_TRAINING (ML 팀이 관리)
    3. S3_TRAINING에서 SageMaker가 데이터를 읽어 학습
    """

    def __init__(
        self,
        source_bucket: str,
        source_prefix: str,
        target_bucket: str,
        target_prefix: str,
        region: str = "ap-northeast-2",
    ):
        self.source_bucket = source_bucket
        self.source_prefix = source_prefix
        self.target_bucket = target_bucket
        self.target_prefix = target_prefix
        self.region = region

        if HAS_BOTO3:
            self.s3_client = boto3.client("s3", region_name=region)
        else:
            self.s3_client = None

    def get_new_files_since(self, since_date: datetime) -> list:
        """
        지정 날짜 이후에 생성된 파일 목록 반환
        운영 S3에서 최근 1주일간 새로 생성된 덤프 파일을 탐색
        """
        if not self.s3_client:
            logger.warning("S3 client not available")
            return []

        new_files = []
        try:
            paginator = self.s3_client.get_paginator("list_objects_v2")
            for page in paginator.paginate(
                Bucket=self.source_bucket,
                Prefix=self.source_prefix,
            ):
                for obj in page.get("Contents", []):
                    if obj["LastModified"].replace(tzinfo=None) >= since_date:
                        new_files.append(obj["Key"])

            logger.info(f"{since_date} 이후 새 파일 {len(new_files)}개 발견")
        except ClientError as e:
            logger.error(f"S3 리스팅 실패: {e}")

        return new_files

    def sync_files(self, file_keys: list) -> dict:
        """
        운영 S3에서 학습용 S3로 파일 복사
        """
        if not self.s3_client:
            logger.warning("S3 client not available")
            return {"synced": 0, "failed": 0}

        synced = 0
        failed = 0

        for key in file_keys:
            # 소스 prefix를 타겟 prefix로 치환
            relative_key = key.replace(self.source_prefix, "", 1)
            target_key = f"{self.target_prefix}{relative_key}"

            try:
                copy_source = {"Bucket": self.source_bucket, "Key": key}
                self.s3_client.copy_object(
                    CopySource=copy_source,
                    Bucket=self.target_bucket,
                    Key=target_key,
                )
                logger.info(f"복사 완료: s3://{self.source_bucket}/{key} → s3://{self.target_bucket}/{target_key}")
                synced += 1
            except ClientError as e:
                logger.error(f"복사 실패: {key} - {e}")
                failed += 1

        result = {"synced": synced, "failed": failed, "total": len(file_keys)}
        logger.info(f"동기화 결과: {result}")
        return result

    def run_weekly_sync(self) -> dict:
        """
        주간 동기화 실행
        지난 7일간의 새로운 데이터를 학습용 S3로 복사
        """
        since_date = datetime.now() - timedelta(days=7)
        logger.info(f"주간 동기화 시작: {since_date.isoformat()} 이후 데이터")

        new_files = self.get_new_files_since(since_date)
        if not new_files:
            logger.info("새로운 파일이 없습니다.")
            return {"synced": 0, "failed": 0, "total": 0}

        return self.sync_files(new_files)

    def save_sync_manifest(self, output_path: str, sync_result: dict):
        """동기화 매니페스트 저장 (추적성 확보용)"""
        manifest = {
            "sync_timestamp": datetime.now().isoformat(),
            "source_bucket": self.source_bucket,
            "source_prefix": self.source_prefix,
            "target_bucket": self.target_bucket,
            "target_prefix": self.target_prefix,
            "result": sync_result,
        }

        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

        logger.info(f"매니페스트 저장: {output_path}")
        return manifest


def run_s3_sync_step(
    source_bucket: str,
    source_prefix: str,
    target_bucket: str,
    target_prefix: str,
    output_dir: str,
):
    """SageMaker Processing Step에서 호출되는 메인 함수"""
    syncer = S3DataSyncer(
        source_bucket=source_bucket,
        source_prefix=source_prefix,
        target_bucket=target_bucket,
        target_prefix=target_prefix,
    )

    result = syncer.run_weekly_sync()
    syncer.save_sync_manifest(
        os.path.join(output_dir, "sync_manifest.json"),
        result,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-bucket", type=str, required=True)
    parser.add_argument("--source-prefix", type=str, required=True)
    parser.add_argument("--target-bucket", type=str, required=True)
    parser.add_argument("--target-prefix", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="/opt/ml/processing/output")
    args = parser.parse_args()

    run_s3_sync_step(
        source_bucket=args.source_bucket,
        source_prefix=args.source_prefix,
        target_bucket=args.target_bucket,
        target_prefix=args.target_prefix,
        output_dir=args.output_dir,
    )
