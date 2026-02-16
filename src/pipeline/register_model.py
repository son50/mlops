"""
모델 레지스트리 관리 모듈
- PendingManualApproval 상태 모델 조회
- 성능 지표 확인 후 수동 승인/거부
- 모델 아티팩트 + 데이터셋 S3 경로 추적
- A/B 테스트 엔드포인트 구성
"""

import json
import logging
from datetime import datetime
from typing import Dict, Any, Optional, List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import boto3
    HAS_BOTO3 = True
except ImportError:
    HAS_BOTO3 = False

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import (
    AWS_REGION,
    SAGEMAKER_ROLE_ARN,
    MODEL_PACKAGE_GROUP_NAME,
    INFERENCE_INSTANCE_TYPE,
    INFERENCE_INSTANCE_COUNT,
    AB_TEST_CONFIG,
)


class ModelRegistryManager:
    """SageMaker Model Registry 관리"""

    def __init__(self, region: str = AWS_REGION):
        if not HAS_BOTO3:
            raise ImportError("boto3가 필요합니다.")
        self.sm_client = boto3.client("sagemaker", region_name=region)
        self.region = region

    def list_pending_models(self, group_name: str = MODEL_PACKAGE_GROUP_NAME) -> List[Dict]:
        """PendingManualApproval 상태의 모델 목록 조회"""
        response = self.sm_client.list_model_packages(
            ModelPackageGroupName=group_name,
            ModelApprovalStatus="PendingManualApproval",
            SortBy="CreationTime",
            SortOrder="Descending",
            MaxResults=10,
        )

        models = []
        for pkg in response.get("ModelPackageSummaryList", []):
            detail = self.sm_client.describe_model_package(
                ModelPackageName=pkg["ModelPackageArn"]
            )
            models.append(self._format_model_detail(detail))

        logger.info(f"대기중인 모델 {len(models)}개 조회됨")
        return models

    def _format_model_detail(self, detail: dict) -> dict:
        """모델 패키지 상세 정보 포맷팅"""
        # 성능 지표 가져오기
        metrics = {}
        model_metrics = detail.get("ModelMetrics", {})
        model_stats = model_metrics.get("ModelQuality", {}) or model_metrics.get("ModelStatistics", {})

        if model_stats:
            metrics_s3_uri = model_stats.get("Statistics", {}).get("S3Uri", "")
            if metrics_s3_uri:
                metrics = self._load_metrics_from_s3(metrics_s3_uri)

        # 고객 메타데이터 (추적성)
        customer_metadata = detail.get("CustomerMetadataProperties", {})

        return {
            "model_package_arn": detail["ModelPackageArn"],
            "model_package_version": detail.get("ModelPackageVersion", "N/A"),
            "creation_time": str(detail.get("CreationTime", "")),
            "approval_status": detail.get("ModelApprovalStatus", ""),
            "model_data_url": detail.get("InferenceSpecification", {})
                .get("Containers", [{}])[0]
                .get("ModelDataUrl", ""),
            "metrics": metrics,
            "dataset_s3_path": customer_metadata.get("dataset_s3_path", "추적 정보 없음"),
            "training_job_name": customer_metadata.get("training_job_name", "추적 정보 없음"),
        }

    def _load_metrics_from_s3(self, s3_uri: str) -> dict:
        """S3에서 evaluation.json 로드"""
        try:
            s3 = boto3.client("s3", region_name=self.region)
            bucket, key = s3_uri.replace("s3://", "").split("/", 1)
            response = s3.get_object(Bucket=bucket, Key=key)
            content = json.loads(response["Body"].read().decode("utf-8"))
            return content.get("recommendation_metrics", {})
        except Exception as e:
            logger.warning(f"메트릭 로드 실패: {e}")
            return {}

    def approve_model(self, model_package_arn: str, reason: str = "") -> dict:
        """
        모델 수동 승인
        PendingManualApproval → Approved
        """
        self.sm_client.update_model_package(
            ModelPackageArn=model_package_arn,
            ModelApprovalStatus="Approved",
            ApprovalDescription=f"엔지니어 수동 승인. 사유: {reason or '성능 지표 확인 완료'}",
        )
        logger.info(f"모델 승인 완료: {model_package_arn}")
        return {"status": "Approved", "arn": model_package_arn}

    def reject_model(self, model_package_arn: str, reason: str = "") -> dict:
        """
        모델 거부
        PendingManualApproval → Rejected
        """
        self.sm_client.update_model_package(
            ModelPackageArn=model_package_arn,
            ModelApprovalStatus="Rejected",
            ApprovalDescription=f"엔지니어 거부. 사유: {reason or '성능 미달'}",
        )
        logger.info(f"모델 거부: {model_package_arn}")
        return {"status": "Rejected", "arn": model_package_arn}

    def get_latest_approved_model(self, group_name: str = MODEL_PACKAGE_GROUP_NAME) -> Optional[Dict]:
        """최신 승인된 모델 조회"""
        response = self.sm_client.list_model_packages(
            ModelPackageGroupName=group_name,
            ModelApprovalStatus="Approved",
            SortBy="CreationTime",
            SortOrder="Descending",
            MaxResults=1,
        )
        packages = response.get("ModelPackageSummaryList", [])
        if not packages:
            return None

        detail = self.sm_client.describe_model_package(
            ModelPackageName=packages[0]["ModelPackageArn"]
        )
        return self._format_model_detail(detail)

    def get_lineage(self, model_package_arn: str) -> dict:
        """
        모델의 완벽한 추적성 정보 조회
        - 모델 아티팩트 S3 경로
        - 학습에 사용된 데이터셋 S3 경로
        - 학습 Job 이름
        """
        detail = self.sm_client.describe_model_package(
            ModelPackageName=model_package_arn
        )
        customer_metadata = detail.get("CustomerMetadataProperties", {})

        model_data_url = (
            detail.get("InferenceSpecification", {})
            .get("Containers", [{}])[0]
            .get("ModelDataUrl", "")
        )

        return {
            "model_package_arn": model_package_arn,
            "model_artifact_s3": model_data_url,
            "dataset_s3_path": customer_metadata.get("dataset_s3_path", "N/A"),
            "training_job_name": customer_metadata.get("training_job_name", "N/A"),
            "creation_time": str(detail.get("CreationTime", "")),
            "approval_status": detail.get("ModelApprovalStatus", ""),
        }


class ABTestDeployer:
    """A/B 테스트 배포 관리"""

    def __init__(self, region: str = AWS_REGION):
        if not HAS_BOTO3:
            raise ImportError("boto3가 필요합니다.")
        self.sm_client = boto3.client("sagemaker", region_name=region)
        self.region = region

    def deploy_ab_test(
        self,
        champion_model_arn: str,
        challenger_model_arn: str,
        endpoint_name: str = "oliveyoung-recommendation-ab",
        champion_weight: int = None,
        challenger_weight: int = None,
    ) -> dict:
        """
        A/B 테스트 엔드포인트 생성
        - Champion(기존 모델): 80% 트래픽
        - Challenger(신규 모델): 20% 트래픽
        """
        champion_weight = champion_weight or AB_TEST_CONFIG["traffic_split"]["champion"]
        challenger_weight = challenger_weight or AB_TEST_CONFIG["traffic_split"]["challenger"]

        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

        # Champion 모델 설정
        champion_model_name = f"champion-{timestamp}"
        self._create_model_from_package(champion_model_arn, champion_model_name)

        # Challenger 모델 설정
        challenger_model_name = f"challenger-{timestamp}"
        self._create_model_from_package(challenger_model_arn, challenger_model_name)

        # 엔드포인트 구성 (다중 변형)
        endpoint_config_name = f"{endpoint_name}-config-{timestamp}"
        self.sm_client.create_endpoint_config(
            EndpointConfigName=endpoint_config_name,
            ProductionVariants=[
                {
                    "VariantName": "champion",
                    "ModelName": champion_model_name,
                    "InstanceType": INFERENCE_INSTANCE_TYPE,
                    "InitialInstanceCount": INFERENCE_INSTANCE_COUNT,
                    "InitialVariantWeight": champion_weight,
                },
                {
                    "VariantName": "challenger",
                    "ModelName": challenger_model_name,
                    "InstanceType": INFERENCE_INSTANCE_TYPE,
                    "InitialInstanceCount": INFERENCE_INSTANCE_COUNT,
                    "InitialVariantWeight": challenger_weight,
                },
            ],
        )

        # 엔드포인트 생성/업데이트
        try:
            self.sm_client.describe_endpoint(EndpointName=endpoint_name)
            # 이미 존재하면 업데이트
            self.sm_client.update_endpoint(
                EndpointName=endpoint_name,
                EndpointConfigName=endpoint_config_name,
            )
            action = "updated"
        except self.sm_client.exceptions.ClientError:
            # 없으면 새로 생성
            self.sm_client.create_endpoint(
                EndpointName=endpoint_name,
                EndpointConfigName=endpoint_config_name,
            )
            action = "created"

        result = {
            "endpoint_name": endpoint_name,
            "action": action,
            "champion_model": champion_model_arn,
            "challenger_model": challenger_model_arn,
            "traffic_split": {
                "champion": champion_weight,
                "challenger": challenger_weight,
            },
        }
        logger.info(f"A/B 테스트 엔드포인트 {action}: {result}")
        return result

    def _create_model_from_package(self, model_package_arn: str, model_name: str):
        """모델 패키지에서 SageMaker Model 생성"""
        self.sm_client.create_model(
            ModelName=model_name,
            PrimaryContainer={
                "ModelPackageName": model_package_arn,
            },
            ExecutionRoleArn=SAGEMAKER_ROLE_ARN,
        )

    def promote_challenger(self, endpoint_name: str = "oliveyoung-recommendation-ab"):
        """Challenger를 100% 트래픽으로 승격"""
        self.sm_client.update_endpoint_weights_and_capacities(
            EndpointName=endpoint_name,
            DesiredWeightsAndCapacities=[
                {"VariantName": "champion", "DesiredWeight": 0},
                {"VariantName": "challenger", "DesiredWeight": 100},
            ],
        )
        logger.info(f"Challenger 승격 완료 (100% 트래픽)")

    def rollback_to_champion(self, endpoint_name: str = "oliveyoung-recommendation-ab"):
        """Champion으로 롤백 (100% 트래픽)"""
        self.sm_client.update_endpoint_weights_and_capacities(
            EndpointName=endpoint_name,
            DesiredWeightsAndCapacities=[
                {"VariantName": "champion", "DesiredWeight": 100},
                {"VariantName": "challenger", "DesiredWeight": 0},
            ],
        )
        logger.info(f"Champion 롤백 완료 (100% 트래픽)")
