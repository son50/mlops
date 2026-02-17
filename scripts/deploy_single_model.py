# scripts/deploy_single_model.py (새 파일 생성)
import boto3
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import SAGEMAKER_ROLE_ARN, INFERENCE_INSTANCE_TYPE, AWS_REGION

sm_client = boto3.client("sagemaker", region_name=AWS_REGION)

# 승인된 최신 모델 가져오기
response = sm_client.list_model_packages(
    ModelPackageGroupName="oliveyoung-recommendation-models",
    ModelApprovalStatus="Approved",
    SortBy="CreationTime",
    SortOrder="Descending",
    MaxResults=1,
)

if not response.get("ModelPackageSummaryList"):
    print("승인된 모델이 없습니다!")
    sys.exit(1)

model_package_arn = response["ModelPackageSummaryList"][0]["ModelPackageArn"]
print(f"배포할 모델: {model_package_arn}")

# SageMaker Model 생성
model_name = f"oliveyoung-recommendation-{datetime.now().strftime('%Y%m%d%H%M%S')}"
sm_client.create_model(
    ModelName=model_name,
    PrimaryContainer={"ModelPackageName": model_package_arn},
    ExecutionRoleArn=SAGEMAKER_ROLE_ARN,
)

# Endpoint Config 생성
endpoint_config_name = f"{model_name}-config"
sm_client.create_endpoint_config(
    EndpointConfigName=endpoint_config_name,
    ProductionVariants=[{
        "VariantName": "AllTraffic",
        "ModelName": model_name,
        "InstanceType": INFERENCE_INSTANCE_TYPE,
        "InitialInstanceCount": 1,
        "InitialVariantWeight": 1,
    }],
)

# Endpoint 생성
endpoint_name = "oliveyoung-recommendation-single"
sm_client.create_endpoint(
    EndpointName=endpoint_name,
    EndpointConfigName=endpoint_config_name,
)

print(f"엔드포인트 생성 시작: {endpoint_name}")
print("약 5-10분 소요됩니다. 상태는 SageMaker 콘솔에서 확인하세요.")