#!/usr/bin/env python
"""
SageMaker Endpoint 재배포 v2

핵심: ModelPackageName 대신 Image URI + ModelDataUrl 직접 지정
ModelPackage 기반은 inference.py를 인식 못하는 문제 해결
"""

import sys
import time
import boto3
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    SAGEMAKER_ROLE_ARN,
    INFERENCE_INSTANCE_TYPE,
    AWS_REGION,
)

ENDPOINT_NAME = "oliveyoung-recommendation-single"

# 재패키징된 model.tar.gz S3 경로 (redeploy_endpoint.py에서 업로드한 경로)
MODEL_DATA_URL = "s3://oy-mlops/recommendation-model/pipelines-ovcif5hhigdf-TrainModel-lIkQG8pLj4/output/model.tar.gz"

# SKLearn 1.2-1 컨테이너 이미지 (ap-northeast-2)
SKLEARN_IMAGE_URI = f"366743142698.dkr.ecr.{AWS_REGION}.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3"


def cleanup(sm_client):
    """기존 엔드포인트 정리"""
    try:
        sm_client.describe_endpoint(EndpointName=ENDPOINT_NAME)
        print(f"엔드포인트 삭제: {ENDPOINT_NAME}")
        sm_client.delete_endpoint(EndpointName=ENDPOINT_NAME)
        print("삭제 대기중...")
        while True:
            try:
                sm_client.describe_endpoint(EndpointName=ENDPOINT_NAME)
                time.sleep(10)
            except sm_client.exceptions.ClientError:
                break
        print("삭제 완료")
    except sm_client.exceptions.ClientError:
        print("기존 엔드포인트 없음 (스킵)")

    for prefix in ["oy-rec-"]:
        try:
            models = sm_client.list_models(NameContains=prefix, MaxResults=10)
            for m in models.get("Models", []):
                try:
                    sm_client.delete_model(ModelName=m["ModelName"])
                    print(f"모델 삭제: {m['ModelName']}")
                except Exception:
                    pass
        except Exception:
            pass
        try:
            configs = sm_client.list_endpoint_configs(NameContains=prefix, MaxResults=10)
            for c in configs.get("EndpointConfigs", []):
                try:
                    sm_client.delete_endpoint_config(EndpointConfigName=c["EndpointConfigName"])
                    print(f"설정 삭제: {c['EndpointConfigName']}")
                except Exception:
                    pass
        except Exception:
            pass


def deploy(sm_client):
    """Image URI + ModelDataUrl 직접 지정 방식으로 배포"""
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    model_name = f"oy-rec-{timestamp}"
    config_name = f"{model_name}-config"

    # ★ 핵심: ModelPackageName 대신 Image + ModelDataUrl + Environment 직접 지정
    sm_client.create_model(
        ModelName=model_name,
        PrimaryContainer={
            "Image": SKLEARN_IMAGE_URI,
            "ModelDataUrl": MODEL_DATA_URL,
            "Environment": {
                "SAGEMAKER_PROGRAM": "inference.py",
                "SAGEMAKER_SUBMIT_DIRECTORY": MODEL_DATA_URL,
            },
        },
        ExecutionRoleArn=SAGEMAKER_ROLE_ARN,
    )
    print(f"모델 생성: {model_name}")
    print(f"  Image: {SKLEARN_IMAGE_URI}")
    print(f"  ModelData: {MODEL_DATA_URL}")
    print(f"  SAGEMAKER_PROGRAM: inference.py")

    sm_client.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[{
            "VariantName": "AllTraffic",
            "ModelName": model_name,
            "InstanceType": INFERENCE_INSTANCE_TYPE,
            "InitialInstanceCount": 1,
            "InitialVariantWeight": 1,
        }],
    )
    print(f"엔드포인트 설정: {config_name}")

    sm_client.create_endpoint(
        EndpointName=ENDPOINT_NAME,
        EndpointConfigName=config_name,
    )
    print(f"엔드포인트 생성 시작: {ENDPOINT_NAME}")
    print("약 5-10분 소요됩니다.")


def main():
    sm_client = boto3.client("sagemaker", region_name=AWS_REGION)

    print("=" * 60)
    print("SageMaker Endpoint 재배포 v2")
    print("(Image URI + ModelDataUrl 직접 지정)")
    print("=" * 60)
    print(f"\nmodel.tar.gz: {MODEL_DATA_URL}")
    print(f"Image: {SKLEARN_IMAGE_URI}")
    print(f"Endpoint: {ENDPOINT_NAME}\n")

    print("[1/2] 기존 리소스 정리")
    cleanup(sm_client)

    print("\n[2/2] 새 엔드포인트 생성")
    deploy(sm_client)

    print("\n" + "=" * 60)
    print(f"엔드포인트: {ENDPOINT_NAME}")
    print("SageMaker 콘솔에서 InService 상태 확인 후 사용하세요.")
    print("=" * 60)


if __name__ == "__main__":
    main()