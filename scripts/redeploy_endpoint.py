#!/usr/bin/env python
"""
model.tar.gz 재패키징 + SageMaker Endpoint 재배포

기존 model.tar.gz에 inference.py가 빠져있어서 엔드포인트 서빙 실패.
이 스크립트가 하는 일:
1. S3에서 기존 model.tar.gz 다운로드
2. inference.py(서빙 스크립트) 추가하여 재패키징
3. S3에 재업로드
4. 기존 엔드포인트/설정/모델 정리
5. 새 엔드포인트 생성
"""

import os
import sys
import tarfile
import tempfile
import shutil
import boto3
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    SAGEMAKER_ROLE_ARN,
    INFERENCE_INSTANCE_TYPE,
    AWS_REGION,
    MODEL_PACKAGE_GROUP_NAME,
)

# ============================================================
# 설정
# ============================================================
ENDPOINT_NAME = "oliveyoung-recommendation-single"
INFERENCE_SCRIPT_PATH = str(Path(__file__).parent.parent / "src" / "inference" / "sagemaker_serve.py")


def get_model_data_url(sm_client):
    """승인된 최신 모델의 S3 경로 가져오기"""
    response = sm_client.list_model_packages(
        ModelPackageGroupName=MODEL_PACKAGE_GROUP_NAME,
        ModelApprovalStatus="Approved",
        SortBy="CreationTime",
        SortOrder="Descending",
        MaxResults=1,
    )
    packages = response.get("ModelPackageSummaryList", [])
    if not packages:
        print("ERROR: 승인된 모델이 없습니다!")
        sys.exit(1)

    model_package_arn = packages[0]["ModelPackageArn"]
    detail = sm_client.describe_model_package(ModelPackageName=model_package_arn)
    model_data_url = (
        detail.get("InferenceSpecification", {})
        .get("Containers", [{}])[0]
        .get("ModelDataUrl", "")
    )
    print(f"모델 패키지: {model_package_arn}")
    print(f"모델 아티팩트: {model_data_url}")
    return model_data_url, model_package_arn


def repackage_model(s3_client, model_data_url):
    """model.tar.gz에 inference.py 추가하여 재패키징"""
    # S3 경로 파싱
    bucket = model_data_url.replace("s3://", "").split("/")[0]
    key = "/".join(model_data_url.replace("s3://", "").split("/")[1:])

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. 기존 model.tar.gz 다운로드
        local_tar = os.path.join(tmpdir, "model.tar.gz")
        print(f"다운로드: s3://{bucket}/{key}")
        s3_client.download_file(bucket, key, local_tar)

        # 2. 압축 해제
        extract_dir = os.path.join(tmpdir, "extracted")
        os.makedirs(extract_dir)
        with tarfile.open(local_tar, "r:gz") as tar:
            tar.extractall(extract_dir)

        print(f"기존 파일: {os.listdir(extract_dir)}")

        # 3. inference.py 복사
        shutil.copy(INFERENCE_SCRIPT_PATH, os.path.join(extract_dir, "inference.py"))
        print(f"inference.py 추가 완료")
        print(f"재패키징 파일: {os.listdir(extract_dir)}")

        # 4. 재패키징
        new_tar = os.path.join(tmpdir, "model_repackaged.tar.gz")
        with tarfile.open(new_tar, "w:gz") as tar:
            for fname in os.listdir(extract_dir):
                tar.add(os.path.join(extract_dir, fname), arcname=fname)

        # 5. S3 업로드 (같은 경로에 덮어쓰기)
        print(f"업로드: s3://{bucket}/{key}")
        s3_client.upload_file(new_tar, bucket, key)

    print("재패키징 완료!")
    return model_data_url


def cleanup_old_endpoint(sm_client):
    """기존 엔드포인트/설정/모델 정리"""
    # 엔드포인트 삭제
    try:
        sm_client.describe_endpoint(EndpointName=ENDPOINT_NAME)
        print(f"기존 엔드포인트 삭제: {ENDPOINT_NAME}")
        sm_client.delete_endpoint(EndpointName=ENDPOINT_NAME)

        # 삭제 완료 대기
        import time
        print("엔드포인트 삭제 대기중...")
        while True:
            try:
                sm_client.describe_endpoint(EndpointName=ENDPOINT_NAME)
                time.sleep(10)
            except sm_client.exceptions.ClientError:
                break
        print("엔드포인트 삭제 완료")
    except sm_client.exceptions.ClientError:
        print("기존 엔드포인트 없음 (스킵)")

    # 관련 엔드포인트 설정 삭제
    try:
        configs = sm_client.list_endpoint_configs(
            SortBy="CreationTime",
            SortOrder="Descending",
            MaxResults=10,
            NameContains="oliveyoung-recommendation",
        )
        for config in configs.get("EndpointConfigs", []):
            try:
                sm_client.delete_endpoint_config(
                    EndpointConfigName=config["EndpointConfigName"]
                )
                print(f"엔드포인트 설정 삭제: {config['EndpointConfigName']}")
            except Exception:
                pass
    except Exception:
        pass

    # 관련 모델 삭제
    try:
        models = sm_client.list_models(
            SortBy="CreationTime",
            SortOrder="Descending",
            MaxResults=10,
            NameContains="oliveyoung-recommendation",
        )
        for model in models.get("Models", []):
            try:
                sm_client.delete_model(ModelName=model["ModelName"])
                print(f"모델 삭제: {model['ModelName']}")
            except Exception:
                pass
    except Exception:
        pass


def deploy_endpoint(sm_client, model_package_arn):
    """새 엔드포인트 생성"""
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

    # SageMaker Model 생성
    model_name = f"oy-rec-{timestamp}"
    sm_client.create_model(
        ModelName=model_name,
        PrimaryContainer={"ModelPackageName": model_package_arn},
        ExecutionRoleArn=SAGEMAKER_ROLE_ARN,
    )
    print(f"모델 생성: {model_name}")

    # Endpoint Config 생성
    config_name = f"{model_name}-config"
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

    # Endpoint 생성
    sm_client.create_endpoint(
        EndpointName=ENDPOINT_NAME,
        EndpointConfigName=config_name,
    )
    print(f"엔드포인트 생성 시작: {ENDPOINT_NAME}")
    print("약 5-10분 소요됩니다.")


def main():
    sm_client = boto3.client("sagemaker", region_name=AWS_REGION)
    s3_client = boto3.client("s3", region_name=AWS_REGION)

    print("=" * 60)
    print("SageMaker Endpoint 재배포 (inference.py 포함)")
    print("=" * 60)

    # 1. 모델 정보 가져오기
    print("\n[1/4] 모델 정보 조회")
    model_data_url, model_package_arn = get_model_data_url(sm_client)

    # 2. 재패키징
    print("\n[2/4] model.tar.gz 재패키징 (inference.py 추가)")
    repackage_model(s3_client, model_data_url)

    # 3. 기존 리소스 정리
    print("\n[3/4] 기존 엔드포인트 정리")
    cleanup_old_endpoint(sm_client)

    # 4. 새 엔드포인트 생성
    print("\n[4/4] 새 엔드포인트 생성")
    deploy_endpoint(sm_client, model_package_arn)

    print("\n" + "=" * 60)
    print("완료! SageMaker 콘솔에서 엔드포인트 상태를 확인하세요.")
    print(f"엔드포인트 이름: {ENDPOINT_NAME}")
    print("=" * 60)


if __name__ == "__main__":
    main()