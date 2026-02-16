"""
SageMaker Pipeline 정의
올리브영 추천 모델 MLOps 파이프라인

파이프라인 흐름:
1. S3DataSync Step     : 운영 S3 → 학습용 S3 주간 데이터 동기화
2. Preprocessing Step  : 데이터 전처리 및 피처 엔지니어링
3. Training Step       : 모델 학습 (RandomForest)
4. Evaluation Step     : 모델 평가 (AUC, F1 등)
5. Condition Step      : 성능 기준 통과 여부 판단
6. Register Step       : 모델 레지스트리 등록 (PendingManualApproval)
7. (수동 승인 후) Deploy Step : A/B 테스트 배포
"""

import os
import json
import logging
from pathlib import Path

import boto3
import sagemaker
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import (
    ProcessingStep,
    TrainingStep,
)
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.parameters import (
    ParameterString,
    ParameterFloat,
    ParameterInteger,
)
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.functions import JsonGet

from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.model_metrics import MetricsSource, ModelMetrics

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import (
    AWS_REGION,
    SAGEMAKER_ROLE_ARN,
    S3_BUCKET_OPERATIONAL,
    S3_PREFIX_OPERATIONAL,
    S3_BUCKET_TRAINING,
    S3_PREFIX_TRAINING,
    S3_PREFIX_RAW,
    S3_PREFIX_PROCESSED,
    S3_BUCKET_MODEL,
    S3_PREFIX_MODEL,
    PIPELINE_NAME,
    MODEL_PACKAGE_GROUP_NAME,
    MODEL_APPROVAL_STATUS,
    TRAINING_INSTANCE_TYPE,
    TRAINING_INSTANCE_COUNT,
    INFERENCE_INSTANCE_TYPE,
    INFERENCE_INSTANCE_COUNT,
    MIN_AUC_SCORE,
    MIN_F1_SCORE,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_pipeline(
    role: str = None,
    pipeline_name: str = None,
    region: str = None,
) -> Pipeline:
    """
    SageMaker Pipeline 생성

    Parameters
    ----------
    role : str
        SageMaker 실행 역할 ARN
    pipeline_name : str
        파이프라인 이름
    region : str
        AWS 리전
    """
    role = role or SAGEMAKER_ROLE_ARN
    pipeline_name = pipeline_name or PIPELINE_NAME
    region = region or AWS_REGION

    sagemaker_session = sagemaker.Session(
        boto_session=boto3.Session(region_name=region)
    )
    default_bucket = sagemaker_session.default_bucket()

    # ============================================================
    # 1. 파이프라인 파라미터 정의
    # ============================================================
    processing_instance_type = ParameterString(
        name="ProcessingInstanceType", default_value="ml.m5.large"
    )
    training_instance_type = ParameterString(
        name="TrainingInstanceType", default_value=TRAINING_INSTANCE_TYPE
    )
    model_approval_status = ParameterString(
        name="ModelApprovalStatus", default_value=MODEL_APPROVAL_STATUS
    )
    # ############ [수정 가능] 입력 데이터 S3 경로 ############
    input_data_s3_uri = ParameterString(
        name="InputDataS3Uri",
        default_value=f"s3://{S3_BUCKET_TRAINING}/{S3_PREFIX_RAW}",  # ############ 본인 S3 경로로 변경 ############
    )
    min_auc_threshold = ParameterFloat(
        name="MinAUCThreshold", default_value=MIN_AUC_SCORE
    )
    n_estimators = ParameterInteger(
        name="NEstimators", default_value=100
    )
    max_depth = ParameterInteger(
        name="MaxDepth", default_value=8
    )

    # ============================================================
    # 2. S3 데이터 동기화 Step (Processing)
    # ============================================================
    s3_sync_processor = SKLearnProcessor(
        framework_version="1.2-1",
        role=role,
        instance_type="ml.m5.large",
        instance_count=1,
        sagemaker_session=sagemaker_session,
    )

    step_s3_sync = ProcessingStep(
        name="S3DataSync",
        processor=s3_sync_processor,
        code="src/data/s3_sync.py",
        job_arguments=[
            "--source-bucket", S3_BUCKET_OPERATIONAL,
            "--source-prefix", S3_PREFIX_OPERATIONAL,
            "--target-bucket", S3_BUCKET_TRAINING,
            "--target-prefix", S3_PREFIX_RAW,
            "--output-dir", "/opt/ml/processing/output",
        ],
        outputs=[
            ProcessingOutput(
                output_name="sync_manifest",
                source="/opt/ml/processing/output",
                destination=f"s3://{S3_BUCKET_TRAINING}/{S3_PREFIX_TRAINING}sync_manifests/",
            )
        ],
    )

    # ============================================================
    # 3. 전처리 Step (Processing)
    # ============================================================
    preprocessing_processor = SKLearnProcessor(
        framework_version="1.2-1",
        role=role,
        instance_type=processing_instance_type,
        instance_count=1,
        sagemaker_session=sagemaker_session,
    )

    step_preprocess = ProcessingStep(
        name="Preprocessing",
        processor=preprocessing_processor,
        code="src/data/preprocessing.py",
        job_arguments=[
            "--input-dir", "/opt/ml/processing/input",
            "--output-dir", "/opt/ml/processing/output",
        ],
        inputs=[
            ProcessingInput(
                source=input_data_s3_uri,
                destination="/opt/ml/processing/input",
                input_name="raw_data",
            )
        ],
        outputs=[
            ProcessingOutput(
                output_name="processed_data",
                source="/opt/ml/processing/output",
                destination=f"s3://{S3_BUCKET_TRAINING}/{S3_PREFIX_PROCESSED}",
            )
        ],
        depends_on=[step_s3_sync],
    )

    # ============================================================
    # 4. 학습 Step (Training)
    # ============================================================
    sklearn_estimator = SKLearn(
        entry_point="src/training/train.py",
        framework_version="1.2-1",
        role=role,
        instance_type=training_instance_type,
        instance_count=TRAINING_INSTANCE_COUNT,
        hyperparameters={
            "model-type": "random_forest",
            "n-estimators": n_estimators,
            "max-depth": max_depth,
        },
        sagemaker_session=sagemaker_session,
        output_path=f"s3://{S3_BUCKET_MODEL}/{S3_PREFIX_MODEL}",
    )

    step_train = TrainingStep(
        name="TrainModel",
        estimator=sklearn_estimator,
        inputs={
            "train": sagemaker.inputs.TrainingInput(
                s3_data=step_preprocess.properties.ProcessingOutputConfig.Outputs[
                    "processed_data"
                ].S3Output.S3Uri,
                content_type="text/csv",
            )
        },
    )

    # ============================================================
    # 5. 평가 Step (Processing)
    # ============================================================
    evaluation_processor = SKLearnProcessor(
        framework_version="1.2-1",
        role=role,
        instance_type="ml.m5.large",
        instance_count=1,
        sagemaker_session=sagemaker_session,
    )

    # 평가 결과를 파이프라인에서 참조하기 위한 PropertyFile
    evaluation_report = PropertyFile(
        name="EvaluationReport",
        output_name="evaluation",
        path="evaluation.json",
    )

    # 데이터셋·모델 S3 경로 (추적성)
    dataset_s3_path = f"s3://{S3_BUCKET_TRAINING}/{S3_PREFIX_PROCESSED}"
    model_s3_path = step_train.properties.ModelArtifacts.S3ModelArtifacts

    step_evaluate = ProcessingStep(
        name="EvaluateModel",
        processor=evaluation_processor,
        code="src/training/evaluate.py",
        job_arguments=[
            "--test-dir", "/opt/ml/processing/test",
            "--model-dir", "/opt/ml/processing/model",
            "--output-dir", "/opt/ml/processing/evaluation",
            "--dataset-s3-path", dataset_s3_path,
        ],
        inputs=[
            ProcessingInput(
                source=step_preprocess.properties.ProcessingOutputConfig.Outputs[
                    "processed_data"
                ].S3Output.S3Uri,
                destination="/opt/ml/processing/test",
                input_name="test_data",
            ),
            ProcessingInput(
                source=step_train.properties.ModelArtifacts.S3ModelArtifacts,
                destination="/opt/ml/processing/model",
                input_name="model_artifact",
            ),
        ],
        outputs=[
            ProcessingOutput(
                output_name="evaluation",
                source="/opt/ml/processing/evaluation",
                destination=f"s3://{S3_BUCKET_MODEL}/{S3_PREFIX_MODEL}evaluation/",
            )
        ],
        property_files=[evaluation_report],
    )

    # ============================================================
    # 6. 모델 레지스트리 등록 Step
    #    ★ PendingManualApproval 상태로 등록
    #    ★ 모델 아티팩트 + 데이터셋 S3 경로 연결 (추적성)
    # ============================================================
    model_metrics = ModelMetrics(
        model_statistics=MetricsSource(
            s3_uri=f"s3://{S3_BUCKET_MODEL}/{S3_PREFIX_MODEL}evaluation/evaluation.json",
            content_type="application/json",
        )
    )

    step_register = RegisterModel(
        name="RegisterModel",
        estimator=sklearn_estimator,
        model_data=step_train.properties.ModelArtifacts.S3ModelArtifacts,
        content_types=["application/json"],
        response_types=["application/json"],
        inference_instances=[INFERENCE_INSTANCE_TYPE, "ml.m5.xlarge"],
        transform_instances=[INFERENCE_INSTANCE_TYPE],
        model_package_group_name=MODEL_PACKAGE_GROUP_NAME,
        approval_status=model_approval_status,  # ★ PendingManualApproval
        model_metrics=model_metrics,
        # ★ 고객 메타데이터에 데이터셋 경로 기록 → 추적성 확보
        customer_metadata_properties={
            "dataset_s3_path": dataset_s3_path,
            "training_job_name": step_train.properties.TrainingJobName,
        },
    )

    # ============================================================
    # 7. 조건 Step (Quality Gate)
    #    AUC가 임계값 이상이면 모델 등록, 아니면 스킵
    # ============================================================
    cond_auc_threshold = ConditionGreaterThanOrEqualTo(
        left=JsonGet(
            step_name=step_evaluate.name,
            property_file=evaluation_report,
            json_path="recommendation_metrics.auc.value",
        ),
        right=min_auc_threshold,
    )

    step_condition = ConditionStep(
        name="CheckModelQuality",
        conditions=[cond_auc_threshold],
        if_steps=[step_register],     # AUC >= 임계값 → 모델 등록
        else_steps=[],                # AUC < 임계값 → 등록 스킵 (파이프라인 종료)
    )

    # ============================================================
    # 8. 파이프라인 조립
    # ============================================================
    pipeline = Pipeline(
        name=pipeline_name,
        parameters=[
            processing_instance_type,
            training_instance_type,
            model_approval_status,
            input_data_s3_uri,
            min_auc_threshold,
            n_estimators,
            max_depth,
        ],
        steps=[
            step_s3_sync,
            step_preprocess,
            step_train,
            step_evaluate,
            step_condition,
        ],
        sagemaker_session=sagemaker_session,
    )

    logger.info(f"파이프라인 '{pipeline_name}' 생성 완료")
    logger.info(f"스텝: S3DataSync → Preprocessing → TrainModel → EvaluateModel → CheckModelQuality → RegisterModel")
    return pipeline


def upsert_and_run_pipeline(
    role: str = None,
    pipeline_name: str = None,
    region: str = None,
) -> dict:
    """파이프라인 생성(업데이트) 및 실행"""
    pipeline = create_pipeline(role, pipeline_name, region)

    # 파이프라인 정의 업로드 (이미 있으면 업데이트)
    pipeline.upsert(role_arn=role or SAGEMAKER_ROLE_ARN)
    logger.info(f"파이프라인 upsert 완료: {pipeline.name}")

    # 파이프라인 실행
    execution = pipeline.start()
    logger.info(f"파이프라인 실행 시작: {execution.arn}")

    return {
        "pipeline_name": pipeline.name,
        "execution_arn": execution.arn,
        "status": "Executing",
    }


if __name__ == "__main__":
    result = upsert_and_run_pipeline()
    print(json.dumps(result, indent=2))
