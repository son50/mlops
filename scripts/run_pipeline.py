#!/usr/bin/env python
"""
SageMaker Pipeline 실행 스크립트
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    SAGEMAKER_ROLE_ARN,
    PIPELINE_NAME,
    AWS_REGION,
)


def main():
    parser = argparse.ArgumentParser(description="SageMaker Pipeline 실행")
    parser.add_argument("--action", choices=["create", "run", "status", "list"],
                        default="run", help="수행할 작업")
    parser.add_argument("--execution-arn", type=str, default=None,
                        help="상태 조회 시 사용할 실행 ARN")
    args = parser.parse_args()

    if args.action in ("create", "run"):
        from src.pipeline.sagemaker_pipeline import upsert_and_run_pipeline

        print(f"=== SageMaker Pipeline 실행 ===")
        print(f"파이프라인 이름: {PIPELINE_NAME}")
        print(f"리전: {AWS_REGION}")
        print(f"역할: {SAGEMAKER_ROLE_ARN}")
        print()

        result = upsert_and_run_pipeline(
            role=SAGEMAKER_ROLE_ARN,
            pipeline_name=PIPELINE_NAME,
            region=AWS_REGION,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))

    elif args.action == "status":
        import boto3
        sm = boto3.client("sagemaker", region_name=AWS_REGION)

        if args.execution_arn:
            response = sm.describe_pipeline_execution(
                PipelineExecutionArn=args.execution_arn
            )
            print(json.dumps({
                "arn": response["PipelineExecutionArn"],
                "status": response["PipelineExecutionStatus"],
                "created": str(response.get("CreationTime", "")),
            }, indent=2))
        else:
            response = sm.list_pipeline_executions(
                PipelineName=PIPELINE_NAME,
                SortBy="CreationTime",
                SortOrder="Descending",
                MaxResults=5,
            )
            for ex in response.get("PipelineExecutionSummaries", []):
                print(f"  {ex['PipelineExecutionArn']} - {ex['PipelineExecutionStatus']}")

    elif args.action == "list":
        import boto3
        sm = boto3.client("sagemaker", region_name=AWS_REGION)
        response = sm.list_pipelines(SortBy="CreationTime", SortOrder="Descending", MaxResults=10)
        for p in response.get("PipelineSummaries", []):
            print(f"  {p['PipelineName']} - {p.get('PipelineDisplayName', '')}")


if __name__ == "__main__":
    main()
