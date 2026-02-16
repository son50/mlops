#!/usr/bin/env python
"""
모델 수동 승인/거부 스크립트
엔지니어가 성능 지표를 확인하고 PendingManualApproval → Approved/Rejected 변경

사용법:
    # 대기중인 모델 목록 조회
    python scripts/approve_model.py --action list

    # 모델 승인
    python scripts/approve_model.py --action approve --arn <model_package_arn> --reason "AUC 0.85 확인"

    # 모델 거부
    python scripts/approve_model.py --action reject --arn <model_package_arn> --reason "AUC 0.50 미달"

    # 추적성 정보 조회
    python scripts/approve_model.py --action lineage --arn <model_package_arn>

    # A/B 테스트 배포
    python scripts/approve_model.py --action ab-deploy --champion-arn <arn> --challenger-arn <arn>
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import MODEL_PACKAGE_GROUP_NAME


def main():
    parser = argparse.ArgumentParser(description="모델 수동 승인/거부 관리")
    parser.add_argument("--action",
                        choices=["list", "approve", "reject", "lineage", "ab-deploy", "promote", "rollback"],
                        required=True)
    parser.add_argument("--arn", type=str, default=None, help="모델 패키지 ARN")
    parser.add_argument("--reason", type=str, default="", help="승인/거부 사유")
    parser.add_argument("--champion-arn", type=str, default=None, help="Champion 모델 ARN")
    parser.add_argument("--challenger-arn", type=str, default=None, help="Challenger 모델 ARN")
    parser.add_argument("--endpoint-name", type=str, default="oliveyoung-recommendation-ab")
    args = parser.parse_args()

    from src.pipeline.register_model import ModelRegistryManager, ABTestDeployer

    if args.action == "list":
        manager = ModelRegistryManager()
        models = manager.list_pending_models()

        if not models:
            print("대기중인 모델이 없습니다.")
            return

        print(f"\n=== PendingManualApproval 모델 목록 ({len(models)}개) ===\n")
        for i, m in enumerate(models, 1):
            print(f"[{i}] ARN: {m['model_package_arn']}")
            print(f"    버전: {m['model_package_version']}")
            print(f"    생성일: {m['creation_time']}")
            print(f"    데이터셋: {m['dataset_s3_path']}")
            print(f"    학습 Job: {m['training_job_name']}")
            if m.get("metrics"):
                print(f"    성능 지표:")
                for k, v in m["metrics"].items():
                    val = v.get("value", v) if isinstance(v, dict) else v
                    print(f"      - {k}: {val}")
            print()

    elif args.action == "approve":
        if not args.arn:
            print("ERROR: --arn 필요")
            return
        manager = ModelRegistryManager()
        result = manager.approve_model(args.arn, args.reason)
        print(f"모델 승인 완료: {json.dumps(result, indent=2)}")

    elif args.action == "reject":
        if not args.arn:
            print("ERROR: --arn 필요")
            return
        manager = ModelRegistryManager()
        result = manager.reject_model(args.arn, args.reason)
        print(f"모델 거부 완료: {json.dumps(result, indent=2)}")

    elif args.action == "lineage":
        if not args.arn:
            print("ERROR: --arn 필요")
            return
        manager = ModelRegistryManager()
        lineage = manager.get_lineage(args.arn)
        print(f"\n=== 모델 추적성 정보 ===")
        print(json.dumps(lineage, indent=2, ensure_ascii=False))

    elif args.action == "ab-deploy":
        if not args.champion_arn or not args.challenger_arn:
            print("ERROR: --champion-arn, --challenger-arn 필요")
            return
        deployer = ABTestDeployer()
        result = deployer.deploy_ab_test(
            champion_model_arn=args.champion_arn,
            challenger_model_arn=args.challenger_arn,
            endpoint_name=args.endpoint_name,
        )
        print(f"A/B 테스트 배포 완료: {json.dumps(result, indent=2)}")

    elif args.action == "promote":
        deployer = ABTestDeployer()
        deployer.promote_challenger(endpoint_name=args.endpoint_name)
        print("Challenger → Champion 승격 완료 (100% 트래픽)")

    elif args.action == "rollback":
        deployer = ABTestDeployer()
        deployer.rollback_to_champion(endpoint_name=args.endpoint_name)
        print("롤백 완료 (100% 트래픽)")


if __name__ == "__main__":
    main()
