# 아키텍처 변경 요약: Bedrock + OpenSearch + Glue/Spark

## 변경 전 → 후 비교

| 구분 | 기존 | 변경 후 |
|------|------|---------|
| **인스트럭션 파싱** | 키워드 매칭 (정규식) | Bedrock Claude LLM 파싱 |
| **상품 검색** | Pandas DataFrame 필터링 | OpenSearch 하이브리드 검색 (BM25 + kNN) |
| **추천 랭킹** | joblib ML 모델 (`predict_proba`) | Bedrock Claude 리랭킹 + 추천 근거 생성 |
| **리뷰 통계** | CSV 파일 로드 | OpenSearch Aggregation 집계 |
| **사용자 프로필** | CSV 파일 로드 | OpenSearch 문서 조회 |
| **데이터 전처리** | Pandas (단일 프로세스) | AWS Glue + Spark (분산 처리) |
| **데이터 형식** | CSV | Parquet (학습) + OpenSearch 인덱스 (서빙) |

## 새 파일 구조

```
oliveyoung-mlops/
├── config.py                                    # ★ Bedrock/OpenSearch/Glue 설정 추가
├── requirements.txt                             # ★ opensearch-py, requests-aws4auth 추가
├── src/
│   ├── inference/
│   │   ├── recommend.py                         # ★ 핵심 변경: Bedrock + OpenSearch 추천 엔진
│   │   └── _keyword_parser.py                   # 폴백용 키워드 파서 (기존 로직 분리)
│   ├── pipeline/
│   │   ├── glue_preprocess_job.py               # ★ 신규: Glue/Spark 전처리 Job
│   │   ├── glue_job_manager.py                  # ★ 신규: Glue Job 관리 (생성/실행/모니터링)
│   │   ├── sagemaker_pipeline.py                # (기존 유지 - 학습 파이프라인)
│   │   └── register_model.py                    # (기존 유지)
│   └── serving/
│       └── api.py                               # ★ 업데이트: Bedrock+OpenSearch 엔진 연동
```

## 추천 흐름 (새 아키텍처)

```
사용자: "나는 쿨톤이야 틴트 추천해줘"
         │
         ▼
┌─── FastAPI /chat ──────────────────────────────────────────┐
│                                                             │
│  1. Bedrock Claude → 인스트럭션 파싱                         │
│     {"personal_color": "여름 쿨톤", "category": "틴트"}     │
│                                                             │
│  2. Bedrock Titan → 쿼리 임베딩 생성 (1024dim 벡터)         │
│                                                             │
│  3. OpenSearch → 하이브리드 검색 (BM25 + kNN)               │
│     후보 상품 50개 반환                                      │
│                                                             │
│  4. OpenSearch → 리뷰 통계 집계 (Aggregation)               │
│     평균 평점, 긍정률, 대표 리뷰                             │
│                                                             │
│  5. Bedrock Claude → 최종 리랭킹 + 추천 근거 생성           │
│     상위 3개 상품 선정 + 자연어 추천 이유                    │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## 데이터 파이프라인 (Glue + Spark)

```
S3 (운영 DB 덤프 CSV)
         │
         ▼
┌─── AWS Glue Job (Spark 분산 처리) ─────────────────────────┐
│                                                             │
│  1. S3에서 원본 CSV 로드 (Spark DataFrame)                  │
│  2. 리뷰 통계 분산 집계 (groupBy + agg)                     │
│  3. 인터랙션 데이터셋 구축 (긍정/부정 샘플링)               │
│  4. 피처 엔지니어링 (Spark UDF + broadcast join)            │
│  5. OpenSearch 분산 벌크 인덱싱 (foreachPartition)          │
│  6. 학습 데이터 S3 Parquet 저장                             │
│                                                             │
│  Worker: G.1X ~ G.8X (트래픽 규모에 따라 스케일링)          │
│  오토스케일링 + Job Bookmark (증분 처리)                     │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## 배포 순서

```bash
# 1. OpenSearch 인덱스 생성
python -m src.pipeline.glue_job_manager --action init-opensearch

# 2. Glue Job 생성
python -m src.pipeline.glue_job_manager --action create

# 3. Glue Job 실행 (데이터 전처리 + OpenSearch 인덱싱)
python -m src.pipeline.glue_job_manager --action run --wait

# 4.  SageMaker Pipeline 실행 (학습 → 평가 → 모델 등록)
python scripts/run_pipeline.py --action run

# 5. 파이프라인 상태 확인
python scripts/run_pipeline.py --action status
```

## 대용량 트래픽 대응 포인트

| 컴포넌트 | 대용량 대응 전략 |
|----------|-----------------|
| **OpenSearch** | 샤드 5-10개, 레플리카 2개, 커넥션 풀 50개 |
| **Bedrock** | adaptive retry, 타임아웃 60s, 커넥션 풀 50개 |
| **Glue/Spark** | G.1X-G.8X 워커, 오토스케일링, 증분 처리 |
| **API** | 비동기 FastAPI, Bedrock/OpenSearch 폴백 전략 |
| **검색** | 하이브리드 검색 (BM25 + kNN), 한국어 nori 분석기 |
