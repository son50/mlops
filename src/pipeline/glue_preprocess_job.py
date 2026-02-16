"""
AWS Glue + Spark 전처리 Job

기존 src/data/preprocessing.py (Pandas 단일 프로세스) →
대용량 트래픽 환경 대응을 위한 Spark 분산 처리 버전

이 스크립트는 AWS Glue Job으로 실행됩니다.
- Glue Worker: G.1X ~ G.8X (트래픽 규모에 따라 스케일링)
- 입력: S3 (운영 DB 덤프 CSV)
- 출력: OpenSearch 인덱싱 + S3 Parquet (학습 데이터)

실행 방법:
1. Glue Console에서 Job 생성 후 이 스크립트를 S3에 업로드
2. 또는 glue_job_manager.py를 통해 프로그래밍 방식으로 실행
"""

import sys
import json
import logging
from datetime import datetime

from awsglue.transforms import *
from awsglue.utils import getResolvedOptions
from awsglue.context import GlueContext
from awsglue.job import Job
from pyspark.context import SparkContext
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import (
    col, when, lit, udf, count, avg, sum as spark_sum,
    broadcast, concat_ws, collect_list, first,
    monotonically_increasing_id,
)
from pyspark.sql.types import (
    FloatType, StringType, IntegerType, StructType, StructField,
)
from pyspark.ml.feature import StringIndexer
from pyspark.ml import Pipeline as SparkPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================
# Glue Job 파라미터
# ============================================================
args = getResolvedOptions(sys.argv, [
    "JOB_NAME",
    "S3_INPUT_PATH",          # s3://oy-mlops/recommendation/raw/
    "S3_OUTPUT_PATH",         # s3://oy-mlops/recommendation/processed/
    "OPENSEARCH_ENDPOINT",    # OpenSearch 도메인 엔드포인트
    "OPENSEARCH_INDEX_PRODUCTS",
    "OPENSEARCH_INDEX_REVIEWS",
    "OPENSEARCH_REGION",
    "OPENSEARCH_USE_IAM_AUTH",      
    "OPENSEARCH_USERNAME",           
    "OPENSEARCH_PASSWORD", 
])

# ============================================================
# Spark / Glue 초기화
# ============================================================
sc = SparkContext()
glue_context = GlueContext(sc)
spark = glue_context.spark_session
job = Job(glue_context)
job.init(args["JOB_NAME"], args)

# Spark 설정 최적화 (대용량 트래픽 환경)
spark.conf.set("spark.sql.shuffle.partitions", "200")
spark.conf.set("spark.sql.adaptive.enabled", "true")
spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", "true")


# ============================================================
# 퍼스널컬러 매칭 UDF
# ============================================================
TONE_MATCH_MAP = {
    ("봄 웜톤", "봄 웜톤"): 1.0,
    ("봄 웜톤", "가을 웜톤"): 0.5,
    ("봄 웜톤", "여름 쿨톤"): 0.2,
    ("봄 웜톤", "겨울 쿨톤"): 0.1,
    ("가을 웜톤", "가을 웜톤"): 1.0,
    ("가을 웜톤", "봄 웜톤"): 0.5,
    ("가을 웜톤", "여름 쿨톤"): 0.15,
    ("가을 웜톤", "겨울 쿨톤"): 0.1,
    ("여름 쿨톤", "여름 쿨톤"): 1.0,
    ("여름 쿨톤", "겨울 쿨톤"): 0.5,
    ("여름 쿨톤", "봄 웜톤"): 0.15,
    ("여름 쿨톤", "가을 웜톤"): 0.1,
    ("겨울 쿨톤", "겨울 쿨톤"): 1.0,
    ("겨울 쿨톤", "여름 쿨톤"): 0.5,
    ("겨울 쿨톤", "봄 웜톤"): 0.1,
    ("겨울 쿨톤", "가을 웜톤"): 0.1,
}

# Spark broadcast로 매칭 맵 전파 (모든 워커에서 로컬 조회)
tone_match_broadcast = sc.broadcast(TONE_MATCH_MAP)


@udf(FloatType())
def tone_match_udf(user_tone, product_tone):
    """분산 환경에서의 톤 매칭 점수 계산"""
    if not user_tone or not product_tone:
        return 0.3
    key = (user_tone, product_tone)
    match_map = tone_match_broadcast.value
    if key in match_map:
        return float(match_map[key])
    user_warm = "웜톤" in str(user_tone)
    product_warm = "웜톤" in str(product_tone)
    return 0.6 if user_warm == product_warm else 0.2


# ============================================================
# Step 1: S3에서 원본 데이터 로드
# ============================================================
def load_raw_data(input_path: str) -> tuple:
    """S3에서 CSV 원본 데이터를 Spark DataFrame으로 로드"""
    logger.info(f"원본 데이터 로드: {input_path}")

    products = spark.read.csv(
        f"{input_path}/products.csv",
        header=True, inferSchema=True, encoding="utf-8",
    ).repartition(20)  # 파티션 수 조정

    users = spark.read.csv(
        f"{input_path}/users.csv",
        header=True, inferSchema=True, encoding="utf-8",
    )

    reviews = spark.read.csv(
        f"{input_path}/product_reviews.csv",
        header=True, inferSchema=True, encoding="utf-8",
    ).repartition(50)  # 리뷰는 대용량이므로 파티션 수 증가

    purchases = spark.read.csv(
        f"{input_path}/purchase_history.csv",
        header=True, inferSchema=True, encoding="utf-8",
    ).repartition(50)

    logger.info(
        f"로드 완료: products={products.count()}, users={users.count()}, "
        f"reviews={reviews.count()}, purchases={purchases.count()}"
    )
    return products, users, reviews, purchases


# ============================================================
# Step 2: 리뷰 통계 집계 (Spark 분산 처리)
# ============================================================
def compute_review_stats(reviews: DataFrame) -> DataFrame:
    """
    리뷰 통계 집계 - 대용량 리뷰 데이터를 Spark로 분산 처리

    기존: Pandas groupby → 단일 프로세스, 메모리 제한
    변경: Spark groupBy → 분산 집계, 수억 건 처리 가능
    """
    logger.info("리뷰 통계 집계 시작")

    review_stats = reviews.groupBy("product_id").agg(
        avg("rating").alias("avg_rating"),
        count("*").alias("review_count"),
        spark_sum(when(col("rating") >= 4, 1).otherwise(0)).alias("positive_count"),
        spark_sum(when(col("rating") <= 2, 1).otherwise(0)).alias("negative_count"),
    )

    # 긍정/부정 대표 리뷰 추출
    positive_reviews = (
        reviews.filter(col("rating") >= 4)
        .groupBy("product_id")
        .agg(first("review_content").alias("sample_positive_review"))
    )

    negative_reviews = (
        reviews.filter(col("rating") <= 2)
        .groupBy("product_id")
        .agg(first("review_content").alias("sample_negative_review"))
    )

    review_stats = (
        review_stats
        .join(positive_reviews, "product_id", "left")
        .join(negative_reviews, "product_id", "left")
    )

    logger.info(f"리뷰 통계 집계 완료: {review_stats.count()}개 상품")
    return review_stats


# ============================================================
# Step 3: 인터랙션 데이터셋 구축 (학습용)
# ============================================================
def build_interaction_dataset(
    products: DataFrame,
    users: DataFrame,
    reviews: DataFrame,
    purchases: DataFrame,
) -> DataFrame:
    """
    사용자-상품 인터랙션 데이터 구축

    긍정 (label=1): 실제 구매 + 높은 평점 리뷰
    부정 (label=0): 네거티브 샘플링
    """
    logger.info("인터랙션 데이터셋 구축 시작")


    users_aliased = users.select(
        col("user_id"),
        col("skin_type").alias("user_skin_type"),
        col("personal_color"),
    )
    products_aliased = products.select(
        col("product_id"),
        col("skin_type").alias("product_skin_type"),
        col("category"),
        col("target_tone"),
        col("average_rating"),
    )

    # 구매 이력 → 긍정 인터랙션
    positive_from_purchase = (
        purchases
        .join(broadcast(users_aliased), "user_id", "left")
        .join(broadcast(products_aliased), "product_id", "left")
        .withColumn("label", lit(1))
    )

    # 높은 평점 리뷰 → 긍정 인터랙션
    positive_from_review = (
        reviews.filter(col("rating") >= 4)
        .join(broadcast(users_aliased), "user_id", "left")
        .join(broadcast(products_aliased), "product_id", "left")
        .withColumn("label", lit(1))
    )

    # 긍정 인터랙션 합산
    positives = positive_from_purchase.unionByName(
        positive_from_review, allowMissingColumns=True
    ).dropDuplicates(["user_id", "product_id"])

    positives = positives.select(
        "user_id", "product_id",
        "user_skin_type", "personal_color",
        "product_skin_type", "category", "target_tone", "average_rating",
        "label",
    )    

    # 네거티브 샘플링: 각 사용자에 대해 구매하지 않은 상품 샘플링
    # 대용량 환경에서는 전체 cross join 대신 샘플링 기반
    all_users = users.select(
        col("user_id"),
        col("skin_type").alias("user_skin_type"),
        col("personal_color"),
    )
    all_products = products.select(
        col("product_id"),
        col("category"),
        col("target_tone"),
        col("average_rating"),
        col("skin_type").alias("product_skin_type"),
    )

    # 구매한 쌍 제거를 위한 anti-join
    user_product_pairs = positives.select("user_id", "product_id").distinct()

    # 랜덤 샘플링으로 네거티브 생성 (긍정의 2배)
    negative_count = positives.count() * 2

    negatives = (
        all_users.crossJoin(all_products.sample(fraction=0.1, seed=42))
        .join(user_product_pairs, ["user_id", "product_id"], "left_anti")
        .withColumn("label", lit(0))
        .limit(negative_count)
    )

    interactions = positives.unionByName(negatives, allowMissingColumns=True)
    logger.info(f"인터랙션 데이터: {interactions.count()}건 (긍정: {positives.count()}, 부정: ~{negative_count})")

    return interactions


# ============================================================
# Step 4: 피처 엔지니어링 (Spark 분산)
# ============================================================
def engineer_features(
    interactions: DataFrame,
    products: DataFrame,
    review_stats: DataFrame,
) -> DataFrame:
    """
    피처 엔지니어링 - Spark UDF로 분산 처리

    기존: Pandas apply → 단일 프로세스
    변경: Spark UDF + broadcast join → 분산 처리
    """
    logger.info("피처 엔지니어링 시작")

    # 리뷰 통계 조인 (broadcast: 상품 수는 상대적으로 적음)
    df = interactions.join(
        broadcast(review_stats.select(
            "product_id", "avg_rating", "review_count",
        ).withColumnRenamed("avg_rating", "product_avg_review_score")
         .withColumnRenamed("review_count", "product_review_count")),
        "product_id",
        "left",
    )

    # 결측치 처리
    df = df.fillna({
        "product_avg_review_score": 3.5,
        "product_review_count": 0,
        "average_rating": 4.0,
    })

    # 톤 매칭 점수 (분산 UDF)
    df = df.withColumn(
        "tone_match_score",
        tone_match_udf(col("personal_color"), col("target_tone")),
    )

    # 피부타입 매칭

    df = df.withColumn(
        "skin_type_match",
        when(
            (col("product_skin_type") == "All") | (col("user_skin_type") == col("product_skin_type")),
            1.0,
        ).otherwise(0.0),
    )

    logger.info(f"피처 엔지니어링 완료: {df.count()}건")
    return df


# ============================================================
# Step 5: OpenSearch 인덱싱
# ============================================================
def index_to_opensearch(
    products: DataFrame,
    review_stats: DataFrame,
    users: DataFrame,
):
    """
    처리된 데이터를 OpenSearch에 인덱싱

    Spark의 foreachPartition을 사용하여 분산 인덱싱
    → 수십만 건의 상품/리뷰 데이터를 빠르게 벌크 인덱싱
    """
    opensearch_endpoint = args["OPENSEARCH_ENDPOINT"]
    region = args["OPENSEARCH_REGION"]
    products_index = args["OPENSEARCH_INDEX_PRODUCTS"]
    reviews_index = args["OPENSEARCH_INDEX_REVIEWS"]

    logger.info(f"OpenSearch 인덱싱 시작: {opensearch_endpoint}")

    def bulk_index_partition(partition, index_name, id_field):
        """파티션 단위 벌크 인덱싱"""
        from opensearchpy import OpenSearch, RequestsHttpConnection, helpers

        host = opensearch_endpoint.replace("https://", "").replace("http://", "")
        use_iam = args["OPENSEARCH_USE_IAM_AUTH"].lower() == "true"
        
        if use_iam:
            import boto3
            from requests_aws4auth import AWS4Auth
            credentials = boto3.Session().get_credentials()
            http_auth = AWS4Auth(
                credentials.access_key,
                credentials.secret_key,
                region,
                "es",
                session_token=credentials.token,
            )
        else:
            http_auth = (args["OPENSEARCH_USERNAME"], args["OPENSEARCH_PASSWORD"])

        client = OpenSearch(
            hosts=[{"host": host, "port": 443}],
            http_auth=http_auth,
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
            timeout=60,
        )

        actions = []
        for row in partition:
            doc = row.asDict()
            doc_id = str(doc.get(id_field, ""))
            actions.append({
                "_index": index_name,
                "_id": doc_id,
                "_source": doc,
            })

            # 500건씩 벌크 인덱싱
            if len(actions) >= 500:
                helpers.bulk(client, actions, raise_on_error=False)
                actions = []

        if actions:
            helpers.bulk(client, actions, raise_on_error=False)

    # 상품 인덱싱
    products_to_index = products.join(review_stats, "product_id", "left")
    products_to_index.foreachPartition(
        lambda partition: bulk_index_partition(partition, products_index, "product_id")
    )
    logger.info("상품 인덱싱 완료")

    # 리뷰 통계 인덱싱
    review_stats.foreachPartition(
        lambda partition: bulk_index_partition(partition, reviews_index, "product_id")
    )
    logger.info("리뷰 통계 인덱싱 완료")

    # 유저 프로필 인덱싱
    users.foreachPartition(
        lambda partition: bulk_index_partition(partition, "users", "user_id")
    )
    logger.info("사용자 프로필 인덱싱 완료")


# ============================================================
# Step 6: 학습 데이터를 S3에 Parquet으로 저장
# ============================================================
def save_training_data(df: DataFrame, output_path: str):
    """학습 데이터를 인코딩 후 S3에 CSV로 저장 (SageMaker 호환)"""
    
    # 문자열 컬럼을 숫자로 인코딩 (LabelEncoder 역할)
    string_columns = ["user_skin_type", "personal_color", "skin_concern",
                       "category", "target_tone"]
    
    indexers = []
    indexed_columns = []
    for col_name in string_columns:
        if col_name in df.columns:
            output_col = f"{col_name}_encoded"
            indexer = StringIndexer(
                inputCol=col_name,
                outputCol=output_col,
                handleInvalid="keep",
            )
            indexers.append(indexer)
            indexed_columns.append(output_col)
    
    if indexers:
        pipeline = SparkPipeline(stages=indexers)
        df = pipeline.fit(df).transform(df)
    
    # SageMaker train.py가 기대하는 컬럼명으로 맞추기
    df = (df
        .withColumnRenamed("user_skin_type_encoded", "skin_type_encoded")
        .withColumnRenamed("skin_concern_encoded", "skin_concern_encoded")
    )
    
    # 최종 피처 컬럼 (preprocessing.py와 동일한 컬럼명)
    feature_columns = [
        "skin_type_encoded",
        "personal_color_encoded",
        "skin_concern_encoded",
        "category_encoded",
        "target_tone_encoded",
        "average_rating",
        "product_avg_review_score",
        "product_review_count",
        "tone_match_score",
        "skin_type_match",
        "label",
    ]
    
    existing_cols = [c for c in feature_columns if c in df.columns]
    training_df = df.select(*existing_cols)
    
    # 학습/테스트 분할
    train_df, test_df = training_df.randomSplit([0.8, 0.2], seed=42)
    
    # ★ CSV로 저장 (SageMaker SKLearn은 CSV를 기대)
    train_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{output_path}/train/")
    test_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{output_path}/test/")
    
    logger.info(
        f"학습 데이터 저장 완료 (CSV): train={train_df.count()}, test={test_df.count()}"
    )


# ============================================================
# 메인 실행
# ============================================================
def main():
    input_path = args["S3_INPUT_PATH"]
    output_path = args["S3_OUTPUT_PATH"]

    logger.info(f"=== Glue Job 시작: {args['JOB_NAME']} ===")
    logger.info(f"입력: {input_path}")
    logger.info(f"출력: {output_path}")

    # 1. 원본 데이터 로드
    products, users, reviews, purchases = load_raw_data(input_path)

    # 2. 리뷰 통계 집계 (Spark 분산)
    review_stats = compute_review_stats(reviews)

    # 3. 인터랙션 데이터셋 구축
    interactions = build_interaction_dataset(products, users, reviews, purchases)

    # 4. 피처 엔지니어링
    features_df = engineer_features(interactions, products, review_stats)

    # 5. OpenSearch 인덱싱 (분산)
    index_to_opensearch(products, review_stats, users)

    # 6. 학습 데이터 S3 저장 (Parquet)
    save_training_data(features_df, output_path)

    logger.info("=== Glue Job 완료 ===")


if __name__ == "__main__":
    main()
    job.commit()
