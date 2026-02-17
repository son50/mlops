"""
AWS Glue + Spark 전처리 Job

이 스크립트는 AWS Glue Job으로 실행됩니다.
- 입력: S3 (운영 DB 덤프 CSV)
- 출력: OpenSearch 인덱싱 + S3 학습 데이터 (CSV) + label_encoders (pickle)
"""

import sys
import json
import logging
import pickle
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
from pyspark.ml.feature import StringIndexer, StringIndexerModel
from pyspark.ml import Pipeline as SparkPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================
# Glue Job 파라미터
# ============================================================
args = getResolvedOptions(sys.argv, [
    "JOB_NAME",
    "S3_INPUT_PATH",
    "S3_OUTPUT_PATH",
    "OPENSEARCH_ENDPOINT",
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

tone_match_broadcast = sc.broadcast(TONE_MATCH_MAP)


@udf(FloatType())
def tone_match_udf(user_tone, product_tone):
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
    logger.info(f"원본 데이터 로드: {input_path}")

    products = spark.read.csv(
        f"{input_path}/products.csv",
        header=True, inferSchema=True, encoding="utf-8",
    ).repartition(20)

    users = spark.read.csv(
        f"{input_path}/users.csv",
        header=True, inferSchema=True, encoding="utf-8",
    )

    reviews = spark.read.csv(
        f"{input_path}/product_reviews.csv",
        header=True, inferSchema=True, encoding="utf-8",
    ).repartition(50)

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
# Step 2: 리뷰 통계 집계
# ============================================================
def compute_review_stats(reviews: DataFrame) -> DataFrame:
    logger.info("리뷰 통계 집계 시작")

    review_stats = reviews.groupBy("product_id").agg(
        avg("rating").alias("avg_rating"),
        count("*").alias("review_count"),
        spark_sum(when(col("rating") >= 4, 1).otherwise(0)).alias("positive_count"),
        spark_sum(when(col("rating") <= 2, 1).otherwise(0)).alias("negative_count"),
    )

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
# Step 3: 인터랙션 데이터셋 구축
# ============================================================
def build_interaction_dataset(
    products: DataFrame, users: DataFrame,
    reviews: DataFrame, purchases: DataFrame,
) -> DataFrame:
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

    positive_from_purchase = (
        purchases
        .join(broadcast(users_aliased), "user_id", "left")
        .join(broadcast(products_aliased), "product_id", "left")
        .withColumn("label", lit(1))
    )

    positive_from_review = (
        reviews.filter(col("rating") >= 4)
        .join(broadcast(users_aliased), "user_id", "left")
        .join(broadcast(products_aliased), "product_id", "left")
        .withColumn("label", lit(1))
    )

    positives = positive_from_purchase.unionByName(
        positive_from_review, allowMissingColumns=True
    ).dropDuplicates(["user_id", "product_id"])

    positives = positives.select(
        "user_id", "product_id",
        "user_skin_type", "personal_color",
        "product_skin_type", "category", "target_tone", "average_rating",
        "label",
    )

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

    user_product_pairs = positives.select("user_id", "product_id").distinct()
    negative_count = positives.count() * 2

    negatives = (
        all_users.crossJoin(all_products.sample(fraction=0.1, seed=42))
        .join(user_product_pairs, ["user_id", "product_id"], "left_anti")
        .withColumn("label", lit(0))
        .limit(negative_count)
    )

    interactions = positives.unionByName(negatives, allowMissingColumns=True)
    logger.info(f"인터랙션 데이터: {interactions.count()}건")
    return interactions


# ============================================================
# Step 4: 피처 엔지니어링
# ============================================================
def engineer_features(
    interactions: DataFrame, products: DataFrame, review_stats: DataFrame,
) -> DataFrame:
    logger.info("피처 엔지니어링 시작")

    df = interactions.join(
        broadcast(review_stats.select(
            "product_id", "avg_rating", "review_count",
        ).withColumnRenamed("avg_rating", "product_avg_review_score")
         .withColumnRenamed("review_count", "product_review_count")),
        "product_id", "left",
    )

    df = df.fillna({
        "product_avg_review_score": 3.5,
        "product_review_count": 0,
        "average_rating": 4.0,
    })

    df = df.withColumn(
        "tone_match_score",
        tone_match_udf(col("personal_color"), col("target_tone")),
    )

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
    products: DataFrame, review_stats: DataFrame, users: DataFrame,
):
    opensearch_endpoint = args["OPENSEARCH_ENDPOINT"]
    region = args["OPENSEARCH_REGION"]
    products_index = args["OPENSEARCH_INDEX_PRODUCTS"]
    reviews_index = args["OPENSEARCH_INDEX_REVIEWS"]

    logger.info(f"OpenSearch 인덱싱 시작: {opensearch_endpoint}")

    def bulk_index_partition(partition, index_name, id_field):
        from opensearchpy import OpenSearch, RequestsHttpConnection, helpers

        host = opensearch_endpoint.replace("https://", "").replace("http://", "")
        use_iam = args["OPENSEARCH_USE_IAM_AUTH"].lower() == "true"

        if use_iam:
            import boto3
            from requests_aws4auth import AWS4Auth
            credentials = boto3.Session().get_credentials()
            http_auth = AWS4Auth(
                credentials.access_key, credentials.secret_key,
                region, "es", session_token=credentials.token,
            )
        else:
            http_auth = (args["OPENSEARCH_USERNAME"], args["OPENSEARCH_PASSWORD"])

        client = OpenSearch(
            hosts=[{"host": host, "port": 443}],
            http_auth=http_auth, use_ssl=True, verify_certs=True,
            connection_class=RequestsHttpConnection, timeout=60,
        )

        actions = []
        for row in partition:
            doc = row.asDict()
            doc_id = str(doc.get(id_field, ""))
            actions.append({"_index": index_name, "_id": doc_id, "_source": doc})
            if len(actions) >= 500:
                helpers.bulk(client, actions, raise_on_error=False)
                actions = []
        if actions:
            helpers.bulk(client, actions, raise_on_error=False)

    products_to_index = products.join(review_stats, "product_id", "left")
    products_to_index.foreachPartition(
        lambda p: bulk_index_partition(p, products_index, "product_id")
    )
    logger.info("상품 인덱싱 완료")

    review_stats.foreachPartition(
        lambda p: bulk_index_partition(p, reviews_index, "product_id")
    )
    logger.info("리뷰 통계 인덱싱 완료")

    users.foreachPartition(
        lambda p: bulk_index_partition(p, "users", "user_id")
    )
    logger.info("사용자 프로필 인덱싱 완료")


# ============================================================
# Step 6: 학습 데이터 저장 + ★ label_encoders 저장
# ============================================================
def save_training_data(df: DataFrame, output_path: str):
    """학습 데이터 인코딩 후 S3 저장 + label_encoders를 pickle로 저장"""

    string_columns = ["user_skin_type", "personal_color", "skin_concern",
                       "category", "target_tone"]

    indexers = []
    for col_name in string_columns:
        if col_name in df.columns:
            output_col = f"{col_name}_encoded"
            indexer = StringIndexer(
                inputCol=col_name, outputCol=output_col, handleInvalid="keep",
            )
            indexers.append(indexer)

    # ★ 인코더 학습 및 매핑 정보 추출
    encoder_mappings = {}
    if indexers:
        pipeline = SparkPipeline(stages=indexers)
        pipeline_model = pipeline.fit(df)
        df = pipeline_model.transform(df)

        # StringIndexerModel에서 labels 추출 → sklearn LabelEncoder 호환 형태로 저장
        for stage in pipeline_model.stages:
            if isinstance(stage, StringIndexerModel):
                input_col = stage.getInputCol()
                labels = stage.labels  # 인덱스 순서대로의 라벨 목록
                encoder_mappings[input_col] = {label: idx for idx, label in enumerate(labels)}
                logger.info(f"인코더 저장: {input_col} → {len(labels)}개 라벨")

    # SageMaker train.py 컬럼명 맞추기
    df = (df
        .withColumnRenamed("user_skin_type_encoded", "skin_type_encoded")
        .withColumnRenamed("skin_concern_encoded", "skin_concern_encoded")
    )

    feature_columns = [
        "skin_type_encoded", "personal_color_encoded", "skin_concern_encoded",
        "category_encoded", "target_tone_encoded",
        "average_rating", "product_avg_review_score", "product_review_count",
        "tone_match_score", "skin_type_match", "label",
    ]

    existing_cols = [c for c in feature_columns if c in df.columns]
    training_df = df.select(*existing_cols)

    train_df, test_df = training_df.randomSplit([0.8, 0.2], seed=42)

    train_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{output_path}/train/")
    test_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{output_path}/test/")

    logger.info(f"학습 데이터 저장 완료: train={train_df.count()}, test={test_df.count()}")

    # ★ label_encoders를 JSON으로 S3에 저장 (추론 시 피처 인코딩에 사용)
    if encoder_mappings:
        import boto3
        # 컬럼명을 추론 시 사용하는 이름으로 매핑
        # Glue: user_skin_type → 추론: skin_type_x
        inference_encoders = {}
        name_map = {
            "user_skin_type": "skin_type_x",
            "personal_color": "personal_color",
            "skin_concern": "skin_concern_x",
            "category": "category",
            "target_tone": "target_tone",
        }
        for glue_name, inference_name in name_map.items():
            if glue_name in encoder_mappings:
                inference_encoders[inference_name] = encoder_mappings[glue_name]

        encoder_json = json.dumps(inference_encoders, ensure_ascii=False, indent=2)
        s3 = boto3.client("s3")
        bucket = output_path.replace("s3://", "").split("/")[0]
        key = "/".join(output_path.replace("s3://", "").split("/")[1:]) + "/label_encoders.json"
        s3.put_object(Bucket=bucket, Key=key, Body=encoder_json.encode("utf-8"))
        logger.info(f"label_encoders 저장 완료: s3://{bucket}/{key}")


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

    # 2. 리뷰 통계 집계
    review_stats = compute_review_stats(reviews)

    # 3. 인터랙션 데이터셋 구축
    interactions = build_interaction_dataset(products, users, reviews, purchases)

    # 4. 피처 엔지니어링
    features_df = engineer_features(interactions, products, review_stats)

    # 5. OpenSearch 인덱싱
    index_to_opensearch(products, review_stats, users)

    # 6. 학습 데이터 + label_encoders 저장
    save_training_data(features_df, output_path)

    logger.info("=== Glue Job 완료 ===")


if __name__ == "__main__":
    main()
    job.commit()