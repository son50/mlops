"""
SageMaker SKLearn 컨테이너 서빙 스크립트

model.tar.gz에 포함되어 SageMaker Endpoint에서 실행됨.
- model_fn: 모델 로드
- input_fn: CSV 입력 파싱
- predict_fn: predict_proba 수행
- output_fn: JSON 응답 생성
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from io import StringIO


def model_fn(model_dir):
    """모델 로드 - SageMaker가 엔드포인트 시작 시 호출"""
    model_path = os.path.join(model_dir, "model.joblib")
    model_data = joblib.load(model_path)
    return model_data["model"]


def input_fn(request_body, request_content_type):
    """입력 데이터 파싱"""
    if request_content_type == "text/csv":
        return pd.read_csv(StringIO(request_body), header=None)
    elif request_content_type == "application/json":
        data = json.loads(request_body)
        if isinstance(data, list):
            return pd.DataFrame(data)
        return pd.DataFrame([data])
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")


def predict_fn(input_data, model):
    """predict_proba 수행 - 구매 확률 반환"""
    probas = model.predict_proba(input_data)
    return probas.tolist()


def output_fn(prediction, accept):
    """응답 JSON 직렬화"""
    return json.dumps(prediction), "application/json"