"""
키워드 기반 인스트럭션 파서 (폴백용)

Bedrock Claude 호출 실패 시 사용되는 기존 키워드 매칭 로직.
원본 recommend.py의 parse_user_instruction()을 분리.
"""

import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

SKIN_TYPE_KEYWORDS = {
    "건성": "건성",
    "지성": "지성",
    "수분부족지성": "수부지",
    "수부지": "수부지",
    "복합성": "수부지",
}

TONE_KEYWORDS = {
    "봄웜": "봄 웜톤",
    "봄 웜톤": "봄 웜톤",
    "가을웜": "가을 웜톤",
    "가을 웜톤": "가을 웜톤",
    "여름쿨": "여름 쿨톤",
    "여름 쿨톤": "여름 쿨톤",
    "겨울쿨": "겨울 쿨톤",
    "겨울 쿨톤": "겨울 쿨톤",
    "웜톤": "봄 웜톤",
    "쿨톤": "여름 쿨톤",
}

CONCERN_KEYWORDS = {
    "여드름": "여드름",
    "트러블": "여드름",
    "미백": "미백",
    "하얗": "미백",
    "밝": "미백",
    "잡티": "잡티",
    "탄력": "탄력",
    "주름": "탄력",
    "모공": "모공",
}

CATEGORY_KEYWORDS = {
    "틴트": "틴트",
    "립": "틴트",
    "크림": "크림",
    "로션": "로션",
    "세럼": "세럼",
    "에센스": "에센스",
    "클렌저": "클렌저",
    "선크림": "선크림",
}


def parse_user_instruction_keyword(instruction: str) -> Dict[str, Optional[str]]:
    """기존 키워드 기반 인스트럭션 파서"""
    parsed = {
        "skin_type": None,
        "personal_color": None,
        "skin_concern": None,
        "category": None,
    }

    instruction_lower = instruction.replace(" ", "")

    for keyword, value in SKIN_TYPE_KEYWORDS.items():
        if keyword in instruction_lower:
            parsed["skin_type"] = value
            break

    for keyword, value in TONE_KEYWORDS.items():
        if keyword.replace(" ", "") in instruction_lower:
            parsed["personal_color"] = value
            break

    for keyword, value in CONCERN_KEYWORDS.items():
        if keyword in instruction_lower:
            parsed["skin_concern"] = value
            break

    for keyword, value in CATEGORY_KEYWORDS.items():
        if keyword in instruction_lower:
            parsed["category"] = value
            break

    logger.info(f"키워드 파싱 (폴백): '{instruction}' → {parsed}")
    return parsed
