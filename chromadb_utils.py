"""
ChromaDB 관련 공통 유틸리티 함수
"""
from typing import Tuple
import chromadb
from chromadb.utils import embedding_functions
from chromadb.api.client import Client

import config


def setup_chromadb() -> Tuple[Client, embedding_functions.OpenAIEmbeddingFunction]:
    """
    ChromaDB 클라이언트 설정

    Returns:
        Tuple[Client, OpenAIEmbeddingFunction]: ChromaDB 클라이언트와 임베딩 함수

    Raises:
        ValueError: API 키가 설정되지 않은 경우
    """
    if not config.OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY가 설정되지 않았습니다. "
            ".env 파일에 OPENAI_API_KEY를 추가하세요."
        )

    # PersistentClient 사용 (데이터 영구 저장)
    client = chromadb.PersistentClient(path=str(config.CHROMA_DB_PATH))

    # OpenAI 임베딩 함수 설정
    openai_ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=config.OPENAI_API_KEY,
        model_name=config.OPENAI_EMBEDDING_MODEL
    )

    return client, openai_ef


if __name__ == "__main__":
    try:
        client, openai_ef = setup_chromadb()
        print("✅ ChromaDB 클라이언트 설정 완료")
        print(f"클라이언트: {client}")
        print(f"임베딩 함수: {openai_ef}")
    except ValueError as e:
        print(f"❌ 오류: {e}")
