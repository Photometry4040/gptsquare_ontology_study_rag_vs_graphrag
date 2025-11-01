"""
프로젝트 설정 파일
모든 하드코딩된 값들을 중앙에서 관리
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# 프로젝트 경로
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
CSV_OUTPUT_DIR = DATA_DIR / "csv_output"
CHROMA_DB_PATH = PROJECT_ROOT / "chroma_db"

# ChromaDB 설정
CHROMA_COLLECTION_NAME = "unified_data"

# OpenAI 설정
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
OPENAI_CHAT_MODEL = "gpt-4o-mini"  # gpt-4.1-mini에서 수정

# 텍스트 청킹 설정
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
MARKDOWN_CHUNK_SIZE = 600
MARKDOWN_CHUNK_OVERLAP = 100

# RAG 설정
DEFAULT_N_RESULTS = 5
MAX_TOKENS = 1000
TEMPERATURE = 0.1

# 병렬 처리 설정
MAX_WORKERS = 3

# 마크다운 파일 설정
MARKDOWN_FILES = {
    "식당정보.md": "restaurant_info",
    "직원.md": "employee_info",
    "메뉴.md": "menu_info",
    "공급업체.md": "supplier_info"
}

# CSV 파일 설정
PURCHASE_CSV = "4데이터_구매이력.csv"
REVIEW_CSV = "5데이터_리뷰.csv"

# 로깅 설정
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

def validate_config():
    """설정 유효성 검사"""
    errors = []

    if not OPENAI_API_KEY:
        errors.append("OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인하세요.")

    if not DATA_DIR.exists():
        errors.append(f"데이터 디렉토리가 존재하지 않습니다: {DATA_DIR}")

    if errors:
        raise ValueError("\n".join(errors))

    return True

if __name__ == "__main__":
    try:
        validate_config()
        print("✅ 설정이 올바르게 구성되었습니다.")
        print(f"프로젝트 루트: {PROJECT_ROOT}")
        print(f"데이터 디렉토리: {DATA_DIR}")
        print(f"ChromaDB 경로: {CHROMA_DB_PATH}")
    except ValueError as e:
        print(f"❌ 설정 오류:\n{e}")
