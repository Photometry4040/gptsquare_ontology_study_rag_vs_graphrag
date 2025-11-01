"""
데이터 전처리 및 ChromaDB 로딩 스크립트
"""
from typing import List, Dict, Tuple, Any
import pandas as pd
from pathlib import Path
import chromadb
from langchain.text_splitter import RecursiveCharacterTextSplitter

import config
from chromadb_utils import setup_chromadb


def chunk_text(text: str, max_chunk_size: int = None, overlap_size: int = None) -> List[str]:
    """
    langchain을 사용하여 텍스트를 청크로 분할

    Args:
        text: 분할할 텍스트
        max_chunk_size: 청크 최대 크기 (기본값: config.DEFAULT_CHUNK_SIZE)
        overlap_size: 청크 간 중첩 크기 (기본값: config.DEFAULT_CHUNK_OVERLAP)

    Returns:
        분할된 텍스트 청크 리스트
    """
    if max_chunk_size is None:
        max_chunk_size = config.DEFAULT_CHUNK_SIZE
    if overlap_size is None:
        overlap_size = config.DEFAULT_CHUNK_OVERLAP

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chunk_size,
        chunk_overlap=overlap_size,
        separators=["\n\n", "\n", ".", "!", "?", " "]
    )
    return splitter.split_text(text)


def get_collection_stats(collection: chromadb.Collection) -> None:
    """
    컬렉션 통계 정보 출력

    Args:
        collection: ChromaDB 컬렉션 객체
    """
    results = collection.get()

    total_docs = len(results['ids'])
    data_types: Dict[str, int] = {}

    for metadata in results['metadatas']:
        data_type = metadata.get('data_type', 'unknown')
        data_types[data_type] = data_types.get(data_type, 0) + 1

    print(f"\n컬렉션: {collection.name}")
    print(f"총 문서 수: {total_docs}")
    print("데이터 타입별 분포:")
    for data_type, count in data_types.items():
        print(f"  {data_type}: {count}개")


def insert_to_chromadb(
    client: chromadb.Client,
    openai_ef: Any,
    collection_name: str,
    documents: List[str],
    metadatas: List[Dict],
    ids: List[str]
) -> chromadb.Collection:
    """
    ChromaDB에 데이터 삽입

    Args:
        client: ChromaDB 클라이언트
        openai_ef: OpenAI 임베딩 함수
        collection_name: 컬렉션 이름
        documents: 문서 리스트
        metadatas: 메타데이터 리스트
        ids: 문서 ID 리스트

    Returns:
        생성된 ChromaDB 컬렉션
    """
    print(f"{collection_name} 컬렉션에 데이터 삽입 중...")

    # 기존 컬렉션 삭제 (있다면)
    try:
        client.delete_collection(collection_name)
        print(f"기존 '{collection_name}' 컬렉션 삭제됨")
    except ValueError:
        # 컬렉션이 없으면 무시
        pass

    # 새 컬렉션 생성
    collection = client.create_collection(
        name=collection_name,
        embedding_function=openai_ef
    )

    # 데이터 삽입
    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    print(f"{collection_name} 삽입 완료: {len(documents)}개 문서")
    return collection


def process_all_data(input_dir: Path = None) -> Tuple[List[str], List[Dict], List[str]]:
    """
    모든 데이터 통합 처리

    Args:
        input_dir: 데이터 디렉토리 경로 (기본값: config.DATA_DIR)

    Returns:
        Tuple[List[str], List[Dict], List[str]]: 문서, 메타데이터, ID 리스트
    """
    if input_dir is None:
        input_dir = config.DATA_DIR

    print("모든 데이터 통합 처리 중...")

    all_documents: List[str] = []
    all_metadatas: List[Dict] = []
    all_ids: List[str] = []

    # 1. 마크다운 파일들 처리
    print("마크다운 파일들 처리 중...")

    for filename, data_type in config.MARKDOWN_FILES.items():
        file_path = Path(input_dir) / filename
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            chunks = chunk_text(
                content,
                max_chunk_size=config.MARKDOWN_CHUNK_SIZE,
                overlap_size=config.MARKDOWN_CHUNK_OVERLAP
            )

            for i, chunk in enumerate(chunks):
                all_documents.append(chunk)
                all_metadatas.append({
                    "data_type": data_type,
                    "filename": filename,
                    "chunk_index": i,
                    "total_chunks": len(chunks)
                })
                all_ids.append(f"{data_type}_{i}")

            print(f"{filename} 처리 완료: {len(chunks)}개 청크")

        except FileNotFoundError:
            print(f"⚠️  {filename} 파일을 찾을 수 없습니다: {file_path}")
            continue
    
    # 2. 구매이력 데이터 처리
    print("구매이력 데이터 처리 중...")
    purchase_file = config.CSV_OUTPUT_DIR / config.PURCHASE_CSV
    try:
        df_purchase = pd.read_csv(purchase_file)
        print(f"총 {len(df_purchase)}개 구매 레코드 로드")

        for idx, row in df_purchase.iterrows():
            purchase_text = (
                f"사용자 {row['User']}이 {row['Date']}에 "
                f"{row['MenuItem']} {row['Quantity']}개를 "
                f"{row['PricePerUnit']:,}원에 구매하여 "
                f"총 {row['TotalPrice']:,}원을 지불했습니다."
            )

            all_documents.append(purchase_text)
            all_metadatas.append({
                "data_type": "purchase",
                "user": row['User'],
                "menu_item": row['MenuItem'],
                "quantity": int(row['Quantity']),
                "price_per_unit": int(row['PricePerUnit']),
                "total_price": int(row['TotalPrice']),
                "date": row['Date']
            })
            all_ids.append(f"purchase_{idx}")

        print(f"구매이력 데이터 처리 완료: {len(df_purchase)}개 문서")

    except FileNotFoundError:
        print(f"⚠️  구매이력 CSV 파일을 찾을 수 없습니다: {purchase_file}")
    
    # 3. 리뷰 데이터 처리
    print("리뷰 데이터 처리 중...")
    review_file = config.CSV_OUTPUT_DIR / config.REVIEW_CSV
    try:
        df_review = pd.read_csv(review_file)
        print(f"총 {len(df_review)}개 리뷰 레코드 로드")

        for idx, row in df_review.iterrows():
            review_text = (
                f"사용자 {row['User']}이 {row['Date']}에 "
                f"평점 {row['Rating']}점으로 '{row['Review']}'라는 리뷰를 남겼습니다."
            )

            all_documents.append(review_text)
            all_metadatas.append({
                "data_type": "review",
                "user": row['User'],
                "rating": int(row['Rating']),
                "review_text": row['Review'],
                "date": row['Date']
            })
            all_ids.append(f"review_{idx}")

        print(f"리뷰 데이터 처리 완료: {len(df_review)}개 문서")

    except FileNotFoundError:
        print(f"⚠️  리뷰 CSV 파일을 찾을 수 없습니다: {review_file}")

    print(f"\n✅ 전체 데이터 처리 완료: {len(all_documents)}개 문서")
    return all_documents, all_metadatas, all_ids


def main() -> None:
    """메인 실행 함수"""
    print("=" * 60)
    print("데이터 처리 및 벡터DB 로딩 시작")
    print("=" * 60)

    try:
        # 설정 유효성 검사
        config.validate_config()

        # ChromaDB 설정
        client, openai_ef = setup_chromadb()

        # 모든 데이터 통합 처리
        print("\n" + "=" * 60)
        print("모든 데이터 통합 처리")
        print("=" * 60)
        all_docs, all_metas, all_ids = process_all_data()

        # 하나의 컬렉션에 저장
        unified_collection = insert_to_chromadb(
            client,
            openai_ef,
            config.CHROMA_COLLECTION_NAME,
            all_docs,
            all_metas,
            all_ids
        )
        get_collection_stats(unified_collection)

        print("\n" + "=" * 60)
        print("✅ 모든 작업 완료!")
        print(f"통합 컬렉션: {unified_collection.count()}개 문서")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        raise


if __name__ == "__main__":
    main()



