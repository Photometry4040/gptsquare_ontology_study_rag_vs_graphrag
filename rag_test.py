"""
RAG (Retrieval-Augmented Generation) 시스템
ChromaDB를 이용한 벡터 검색 + OpenAI LLM 답변 생성
"""
from typing import Dict, List, Optional
import logging
import time
import concurrent.futures

import chromadb
from openai import OpenAI

import config
from chromadb_utils import setup_chromadb

# 로깅 설정
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT
)
logger = logging.getLogger(__name__)


def query_chromadb(
    question: str,
    n_results: int = None
) -> Optional[Dict]:
    """
    ChromaDB에서 질문에 대한 답변 검색

    Args:
        question: 검색 질문
        n_results: 반환할 결과 수 (기본값: config.DEFAULT_N_RESULTS)

    Returns:
        검색 결과 딕셔너리 또는 None (오류 시)
    """
    if n_results is None:
        n_results = config.DEFAULT_N_RESULTS

    try:
        # ChromaDB 클라이언트 생성
        client, openai_ef = setup_chromadb()

        # 컬렉션 가져오기
        collection = client.get_collection(
            name=config.CHROMA_COLLECTION_NAME,
            embedding_function=openai_ef
        )

        logger.info(f"질문: {question}")

        # 벡터 검색 실행
        results = collection.query(
            query_texts=[question],
            n_results=n_results
        )

        logger.info(f"검색된 문서 수: {len(results['documents'][0])}")

        return results

    except ValueError as e:
        logger.error(f"설정 오류: {e}")
        return None
    except Exception as e:
        logger.error(f"검색 중 오류 발생: {e}", exc_info=True)
        return None


def generate_answer_with_llm(
    question: str,
    search_results: Dict
) -> Optional[str]:
    """
    검색된 문서를 바탕으로 LLM이 답변 생성

    Args:
        question: 사용자 질문
        search_results: ChromaDB 검색 결과

    Returns:
        LLM이 생성한 답변 또는 None (오류 시)
    """
    try:
        # OpenAI 클라이언트 초기화
        client = OpenAI(api_key=config.OPENAI_API_KEY)

        # 검색된 문서들을 context로 구성
        context_docs = search_results['documents'][0]
        context_metadatas = search_results['metadatas'][0]

        # Context 구성
        context = ""
        for i, (doc, metadata) in enumerate(zip(context_docs, context_metadatas)):
            context += f"[문서 {i+1} - {metadata['data_type']}]\n{doc}\n\n"

        # 프롬프트 구성
        prompt = f"""다음은 레스토랑 관련 데이터베이스에서 검색된 문서들입니다.
이 정보를 바탕으로 사용자의 질문에 정확하고 도움이 되는 답변을 해주세요.

검색된 문서들:
{context}

사용자 질문: {question}

답변 시 주의사항:
- 검색된 문서의 정보만을 바탕으로 답변하세요
- 정보가 부족하거나 불확실한 경우 그렇게 명시하세요
- 구체적인 수치나 정보가 있다면 정확히 제시하세요
- 친근하고 도움이 되는 톤으로 답변하세요

답변:"""

        logger.info("LLM 답변 생성 중...")

        # OpenAI API 호출
        response = client.chat.completions.create(
            model=config.OPENAI_CHAT_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "당신은 레스토랑 정보를 도와주는 친절한 AI 어시스턴트입니다."
                },
                {"role": "user", "content": prompt}
            ],
            max_tokens=config.MAX_TOKENS,
            temperature=config.TEMPERATURE
        )

        return response.choices[0].message.content

    except Exception as e:
        logger.error(f"LLM 답변 생성 중 오류 발생: {e}", exc_info=True)
        return None
    

def rag_query(question: str, n_results: int = None) -> Optional[str]:
    """
    RAG 시스템: 검색 + LLM 답변 생성

    Args:
        question: 사용자 질문
        n_results: 반환할 검색 결과 수

    Returns:
        LLM이 생성한 답변 또는 None
    """
    logger.info("관련 문서 검색 중...")
    search_results = query_chromadb(question, n_results)

    if search_results is None:
        logger.error("문서 검색에 실패했습니다.")
        return None

    answer = generate_answer_with_llm(question, search_results)

    if answer:
        print("\n" + "="*60)
        print("최종 답변:")
        print("="*60)
        print(answer)
        print("="*60)

    return answer


def rag_query_parallel(
    questions: List[str],
    n_results: int = None,
    max_workers: int = None
) -> Dict[str, Optional[str]]:
    """
    여러 질문을 병렬로 처리하는 RAG 시스템

    Args:
        questions: 질문 리스트
        n_results: 각 질문당 반환할 검색 결과 수
        max_workers: 동시 처리할 최대 워커 수 (기본값: config.MAX_WORKERS)

    Returns:
        질문을 키로 하고 답변을 값으로 하는 딕셔너리
    """
    if max_workers is None:
        max_workers = config.MAX_WORKERS

    logger.info(
        f"{len(questions)}개 질문을 병렬로 처리 시작 "
        f"(최대 {max_workers}개 동시 처리)"
    )
    logger.info(f"시작 시간: {time.strftime('%H:%M:%S')}")

    start_time = time.time()

    # ThreadPoolExecutor를 사용한 병렬 처리
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 각 질문에 대해 RAG 처리 작업 제출
        future_to_question = {
            executor.submit(rag_query, question, n_results): question
            for question in questions
        }

        # 결과 수집
        results: Dict[str, Optional[str]] = {}
        for future in concurrent.futures.as_completed(future_to_question):
            question = future_to_question[future]
            try:
                answer = future.result()
                results[question] = answer
                logger.info(f"'{question}' 처리 완료")
            except Exception as e:
                logger.error(f"'{question}' 처리 중 오류: {e}", exc_info=True)
                results[question] = None

    end_time = time.time()
    total_time = end_time - start_time

    logger.info(f"\n모든 질문 처리 완료!")
    logger.info(f"총 소요 시간: {total_time:.2f}초")
    logger.info(f"평균 처리 시간: {total_time/len(questions):.2f}초/질문")

    return results


def test_queries() -> None:
    """다양한 질문 순차 테스트"""
    questions = [
        "Bella Roma 레스토랑의 영업시간을 알려주세요.",
        "Bella Roma 전화번호는?",
        "Bella Roma 좌석 수는?",
        "김철수 주방장 정보는?",
        "마르게리타 피자 가격은?",
        "사용자1이 구매한 메뉴는?",
        "5점 리뷰는 어떤 것들이 있나요?",
        "티라미수에 대한 리뷰는?"
    ]

    for question in questions:
        print("\n" + "="*80)
        rag_query(question)
        print("\n" + "="*80)


def test_queries_parallel() -> None:
    """병렬 처리로 다양한 질문 테스트"""
    questions = [
        "Bella Roma 레스토랑의 영업시간을 알려주세요.",
        "Bella Roma의 전화번호는?",
        "Bella Roma의 좌석 수는?",
        "김철수 주방장 정보는?",
        "마르게리타 피자 가격은?",
        "사용자1이 구매한 메뉴는?",
        "5점 리뷰는 어떤 것들이 있나요?",
        "티라미수에 대한 리뷰는?"
    ]

    # 병렬 처리 실행
    results = rag_query_parallel(questions, n_results=3, max_workers=3)

    # 결과 요약
    print(f"\n처리 결과 요약:")
    print(f"{'='*60}")
    for question, answer in results.items():
        status = "✅ 성공" if answer else "❌ 실패"
        print(f"{status} | {question}")


if __name__ == "__main__":
    # 단일 질문 테스트
    rag_query("Bella Roma의 전화번호, 영업시간, 좌석 수는?")

    # 다른 테스트 실행을 원하면 아래 주석을 해제하세요
    # test_queries()  # 모든 질문 순차 테스트
    # test_queries_parallel()  # 모든 질문 병렬 테스트