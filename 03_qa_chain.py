"""RAG QA 체인 모듈.

FAISS 벡터 스토어에서 검색한 문서를 컨텍스트로 사용하여 Claude LLM으로 답변을
생성하는 LCEL(LangChain Expression Language) 체인을 구성한다.
"""

import importlib.util
import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableParallel, RunnablePassthrough
from langchain_core.vectorstores import VectorStore

# .env 파일 로드 (ANTHROPIC_API_KEY 등)
load_dotenv()

# 02_build_vectorstore.py는 파일명이 숫자로 시작해 `import`문으로 바로 불러올 수 없으므로
# importlib로 동적 로드하여 get_embeddings/load_vectorstore를 재사용한다.
_spec = importlib.util.spec_from_file_location(
    "build_vectorstore",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "02_build_vectorstore.py"),
)
_build_vectorstore = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_build_vectorstore)

get_embeddings = _build_vectorstore.get_embeddings
load_vectorstore = _build_vectorstore.load_vectorstore
FAISS_INDEX_DIR = _build_vectorstore.FAISS_INDEX_DIR

LLM_MODEL_NAME = "claude-sonnet-4-6"
RETRIEVER_K = 3

QA_SYSTEM_PROMPT = (
    "당신은 주어진 컨텍스트를 기반으로 질문에 답하는 어시스턴트입니다.\n"
    "아래 컨텍스트만 사용하여 답변하고, 컨텍스트에 답이 없으면 "
    "모른다고 솔직하게 답하세요.\n\n"
    "--- 컨텍스트 ---\n{context}"
)


def get_llm(model_name: str = LLM_MODEL_NAME) -> ChatAnthropic:
    """Claude LLM 인스턴스를 생성한다.

    Args:
        model_name: 사용할 Claude 모델 이름.

    Returns:
        ChatAnthropic 인스턴스.
    """
    return ChatAnthropic(model=model_name, temperature=0)


def format_docs(docs: list[Document]) -> str:
    """검색된 Document 리스트를 하나의 텍스트로 합친다.

    Args:
        docs: 포맷할 Document 객체 리스트.

    Returns:
        각 문서의 본문을 구분선 없이 두 줄바꿈으로 이어붙인 문자열.
    """
    return "\n\n".join(doc.page_content for doc in docs)


def build_qa_chain(
    vectorstore: VectorStore,
    llm: ChatAnthropic,
    k: int = RETRIEVER_K,
) -> tuple[Runnable, Runnable]:
    """FAISS 검색기와 Claude LLM을 연결한 LCEL QA 체인을 구성한다.

    Args:
        vectorstore: 검색에 사용할 FAISS 벡터 스토어.
        llm: 답변 생성에 사용할 ChatAnthropic 인스턴스.
        k: 검색할 문서 개수.

    Returns:
        (qa_chain, retriever) 튜플.
        qa_chain은 질문 문자열을 입력받아 답변 문자열을 반환하는 Runnable이고,
        retriever는 참조 문서 조회에 재사용하는 Runnable이다.
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", QA_SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )

    qa_chain = (
        RunnableParallel(context=retriever | format_docs, question=RunnablePassthrough())
        | prompt
        | llm
        | StrOutputParser()
    )

    return qa_chain, retriever


def ask_question(question: str, qa_chain: Runnable, retriever: Runnable) -> dict:
    """질문에 대한 답변과 참조 문서를 함께 출력하고 반환한다.

    Args:
        question: 사용자 질문.
        qa_chain: build_qa_chain()으로 생성한 LCEL QA 체인.
        retriever: build_qa_chain()으로 생성한 검색기.

    Returns:
        "question", "answer", "source_documents" 키를 가진 딕셔너리.
    """
    answer = qa_chain.invoke(question)
    source_documents = retriever.invoke(question)

    print(f"질문: {question}")
    print(f"답변: {answer}")
    print("--- 참조 문서 ---")
    for i, doc in enumerate(source_documents, start=1):
        page_label = doc.metadata.get("page_label", doc.metadata.get("page"))
        print(f"[{i}] (page {page_label}) {doc.page_content[:200]}")

    return {
        "question": question,
        "answer": answer,
        "source_documents": source_documents,
    }


if __name__ == "__main__":
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("경고: ANTHROPIC_API_KEY가 .env에 설정되어 있지 않습니다.")

    try:
        embeddings = get_embeddings()
        vectorstore = load_vectorstore(embeddings, FAISS_INDEX_DIR)
    except FileNotFoundError as e:
        print(e)
        print("먼저 02_build_vectorstore.py를 실행하여 FAISS 인덱스를 생성하세요.")
        raise SystemExit(1)

    llm = get_llm()
    qa_chain, retriever = build_qa_chain(vectorstore, llm)

    question = "이 사람의 총 경력은 몇 년인가요?"
    ask_question(question, qa_chain, retriever)
