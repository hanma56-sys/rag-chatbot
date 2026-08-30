"""FAISS 벡터 스토어 구축 모듈.

HuggingFace 임베딩(all-MiniLM-L6-v2)으로 PDF 문서를 벡터화하여
FAISS 인덱스로 저장하고, 저장된 인덱스를 다시 불러온다.
"""

import importlib.util
import os

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

# 01_load_documents.py는 파일명이 숫자로 시작해 `import`문으로 바로 불러올 수 없으므로
# importlib로 동적 로드하여 load_pdf/split_documents를 재사용한다.
_spec = importlib.util.spec_from_file_location(
    "load_documents",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "01_load_documents.py"),
)
_load_documents = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_load_documents)

load_pdf = _load_documents.load_pdf
split_documents = _load_documents.split_documents

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
FAISS_INDEX_DIR = "faiss_index"


def get_embeddings() -> HuggingFaceEmbeddings:
    """HuggingFace 임베딩 모델을 생성한다.

    Returns:
        all-MiniLM-L6-v2 기반 HuggingFaceEmbeddings 인스턴스.
    """
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def build_vectorstore(
    chunks: list[Document],
    embeddings: HuggingFaceEmbeddings,
) -> FAISS:
    """문서 청크를 벡터화하여 FAISS 벡터 스토어를 생성한다.

    Args:
        chunks: 벡터화할 Document 청크 리스트.
        embeddings: 사용할 임베딩 모델.

    Returns:
        생성된 FAISS 벡터 스토어.
    """
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore


def save_vectorstore(vectorstore: FAISS, index_dir: str = FAISS_INDEX_DIR) -> None:
    """FAISS 벡터 스토어를 로컬 디렉터리에 저장한다.

    Args:
        vectorstore: 저장할 FAISS 벡터 스토어.
        index_dir: 인덱스를 저장할 디렉터리 경로.
    """
    vectorstore.save_local(index_dir)


def load_vectorstore(
    embeddings: HuggingFaceEmbeddings,
    index_dir: str = FAISS_INDEX_DIR,
) -> FAISS:
    """로컬에 저장된 FAISS 벡터 스토어를 불러온다.

    Args:
        embeddings: 저장 시 사용한 것과 동일한 임베딩 모델.
        index_dir: 인덱스가 저장된 디렉터리 경로.

    Returns:
        불러온 FAISS 벡터 스토어.

    Raises:
        FileNotFoundError: index_dir에 저장된 인덱스가 없는 경우.
    """
    if not os.path.exists(index_dir):
        raise FileNotFoundError(f"FAISS 인덱스를 찾을 수 없습니다: {index_dir}")

    vectorstore = FAISS.load_local(
        index_dir,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vectorstore


if __name__ == "__main__":
    pdf_path = "document.pdf"

    docs = load_pdf(pdf_path)
    chunks = split_documents(docs)
    print(f"총 {len(chunks)}개의 청크를 벡터화합니다.")

    embeddings = get_embeddings()

    vectorstore = build_vectorstore(chunks, embeddings)
    save_vectorstore(vectorstore, FAISS_INDEX_DIR)
    print(f"FAISS 인덱스를 '{FAISS_INDEX_DIR}/' 에 저장했습니다.")

    loaded_vectorstore = load_vectorstore(embeddings, FAISS_INDEX_DIR)
    print(f"FAISS 인덱스를 '{FAISS_INDEX_DIR}/' 에서 다시 불러왔습니다.")

    query = "머신러닝의 주요 유형"
    results = loaded_vectorstore.similarity_search(query, k=3)

    print(f"--- 검색 테스트: '{query}' ---")
    for i, doc in enumerate(results, start=1):
        print(f"[{i}] {doc.page_content[:200]}")
        print(f"    메타데이터: {doc.metadata}")
