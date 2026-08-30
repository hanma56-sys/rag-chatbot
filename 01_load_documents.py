"""PDF 문서 로드 모듈.

PyPDFLoader를 사용하여 PDF 파일을 LangChain Document 객체 리스트로 로드한다.
"""

import os

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# .env 파일 로드 (ANTHROPIC_API_KEY 등)
load_dotenv()


def load_pdf(file_path: str) -> list[Document]:
    """PDF 파일을 로드하여 Document 객체 리스트로 반환한다.

    Args:
        file_path: 로드할 PDF 파일 경로.

    Returns:
        페이지 단위로 분리된 Document 객체 리스트.

    Raises:
        FileNotFoundError: file_path에 파일이 존재하지 않는 경우.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF 파일을 찾을 수 없습니다: {file_path}")

    loader = PyPDFLoader(file_path)
    documents = loader.load()
    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Document 리스트를 작은 청크로 분할한다.

    Args:
        documents: 분할할 Document 객체 리스트.
        chunk_size: 청크 하나의 최대 길이.
        chunk_overlap: 인접한 청크 간 중첩되는 길이.

    Returns:
        분할된 Document 객체 리스트.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = text_splitter.split_documents(documents)
    return chunks


if __name__ == "__main__":
    pdf_path = "document.pdf"

    if not os.getenv("ANTHROPIC_API_KEY"):
        print("경고: ANTHROPIC_API_KEY가 .env에 설정되어 있지 않습니다.")

    try:
        docs = load_pdf(pdf_path)
        print(f"총 {len(docs)}개의 페이지를 로드했습니다.")
        if docs:
            print("--- 첫 번째 페이지 미리보기 ---")
            print(docs[0].page_content[:300])
            print("--- 메타데이터 ---")
            print(docs[0].metadata)

        chunks = split_documents(docs)
        print(f"총 {len(chunks)}개의 청크로 분할했습니다.")
        if chunks:
            print("--- 첫 번째 청크 ---")
            print(chunks[0].page_content)
    except FileNotFoundError as e:
        print(e)
