# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 프로젝트 개요

LangChain 기반 RAG(검색 증강 생성) 문서 Q&A 챗봇.

- PDF 문서를 로드하여 FAISS 벡터 DB에 저장한다.
- 저장된 벡터 DB를 기반으로 자연어 질문에 답변한다.
- 벡터화에는 HuggingFace 임베딩(로컬 실행)을 사용한다.
- 답변 생성에는 Claude LLM을 사용한다.

## 현재 상태

이 저장소에는 아직 실제 소스 코드가 없다 — 현재는 이 파일과 `.mcp.json`만 존재한다.
프로젝트가 실제로 구성되기 전까지는 빌드/린트/테스트 명령어가 없다. 패키지 매니페스트
(`pyproject.toml` 또는 `requirements.txt`), 진입점(entry point), 테스트 코드가 생기는 즉시
이 파일을 업데이트하여 실제 명령어와 실제 모듈 구조(PDF 로더 → 청크 분할 → FAISS 인덱스 →
리트리버 → Claude LLM 체인)를 기록해야 한다.

## 도구

프로젝트 스코프(`.mcp.json`)에 `context7` MCP 서버가 설정되어 있다. 개발 중 LangChain, FAISS,
HuggingFace 등 최신 라이브러리 문서를 조회하는 데 사용한다.
