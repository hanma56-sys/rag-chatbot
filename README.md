# RAG 문서 Q&A 챗봇 (교육용)

> PDF 문서 하나를 던져주면, 그 문서 내용을 근거로 자연어 질문에 답하는 작은 챗봇을 만드는 프로젝트입니다.
> **대상 독자**: AI/ML 배경지식은 없지만 웹 개발(특히 백엔드/API) 경험이 있는 개발자.
> 최대한 이미 알고 있는 개념(DB 인덱스, 미들웨어 파이프라인, 템플릿 엔진 등)에 빗대어 설명합니다.

---

## 1. 이 프로젝트가 하는 일

일반적인 ChatGPT/Claude 같은 LLM(대형 언어 모델)은 "학습 당시까지 알던 지식"으로만 답합니다.
내가 가진 사내 문서나 PDF 파일 내용은 당연히 모릅니다.

이 문제를 해결하는 방법이 **RAG(Retrieval-Augmented Generation, 검색 증강 생성)** 입니다.
아이디어는 단순합니다.

> "LLM이 모르는 내용이면, 질문할 때 관련 문서 내용을 같이 첨부해서 물어보자."

즉,

1. PDF 문서를 미리 잘게 쪼개서 검색 가능한 형태로 저장해두고 (인덱싱)
2. 사용자가 질문하면, 그 질문과 **의미가 비슷한** 문서 조각을 찾아서 (검색)
3. "이 문서 내용을 참고해서 질문에 답해줘" 라고 LLM에게 문서 조각 + 질문을 같이 전달합니다 (생성)

이 프로젝트는 이 3단계를 각각 하나의 파이썬 스크립트로 나눠서 구현합니다.

---

## 2. 핵심 개념 이해하기 (비유로)

AI 용어가 낯설다면 아래 표부터 읽어보세요. 웹 개발에서 이미 써본 개념에 빗댔습니다.

| AI 용어 | 이게 뭔가요 | 웹 개발에 빗대면 |
|---|---|---|
| **임베딩 (Embedding)** | 텍스트를 "의미를 담은 숫자 배열(벡터)"로 변환하는 것. 의미가 비슷한 문장은 벡터 공간에서 서로 가까운 위치에 놓입니다. | 해시(hash)와 비슷하게 텍스트 → 숫자로 바꾸지만, 해시와 달리 "비슷한 의미 = 비슷한 값"이 보장됩니다. 지도 위의 좌표라고 생각하면 쉽습니다. |
| **벡터 스토어 (Vector Store)** | 임베딩(벡터)들을 저장하고, "이 벡터와 가장 가까운 벡터들"을 빠르게 찾아주는 저장소. | DB의 인덱스와 비슷한 역할이지만, `WHERE id = 1` 같은 정확한 매칭이 아니라 `ORDER BY 유사도 LIMIT k` 같은 **최근접 이웃 검색(k-NN)**을 합니다. |
| **FAISS** | Meta(구 Facebook)가 만든 벡터 유사도 검색 라이브러리. 이 프로젝트에서 벡터 스토어 구현체로 사용합니다. | SQLite처럼, 별도 서버 없이 로컬 파일로 동작하는 "벡터 전용 DB 엔진"이라고 보면 됩니다. |
| **청크 (Chunk)** | 긴 문서를 일정 크기(예: 1000자)로 잘라낸 조각. | 큰 로그 파일을 한 줄씩(또는 레코드 단위로) 나눠서 검색 인덱스를 만드는 것과 비슷합니다. 문서 전체를 통째로 임베딩하면 너무 뭉뚱그려져서 검색 정확도가 떨어지기 때문에 잘게 나눕니다. |
| **리트리버 (Retriever)** | "질문과 의미가 비슷한 청크 k개를 찾아줘"를 실행하는 컴포넌트. | `SELECT * FROM chunks ORDER BY similarity(embedding, 질문벡터) LIMIT 3` 같은 쿼리를 실행하는 함수라고 생각하면 됩니다. |
| **LLM (Claude)** | 질문 + 참고 문서를 받아서 자연어 답변을 생성하는 모델. API로 호출합니다(유료). | REST API로 호출하는 외부 서비스입니다. 다만 결정적(deterministic)이지 않고, 프롬프트(입력 텍스트) 품질에 따라 답변 품질이 크게 달라집니다. |
| **프롬프트 (Prompt)** | LLM에게 보내는 지시문 템플릿. `{context}`, `{question}` 같은 변수를 채워서 완성합니다. | EJS/Handlebars 같은 템플릿 엔진에서 변수를 채워 최종 HTML을 만드는 것과 동일한 개념입니다. |
| **LCEL 체인 (LangChain Expression Language)** | `A \| B \| C` 형태로 여러 단계를 파이프처럼 연결하는 LangChain의 문법. | Express.js의 미들웨어 체인(`app.use(mw1).use(mw2)`)이나 Unix 파이프(`cat file \| grep x \| sort`)와 동일한 발상입니다. 앞 단계의 출력이 다음 단계의 입력이 됩니다. |

### 전체 흐름을 한 문장으로

> **PDF → (읽기) → (청크로 분할) → (임베딩으로 벡터화) → (FAISS에 저장) → (질문과 유사한 청크 검색) → (청크 + 질문을 프롬프트에 채워 Claude에게 전달) → 답변**

---

## 3. 프로젝트 구조

```
rag-chatbot/
├── 01_load_documents.py     # 1단계: PDF 로드 + 청크 분할
├── 02_build_vectorstore.py  # 2단계: 임베딩 + FAISS 인덱스 생성/저장/로드
├── 03_qa_chain.py           # 3단계: 검색 + Claude LLM으로 질의응답
├── document.pdf             # 인덱싱 대상 PDF 파일 (직접 교체해서 사용)
├── faiss_index/             # 2단계 실행 후 생성되는 FAISS 인덱스 파일 (index.faiss, index.pkl)
├── requirements.txt         # 파이썬 패키지 의존성 목록
├── .env                     # ANTHROPIC_API_KEY 등 비밀 값 (git에 커밋되지 않음)
├── .gitignore
└── venv/                    # 파이썬 가상환경
```

---

## 4. 시작하기 (설치)

### 4.1. 필요한 것

- Python 3.10 이상
- Anthropic API 키 ([console.anthropic.com](https://console.anthropic.com)에서 발급, 계정에 **크레딧 충전** 필요 — 3단계 실행 시 실제 과금됩니다)

### 4.2. 가상환경 설정 및 패키지 설치

```bash
# 가상환경이 이미 있다면 활성화만 하면 됩니다
source venv/bin/activate

# 처음 설정하는 경우
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 4.3. 환경 변수 설정

프로젝트 루트에 `.env` 파일을 만들고 API 키를 넣습니다.

```bash
ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxxxxxx
```

`.env`는 `.gitignore`에 등록되어 있어 git에 커밋되지 않습니다.

### 4.4. 대상 PDF 준비

`document.pdf`라는 이름으로 프로젝트 루트에 PDF 파일을 두면 됩니다. (파일명을 바꾸려면 각 스크립트의 `pdf_path` 변수를 수정하세요.)

---

## 5. 실행 방법 (순서대로)

이 파이프라인은 **"인덱싱(1~2단계)은 문서가 바뀔 때만 한 번, 질의응답(3단계)은 매번"** 이라는 구조입니다. 웹 서버로 치면 1~2단계는 "빌드 타임에 검색 인덱스를 굽는 작업", 3단계는 "런타임에 요청을 처리하는 API 핸들러"에 해당합니다.

### 1단계 — PDF 로드 및 청크 분할

```bash
python 01_load_documents.py
```

PDF를 페이지 단위 `Document` 객체로 읽고, 다시 1000자 단위(200자씩 겹치게)로 잘게 나눕니다. 이 스크립트는 **저장은 하지 않고** 결과를 화면에 출력만 합니다 — 다음 단계에서 재사용할 함수(`load_pdf`, `split_documents`)를 제공하는 역할이 큽니다.

### 2단계 — 벡터 스토어 생성

```bash
python 02_build_vectorstore.py
```

1단계 결과(청크)를 HuggingFace 임베딩 모델(`all-MiniLM-L6-v2`, 로컬에서 무료로 실행됨)로 벡터화하고, `faiss_index/` 폴더에 저장합니다. 그 다음 저장된 인덱스를 다시 불러와 정상 동작하는지 확인하고, 검색 테스트까지 수행합니다.

> 첫 실행 시 HuggingFace에서 임베딩 모델(약 80MB)을 다운로드하므로 시간이 조금 걸릴 수 있습니다.

### 3단계 — 질문에 답하기

```bash
python 03_qa_chain.py
```

`faiss_index/`에서 벡터 스토어를 불러오고, 질문과 유사한 청크 3개를 검색한 뒤, 그 내용을 컨텍스트로 Claude(`claude-sonnet-4-6`)에게 전달해 답변을 생성합니다. 답변과 함께 **어떤 문서 조각을 근거로 답했는지**도 같이 출력합니다.

> ⚠️ 이 단계는 Anthropic API를 실제로 호출하므로 **비용이 발생**하고, API 키에 크레딧이 없으면 다음과 같은 에러가 납니다.
> `anthropic.BadRequestError: ... Your credit balance is too low ...`
> → console.anthropic.com에서 크레딧을 충전하세요.

---

## 6. 각 스크립트 자세히 보기

### `01_load_documents.py`

| 함수 | 역할 |
|---|---|
| `load_pdf(file_path)` | `PyPDFLoader`로 PDF를 읽어 페이지별 `Document` 리스트로 반환 |
| `split_documents(documents, chunk_size=1000, chunk_overlap=200)` | `RecursiveCharacterTextSplitter`로 문서를 청크 단위로 분할 |

`chunk_overlap`(겹침)을 두는 이유: 청크 경계에서 문장이 잘려 문맥이 끊기는 것을 완화하기 위해, 앞 청크의 끝부분을 다음 청크 시작에 일부 반복해서 넣습니다.

### `02_build_vectorstore.py`

| 함수 | 역할 |
|---|---|
| `get_embeddings()` | `sentence-transformers/all-MiniLM-L6-v2` 기반 임베딩 모델 생성 |
| `build_vectorstore(chunks, embeddings)` | 청크들을 벡터화해서 FAISS 벡터 스토어 객체 생성 |
| `save_vectorstore(vectorstore, index_dir)` | 벡터 스토어를 로컬 폴더에 저장 (`faiss_index/`) |
| `load_vectorstore(embeddings, index_dir)` | 저장된 벡터 스토어를 다시 불러옴 |

#### HuggingFace 임베딩 모델이란?

**HuggingFace**는 오픈소스 AI 모델들을 공유하는 플랫폼(허브)입니다. GitHub이 코드를 위한 곳이라면, HuggingFace는 학습된 모델(가중치 파일)을 위한 곳이라고 보면 됩니다.

이 프로젝트에서는 그중 `sentence-transformers/all-MiniLM-L6-v2` 모델을 사용합니다. 텍스트(문장/문단)를 **384차원 숫자 벡터**로 변환하는 모델로, 의미가 비슷한 문장일수록 벡터 공간에서 가까운 위치에 놓이도록 학습되어 있습니다.

```
"강아지가 뛰어논다"      → [0.12, -0.45, 0.88, ...] (384개 숫자)
"개가 놀고 있다"         → [0.14, -0.42, 0.85, ...] (위 벡터와 매우 가까움)
"오늘 주가가 올랐다"      → [0.91,  0.03, -0.20, ...] (위 벡터들과 멂)
```

**왜 이 모델을 골랐나 (LLM인 Claude와의 차이)**

| 구분 | 임베딩 모델 (`all-MiniLM-L6-v2`) | LLM (Claude) |
|---|---|---|
| 하는 일 | 텍스트 → 숫자 벡터 변환만 | 텍스트를 "이해"하고 새 텍스트 생성 |
| 실행 위치 | 로컬 컴퓨터 (다운로드 후 오프라인 실행) | Anthropic 서버 (API 호출) |
| 비용 | 무료 | API 호출당 과금 |
| 크기 | 약 80MB (가벼움) | 서버에서 실행되는 초대형 모델 |

즉 "검색용 벡터화"는 가볍고 공짜인 로컬 모델(HuggingFace)에게 맡기고, "실제 답변 생성"만 유료 LLM(Claude)에게 맡기는 구조입니다. 문서 전체를 매번 Claude에게 보내 벡터화시키면 비용이 크게 들기 때문에, 이렇게 역할을 나누는 게 일반적인 RAG 설계 패턴입니다. `all-MiniLM-L6-v2`는 그중에서도 속도/정확도 균형이 좋아 튜토리얼·소규모 프로젝트에서 가장 흔히 쓰이는 임베딩 모델입니다.

`load_vectorstore`는 내부적으로 `allow_dangerous_deserialization=True` 옵션을 사용합니다. FAISS 인덱스 저장 파일은 Python의 `pickle` 형식을 일부 사용하는데, pickle은 임의 코드 실행이 가능한 포맷이라 LangChain이 기본적으로 로드를 막아둔 것입니다. **본인이 직접 생성한 인덱스만 신뢰하고 로드**한다는 전제하에 이 옵션을 켭니다 — 출처를 알 수 없는 `faiss_index/` 폴더를 그대로 받아서 로드하면 안 됩니다.

### `03_qa_chain.py`

| 함수 | 역할 |
|---|---|
| `get_llm(model_name)` | Claude LLM(`ChatAnthropic`) 인스턴스 생성 |
| `format_docs(docs)` | 검색된 문서 조각들을 하나의 문자열로 합침 |
| `build_qa_chain(vectorstore, llm, k)` | 리트리버 + 프롬프트 + LLM을 LCEL로 연결한 체인 생성 |
| `ask_question(question, qa_chain, retriever)` | 질문을 실행하고 답변 + 참조 문서를 출력·반환 |

LCEL 체인 부분만 조금 풀어서 보면:

```python
qa_chain = (
    RunnableParallel(context=retriever | format_docs, question=RunnablePassthrough())
    | prompt   # {context}, {question}을 채운 프롬프트 생성
    | llm      # Claude 호출
    | StrOutputParser()  # 응답에서 텍스트만 추출
)
```

- `RunnableParallel(...)`: `context`와 `question`을 **동시에** 준비합니다. `context`는 리트리버로 검색한 뒤 텍스트로 합친 것, `question`은 입력받은 질문 그대로(`RunnablePassthrough`)입니다.
- `| prompt`: 위에서 준비한 `context`/`question`을 템플릿에 채워 넣습니다.
- `| llm`: 완성된 프롬프트를 Claude에게 보냅니다.
- `| StrOutputParser()`: Claude 응답 객체에서 순수 텍스트만 뽑아냅니다.

Express.js 미들웨어에 익숙하다면, 이 4단계를 `req → context/question 준비 → 템플릿 렌더링 → 외부 API 호출 → 응답 텍스트 추출` 하는 미들웨어 체인이라고 생각하면 자연스럽습니다.

---

## 7. 자주 만나는 문제 (트러블슈팅)

| 증상 | 원인 | 해결 |
|---|---|---|
| `DeprecationWarning: langchain-community is being sunset` | `FAISS`, `PyPDFLoader`를 아직 `langchain-community` 패키지에서 가져오고 있음 (해당 패키지는 유지보수 축소 예정) | 지금 당장 동작에는 문제없음. 추후 `langchain-huggingface`/전용 FAISS 패키지 등 standalone 패키지로 옮기는 마이그레이션이 필요할 수 있음 |
| `Warning: You are sending unauthenticated requests to the HF Hub` | HuggingFace 임베딩 모델을 다운로드할 때 `HF_TOKEN`(HuggingFace 계정 토큰)이 없어서 뜨는 경고 | 무시해도 동작에는 문제없음. 다운로드 속도 제한이 더 엄격해질 뿐 |
| `anthropic.BadRequestError: Your credit balance is too low` | Anthropic API 계정에 크레딧이 없음 | console.anthropic.com → Plans & Billing에서 크레딧 충전 |
| `FileNotFoundError: FAISS 인덱스를 찾을 수 없습니다` | `02_build_vectorstore.py`를 먼저 실행하지 않아 `faiss_index/`가 없음 | `03_qa_chain.py` 실행 전에 `02_build_vectorstore.py`를 먼저 실행 |
| 검색 결과가 질문과 전혀 관련 없어 보임 | `document.pdf` 내용에 애초에 그 주제가 없음 | 벡터 검색은 "저장된 문서 중 가장 비슷한 것"을 찾을 뿐, 관련 내용이 없어도 뭔가는 반환합니다. PDF 내용을 확인하세요 |

---

## 8. 용어집 (Glossary)

- **LLM (Large Language Model)**: 방대한 텍스트로 학습되어 자연어를 이해·생성하는 모델. 이 프로젝트에서는 Anthropic의 Claude를 사용합니다.
- **임베딩 모델**: 텍스트를 벡터로 변환하는 모델. 여기서는 LLM 호출과 달리 **로컬 컴퓨터에서 무료로** 실행됩니다.
- **RAG**: LLM이 모르는 외부 지식을, 검색을 통해 프롬프트에 실시간으로 주입하는 기법.
- **LangChain**: RAG 같은 LLM 애플리케이션을 조립하기 쉽게 만들어주는 파이썬(및 JS) 프레임워크. 이 프로젝트가 사용하는 뼈대입니다.
- **LCEL**: LangChain에서 여러 처리 단계를 `|` 연산자로 연결하는 문법.

---

## 9. 다음에 시도해볼 만한 것

- `document.pdf` 하나가 아니라 여러 PDF를 한 번에 인덱싱하기
- `ask_question()`을 반복 호출하는 CLI 대화 루프 만들기
- FastAPI/Flask로 감싸서 웹 API로 노출하기
- 대화 기록(멀티턴 문맥)을 프롬프트에 포함시켜 이전 질문을 기억하게 만들기
