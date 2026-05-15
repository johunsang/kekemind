# 🧠 KekeMind

> **내 머릿속을 브라우저에 — AI가 자동으로 분류·태그·검색**

한국어 특화 초경량 임베딩 모델([kekeappa/kor-static-embedding-512](https://huggingface.co/kekeappa/kor-static-embedding-512), 68MB)을 활용한 **완전 로컬 개인 메모리** 시스템.

**모든 데이터는 브라우저 IndexedDB에만 저장** — 서버에 메모/기록이 전송되지 않습니다. AI는 임베딩 추출만 담당.

## ✨ 주요 기능

| 탭 | 기능 | 설명 |
|---|---|---|
| 💾 **저장** | 자동 분류 + 자동 태그 | 입력하는 동안 AI가 카테고리·태그를 실시간 제안 (500ms 디바운스) |
| 🔍 **회상** | 자연어 의미 검색 | "지난주 김부장 얘기" → 관련 메모 Top-K 추출 |
| 📅 **자동 일지** | 시간 범위 요약 | 오늘/이번 주/이번 달 메모 자동 핵심 추출 |
| 🔥 **자주 쓰는 주제** | 클러스터링 | 비슷한 메모 자동 그룹화 + 빈도 키워드 |
| 📂 **전체 목록** | 시간순 보기 | 최근 저장 순으로 전체 메모 |
| ⚙️ **백업** | JSON 내보내기/가져오기 | 디바이스 이동 / 영구 보관 |

## 🔒 프라이버시

- **메모 텍스트와 벡터는 브라우저에만 저장** (IndexedDB)
- 서버는 임베딩 추출 시 텍스트를 잠깐 처리할 뿐, 저장하지 않음
- **백엔드를 로컬에 띄워두면** 진짜 100% 오프라인 동작
- 향후 transformers.js + ONNX로 **완전 클라이언트 추론** 예정

## 🚀 빠른 시작

```bash
git clone https://github.com/johunsang/kekemind.git
cd kekemind

# 1. Python 환경
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. HTTPS 인증서 (Chrome HSTS 우회용 자가서명)
openssl req -x509 -newkey rsa:2048 -keyout /tmp/key.pem -out /tmp/cert.pem \
  -days 365 -nodes -subj "/CN=localhost"

# 3. 서버 실행
uvicorn server:app --host 127.0.0.1 --port 8443 \
  --ssl-keyfile /tmp/key.pem --ssl-certfile /tmp/cert.pem
```

브라우저: **https://localhost:8443**
- Chrome 보안 경고 시: 키보드로 `thisisunsafe` 입력 → 통과
- 또는 "고급 → 진행" 버튼 클릭

## 🛠 사용 예시

### 1. 저장 — AI 자동 분류
```
입력: "강남역 4번 출구 '본수제비' 칼국수 진짜 맛집"
   ↓ 500ms 후 AI 자동 추천
카테고리: 맛집/장소 (89%) · 일상/메모 (52%)
태그: #강남역 #본수제비 #칼국수 #맛집
```

### 2. 회상 — 자연어로 과거 찾기
```
질문: "최근에 본 영화 뭐였더라?"
   ↓ ~10ms
1. [0.823] 어제 본 영화 '오펜하이머' 진짜 좋았음
2. [0.671] 왓챠 '폭싹 속았수다' 정말 좋다
```

### 3. 자동 일지 — 시간 범위 요약
```
"이번 주" 클릭 → 24개 메모 → 핵심 5개 추출
1. Q3 신제품 출시 12월 확정
2. OKR Q2 매출 목표 120% 달성
3. 전세 만료일 2026-03-15
...
```

### 4. 자주 쓰는 주제 — 자동 그룹화
```
80개 메모 → 6개 그룹 발견:
  그룹1 (24개): #회의 #업무 #프로젝트
    📌 OKR Q2 진행 회의...
  그룹2 (18개): #맛집 #카페 #강남
    📌 강남역 본수제비 칼국수...
  ...
```

## 🏗 기술 스택

- **임베딩 모델**: [kekeappa/kor-static-embedding-512](https://huggingface.co/kekeappa/kor-static-embedding-512)
  - 한국어 Static Embedding (model2vec 계열, 68MB, 512차원)
  - KorSTS Spearman 0.78, BGE-M3 대비 158배 빠름
  - 한영 cross-lingual 호환 (영어 쿼리도 가능)
- **백엔드**: FastAPI + sentence-transformers
- **프론트엔드**: Vanilla JS + IndexedDB (의존성 0)
- **검색**: 코사인 유사도 (브라우저 CPU에서 1만 개 메모 ~10ms)

## 📋 API

| Endpoint | 용도 |
|---|---|
| `POST /api/embed` | 텍스트 리스트 → 임베딩 |
| `POST /api/analyze` | 텍스트 → 임베딩 + 자동 카테고리 + 자동 태그 |
| `POST /api/recall` | 자연어 쿼리 → 쿼리 임베딩 (클라이언트가 IndexedDB와 비교) |
| `POST /api/summarize` | 메모 모음 → 중심 기반 추출 요약 |
| `POST /api/patterns` | 메모 모음 → KMeans 클러스터 + 키워드 |
| `GET /api/info` | 모델 정보 / 지원 카테고리 |

## 🗺 로드맵

- [x] 자동 카테고리 분류 (10개 기본)
- [x] 자동 태그 추출 (키워드 빈도)
- [x] 자연어 의미 검색
- [x] 시간 범위 자동 일지
- [x] 클러스터링 패턴 발견
- [x] JSON 내보내기/가져오기
- [ ] **Chrome Extension** — 모든 웹사이트 입력란에서 자동 스니펫 추천 + 복붙
- [ ] **transformers.js + ONNX** — 100% 클라이언트 추론 (서버 불필요)
- [ ] **WebGPU 가속** — 1만 개 검색 < 1ms
- [ ] **다중 워크스페이스** — 개인/업무/CS 분리
- [ ] **사용자 정의 카테고리** — 자동 카테고리 학습
- [ ] **PWA** — 오프라인 동작

## 🤝 활용 시나리오

- **개인 메모**: 일기, 생각, 메모, URL, 인용구
- **CS 상담사**: 자주 쓰는 답변 템플릿 저장 + 고객 질문에 따른 자동 추천
- **개발자**: 코드 스니펫, 명령어, 트러블슈팅 기록
- **연구원**: 논문 메모, 인사이트, 참고 자료
- **세일즈**: 미팅 노트, 클라이언트 정보, 협상 패턴

## 📦 관련 프로젝트

- [kor-static-embedding-512](https://github.com/johunsang/kor-static-embedding-512) — 사용 중인 한국어 임베딩 모델 학습 코드

## 라이선스

Apache 2.0
