"""KekeMind 서버 — 임베딩 추출 + 자동 태그/카테고리 제안.

데이터는 모두 브라우저 IndexedDB에 저장. 서버는 모델 추론만 담당.

사용법:
  python -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt
  uvicorn server:app --host 127.0.0.1 --port 8443 \\
    --ssl-keyfile /tmp/key.pem --ssl-certfile /tmp/cert.pem
  → https://localhost:8443
"""

import os
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

app = FastAPI(title="KekeMind", version="0.1.0")

ROOT = Path(__file__).parent
STATIC_DIR = ROOT / "static"

# -------- 모델 로딩 --------
MODEL_ID = os.getenv("KEKE_MODEL", "kekeappa/kor-static-embedding-512")
print(f"[KekeMind] 모델 로드: {MODEL_ID}")
t0 = time.time()
MODEL = SentenceTransformer(MODEL_ID)
print(f"  완료 ({(time.time()-t0)*1000:.0f}ms, dim={MODEL.get_embedding_dimension()})")


# -------- 기본 카테고리 (자동 분류용) --------
DEFAULT_CATEGORIES = {
    "일상/메모": ["오늘 있었던 일", "기분 메모", "느낀 점", "잡생각"],
    "업무/회의": ["회의 기록", "업무 진행 상황", "프로젝트 회의", "팀 미팅 결과"],
    "학습/공부": ["새로 배운 것", "공부 노트", "강의 내용", "독서 메모"],
    "아이디어": ["새 아이디어", "프로젝트 구상", "비즈니스 아이디어", "창의적 발상"],
    "할일/일정": ["해야 할 일", "마감 일정", "약속 시간", "예정된 일"],
    "맛집/장소": ["맛있는 식당", "가본 카페", "여행지", "데이트 장소"],
    "영화/책": ["본 영화 리뷰", "읽은 책", "드라마 감상", "콘텐츠 후기"],
    "사람/관계": ["만난 사람", "친구 이야기", "가족 일", "동료와 대화"],
    "건강/운동": ["운동 기록", "건강 상태", "병원 방문", "식단"],
    "재정/계약": ["전세 계약", "월급", "지출 내역", "투자 메모"],
}
CAT_NAMES = list(DEFAULT_CATEGORIES.keys())

print("[KekeMind] 카테고리 임베딩 캐시...")
CAT_EMB = []
for name in CAT_NAMES:
    emb = MODEL.encode(DEFAULT_CATEGORIES[name], normalize_embeddings=True)
    centroid = emb.mean(axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
    CAT_EMB.append(centroid)
CAT_EMB = np.array(CAT_EMB)


# -------- 자동 태그 추출 --------
_HANGUL_RE = re.compile(r"[가-힣]+")
_STOP_WORDS = {"오늘", "어제", "내일", "정말", "진짜", "그냥", "그리고", "그래서",
               "하지만", "이거", "저거", "이런", "그런", "저런", "있다", "없다",
               "하고", "하는", "하면", "한다", "했다", "한테", "에게", "이다",
               "되다", "된다", "됐다", "위해", "위한", "에서", "으로", "처럼"}


def extract_keywords(text, top_n=5):
    """간단한 명사 후보 추출 (한국어, 2~6자)."""
    candidates = _HANGUL_RE.findall(text)
    candidates = [w for w in candidates if 2 <= len(w) <= 6 and w not in _STOP_WORDS]
    counter = Counter(candidates)
    return [w for w, _ in counter.most_common(top_n)]


# -------- API --------
class EmbedReq(BaseModel):
    texts: list


class AnalyzeReq(BaseModel):
    text: str
    top_n_categories: int = 3
    top_n_tags: int = 5


@app.post("/api/embed")
def api_embed(req: EmbedReq):
    t = time.time()
    emb = MODEL.encode(req.texts, normalize_embeddings=True, batch_size=64)
    return {"elapsed_ms": (time.time() - t) * 1000,
            "embeddings": emb.tolist(),
            "dim": int(emb.shape[1])}


@app.post("/api/analyze")
def api_analyze(req: AnalyzeReq):
    """텍스트 분석: 임베딩 + 자동 카테고리 + 자동 태그."""
    t = time.time()
    emb = MODEL.encode([req.text], normalize_embeddings=True)[0]

    # 카테고리 자동 추천
    scores = CAT_EMB @ emb
    top_idx = np.argsort(-scores)[: req.top_n_categories]
    suggested_categories = [
        {"name": CAT_NAMES[i], "score": float(scores[i])} for i in top_idx
    ]

    # 자동 태그
    suggested_tags = extract_keywords(req.text, top_n=req.top_n_tags)

    return {
        "elapsed_ms": (time.time() - t) * 1000,
        "embedding": emb.tolist(),
        "dim": int(emb.shape[0]),
        "suggested_categories": suggested_categories,
        "suggested_tags": suggested_tags,
    }


@app.get("/api/info")
def api_info():
    return {
        "model": MODEL_ID,
        "dim": MODEL.get_embedding_dimension(),
        "categories": CAT_NAMES,
        "version": "0.1.0",
    }


# -------- 자연어 회상 (Recall) --------
class RecallReq(BaseModel):
    """클라이언트가 IndexedDB에서 가져온 메모들을 통째로 전송 (또는 임베딩만)
    + 자연어 쿼리 → 관련 메모 Top-K + 자동 요약 문장.

    embeddings는 클라이언트에 이미 있으니, 서버는 쿼리 임베딩만 새로 만들고
    실제 검색은 클라이언트에서 처리하는 게 빠름. 이 API는 보조용.
    """
    query: str


@app.post("/api/recall")
def api_recall(req: RecallReq):
    t = time.time()
    emb = MODEL.encode([req.query], normalize_embeddings=True)[0]
    return {
        "elapsed_ms": (time.time() - t) * 1000,
        "query_embedding": emb.tolist(),
    }


# -------- 자동 요약 (시간 범위) --------
class SummarizeReq(BaseModel):
    """클라이언트가 시간 범위의 메모 텍스트와 임베딩을 함께 전송 → 중심 기반 추출 요약."""
    texts: list
    embeddings: list  # 각 텍스트의 임베딩 (클라이언트에 이미 있음)
    n_sentences: int = 5
    period_label: str = "이번 주"


@app.post("/api/summarize")
def api_summarize(req: SummarizeReq):
    t = time.time()
    if not req.embeddings:
        return {"summary": [], "elapsed_ms": 0}
    embs = np.array(req.embeddings, dtype=np.float32)
    centroid = embs.mean(axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
    sims = embs @ centroid
    n = min(req.n_sentences, len(req.texts))
    top_idx = sorted(np.argsort(-sims)[:n])
    summary = [{"text": req.texts[i], "score": float(sims[i])} for i in top_idx]
    return {
        "elapsed_ms": (time.time() - t) * 1000,
        "period": req.period_label,
        "n_total": len(req.texts),
        "summary": summary,
    }


# -------- 자주 쓰는 패턴 발견 (클러스터링) --------
class PatternsReq(BaseModel):
    texts: list
    embeddings: list
    n_clusters: int = 6
    min_cluster_size: int = 2


@app.post("/api/patterns")
def api_patterns(req: PatternsReq):
    """비슷한 메모들 자동 그룹화 + 빈도 높은 키워드 추출."""
    t = time.time()
    from sklearn.cluster import KMeans

    if len(req.texts) < req.n_clusters:
        return {"clusters": [], "elapsed_ms": 0, "n_total": len(req.texts),
                "note": "메모 수가 너무 적습니다."}

    embs = np.array(req.embeddings, dtype=np.float32)
    k = min(req.n_clusters, len(req.texts))
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(embs)
    labels = km.labels_

    clusters = []
    for c in range(k):
        idx = np.where(labels == c)[0]
        if len(idx) < req.min_cluster_size:
            continue
        cluster_texts = [req.texts[i] for i in idx]
        cluster_embs = embs[idx]
        # 중심에 가장 가까운 텍스트가 대표
        center = km.cluster_centers_[c]
        center = center / (np.linalg.norm(center) + 1e-9)
        sims = cluster_embs @ center
        rep_idx = idx[int(np.argmax(sims))]

        # 클러스터 내 빈도 키워드
        combined = " ".join(cluster_texts)
        keywords = extract_keywords(combined, top_n=5)

        clusters.append({
            "id": int(c),
            "size": int(len(idx)),
            "representative": req.texts[rep_idx],
            "keywords": keywords,
            "members": cluster_texts[:5],  # 처음 5개만
        })

    clusters.sort(key=lambda x: -x["size"])

    return {
        "elapsed_ms": (time.time() - t) * 1000,
        "n_total": len(req.texts),
        "clusters": clusters,
    }


# -------- 정적 파일 / 메인 페이지 --------
@app.get("/", response_class=HTMLResponse)
def index():
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return index_path.read_text(encoding="utf-8")
    return "<h1>KekeMind</h1><p>static/index.html이 필요합니다.</p>"


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
