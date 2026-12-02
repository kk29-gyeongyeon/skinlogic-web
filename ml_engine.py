"""
SkinLogic Stage 2 ML Engine (ml_engine.py)
외부 LLM 없이 skinlogic.db(화장품 509종 × 2,100+ 전성분) + scikit-learn/numpy 기반으로 구축된 경량 AI/ML 엔진:

1. 1% 경계 앵커(1% Line Anchor) + 완만한 고원 가중치(Soft Plateau Weighting) + 명시 농도 보정:
   - 화장품법상 함량 비공개 및 전성분 총 개수 차이(3개 vs 40개)에 따른 단순 순위 왜곡을 최소화
2. 전성분 함량 가중 TF-IDF + TruncatedSVD(64차원) 임베딩 기반 유사 제품(Dupe) & 안전 대체품 ML 추천
3. 전성분 텍스트 전용 6대 역할군(클렌징/선케어/마스크팩/토너/세럼/크림) 지도학습 분류기 + XAI 기여 성분 추출
4. 사용자 피부 반응 피드백(👍 잘 맞음 / 👎 자극·트러블) 기반 베이지안 로그-오즈비(Bayesian Log-Odds) 개인화 적응 학습
"""

import os
import re
import math
import sqlite3
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.metrics import confusion_matrix

from ingredient_mapper import extract_standard_ingredients, CONCERN_TARGET_INGREDIENTS

# ==============================================================================
# 1. 화장품 처방학 기반 1% 경계 앵커(1% Line) & 완만한 고원 가중치(Soft Plateau)
# ==============================================================================
# 처방상 법적/제형적 상한으로 인해 거의 항상 1% 이하 구간에 위치하는 대표 앵커 성분
STRICT_ONE_PERCENT_ANCHORS = (
    "카보머", "잔탄검", "알지닌", "아르지닌", "트로메타민", "다이소듐이디티에이",
    "소듐파이테이트", "페녹시에탄올", "클로페네신", "에틸헥실글리세린",
    "향료", "아데노신", "소듐폴리아크릴레이트", "암모늄아크릴로일다이메틸타우레이트",
    "아크릴레이트/c10-30", "시트릭애씨드", "소듐시트레이트", "토코페롤",
    "알란토인", "하이드록시아세토페논", "카프릴릴글라이콜", "에틸헥실글리세린"
)

# 1~2% 경계 부근에 흔히 등장하는 보조 앵커 (엄격 앵커가 없을 때 직후를 경계로 추정)
SOFT_ONE_PERCENT_ANCHORS = ("1,2-헥산다이올", "펜틸렌글라이콜")

# 개인 피드백 학습 시 모든 제품에 공통으로 들어가 의심 성분 노이즈가 되는 최상위 범용 용매
UBIQUITOUS_SOLVENT_STOP = {
    "정제수", "글리세린", "부틸렌글라이콜", "다이프로필렌글라이콜",
    "프로판다이올", "1,2-헥산다이올", "메틸프로판다이올", "에틸헥실글리세린",
    "카프릴릴글라이콜", "펜틸렌글라이콜", "다이소듐이디티에이"
}

# 6대 역할군 메타 정보 (UI 드롭다운 매핑 포함)
ROLE_META: Dict[str, Dict[str, str]] = {
    "CLEANSING": {"label": "클렌징(폼/오일/워터)", "default_item_type": "클렌징 폼/젤", "sub_category": "Cleansing"},
    "SUNCARE": {"label": "선케어(선크림/선세럼/선스틱)", "default_item_type": "선크림/로션", "sub_category": "SunCare"},
    "MASKPACK": {"label": "마스크팩(시트/하이드로겔/워시오프)", "default_item_type": "시트마스크", "sub_category": "MaskPack"},
    "TONER": {"label": "스킨/토너 · 토너패드", "default_item_type": "스킨/토너", "sub_category": "Skincare"},
    "SERUM": {"label": "에센스/세럼/앰플", "default_item_type": "에센스/세럼/앰플", "sub_category": "Skincare"},
    "CREAM": {"label": "크림/로션/밤", "default_item_type": "크림/밤", "sub_category": "Skincare"}
}

# 전성분만 보고 제형 특성을 파악하기 위한 구조적 처방 시그널 키워드
UV_FILTER_CUES = (
    "징크옥사이드", "티타늄디옥사이드", "에칠헥실트리아존", "디에칠아미노하이드록시벤조일",
    "비스-에칠헥실옥시페놀", "에칠헥실메톡시신나메이트", "호모살레이트", "에칠헥실살리실레이트",
    "테레프탈릴리덴디캠퍼설포닉애씨드", "폴리실리콘-15", "드로메트리졸", "옥토크릴렌",
    "부틸옥틸살리실레이트", "다이부틸아디페이트"
)
SURFACTANT_CUES = (
    "코코일", "라우릴", "라우레스", "글루코사이드", "베타인", "미리스틱애씨드",
    "라우릭애씨드", "포타슘하이드록사이드", "솔베스-30", "피이지-20글리세릴",
    "소듐메틸코코일타우레이트", "코카미도프로필", "이세티오네이트", "글라이시네이트", "글루타메이트"
)
HEAVY_EMOLLIENT_CUES = (
    "시어버터", "세테아릴알코올", "세틸에틸헥사노에이트", "카프릴릭/카프릭트라이글리세라이드",
    "스쿠알란", "비즈왁스", "칸데릴라왁스", "카나우바왁스", "세테아릴올리베이트",
    "소르비탄올리베이트", "폴리글리세릴-3메틸글루코오스", "하이드로제네이티드폴리데센",
    "마카다미아씨오일", "호호바씨오일", "다이메티콘", "페트롤라툼"
)
HYDROGEL_MASK_CUES = (
    "카라기난", "로커스트콩검", "캐롭검", "구아검", "아가", "셀룰로오스검",
    "포타슘클로라이드", "글루코만난", "젤란검", "하이드록시에틸셀룰로오스", "알진"
)
CLEANSING_OIL_CUES = (
    "돌콩오일", "해바라기씨오일", "에틸헥실팔미테이트", "세틸에틸헥사노에이트",
    "솔베스-30테트라올리에이트", "피이지-20글리세릴트라이아이소스테아레이트",
    "아이소프로필미리스테이트", "미네랄오일"
)

# 안전 대체품 필터용 기피 카테고리 (main.py의 AVOID_RULE_CATALOG와 일관 유지)
SAFE_FATTY_ALCOHOLS = (
    "세테아릴알코올", "세틸알코올", "스테아릴알코올", "베헤닐알코올",
    "미리스틸알코올", "올레일알코올", "라우릴알코올", "아라키딜알코올",
    "벤질알코올", "페네틸알코올", "판테닐", "바틸알코올"
)

SAFE_FILTER_PATTERNS: Dict[str, Dict[str, Any]] = {
    "fragrance_eo": {
        "label": "향료·에센셜오일 제외",
        "tokens": (
            "향료", "리모넨", "리날룰", "시트로넬올", "제라니올", "유제놀", "시트랄",
            "라벤더오일", "오렌지껍질오일", "레몬껍질오일", "베르가모트오일",
            "로즈마리잎오일", "유칼립투스잎오일", "페퍼민트오일", "광귤껍질오일"
        )
    },
    "drying_alcohol": {
        "label": "건조 유발 알코올(에탄올) 제외",
        "tokens": ("변성알코올", "에탄올", "에칠알코올", "에틸알코올", "이소프로필알코올", "알코올디네이처"),
        "fatty_safe": True
    },
    "comedogenic_oil": {
        "label": "모공 막힘 오일/시어버터 제외",
        "tokens": (
            "시어버터", "코코넛야자오일", "코코넛오일", "미네랄오일", "페트롤라툼",
            "바세린", "이소프로필미리스테이트", "이소프로필팔미테이트", "미리스틱애씨드", "라놀린"
        )
    },
    "retinol": {
        "label": "레티놀 제외",
        "tokens": ("레티놀", "레티날", "레티닐팔미테이트", "하이드록시피나콜론레티노에이트")
    },
    "aha_bha": {
        "label": "AHA/BHA 각질산 제외",
        "tokens": ("글라이콜릭애씨드", "락틱애씨드", "만델릭애씨드", "말릭애씨드", "살리실릭애씨드", "베타인살리실레이트")
    },
    "essential_oil": {
        "label": "에센셜오일 제외",
        "tokens": ("라벤더오일", "오렌지껍질오일", "레몬껍질오일", "베르가모트오일", "로즈마리잎오일", "유칼립투스잎오일", "페퍼민트오일", "티트리잎오일")
    }
}

RE_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
RE_PPM = re.compile(r"(\d+(?:,\d+)*(?:\.\d+)?)\s*ppm", re.IGNORECASE)
RE_PARENS = re.compile(r"\([^)]*\)|\[[^\]]*\]")


def _classify_db_macro_role(item_type: str, product_name: str, sub_category: str) -> str:
    """DB 메타 정보(학습 라벨 생성 전용 — 추론 입력 피처에는 절대 사용 안 함)"""
    it = (item_type or "").strip()
    nm = (product_name or "").strip()
    cat = (sub_category or "").strip()
    combined = f"{it} {nm}"

    if cat == "Cleansing" or any(k in combined for k in ("클렌징", "클렌저", "세안", "리무버", "폼클렌징", "파우더 워시")):
        return "CLEANSING"
    if cat == "SunCare" or any(k in combined for k in ("선크림", "선세럼", "선젤", "선플루이드", "선스틱", "선쿠션", "선팩트", "선스프레이", "선케어", "애프터선", "톤업/커버 선")):
        return "SUNCARE"
    if "토너패드" in it or "스킨/토너" in it or "미스트/픽서" in it:
        return "TONER"
    if cat == "MaskPack" or any(k in it for k in ("마스크", "특수팩", "패치", "코팩")):
        return "MASKPACK"
    if any(k in it for k in ("크림", "로션", "에멀젼", "올인원", "아이케어")):
        return "CREAM"
    if any(k in it for k in ("에센스", "세럼", "앰플")):
        return "SERUM"
    if any(k in nm for k in ("토너", "스킨", "패드", "미스트")):
        return "TONER"
    if any(k in nm for k in ("크림", "로션", "에멀젼", "밤")):
        return "CREAM"
    return "SERUM"


def parse_ingredients_with_meta(raw_text: str) -> List[Tuple[str, Optional[float]]]:
    """
    전성분 원문에서 (정규화 성분명, 명시 농도 % 또는 None) 리스트를 함량 순서대로 추출합니다.
    """
    if not raw_text:
        return []
    text = str(raw_text)
    protected = re.sub(r"(\d)\s*,\s*(\d)\s*-", r"\1__NC__\2-", text)
    results: List[Tuple[str, Optional[float]]] = []
    seen = set()

    for part in re.split(r"[,;，、\n]+", protected):
        raw_part = part.replace("__NC__", ",").strip()
        if not raw_part:
            continue

        # 괄호 안 명시 농도(% 또는 ppm) 파싱
        explicit_pct: Optional[float] = None
        m_pct = RE_PCT.search(raw_part)
        if m_pct:
            try:
                explicit_pct = float(m_pct.group(1))
            except ValueError:
                pass
        else:
            m_ppm = RE_PPM.search(raw_part)
            if m_ppm:
                try:
                    ppm_val = float(m_ppm.group(1).replace(",", ""))
                    explicit_pct = ppm_val / 10000.0
                except ValueError:
                    pass

        cleaned = RE_PARENS.sub("", raw_part)
        cleaned = re.sub(r"^(전성분|성분명|성분)\s*[:：]?\s*", "", cleaned)
        tok = re.sub(r"\s+", "", cleaned).strip(" .:-*•·")
        if len(tok) < 2:
            continue
        tok_key = tok.lower()
        if tok_key not in seen:
            seen.add(tok_key)
            results.append((tok, explicit_pct))

    return results


def compute_ingredient_weights(raw_text: str) -> Dict[str, Any]:
    """
    [핵심 보정 기법] 1% 경계 앵커(1% Line) + 완만한 고원 가중치(Soft Plateau Weighting):
    - 전성분 3개짜리 제품과 40개짜리 제품에서 동일 함량(예: 2%) 성분이 순위 차이만으로
      과도하게 왜곡되지 않도록, 점증제·방부제·킬레이트제 등 1% 경계 앵커를 먼저 탐지합니다.
    - 앵커 앞쪽(주성분 구간, >1%): 완만한 고원 감쇠 (1.00 -> 0.85)로 동등하게 주성분 대우
    - 앵커 뒤쪽(미량 구간, <=1%): 확실한 하향 감쇠 (0.55 -> 0.35)로 컨셉 성분·L2 분모 왜곡 차단
    - 괄호에 실제 농도(%, ppm)가 명시된 경우 이를 직접 보정에 반영
    """
    items = parse_ingredients_with_meta(raw_text)
    n = len(items)
    if n == 0:
        return {
            "weights": {},
            "ordered_tokens": [],
            "anchor_ingredient": None,
            "anchor_index": None,
            "major_ingredients": [],
            "trace_ingredients": []
        }

    # 1) 1% 경계 앵커 위치 추정
    anchor_idx: Optional[int] = None
    anchor_name: Optional[str] = None

    for idx, (tok, _) in enumerate(items):
        if idx < 2:
            continue
        tl = tok.lower()
        if any(mk in tl for mk in STRICT_ONE_PERCENT_ANCHORS):
            anchor_idx = idx
            anchor_name = tok
            break

    if anchor_idx is None:
        for idx, (tok, _) in enumerate(items):
            if idx < 4:
                continue
            tl = tok.lower()
            if any(mk in tl for mk in SOFT_ONE_PERCENT_ANCHORS):
                anchor_idx = min(n, idx + 1)
                anchor_name = f"{tok} 이후"
                break

    # 앵커가 전혀 없는 짧은 전성분(예: 3~12개)은 전부를 주성분 구간으로 대우;
    # 앵커가 없는 매우 긴 전성분(>15개)만 완만한 폴백 경계(상위 12개) 적용
    effective_boundary = anchor_idx if anchor_idx is not None else (n if n <= 15 else 12)

    weights: Dict[str, float] = {}
    major_ings: List[str] = []
    trace_ings: List[str] = []

    for idx, (tok, explicit_pct) in enumerate(items):
        if idx < effective_boundary:
            # 주성분 구간: 완만한 고원 감쇠 (3위 0.97 vs 6위 0.925 -> 5% 미만 차이)
            w = max(0.85, 1.00 - 0.015 * idx)
            major_ings.append(tok)
        else:
            # 1% 경계 이후 미량 구간: 명확한 감쇠로 미량 추출물 30개에 의한 L2 노름 왜곡 방지
            offset = idx - effective_boundary
            w = max(0.35, 0.55 - 0.008 * offset)
            trace_ings.append(tok)

        # 명시 농도(% / ppm)가 표기된 경우 실제 함량에 맞게 보정
        if explicit_pct is not None:
            if explicit_pct >= 2.0:
                w = max(w, 1.15)
            elif explicit_pct >= 0.5:
                w = max(w, 0.92)
            elif explicit_pct < 0.05:
                w = min(w, 0.42)

        weights[tok] = round(w, 4)

    return {
        "weights": weights,
        "ordered_tokens": [t for t, _ in items],
        "anchor_ingredient": anchor_name,
        "anchor_index": anchor_idx,
        "effective_boundary": effective_boundary,
        "major_ingredients": major_ings,
        "trace_ingredients": trace_ings
    }


def _extract_structural_features(ordered_tokens: List[str], effective_boundary: int) -> np.ndarray:
    """오직 전성분 텍스트에서만 추출하는 6개 제형 구조 피처 (제품명/브랜드 누출 0%)"""
    n = max(1, len(ordered_tokens))
    lower_toks = [t.lower() for t in ordered_tokens]
    top12 = lower_toks[:12]

    uv_cnt = sum(1 for t in lower_toks if any(c in t for c in UV_FILTER_CUES))
    surf_top = sum(1 for t in top12 if any(c in t for c in SURFACTANT_CUES))
    emoll_top = sum(1 for t in top12 if any(c in t for c in HEAVY_EMOLLIENT_CUES))
    hydro_cnt = sum(1 for t in lower_toks if any(c in t for c in HYDROGEL_MASK_CUES))
    oil_top = sum(1 for t in top12[:6] if any(c in t for c in CLEANSING_OIL_CUES))
    water_first = 1.0 if (lower_toks and "정제수" in lower_toks[0]) else 0.0

    return np.array([
        math.log1p(n),
        min(1.0, effective_boundary / float(n)),
        float(uv_cnt),
        float(surf_top),
        float(emoll_top),
        float(hydro_cnt) + (0.5 * float(oil_top)),
        water_first
    ], dtype=np.float32)


def _has_excluded_pattern(ordered_tokens: List[str], exclude_keys: List[str], exclude_custom: List[str]) -> List[str]:
    """안전 대체품 필터용 기피 패턴/개인 의심 성분 포함 여부 검사"""
    hit_reasons: List[str] = []
    lower_toks = [t.lower() for t in ordered_tokens]

    for k in (exclude_keys or []):
        spec = SAFE_FILTER_PATTERNS.get(k)
        if not spec:
            continue
        is_fatty_safe = spec.get("fatty_safe", False)
        for tok in lower_toks:
            if is_fatty_safe:
                if any(sf in tok for sf in SAFE_FATTY_ALCOHOLS):
                    continue
                if tok == "알코올" or any(p in tok for p in spec["tokens"]):
                    hit_reasons.append(spec["label"])
                    break
            else:
                if any(p in tok for p in spec["tokens"]):
                    hit_reasons.append(spec["label"])
                    break

    for custom_ing in (exclude_custom or []):
        ci = re.sub(r"\s+", "", str(custom_ing or "")).lower()
        if len(ci) < 2:
            continue
        if any(ci in tok or tok in ci for tok in lower_toks):
            hit_reasons.append(f"'{custom_ing}' 포함")

    return hit_reasons


# ==============================================================================
# 2. 통합 ML 엔진 클래스 (싱글톤으로 기동 시 0.3초 이내 로드 · 메모리 < 5MB)
# ==============================================================================
class SkinLogicMLEngine:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.is_ready = False

        # 카탈로그 인덱스
        self.catalog: List[Dict[str, Any]] = []
        self.pid_to_idx: Dict[int, int] = {}

        # 1% 앵커 가중 TF-IDF + SVD 임베딩 자산
        self.vocab_to_idx: Dict[str, int] = {}
        self.idx_to_vocab: List[str] = []
        self.idf_vec: np.ndarray = np.array([], dtype=np.float32)
        self.doc_freq: Dict[str, int] = {}
        self.sparse_matrix: Optional[sparse.csr_matrix] = None
        self.svd: Optional[TruncatedSVD] = None
        self.svd_matrix: Optional[np.ndarray] = None

        # 6대 역할군 지도학습 분류기 자산 (LogisticRegression + MLP Soft-Voting Ensemble)
        self.char_vectorizer: Optional[TfidfVectorizer] = None
        self.struct_scaler: Optional[StandardScaler] = None
        self.role_classifier: Optional[LogisticRegression] = None
        self.role_mlp: Optional[MLPClassifier] = None
        self.role_classes: List[str] = []
        self.cv_metrics: Dict[str, Any] = {}

        # 7대 고민 프로토타입 임베딩 (효능 프로파일 추론용)
        self.concern_prototypes: Dict[str, Tuple[sparse.csr_matrix, np.ndarray]] = {}

        if os.path.exists(self.db_path):
            self.fit_from_db(run_cv_benchmark=False)

    def _build_weighted_sparse_row(self, weight_dict: Dict[str, float]) -> sparse.csr_matrix:
        cols = []
        vals = []
        for tok, pos_w in weight_dict.items():
            idx = self.vocab_to_idx.get(tok.lower())
            if idx is not None:
                cols.append(idx)
                vals.append(float(pos_w) * float(self.idf_vec[idx]))
        if not cols:
            return sparse.csr_matrix((1, len(self.idx_to_vocab)), dtype=np.float32)
        row = sparse.csr_matrix(
            (np.array(vals, dtype=np.float32), (np.zeros(len(cols), dtype=np.int32), np.array(cols, dtype=np.int32))),
            shape=(1, len(self.idx_to_vocab)),
            dtype=np.float32
        )
        return normalize(row, norm="l2")

    def fit_from_db(self, run_cv_benchmark: bool = False) -> Dict[str, Any]:
        """skinlogic.db 화장품 전성분 전체로 임베딩 + 6대 역할군 분류기를 학습합니다."""
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("""
            SELECT product_id, company, product_name, sub_category, item_type, raw_ingredients_text
            FROM products
            WHERE category = 'cosmetic'
              AND raw_ingredients_text IS NOT NULL
              AND LENGTH(TRIM(raw_ingredients_text)) > 10
              AND product_id NOT IN (9001, 9002, 9003, 9004)
              AND product_name NOT IN ('샘플A', '샘플B', '샘플C', '샘플D')
            ORDER BY product_id ASC
        """)
        rows = cur.fetchall()
        conn.close()

        if len(rows) < 20:
            self.is_ready = False
            return {"status": "insufficient_data", "count": len(rows)}

        catalog: List[Dict[str, Any]] = []
        df_counter: Dict[str, int] = {}

        for r in rows:
            raw_txt = r["raw_ingredients_text"] or ""
            w_info = compute_ingredient_weights(raw_txt)
            if not w_info["ordered_tokens"]:
                continue
            role = _classify_db_macro_role(r["item_type"], r["product_name"], r["sub_category"])
            std_ings = extract_standard_ingredients(raw_txt)

            for tok in w_info["ordered_tokens"]:
                tk = tok.lower()
                df_counter[tk] = df_counter.get(tk, 0) + 1

            catalog.append({
                "product_id": int(r["product_id"]),
                "brand": r["company"] or "",
                "name": r["product_name"] or "",
                "sub_category": r["sub_category"] or "Skincare",
                "item_type": r["item_type"] or ROLE_META[role]["default_item_type"],
                "role": role,
                "raw_ingredients_text": raw_txt,
                "active_ingredients": std_ings,
                "weight_info": w_info
            })

        n_docs = len(catalog)
        self.catalog = catalog
        self.pid_to_idx = {item["product_id"]: i for i, item in enumerate(catalog)}
        self.doc_freq = df_counter

        # 1) 어휘 사전 및 스무딩 IDF 구축
        vocab_list = sorted(df_counter.keys())
        self.idx_to_vocab = vocab_list
        self.vocab_to_idx = {tok: i for i, tok in enumerate(vocab_list)}
        self.idf_vec = np.array(
            [math.log((n_docs + 1.0) / (df_counter[tok] + 1.0)) + 1.0 for tok in vocab_list],
            dtype=np.float32
        )

        # 2) 1% 앵커 가중 TF-IDF 희소 행렬 구성
        row_indices = []
        col_indices = []
        data_vals = []
        joined_docs = []
        struct_rows = []
        y_roles = []

        for doc_i, item in enumerate(catalog):
            w_info = item["weight_info"]
            for tok, pos_w in w_info["weights"].items():
                col_i = self.vocab_to_idx.get(tok.lower())
                if col_i is not None:
                    row_indices.append(doc_i)
                    col_indices.append(col_i)
                    data_vals.append(float(pos_w) * float(self.idf_vec[col_i]))
            # 문자 n-gram용 전성분 텍스트 (제품명/브랜드 완전 배제!)
            joined_docs.append(" ".join(w_info["ordered_tokens"]))
            struct_rows.append(_extract_structural_features(w_info["ordered_tokens"], w_info["effective_boundary"]))
            y_roles.append(item["role"])

        raw_sparse = sparse.csr_matrix(
            (np.array(data_vals, dtype=np.float32), (np.array(row_indices, dtype=np.int32), np.array(col_indices, dtype=np.int32))),
            shape=(n_docs, len(vocab_list)),
            dtype=np.float32
        )
        self.sparse_matrix = normalize(raw_sparse, norm="l2")

        # 3) TruncatedSVD (64차원 잠재 성분 임베딩 공간, float64로 BLAS 수치 안정화)
        n_comp = min(64, max(8, min(n_docs - 1, len(vocab_list) - 1)))
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        svd_raw = self.svd.fit_transform(self.sparse_matrix.astype(np.float64))
        self.svd_matrix = normalize(svd_raw, norm="l2").astype(np.float64)

        # 4) 6대 역할군 지도학습 분류기 피처 결합 (전성분 TF-IDF + 화학 접미사 문자 n-gram + 7개 구조 피처)
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            min_df=2,
            max_features=1200,
            sublinear_tf=True,
            dtype=np.float64
        )
        char_mat = self.char_vectorizer.fit_transform(joined_docs)

        self.struct_scaler = StandardScaler()
        struct_scaled = self.struct_scaler.fit_transform(np.vstack(struct_rows)).astype(np.float64)
        struct_sparse = sparse.csr_matrix(struct_scaled * 0.45)

        X_cls = sparse.hstack([self.sparse_matrix.astype(np.float64), char_mat * 0.7, struct_sparse], format="csr")
        y_arr = np.array(y_roles)

        self.role_classifier = LogisticRegression(
            C=2.5,
            class_weight="balanced",
            max_iter=600,
            random_state=42
        )
        self.role_classifier.fit(X_cls, y_arr)

        self.role_mlp = MLPClassifier(
            hidden_layer_sizes=(96, 48),
            max_iter=180,
            random_state=42
        )
        self.role_mlp.fit(X_cls, y_arr)
        self.role_classes = [str(c) for c in self.role_classifier.classes_]

        # 5) 7대 피부 고민별 프로토타입 벡터 생성 (전성분 효능 프로파일 추론용)
        self.concern_prototypes = {}
        for concern_name, target_stds in CONCERN_TARGET_INGREDIENTS.items():
            target_set = set(target_stds)
            member_idxs = []
            for idx_c, item in enumerate(catalog):
                overlap = len(target_set.intersection(item["active_ingredients"]))
                if overlap >= 1:
                    member_idxs.append((idx_c, overlap))
            if member_idxs:
                # 해당 고민 유효 성분이 많을수록 프로토타입 기여도 가중
                weights_proto = np.array([ov for _, ov in member_idxs], dtype=np.float32)
                idxs_proto = [i for i, _ in member_idxs]
                sub_sp = self.sparse_matrix[idxs_proto].multiply(weights_proto[:, None])
                mean_sp = normalize(sparse.csr_matrix(sub_sp.mean(axis=0)), norm="l2")
                sub_svd = self.svd_matrix[idxs_proto] * weights_proto[:, None]
                mean_svd = normalize(sub_svd.mean(axis=0, keepdims=True), norm="l2")[0]
                self.concern_prototypes[concern_name] = (mean_sp, mean_svd)

        if run_cv_benchmark:
            self.cv_metrics = self._run_5fold_cv_comparison(X_cls, y_arr)
        else:
            # 경량 요약 정보 (서버 기동 지연 최소화)
            self.cv_metrics = {
                "catalog_size": n_docs,
                "vocab_size": len(vocab_list),
                "svd_dimensions": n_comp,
                "svd_explained_variance_ratio": round(float(np.sum(self.svd.explained_variance_ratio_)), 4),
                "classes": self.role_classes
            }

        self.is_ready = True
        return self.cv_metrics

    def _run_5fold_cv_comparison(self, X_cls: sparse.csr_matrix, y_arr: np.ndarray) -> Dict[str, Any]:
        """교수님 발표·검증용 4개 ML 모델 Stratified 5-Fold 교차검증 비교"""
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        models = {
            "LogisticRegression": LogisticRegression(C=2.5, class_weight="balanced", max_iter=600, random_state=42),
            "LinearSVC_Calibrated": CalibratedClassifierCV(
                LinearSVC(C=1.0, class_weight="balanced", random_state=42, max_iter=2000), cv=3
            ),
            "RandomForest": RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=1),
            "MLPClassifier": MLPClassifier(hidden_layer_sizes=(96, 48), max_iter=200, random_state=42)
        }
        comparison = {}
        for m_name, clf in models.items():
            scores = cross_validate(
                clf, X_cls, y_arr, cv=skf,
                scoring=["accuracy", "f1_macro", "f1_weighted"],
                n_jobs=1
            )
            comparison[m_name] = {
                "accuracy": round(float(np.mean(scores["test_accuracy"])), 4),
                "f1_macro": round(float(np.mean(scores["test_f1_macro"])), 4),
                "f1_weighted": round(float(np.mean(scores["test_f1_weighted"])), 4)
            }

        # 주 모델(LR + MLP Soft-Voting Ensemble) OOF 평가 및 혼동행렬 계산
        oof_preds = np.empty_like(y_arr)
        fold_accs = []
        fold_f1m = []
        fold_f1w = []
        from sklearn.metrics import accuracy_score, f1_score
        for tr_idx, va_idx in skf.split(X_cls, y_arr):
            lr_f = LogisticRegression(C=2.5, class_weight="balanced", max_iter=600, random_state=42)
            mlp_f = MLPClassifier(hidden_layer_sizes=(96, 48), max_iter=180, random_state=42)
            lr_f.fit(X_cls[tr_idx], y_arr[tr_idx])
            mlp_f.fit(X_cls[tr_idx], y_arr[tr_idx])
            p_ens = 0.5 * lr_f.predict_proba(X_cls[va_idx]) + 0.5 * mlp_f.predict_proba(X_cls[va_idx])
            preds_va = lr_f.classes_[np.argmax(p_ens, axis=1)]
            oof_preds[va_idx] = preds_va
            fold_accs.append(accuracy_score(y_arr[va_idx], preds_va))
            fold_f1m.append(f1_score(y_arr[va_idx], preds_va, average="macro"))
            fold_f1w.append(f1_score(y_arr[va_idx], preds_va, average="weighted"))
        comparison["LR_MLP_Ensemble"] = {
            "accuracy": round(float(np.mean(fold_accs)), 4),
            "f1_macro": round(float(np.mean(fold_f1m)), 4),
            "f1_weighted": round(float(np.mean(fold_f1w)), 4)
        }
        cm = confusion_matrix(y_arr, oof_preds, labels=self.role_classes).tolist()

        # 유사 제품 추천 Precision@5 (동일 역할군 일치율) 오프라인 평가
        sim_sparse_all = (self.sparse_matrix @ self.sparse_matrix.T).toarray()
        sim_svd_all = self.svd_matrix @ self.svd_matrix.T
        sim_ens = 0.65 * sim_sparse_all + 0.35 * sim_svd_all
        np.fill_diagonal(sim_ens, -1.0)
        top5_hits = 0
        total_eval = 0
        for i in range(len(self.catalog)):
            top5_idx = np.argsort(-sim_ens[i])[:5]
            true_role = self.catalog[i]["role"]
            top5_hits += sum(1 for j in top5_idx if self.catalog[j]["role"] == true_role)
            total_eval += 5
        sim_p5 = round(top5_hits / max(1, total_eval), 4)

        return {
            "catalog_size": len(self.catalog),
            "vocab_size": len(self.idx_to_vocab),
            "svd_dimensions": int(self.svd.n_components),
            "svd_explained_variance_ratio": round(float(np.sum(self.svd.explained_variance_ratio_)), 4),
            "classes": self.role_classes,
            "model_comparison_5fold_cv": comparison,
            "confusion_matrix": cm,
            "embedding_same_role_precision_at_5": sim_p5
        }

    # --------------------------------------------------------------------------
    # [모듈 ②] 전성분 텍스트 전용 제형(6대 역할군) & 7대 효능 ML 추론 + XAI
    # --------------------------------------------------------------------------
    def predict_role_from_ingredients(self, raw_ingredients_text: str) -> Dict[str, Any]:
        if not self.is_ready or not raw_ingredients_text or not str(raw_ingredients_text).strip():
            return {
                "available": False,
                "predicted_role": "SERUM",
                "predicted_role_label": ROLE_META["SERUM"]["label"],
                "recommended_item_type": ROLE_META["SERUM"]["default_item_type"],
                "recommended_sub_category": ROLE_META["SERUM"]["sub_category"],
                "confidence_pct": 0.0,
                "top3_probabilities": [],
                "contributing_ingredients": [],
                "one_pct_analysis": {},
                "efficacy_profile": []
            }

        w_info = compute_ingredient_weights(raw_ingredients_text)
        ordered = w_info["ordered_tokens"]
        if not ordered:
            return {"available": False, "predicted_role": "SERUM", "confidence_pct": 0.0}

        q_sparse = self._build_weighted_sparse_row(w_info["weights"]).astype(np.float64)
        q_char = self.char_vectorizer.transform([" ".join(ordered)])
        q_struct = self.struct_scaler.transform(
            _extract_structural_features(ordered, w_info["effective_boundary"]).reshape(1, -1)
        ).astype(np.float64)
        q_X = sparse.hstack([q_sparse, q_char * 0.7, sparse.csr_matrix(q_struct * 0.45)], format="csr")

        probs_lr = self.role_classifier.predict_proba(q_X)[0]
        if self.role_mlp is not None:
            probs_mlp = self.role_mlp.predict_proba(q_X)[0]
            probs = 0.5 * probs_lr + 0.5 * probs_mlp
        else:
            probs = probs_lr
        sorted_cls_idxs = np.argsort(-probs)
        top_idx = int(sorted_cls_idxs[0])
        pred_role = str(self.role_classes[top_idx])
        conf_pct = round(float(probs[top_idx]) * 100.0, 1)

        # 세부 제형 보정 (예: 클렌징 중 오일 기반이면 클렌징 오일)
        default_item_type = ROLE_META[pred_role]["default_item_type"]
        if pred_role == "CLEANSING":
            top6 = [t.lower() for t in ordered[:6]]
            if sum(1 for t in top6 if any(c in t for c in CLEANSING_OIL_CUES)) >= 2:
                default_item_type = "클렌징 오일"

        top3 = []
        for c_i in sorted_cls_idxs[:3]:
            r_code = str(self.role_classes[int(c_i)])
            top3.append({
                "role": r_code,
                "label": ROLE_META[r_code]["label"],
                "prob_pct": round(float(probs[int(c_i)]) * 100.0, 1)
            })

        # XAI: 선형 분류기 가중치(coef_[top_idx] * x_sparse) 기반 판단 근거 성분 TOP 5 추출
        n_vocab = len(self.idx_to_vocab)
        cls_coefs = self.role_classifier.coef_[top_idx][:n_vocab]
        q_coo = q_sparse.tocoo()
        contribs = []
        orig_case_map = {t.lower(): t for t in ordered}
        for col_i, val in zip(q_coo.col, q_coo.data):
            c_score = float(cls_coefs[col_i]) * float(val)
            if c_score > 0.01:
                v_tok = self.idx_to_vocab[col_i]
                disp_tok = orig_case_map.get(v_tok, v_tok)
                contribs.append({
                    "ingredient": disp_tok,
                    "position_weight": w_info["weights"].get(disp_tok, 1.0),
                    "contribution": round(c_score, 3),
                    "tier": "주성분(>1%)" if disp_tok in w_info["major_ingredients"] else "미량(≤1%)"
                })
        contribs.sort(key=lambda x: -x["contribution"])

        # 7대 피부 효능 프로파일 추론 (활성 성분 커버리지 + 프로토타입 코사인 유사도)
        q_svd = normalize(self.svd.transform(q_sparse), norm="l2")[0]
        std_ings = set(extract_standard_ingredients(raw_ingredients_text))
        efficacy_list = []
        for concern_name, (p_sp, p_svd) in self.concern_prototypes.items():
            sim_sp = float((q_sparse @ p_sp.T).toarray()[0, 0])
            sim_sv = float(np.dot(q_svd, p_svd))
            ens_sim = max(0.0, 0.55 * sim_sp + 0.45 * sim_sv)
            target_set = set(CONCERN_TARGET_INGREDIENTS.get(concern_name, []))
            matched_actives = sorted(list(std_ings.intersection(target_set)))
            active_boost = min(0.45, len(matched_actives) * 0.14)
            eff_score = min(98, max(12, round((ens_sim * 115.0) + (active_boost * 100.0))))
            efficacy_list.append({
                "concern": concern_name,
                "score_pct": eff_score,
                "matched_actives": matched_actives[:4]
            })
        efficacy_list.sort(key=lambda x: -x["score_pct"])

        return {
            "available": True,
            "model_name": "1%-Anchor TF-IDF + Char N-gram + LR·MLP Ensemble (6-Role)",
            "predicted_role": pred_role,
            "predicted_role_label": ROLE_META[pred_role]["label"],
            "recommended_item_type": default_item_type,
            "recommended_sub_category": ROLE_META[pred_role]["sub_category"],
            "confidence_pct": conf_pct,
            "top3_probabilities": top3,
            "contributing_ingredients": contribs[:5],
            "one_pct_analysis": {
                "anchor_ingredient": w_info["anchor_ingredient"] or "전성분 전체 주성분 구간",
                "anchor_index": w_info["anchor_index"],
                "major_count": len(w_info["major_ingredients"]),
                "trace_count": len(w_info["trace_ingredients"]),
                "major_sample": w_info["major_ingredients"][:6]
            },
            "efficacy_profile": efficacy_list[:5]
        }

    # --------------------------------------------------------------------------
    # [모듈 ①] 1% 앵커 가중 TF-IDF + SVD 유사 제품(Dupe) & 안전 대체품 ML 추천
    # --------------------------------------------------------------------------
    def find_similar_products(
        self,
        product_id: Optional[int] = None,
        raw_ingredients_text: str = "",
        same_role_only: bool = True,
        target_role: Optional[str] = None,
        exclude_avoid_keys: Optional[List[str]] = None,
        exclude_custom_ingredients: Optional[List[str]] = None,
        top_k: int = 5
    ) -> Dict[str, Any]:
        if not self.is_ready:
            return {"status": "error", "message": "ML 인덱스가 초기화되지 않았습니다.", "items": []}

        exclude_pid = None
        query_meta: Dict[str, Any] = {}

        if product_id and int(product_id) in self.pid_to_idx:
            q_idx = self.pid_to_idx[int(product_id)]
            q_item = self.catalog[q_idx]
            exclude_pid = q_item["product_id"]
            q_sparse = self.sparse_matrix[q_idx]
            q_svd = self.svd_matrix[q_idx]
            q_w_info = q_item["weight_info"]
            resolved_role = target_role or q_item["role"]
            query_meta = {
                "source": "DB_PRODUCT",
                "product_id": q_item["product_id"],
                "brand": q_item["brand"],
                "name": q_item["name"],
                "role": resolved_role,
                "role_label": ROLE_META[resolved_role]["label"],
                "anchor_ingredient": q_w_info["anchor_ingredient"]
            }
        elif raw_ingredients_text and str(raw_ingredients_text).strip():
            q_w_info = compute_ingredient_weights(raw_ingredients_text)
            if not q_w_info["ordered_tokens"]:
                return {"status": "error", "message": "유사도 분석을 위한 전성분 텍스트가 부족합니다.", "items": []}
            q_sparse = self._build_weighted_sparse_row(q_w_info["weights"]).astype(np.float64)
            q_svd = normalize(self.svd.transform(q_sparse), norm="l2")[0]
            if target_role and target_role in ROLE_META:
                resolved_role = target_role
            else:
                pred = self.predict_role_from_ingredients(raw_ingredients_text)
                resolved_role = pred.get("predicted_role", "SERUM")
            query_meta = {
                "source": "CUSTOM_OR_OCR_INGREDIENTS",
                "product_id": 0,
                "brand": "입력/스캔 제품",
                "name": "전성분 기반 분석",
                "role": resolved_role,
                "role_label": ROLE_META[resolved_role]["label"],
                "anchor_ingredient": q_w_info["anchor_ingredient"]
            }
        else:
            return {"status": "error", "message": "product_id 또는 전성분 텍스트가 필요합니다.", "items": []}

        sparse_sims = (self.sparse_matrix @ q_sparse.T).toarray().ravel()
        svd_sims = (self.svd_matrix @ q_svd).ravel()
        ensemble_sims = 0.65 * np.clip(sparse_sims, 0.0, 1.0) + 0.35 * np.clip(svd_sims, 0.0, 1.0)

        q_major_set = {t.lower(): t for t in q_w_info["major_ingredients"]}
        q_all_set = {t.lower(): t for t in q_w_info["ordered_tokens"]}
        excl_keys = exclude_avoid_keys or []
        excl_custom = exclude_custom_ingredients or []
        is_safe_alt_mode = bool(excl_keys or excl_custom)

        sorted_idxs = np.argsort(-ensemble_sims)
        results = []
        filtered_out_cnt = 0

        for idx in sorted_idxs:
            cand = self.catalog[int(idx)]
            if exclude_pid is not None and cand["product_id"] == exclude_pid:
                continue
            if same_role_only and resolved_role and cand["role"] != resolved_role:
                continue

            cand_tokens = cand["weight_info"]["ordered_tokens"]
            if is_safe_alt_mode:
                bad_hits = _has_excluded_pattern(cand_tokens, excl_keys, excl_custom)
                if bad_hits:
                    filtered_out_cnt += 1
                    continue

            sim_pct = round(float(ensemble_sims[idx]) * 100.0, 1)
            if sim_pct < 5.0:
                continue

            cand_major_lower = {t.lower(): t for t in cand["weight_info"]["major_ingredients"]}
            cand_all_lower = {t.lower(): t for t in cand_tokens}

            shared_major = [
                cand_major_lower[k] for k in cand_major_lower
                if k in q_major_set and k not in ("정제수",)
            ][:6]
            shared_all = [
                cand_all_lower[k] for k in cand_all_lower
                if k in q_all_set and k not in ("정제수",)
            ]
            # 원 제품에는 있었지만 대체품에서 빠진 주요 성분 (안전 대체품 근거)
            removed_from_query = [
                q_all_set[k] for k in q_all_set
                if k not in cand_all_lower and k not in ("정제수",)
            ][:4]

            results.append({
                "rank": len(results) + 1,
                "product_id": cand["product_id"],
                "brand": cand["brand"],
                "name": cand["name"],
                "category": cand["sub_category"],
                "item_type": cand["item_type"],
                "role": cand["role"],
                "role_label": ROLE_META[cand["role"]]["label"],
                "similarity_pct": sim_pct,
                "tfidf_sim_pct": round(float(max(0.0, sparse_sims[idx])) * 100.0, 1),
                "svd_latent_sim_pct": round(float(max(0.0, svd_sims[idx])) * 100.0, 1),
                "shared_major_ingredients": shared_major or shared_all[:5],
                "shared_count": len(shared_all),
                "removed_ingredients_sample": removed_from_query,
                "active_ingredients": cand["active_ingredients"][:6],
                "safe_verified": is_safe_alt_mode,
                "raw_ingredients_text": cand["raw_ingredients_text"]
            })
            if len(results) >= max(1, min(15, int(top_k))):
                break

        return {
            "status": "success",
            "mode": "SAFE_ALTERNATIVE" if is_safe_alt_mode else "DUPE_SIMILARITY",
            "query": query_meta,
            "excluded_filters": [SAFE_FILTER_PATTERNS[k]["label"] for k in excl_keys if k in SAFE_FILTER_PATTERNS] + [f"개인 제외: {c}" for c in excl_custom],
            "filtered_out_count": filtered_out_cnt,
            "total_found": len(results),
            "items": results
        }

    # --------------------------------------------------------------------------
    # [모듈 ③] 사용자 피부 반응(👍/👎) 베이지안 로그-오즈비 개인화 적응 학습
    # --------------------------------------------------------------------------
    def compute_personal_feedback_profile(
        self,
        feedback_items: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        사용자가 남긴 제품별 피부 반응(GOOD / BAD)과 2,128종 전체 전성분(1% 앵커 가중치 + IDF)을
        결합하여 베이지안 로그-오즈비(Bayesian Log-Odds Ratio)로
        '나만의 숨은 자극 의심 성분 TOP 6'와 '잘 맞는 선호 성분 TOP 5'를 실시간 학습합니다.
        """
        good_docs: List[Tuple[str, Dict[str, float], List[str]]] = []
        bad_docs: List[Tuple[str, Dict[str, float], List[str]]] = []

        for fb in (feedback_items or []):
            rating = str(fb.get("rating") or "").upper()
            if rating not in ("GOOD", "BAD"):
                continue
            pname = fb.get("name") or fb.get("product_name") or "제품"
            raw_txt = (fb.get("raw_ingredients_text") or "").strip()
            pid = fb.get("product_id")

            # DB에서 전체 전성분 보강
            if (not raw_txt or len(raw_txt) < 10) and pid:
                try:
                    pid_int = int(pid)
                    if pid_int in self.pid_to_idx:
                        raw_txt = self.catalog[self.pid_to_idx[pid_int]]["raw_ingredients_text"]
                except (ValueError, TypeError):
                    pass

            if not raw_txt and fb.get("active_ingredients"):
                raw_txt = ", ".join(fb.get("active_ingredients") or [])

            w_info = compute_ingredient_weights(raw_txt)
            if not w_info["ordered_tokens"]:
                continue

            entry = (pname, w_info["weights"], w_info["major_ingredients"])
            if rating == "BAD":
                bad_docs.append(entry)
            else:
                good_docs.append(entry)

        n_bad = len(bad_docs)
        n_good = len(good_docs)

        if n_bad == 0 and n_good == 0:
            return {
                "has_feedback": False,
                "bad_count": 0,
                "good_count": 0,
                "suspect_ingredients": [],
                "preferred_ingredients": [],
                "penalty_map": {},
                "boost_map": {},
                "summary": "내 화장대 제품에 👍(잘 맞음) 또는 👎(따가움·트러블) 반응을 남기면 개인별 의심 성분을 실시간 학습합니다."
            }

        n_catalog = max(1, len(self.catalog))
        max_idf = math.log((n_catalog + 1.0) / 2.0) + 1.0

        # 성분별 BAD / GOOD 출현 통계 및 평균 위치 가중치 집계
        bad_counts: Dict[str, int] = {}
        bad_weight_sum: Dict[str, float] = {}
        bad_products_map: Dict[str, List[str]] = {}
        bad_major_hits: Dict[str, int] = {}
        orig_name_map: Dict[str, str] = {}

        for pname, w_dict, maj_list in bad_docs:
            maj_set = {m.lower() for m in maj_list}
            for tok, pw in w_dict.items():
                tk = tok.lower()
                orig_name_map.setdefault(tk, tok)
                bad_counts[tk] = bad_counts.get(tk, 0) + 1
                bad_weight_sum[tk] = bad_weight_sum.get(tk, 0.0) + pw
                bad_products_map.setdefault(tk, []).append(pname)
                if tk in maj_set:
                    bad_major_hits[tk] = bad_major_hits.get(tk, 0) + 1

        good_counts: Dict[str, int] = {}
        good_weight_sum: Dict[str, float] = {}
        good_products_map: Dict[str, List[str]] = {}

        for pname, w_dict, _ in good_docs:
            for tok, pw in w_dict.items():
                tk = tok.lower()
                orig_name_map.setdefault(tk, tok)
                good_counts[tk] = good_counts.get(tk, 0) + 1
                good_weight_sum[tk] = good_weight_sum.get(tk, 0.0) + pw
                good_products_map.setdefault(tk, []).append(pname)

        alpha = 0.5  # 라플라스 스무딩 상수
        suspects = []
        preferred = []
        penalty_map: Dict[str, float] = {}
        boost_map: Dict[str, float] = {}

        all_seen = set(bad_counts.keys()).union(good_counts.keys())

        for tk in all_seen:
            disp = orig_name_map.get(tk, tk)
            if disp in UBIQUITOUS_SOLVENT_STOP:
                continue

            bc = bad_counts.get(tk, 0)
            gc = good_counts.get(tk, 0)
            df = self.doc_freq.get(tk, 1)
            bg_rate = min(0.95, max(0.01, df / float(n_catalog)))
            idf_val = math.log((n_catalog + 1.0) / (df + 1.0)) + 1.0
            idf_norm = idf_val / max(1.0, max_idf)

            # 1) 의심 성분 스코어링 (👎 1개 이상일 때)
            if bc >= 1:
                p_bad = (bc + alpha) / (n_bad + 2.0 * alpha)
                if n_good >= 1:
                    # 사용자 본인 👍 제품과 카탈로그 배경 빈도를 혼합해 기준선(Baseline) 구성
                    p_good_user = (gc + alpha) / (n_good + 2.0 * alpha)
                    p_baseline = 0.7 * p_good_user + 0.3 * bg_rate
                else:
                    # 👎만 남긴 콜드스타트에서도 전체 509개 카탈로그 배경 빈도 대비 과출현율로 정밀 포착!
                    p_baseline = max(0.04, bg_rate)

                log_odds = math.log(max(1e-6, p_bad) / max(1e-6, p_baseline))
                avg_pos_w = bad_weight_sum[tk] / bc
                multi_bonus = 1.25 if bc >= 2 else 0.90
                raw_risk = log_odds * (0.55 + 0.65 * idf_norm) * avg_pos_w * multi_bonus

                # BAD 비율이 GOOD 비율보다 뚜렷이 높고 배경 대비 유의미할 때만 의심 성분 등록
                if raw_risk > 0.35 and (n_good == 0 or (bc / max(1, n_bad)) > (gc / max(1, n_good))):
                    risk_pct = int(min(96, max(35, round(38.0 + raw_risk * 26.0))))
                    suspects.append({
                        "ingredient": disp,
                        "risk_pct": risk_pct,
                        "log_odds": round(log_odds, 3),
                        "bad_count": bc,
                        "good_count": gc,
                        "is_major_in_bad": bad_major_hits.get(tk, 0) > 0,
                        "bad_products": bad_products_map.get(tk, [])[:3]
                    })
                    # 추천 엔진 감점 가중치 (의심도 비례 -8 ~ -26점)
                    penalty_map[tk] = round(min(26.0, max(8.0, raw_risk * 11.0)), 2)

            # 2) 잘 맞는 선호 성분 스코어링 (👍 1개 이상이고 👎에는 없는 경우)
            if gc >= 1 and bc == 0:
                p_good = (gc + alpha) / (n_good + 2.0 * alpha)
                p_ref = max(0.05, bg_rate)
                pos_log_odds = math.log(max(1e-6, p_good) / p_ref)
                avg_gw = good_weight_sum[tk] / gc
                pref_score = pos_log_odds * (0.5 + 0.6 * idf_norm) * avg_gw
                if pref_score > 0.25:
                    pref_pct = int(min(95, max(45, round(48.0 + pref_score * 22.0))))
                    preferred.append({
                        "ingredient": disp,
                        "affinity_pct": pref_pct,
                        "good_count": gc,
                        "good_products": good_products_map.get(tk, [])[:3]
                    })
                    boost_map[tk] = round(min(8.0, max(2.5, pref_score * 3.5)), 2)

        suspects.sort(key=lambda x: (-x["bad_count"], -x["risk_pct"], -x["log_odds"]))
        preferred.sort(key=lambda x: (-x["good_count"], -x["affinity_pct"]))

        top_suspects = suspects[:6]
        top_preferred = preferred[:5]

        # 상위 의심/선호 성분만 최종 추천 맵으로 정제해 노이즈 방지
        top_penalty_map = {s["ingredient"].lower(): penalty_map[s["ingredient"].lower()] for s in top_suspects}
        top_boost_map = {p["ingredient"].lower(): boost_map[p["ingredient"].lower()] for p in top_preferred}

        if top_suspects:
            top_names = ", ".join(s["ingredient"] for s in top_suspects[:3])
            summary = (
                f"피부 반응 데이터(👍 {n_good}건 · 👎 {n_bad}건) 베이지안 학습 결과, "
                f"개인 자극 의심 성분 [{top_names}] 등을 발견하여 추천 순위 감점 및 스캔 경고에 실시간 반영 중입니다."
            )
        else:
            summary = (
                f"피부 반응 데이터(👍 {n_good}건 · 👎 {n_bad}건)를 학습했습니다. "
                f"잘 맞는 선호 성분을 중심으로 개인화 추천에 반영 중입니다."
            )

        return {
            "has_feedback": True,
            "bad_count": n_bad,
            "good_count": n_good,
            "suspect_ingredients": top_suspects,
            "preferred_ingredients": top_preferred,
            "penalty_map": top_penalty_map,
            "boost_map": top_boost_map,
            "summary": summary
        }
