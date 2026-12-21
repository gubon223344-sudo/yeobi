"""
여비(YEOBI): 여행 예산을 계산하는 AI

데이터: Global Cost of Living (Kaggle, mvieira101), 4,874개 도시의 55개 물가 항목(미국 달러, 2022년 수집)
AI 1. 빠진 물가 채우기: 다른 물가 항목들로 빠진 항목을 예측 (그래디언트 부스팅)
AI 2. 이상한 값 찾기: 데이터 값과 AI 예측이 크게 다르면 알려줌
AI 3. 비슷한 도시 찾기: 여행 물가 구성이 닮은 도시 (최근접 이웃)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors

ITEMS = {  # 데이터 열: (한글 이름, 단위)
    "x1": "저렴한 식당 한 끼", "x2": "중급 레스토랑 2인 식사", "x3": "패스트푸드 세트",
    "x4": "생맥주 500ml", "x6": "카페 라테·카푸치노", "x7": "콜라 330ml",
    "x8": "식당 생수 330ml", "x23": "마트 생수 1.5L", "x17": "바나나 1kg",
    "x28": "대중교통 1회", "x30": "택시 기본요금", "x31": "택시 1km",
    "x41": "영화관 1석", "x48": "도심 원룸 월세",
}
TRAVEL = list(ITEMS)
ALL_X = [f"x{i}" for i in range(1, 56)]

STYLES = {
    # 하루 기준 수량
    "아껴서": {"x1": 2, "x3": 1, "x2": 0, "x6": 1, "x23": 1, "x7": 0, "x4": 0,
             "x28": 4, "taxi": 0, "x17": .2},
    "보통": {"x1": 2, "x3": 0, "x2": .5, "x6": 1, "x23": 1, "x7": 1, "x4": 1,
           "x28": 2, "taxi": 1, "x17": .2},
    "여유 있게": {"x1": 1, "x3": 0, "x2": 1, "x6": 2, "x23": 1, "x7": 1, "x4": 2,
              "x28": 0, "taxi": 3, "x17": .3},
}
TAXI_KM = 5                      # 택시 한 번 평균 거리
LODGING_MULT = {"게스트하우스": 1.5, "3성급 호텔": 3.0, "4성급 이상": 5.0}  # 도심 원룸 하루 월세 대비


def load_cities(path):
    df = pd.read_csv(path).drop(columns=["Unnamed: 0"], errors="ignore")
    df = df.drop_duplicates(["city", "country"]).reset_index(drop=True)
    df["label"] = df["city"] + ", " + df["country"]
    dup = df["label"].duplicated(keep=False)
    df.loc[dup, "label"] = df.loc[dup, "label"] + " (" + df.index[dup].astype(str) + ")"
    return df


def _model():
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=.06, max_leaf_nodes=15,
                                         min_samples_leaf=20, l2_regularization=1, random_state=0)


class Engine:
    def __init__(self, df):
        self.df = df
        logx = np.log(df[ALL_X].where(df[ALL_X] > 0))
        self.logx = logx
        self.models, self.cv, self.pred = {}, {}, pd.DataFrame(index=df.index)
        rows = []
        country = df["country"]
        for item in TRAVEL:
            feats = [c for c in ALL_X if c != item]
            known = logx[item].notna()
            X, y = logx.loc[known, feats], logx.loc[known, item]
            # 5겹 교차검증: AI 예측과 '같은 나라 다른 도시 중앙값'을 따로 만들어 둔다
            oof, base = pd.Series(np.nan, y.index), pd.Series(np.nan, y.index)
            for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
                m = _model().fit(X.iloc[tr], y.iloc[tr])
                oof.iloc[te] = m.predict(X.iloc[te])
                cmed = y.iloc[tr].groupby(country[y.index[tr]]).median()
                cte = country[y.index[te]].map(cmed)
                base.iloc[te] = cte.fillna(pd.Series(oof.iloc[te].to_numpy(), cte.index)).to_numpy()
            # 두 예측을 섞는 비율도 데이터로 정한다 (오차 중앙값이 가장 작은 비율)
            grid = np.linspace(0, 1, 11)
            errs = [np.median(np.abs(np.exp(w * oof + (1 - w) * base - y) - 1)) for w in grid]
            w = float(grid[int(np.argmin(errs))])
            mix = w * oof + (1 - w) * base
            err = np.abs(np.exp(mix - y) - 1)
            berr = np.abs(np.exp(base - y) - 1)
            aerr = np.abs(np.exp(oof - y) - 1)
            good = df.loc[y.index, "data_quality"] == 1
            rows.append({"item": item, "name": ITEMS[item], "n": int(known.sum()),
                         "missing": float(1 - known.mean()), "weight": w,
                         "ai_err": float(err.median()), "model_err": float(aerr.median()),
                         "base_err": float(berr.median()),
                         "ai_err_good": float(err[good].median()),
                         "log_sd": float((mix - y)[good].std())})
            self.models[item] = _model().fit(X, y)
            ai = self.models[item].predict(logx[feats])
            cm = country.map(y.groupby(country[y.index]).median()).to_numpy(dtype=float)
            cm = np.where(np.isnan(cm), ai, cm)
            self.pred[item] = w * ai + (1 - w) * cm
        self.report = pd.DataFrame(rows).set_index("item")
        # 채운 물가: 데이터 값이 있으면 그 값, 없으면 AI 예측
        self.filled = np.exp(logx[TRAVEL].fillna(self.pred[TRAVEL]))
        self.is_ai = logx[TRAVEL].isna()
        # 이상한 값: AI 예측과 2.5배 이상 차이
        ratio = np.exp(logx[TRAVEL] - self.pred[TRAVEL])
        self.odd = (ratio > 2.5) | (ratio < 1 / 2.5)
        self.ratio = ratio
        # 비슷한 도시: 여행 물가 구성(로그, 표준화)
        z = np.log(self.filled)
        self.z = (z - z.mean()) / z.std()
        self.nn = NearestNeighbors(n_neighbors=40).fit(self.z)

    def prices(self, i):
        return self.filled.loc[i]

    def daily(self, i, style, lodging, people=1):
        """1인 하루 생활비(숙소 제외)와 항목별 내역 (미국 달러)."""
        p = self.prices(i)
        q = STYLES[style]
        parts = {
            "식사": q["x1"] * p["x1"] + q["x3"] * p["x3"] + q["x2"] * p["x2"] / 2,
            "카페·음료": q["x6"] * p["x6"] + q["x7"] * p["x7"] + q["x23"] * p["x23"] + q["x4"] * p["x4"],
            "교통": q["x28"] * p["x28"] + q["taxi"] * (p["x30"] + TAXI_KM * p["x31"]) / max(min(people, 3), 1),
            "간식·과일": q["x17"] * p["x17"],
        }
        night = p["x48"] / 30 * LODGING_MULT[lodging]
        return parts, night

    def total_daily(self, style, lodging):
        """모든 도시의 1인 하루 비용(숙소 포함, 1인 1실 기준)."""
        out = []
        for i in self.df.index:
            parts, night = self.daily(i, style, lodging)
            out.append(sum(parts.values()) + night)
        return pd.Series(out, self.df.index)

    def uncertainty(self, i, style):
        """AI가 채운 항목과 품질 낮은 데이터의 불확실성으로 하루 생활비의 범위(10~90%)."""
        rng = np.random.default_rng(i)
        good = self.df.loc[i, "data_quality"] == 1
        sims = []
        base_p = self.prices(i)
        for _ in range(400):
            noise = {}
            for it in TRAVEL:
                sd = self.report.loc[it, "log_sd"]
                sd = sd if self.is_ai.loc[i, it] else (sd * .25 if good else sd * .6)
                noise[it] = base_p[it] * np.exp(rng.normal(0, sd))
            q = STYLES[style]
            sims.append(q["x1"] * noise["x1"] + q["x3"] * noise["x3"] + q["x2"] * noise["x2"] / 2
                        + q["x6"] * noise["x6"] + q["x7"] * noise["x7"] + q["x23"] * noise["x23"]
                        + q["x4"] * noise["x4"] + q["x28"] * noise["x28"]
                        + q["taxi"] * (noise["x30"] + TAXI_KM * noise["x31"]) + q["x17"] * noise["x17"])
        return np.quantile(sims, [.1, .9])

    def similar(self, i, k=8):
        d, idx = self.nn.kneighbors(self.z.loc[[i]])
        out = [(j, dist) for j, dist in zip(idx[0], d[0]) if j != i]
        return out[:k]
