"""여비(YEOBI): 여행 예산을 계산하는 AI (Streamlit 웹앱)"""
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import yeobi_model as ym

PASSWORD = "kmis"
SEA, CORAL, SAND, INK, MUTED, GRID, MINT = (
    "#0F4C5C", "#E36414", "#F3E3C3", "#1D2B30", "#5F6F73", "#E3E8E9", "#2A9D8F")

st.set_page_config(page_title="여비 여행 예산 AI", page_icon="🧳", layout="wide")

try:  # 기기가 다크모드여도 같은 화면
    from streamlit import config as _config
    _theme = {"base": "light", "primaryColor": SEA, "backgroundColor": "#FFFFFF",
              "secondaryBackgroundColor": "#EEF3F4", "textColor": INK}
    if _config.get_option("theme.primaryColor") != SEA:
        for _k, _v in _theme.items():
            _config.set_option(f"theme.{_k}", _v)
        st.rerun()
except (ImportError, AttributeError, RuntimeError):
    pass

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Gowun+Batang:wght@700&family=IBM+Plex+Sans+KR:wght@400;500;600&display=swap');
html, body, .stApp, .stApp p, .stApp label, .stApp input, .stApp button p, .stApp li, .stApp td
  {font-family:'IBM Plex Sans KR','Noto Sans KR','Noto Sans CJK KR',sans-serif; word-break:keep-all;}
.stApp h1,.stApp h2,.stApp h3 {font-family:'Gowun Batang','Noto Serif CJK KR',serif; color:#0F4C5C;}
.block-container {max-width:1120px; padding-top:3.2rem;}
.brand {font-family:'Gowun Batang','Noto Serif CJK KR',serif; font-size:1.8rem; color:#0F4C5C; margin-bottom:.8rem;}
.brand span {font-family:'IBM Plex Sans KR','Noto Sans CJK KR',sans-serif; font-size:.98rem; color:#5F6F73; margin-left:.6rem;}
/* 탑승권 모양 합계 카드 */
.pass {display:grid; grid-template-columns:1.6fr 1fr; border-radius:14px; overflow:hidden; margin:.6rem 0 1.2rem;}
.pass .main {background:#0F4C5C; color:#fff; padding:20px 26px;}
.pass .stub {background:#F3E3C3; color:#1D2B30; padding:20px 22px; border-left:3px dashed #fff;}
.pass small {display:block; font-size:.9rem; opacity:.85;}
.pass .big {font-size:2.4rem; font-weight:600; font-variant-numeric:tabular-nums; line-height:1.25;}
.pass .mid {font-size:1.35rem; font-weight:600; font-variant-numeric:tabular-nums;}
.pass .route {font-family:'Gowun Batang','Noto Serif CJK KR',serif; font-size:1.25rem; margin-bottom:6px;}
@media (max-width:760px) {.pass {grid-template-columns:1fr;} .pass .stub {border-left:0; border-top:3px dashed #fff;} .brand span {display:block; margin-left:0;}}
.note {color:#5F6F73; font-size:.92rem;}
</style>""", unsafe_allow_html=True)


def login():
    if st.session_state.get("authed"):
        return
    _, mid, _ = st.columns([1, 1.5, 1])
    with mid:
        st.markdown("<div style='height:8vh'></div>"
                    "<div class='pass' style='grid-template-columns:1fr'><div class='main'>"
                    "<div class='route'>부산 → 어디든</div><small>여행 예산, 출발 전에 정확하게</small></div></div>",
                    unsafe_allow_html=True)
        st.title("여비", anchor=False)
        st.write("전 세계 4,874개 도시의 물가로 여행 예산을 계산하는 AI")
        with st.form("login"):
            typed = st.text_input("비밀번호", type="password")
            if st.form_submit_button("탑승하기", type="primary", width="stretch"):
                if typed == PASSWORD:
                    st.session_state["authed"] = True
                    st.rerun()
                st.error("비밀번호가 맞지 않아요. 과제 안내문의 비밀번호를 입력해 주세요.")
    st.stop()


login()


@st.cache_resource(show_spinner="전 세계 도시 물가로 AI를 학습하고 있어요. 처음 한 번만 30초~1분 걸려요.")
def get_engine():
    folder = Path(__file__).parent
    names = ["cost-of-living.csv", "cost-of-living.csv.zip"]
    path = next((folder / n for n in names if (folder / n).exists()), None)
    if path is None:
        st.error("데이터 파일이 없어요. app.py와 같은 위치에 cost-of-living.csv를 올려 주세요.")
        st.stop()
    return ym.Engine(ym.load_cities(path))


engine = get_engine()
df = engine.df
LABELS = df["label"].tolist()
idx_of = {lab: i for i, lab in enumerate(df["label"])}
HANOI = df.index[(df["city"] == "Hanoi") & (df["country"] == "Vietnam")][0]
BUSAN = df.index[(df["city"] == "Busan") & (df["country"] == "South Korea")][0]


def style_fig(fig, height=340, left=80, **layout):
    fig.update_layout(height=height, margin=dict(l=left, r=30, t=40, b=50),
                      paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(family="IBM Plex Sans KR, Noto Sans CJK KR, sans-serif", size=14, color=INK),
                      legend=dict(orientation="h", y=1.15, x=0), **layout)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, fixedrange=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, fixedrange=True)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def won(x):
    return f"{x:,.0f}원"


with st.sidebar:
    st.subheader("환율과 물가 보정", anchor=False)
    fx = st.number_input("1달러 환율 (원)", 900, 2500, 1450, 10,
                         help="여행 전에 은행 앱에서 오늘 환율로 바꿔 주세요.")
    infl = st.slider("2022년 이후 물가 상승 보정", 0, 40, 10, 5, format="%d%%",
                     help="데이터는 2022년에 모은 가격이에요. 그 뒤 오른 만큼 더해요.") / 100
    st.caption("모든 화면의 계산에 함께 적용돼요.")
    if st.button("로그아웃", width="stretch"):
        st.session_state.clear()
        st.rerun()

K = fx * (1 + infl)  # 달러 → 원(보정 포함)

st.markdown("<div class='brand'>여비<span>여행 경비, 떠나기 전에 정확하게</span></div>", unsafe_allow_html=True)
PAGES = ["여행 예산", "도시 비교", "AI 성적표"]
page = st.segmented_control("화면", PAGES, default=PAGES[0], required=True, label_visibility="collapsed")


# ------------------------------------------------------------------ 1. 예산
def page_budget():
    st.header("이번 여행, 얼마나 들까요?", anchor=False)
    a, b, c = st.columns([1.6, 1.2, 1])
    city = a.selectbox("어디로 가나요?", LABELS, index=int(HANOI),
                       help="도시 이름을 영어로 입력해 찾을 수 있어요.")
    dates = b.date_input("여행 날짜", (dt.date(2027, 1, 20), dt.date(2027, 1, 29)), format="YYYY.MM.DD")
    people = c.number_input("인원", 1, 10, 1)
    a, b, c = st.columns([1.6, 1.2, 1])
    style = a.radio("여행 스타일", list(ym.STYLES), index=1, horizontal=True)
    lodging = b.selectbox("숙소", list(ym.LODGING_MULT), index=1)
    rooms_shared = c.toggle("일행과 방 같이 쓰기", value=people > 1)
    i = idx_of[city]
    if isinstance(dates, tuple) and len(dates) == 2:
        nights = max((dates[1] - dates[0]).days, 1)
    else:
        nights = 1
    days = nights + 1

    parts, night_usd = engine.daily(i, style, lodging, people)
    est_night = night_usd * K
    with st.expander("숙소비와 항공권 직접 입력", expanded=False):
        x, y = st.columns(2)
        own_night = x.number_input("1박 숙소비 (원, 0이면 AI 추정)", 0, 2_000_000, 0, 5000)
        flight = y.number_input("1인 왕복 항공권 (원)", 0, 5_000_000, 0, 10000,
                                help="예약 사이트에서 본 가격을 넣어 주세요.")
        extra = st.number_input("1인 입장료·투어·쇼핑 (원, 여행 전체)", 0, 10_000_000, 0, 10000)
    night_krw = own_night if own_night else est_night
    rooms = int(np.ceil(people / 2)) if rooms_shared else people
    living = sum(parts.values()) * K * days * people
    lodging_total = night_krw * nights * rooms
    total = living + lodging_total + (flight + extra) * people
    low, high = engine.uncertainty(i, style)
    lo_total = low * K * days * people + lodging_total + (flight + extra) * people
    hi_total = high * K * days * people + lodging_total + (flight + extra) * people
    cash = living * 1.1

    st.markdown(
        f"<div class='pass'><div class='main'><div class='route'>부산 → {df.loc[i, 'city']}</div>"
        f"<small>{nights}박 {days}일 · {people}명 · {style}</small>"
        f"<div class='big'>{won(total)}</div>"
        f"<small>현지 물가 불확실성을 넣으면 {won(lo_total)} ~ {won(hi_total)}</small></div>"
        f"<div class='stub'><small>1인 하루 생활비</small><div class='mid'>{won(sum(parts.values()) * K)}</div>"
        f"<small style='margin-top:10px'>현지 통화로 바꿔 갈 돈</small><div class='mid'>{won(cash)}</div>"
        f"<small>생활비에 여유 10%를 더한 금액</small></div></div>", unsafe_allow_html=True)
    if own_night == 0:
        st.caption(f"숙소비 {won(est_night)}/박은 이 도시 월세로 AI가 추정한 값이에요. "
                   "공개된 호텔 가격 데이터가 없어서예요. 예약 사이트 가격을 알면 위에서 직접 넣어 주세요.")
    if flight == 0:
        st.caption("항공권이 0원으로 빠져 있어요. 위의 ‘숙소비와 항공권 직접 입력’에서 넣으면 합계에 들어가요.")

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.subheader("어디에 쓰나요?", anchor=False)
        rows = {k: v * K * days * people for k, v in parts.items()}
        rows["숙소"] = lodging_total
        if flight:
            rows["항공권"] = flight * people
        if extra:
            rows["입장료·투어·쇼핑"] = extra * people
        s = pd.Series(rows).sort_values()
        fig = go.Figure(go.Bar(x=s, y=s.index, orientation="h",
                               marker_color=[CORAL if k == "숙소" else SEA for k in s.index],
                               text=[won(v) for v in s], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: %{x:,.0f}원<extra></extra>"))
        show(style_fig(fig, 90 + 48 * len(s), left=120, xaxis=dict(range=[0, s.max() * 1.45], visible=False)))
    with right:
        st.subheader("하루 이렇게 계산했어요", anchor=False)
        q = ym.STYLES[style]
        p = engine.prices(i)
        plan = [("저렴한 식당", q["x1"], p["x1"], "x1"), ("패스트푸드", q["x3"], p["x3"], "x3"),
                ("레스토랑 (1인분)", q["x2"], p["x2"] / 2, "x2"), ("카페", q["x6"], p["x6"], "x6"),
                ("음료·생수", q["x7"] + q["x23"], (q["x7"] * p["x7"] + q["x23"] * p["x23"]) / max(q["x7"] + q["x23"], 1), "x23"),
                ("맥주", q["x4"], p["x4"], "x4"), ("대중교통", q["x28"], p["x28"], "x28"),
                (f"택시 ({ym.TAXI_KM}km)", q["taxi"], p["x30"] + ym.TAXI_KM * p["x31"], "x31")]
        table = pd.DataFrame([{"항목": n, "횟수": c, "1회 가격": v * K,
                               "출처": "AI 추정" if engine.is_ai.loc[i, code] else "데이터"}
                              for n, c, v, code in plan if c > 0])
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "횟수": st.column_config.NumberColumn(format="%.1f"),
            "1회 가격": st.column_config.NumberColumn(format="%,.0f원")})
        ai_n = int(engine.is_ai.loc[i].sum())
        st.markdown(f"<span class='note'>이 도시는 14개 항목 중 {ai_n}개를 AI가 채웠어요. "
                    "택시는 일행이 나눠 타는 것으로 계산해요.</span>", unsafe_allow_html=True)

    odd = engine.odd.loc[i]
    if odd.any():
        names = ", ".join(ym.ITEMS[c] for c in odd[odd].index)
        st.warning(f"‘{names}’ 가격이 비슷한 도시들과 크게 달라요. 현지에서 한 번 더 확인해 보세요.")


# ------------------------------------------------------------------ 2. 비교
def page_compare():
    st.header("우리 동네 물가와 비교하면?", anchor=False)
    a, b, c = st.columns(3)
    home = a.selectbox("사는 곳", LABELS, index=int(BUSAN))
    dest = b.selectbox("가는 곳", LABELS, index=int(HANOI))
    style = c.radio("여행 스타일", list(ym.STYLES), index=1, horizontal=True, key="c_style")
    h, d = idx_of[home], idx_of[dest]
    ph, pd_ = engine.prices(h), engine.prices(d)
    items = ["x1", "x2", "x3", "x6", "x4", "x23", "x28", "x30", "x41", "x48"]
    ratio = (pd_[items] / ph[items]).rename(lambda c: ym.ITEMS[c]).sort_values()
    fig = go.Figure(go.Bar(x=ratio * 100, y=ratio.index, orientation="h",
                           marker_color=[MINT if v < 1 else CORAL for v in ratio],
                           text=[f"{v * 100:.0f}%" for v in ratio], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.0f}%<extra></extra>"))
    fig.add_vline(x=100, line=dict(color=MUTED, dash="dot"),
                  annotation_text=f"{df.loc[h, 'city']} = 100", annotation_position="top")
    show(style_fig(fig, 460, left=150, xaxis=dict(ticksuffix="%", range=[0, max(ratio.max() * 125, 130)])))
    pr, ph_d = engine.daily(d, style, "3성급 호텔")[0], engine.daily(h, style, "3성급 호텔")[0]
    st.markdown(f"<b>{df.loc[d, 'city']}</b>에서의 하루 생활비는 {won(sum(pr.values()) * K)}로, "
                f"<b>{df.loc[h, 'city']}</b>({won(sum(ph_d.values()) * K)})의 "
                f"<b>{sum(pr.values()) / sum(ph_d.values()):.0%}</b>예요. 초록색은 더 싼 항목, 주황색은 더 비싼 항목이에요.",
                unsafe_allow_html=True)

    st.subheader("이런 도시도 비슷해요", anchor=False)
    other = st.toggle("다른 나라만 보기", value=True)
    near = engine.similar(d, k=40)
    rows = []
    tot = engine.total_daily(style, "3성급 호텔")
    for j, dist in near:
        if other and df.loc[j, "country"] == df.loc[d, "country"]:
            continue
        rows.append({"도시": df.loc[j, "city"], "나라": df.loc[j, "country"],
                     "물가 구성 닮은 정도": max(0, 100 - dist * 25),
                     "1인 하루 예산": tot[j] * K, f"{df.loc[d, 'city']} 대비": tot[j] / tot[d] * 100})
    table = pd.DataFrame(rows).head(8)
    if table.empty:
        st.info("조건에 맞는 도시가 없어요. ‘다른 나라만 보기’를 꺼 보세요.")
    else:
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "물가 구성 닮은 정도": st.column_config.ProgressColumn(format="%.0f점", min_value=0, max_value=100),
            "1인 하루 예산": st.column_config.NumberColumn(format="%,.0f원"),
            f"{df.loc[d, 'city']} 대비": st.column_config.NumberColumn(format="%.0f%%")})
        st.caption("식비·교통·숙소 등 14개 여행 물가의 비율이 비슷한 도시를 AI(최근접 이웃)가 찾았어요. "
                   "하루 예산은 3성급 호텔 1인 1실 기준이에요.")


# ------------------------------------------------------------------ 3. 성적표
def page_report():
    st.header("AI가 채운 물가, 믿어도 될까요?", anchor=False)
    r = engine.report
    filled = int(engine.is_ai.to_numpy().sum())
    m = st.columns(4)
    m[0].metric("학습한 도시", f"{len(df):,}곳")
    m[1].metric("AI가 채운 빈칸", f"{filled:,}개")
    m[2].metric("AI 오차 (중앙값)", f"{r['ai_err'].median():.1%}")
    m[3].metric("나라 평균만 쓸 때", f"{r['base_err'].median():.1%}")
    st.write("가격을 아는 도시의 값을 일부러 가리고, AI가 얼마나 맞히는지 5번 나눠 시험했어요(5겹 교차검증). "
             "비교 기준은 ‘같은 나라 다른 도시들의 중앙값’이에요.")
    t = r.sort_values("ai_err")
    fig = go.Figure([
        go.Bar(name="나라 평균만", y=t["name"], x=t["base_err"] * 100, orientation="h", marker_color="#C9D3D5",
               hovertemplate="%{y}: %{x:.1f}%<extra>나라 평균만</extra>"),
        go.Bar(name="여비 AI", y=t["name"], x=t["ai_err"] * 100, orientation="h", marker_color=SEA,
               text=[f"{v * 100:.0f}%" for v in t["ai_err"]], textposition="outside", cliponaxis=False,
               textfont=dict(size=13),
               hovertemplate="%{y}: %{x:.1f}%<extra>여비 AI</extra>")])
    show(style_fig(fig, 560, left=150, barmode="group", bargap=.25,
                   xaxis=dict(title="가격 오차 (중앙값, 낮을수록 좋음)", ticksuffix="%")))
    st.markdown("<span class='note'>여비 AI는 다른 물가 항목으로 예측한 값과 나라 평균을 섞어요. "
                "섞는 비율도 항목마다 데이터로 정했어요. 예를 들어 월세는 AI 예측만, 택시는 나라 평균을 더 많이 써요.</span>",
                unsafe_allow_html=True)
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("숙소비 추정 확인", anchor=False)
        h = engine.daily(HANOI, "보통", "3성급 호텔")[1]
        st.markdown(f"- 하노이 3성급 1박 AI 추정: **{h:.0f}달러**\n"
                    "- 호텔 예약 사이트(momondo)가 밝힌 하노이 3성급 평균: **39달러**\n"
                    "- 호텔 가격은 공개 데이터가 없어 월세로 추정해요. 실제 예약가를 넣는 걸 권해요.")
    with b:
        st.subheader("데이터에서 한 일", anchor=False)
        st.markdown(f"- 같은 도시가 두 번 나온 행은 하나만 남겼어요.\n"
                    f"- 비어 있던 여행 물가 {filled:,}칸을 AI로 채웠어요.\n"
                    f"- 비슷한 도시들과 2.5배 넘게 다른 값 {int(engine.odd.to_numpy().sum())}개를 표시해요.\n"
                    "- 가격은 2022년 미국 달러 기준이라 환율과 물가 상승 보정을 함께 써요.")
    st.caption("데이터: Global Cost of Living (Kaggle, mvieira101). Numbeo의 도시별 물가를 모은 자료예요.")


{PAGES[0]: page_budget, PAGES[1]: page_compare, PAGES[2]: page_report}[page]()
