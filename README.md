# 여비: 여행 예산을 계산하는 AI

도시, 날짜, 인원, 여행 스타일을 고르면 항목별 여행 예산과 환전할 금액을 계산하는 Streamlit 웹앱입니다. 비밀번호는 `kmis`입니다.

- `app.py`: 화면 (여행 예산, 도시 비교, AI 성적표)
- `yeobi_model.py`: 빈칸 물가 예측 AI, 예산 계산, 비슷한 도시 찾기
- `cost-of-living.csv`: 공개 데이터 원본
- `requirements.txt`: 필요한 패키지

## 데이터

Global Cost of Living (Kaggle, mvieira101). 4,874개 도시의 55개 물가 항목, 2022년 미국 달러 기준.
https://www.kaggle.com/datasets/mvieira101/global-cost-of-living
