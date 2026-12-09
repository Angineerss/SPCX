# SPCX 1분 midquote 수익률 예측

SPCX(SpaceX) 주식의 **Level-1 호가·체결 데이터**로 1분 단위 미시구조 피처를 만들고, XGBoost로 **다음 1분의 midquote 수익률**을 예측한 뒤, 그 부호대로 포지션을 잡는 전략을 몬테카를로로 검증한 프로젝트입니다.

```
Alpaca Level-1 (trades + quotes)
  → 1분 피처 60개 (스프레드, 호가 잔량 불균형, 체결 VWAP, 시차 변수 등)
  → XGBoost: 다음 1분 midquote 수익률 회귀 (확장 창 시계열 CV + 그리드 서치)
  → 최종 모델 고정 → 예측·비교·시각화
  → 몬테카를로 백테스트 (블록 부트스트랩 + 부호 순열 귀무가설, 비용·진입 임계값 스윕)
```

## 데이터

| 파일 | 내용 | 만드는 스크립트 |
|---|---|---|
| `data/SPCX_daily.csv` | 일봉 OHLCV (2026-06-12 ~ 2026-07-31, 34일) | `collect_spcx_daily.py` (Yahoo Finance) |
| `data/SPCX_features.csv` | 일봉 기반 피처 (수익률·변동성·캔들 모양 등, 20일) | 이 저장소에는 생성 스크립트가 없음 |
| `data/SPCX_minute_features.csv` | **학습에 쓰는 1분 피처** (2026-07-28 ~ 08-04 정규장 6일, 2,340행) | `build_minute_features.py` |
| `data/alpaca_l1*/` | 원본 체결·호가 (gitignore) | `collect_spcx_l1.py` |

- Alpaca 무료(Basic) 계정은 **IEX 피드**만 씁니다. 단일 거래소의 최우선 호가와 체결이라 전체 시장(SIP)보다 호가가 넓고 띄엄띄엄합니다.
- 타깃은 `target_next_midquote_return` = 다음 1분 마지막 midquote의 수익률입니다.

## 실행 순서

```bash
pip install -r requirements.txt
cp .env.example .env          # ALPACA_API_KEY / ALPACA_SECRET_KEY 입력

# 1) 수집
python collect_spcx_daily.py
python collect_spcx_l1.py --start 2026-07-28 --end 2026-08-04 --feed iex --session rth

# 2) 1분 피처
python build_minute_features.py \
  --trades data/alpaca_l1/SPCX_trades_2026-07-28_2026-08-04.csv \
  --quotes data/alpaca_l1/SPCX_quotes_2026-07-28_2026-08-04.csv

# 3) 하이퍼파라미터 탐색 → 최종 모델 → 분석
python train_xgb_expanding_cv.py --out-dir results/xgb_expanding_grid_es_lr001
python train_final_model.py --params results/xgb_expanding_grid_es_lr001/summary.json --out-dir results/xgb_final_lr001
python analyze_model.py --summary results/xgb_final_lr001/final_summary.json --model results/xgb_final_lr001/spcx_xgb_final_frozen.json

# 4) 새 데이터로 예측, 실제값과 비교, 그림
python predict_spcx.py --start 2026-08-05 --end 2026-08-05
python compare_predictions.py      # 인자 없음: 2026-08-04 예측 CSV로 고정 (아래 주의 참고)
python visualize_predictions.py    # 위와 같음

# 5) 몬테카를로 백테스트 (비용·임계값을 바꿔 가며)
python monte_carlo_backtest.py --cost-bps 2 --out-dir results/monte_carlo_2bp
python find_cost_threshold.py
```

## 스크립트

| 스크립트 | 하는 일 |
|---|---|
| `collect_spcx_daily.py` | Yahoo Finance 일봉 수집 |
| `collect_spcx_l1.py` | Alpaca 체결·호가 수집. 10,000행 페이지 한도를 피하려고 15분 단위로 나눠 받음. `--session rth/premarket/afterhours/extended` |
| `build_minute_features.py` | 체결·호가 → 1분 피처와 타깃 |
| `train_xgb_expanding_cv.py` | 확장 창 CV(1~k일 학습 → k+1일 테스트, 5 fold) + 그리드 24개 + early stopping |
| `train_final_model.py` | 고른 파라미터로 최종 모델 학습·고정(frozen). 0 예측, 직전 수익률 지속(persistence)과 비교 |
| `analyze_model.py` | 피처 중요도(gain), 방향 적중률 |
| `predict_spcx.py` | 새 날짜 데이터를 받아(이전 날로 시차 변수 워밍업) 다음 1분 예측 |
| `compare_predictions.py` | 예측 vs 실제 (시간대별 RMSE·상관·방향 적중률). 2026-08-04 파일 고정 |
| `visualize_predictions.py` | 예측 그림(PNG)과 시각화용 JSON. 2026-08-04 파일 고정 |
| `monte_carlo_backtest.py` | 포지션 = sign(예측). 블록 부트스트랩(15분 블록, 2,000회)과 부호 순열 귀무가설 |
| `find_cost_threshold.py` | 부트스트랩 경로가 처음 0 이하가 되는 거래비용(bps) 탐색 |

## 결과 (`results/`)

**최종 하이퍼파라미터** (`xgb_final_lr001/`): `max_depth=7`, `learning_rate=0.01`, `subsample=0.8`, `colsample_bytree=1.0`, `min_child_weight=5`, best iteration 248

**예측 성능** (확장 창 5 fold, 테스트는 매번 처음 보는 하루)

| 모델 | 평균 RMSE | 방향 적중률 |
|---|---|---|
| XGBoost | 0.526% | 56.7% |
| 0 예측 | 0.568% | – |
| 직전 수익률 지속 | 0.961% | 37.1% |

XGBoost가 5 fold 모두에서 두 기준선보다 낫습니다. 중요도 1위는 직전 1분 midquote 수익률(gain 10.4%)이고, 그다음은 호가 잔량 불균형과 2분 전 체결량입니다.

**몬테카를로 백테스트** (OOS 1,949분, 수익률 단순 합산)

| 1회 전환 비용 | 합산 수익률 | 적중률 | 부트스트랩 5%~95% | 순열 귀무 p값 |
|---|---|---|---|---|
| 0 bp | 268% | 55.3% | 214% ~ 329% | < 0.001 |
| 1 bp | 251% | 53.7% | 197% ~ 311% | < 0.001 |
| 2 bp | 233% | 52.2% | 180% ~ 293% | < 0.001 |
| 4 bp | 198% | 48.8% | 146% ~ 257% | < 0.001 |
| 6 bp | 163% | 46.7% | 111% ~ 221% | < 0.001 |

부트스트랩 경로 가운데 처음으로 0 이하가 나오는 비용은 약 **9.8bp**입니다(`monte_carlo_cost_threshold.json`). 진입 임계값을 0.02%나 |예측|의 평균(0.138%)으로 두면 포지션 전환 횟수가 878회에서 698회, 346회로 줄지만 수익률은 거의 같습니다.

## 결과를 읽을 때 주의할 점

위 숫자는 **실제로 얻을 수 있는 수익이 아닙니다.** 모델이 신호를 잡는다는 정도로만 읽어야 합니다.

- **표본이 매우 작습니다.** 정규장 6일, 테스트는 5일입니다. 레짐이 바뀌면 그대로 유지된다는 근거가 없습니다.
- **midquote는 체결 가격이 아닙니다.** 실제로는 스프레드를 내고 사고팔아야 합니다. IEX 피드는 호가가 넓어서 1분 수익률의 표준편차가 약 0.58%로 큽니다. 이 변동 중 상당 부분이 호가가 튀는 잡음일 수 있습니다.
- **합산 수익률과 연율 Sharpe(45~78)는 비현실적입니다.** 분 단위 수익률을 단순히 더한 값이고, 슬리피지·체결 실패·시장 충격이 빠져 있습니다.
- **`results/predictions/`의 2026-08-04 예측은 표본 안 데이터입니다.** 최종 모델은 08-04를 포함한 6일 전체로 학습했습니다. 그래서 그날의 높은 상관(09시대 0.95 등)은 성능 근거가 아닙니다. 표본 밖 성능은 위의 확장 창 CV 결과를 보세요.
- `final_summary.json` 안의 모델 경로는 처음 실행한 PC 기준의 절대경로입니다. 다른 곳에서 실행하면 `--model` / `--params`로 지정하세요.
- `compare_predictions.py`와 `visualize_predictions.py`는 입력이 `results/predictions/SPCX_predictions_2026-08-04.csv`로 고정돼 있습니다. 또 Cursor 캔버스 파일을 처음 실행한 PC의 절대경로(`C:\Users\USER\.cursor\...`)에 씁니다. 다른 날짜나 다른 PC에서 쓰려면 파일 맨 위의 경로 상수를 고쳐야 합니다.
