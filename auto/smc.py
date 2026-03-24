import yfinance as yf
import pandas as pd
import numpy as np
import pandas_ta as ta
import vectorbt as vbt
from curl_cffi import requests
import urllib3

# SSL 인증서 경고 메시지 숨기기
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Yahoo API 보안 기준을 충족하면서 SSL 검증을 우회하는 curl_cffi 세션 생성
session = requests.Session(impersonate="chrome", verify=False)

# pandas Warning 방지
pd.set_option('future.no_silent_downcasting', True)

print("비트코인(BTC) 2026년 1분기 다중 시간 프레임 데이터 다운로드 중...")
# 데이터 수집 (우회 세션 적용)
df_1h = yf.download('BTC-USD', start='2026-01-01', end='2026-03-24', interval='1h', progress=False, session=session).squeeze()
df_1d = yf.download('BTC-USD', start='2025-11-01', end='2026-03-24', interval='1d', progress=False, session=session).squeeze()

# MultiIndex 및 튜플 구조 컬럼명 평탄화 로직
if isinstance(df_1h.columns, pd.MultiIndex):
    df_1h.columns = df_1h.columns.get_level_values(0)
df_1h.columns = [str(col).lower() for col in df_1h.columns]

if isinstance(df_1d.columns, pd.MultiIndex):
    df_1d.columns = df_1d.columns.get_level_values(0)
df_1d.columns = [str(col).lower() for col in df_1d.columns]

# ==========================================
# 1단계: VSA(거래량 스프레드 분석) 필터 생성
# ==========================================
df_1h['spread'] = df_1h['high'] - df_1h['low']
df_1h['avg_spread'] = ta.sma(df_1h['spread'], length=20)
df_1h['vol_sma'] = ta.sma(df_1h['volume'], length=20)
df_1h['vsa_valid'] = (df_1h['volume'] > df_1h['vol_sma']) & (df_1h['spread'] > df_1h['avg_spread'])

# ==========================================
# 2단계: 일봉(Daily) 추세 필터
# ==========================================
df_1d['ema_20'] = ta.ema(df_1d['close'], length=20)
df_1d['daily_bull'] = (df_1d['close'] > df_1d['ema_20']).shift(1)
df_1d['daily_bear'] = (df_1d['close'] < df_1d['ema_20']).shift(1)

if df_1h.index.tz is not None and df_1d.index.tz is None:
    df_1d.index = df_1d.index.tz_localize('UTC')

df_1h['daily_bull'] = df_1d['daily_bull'].reindex(df_1h.index.normalize(), method='ffill').fillna(False).astype(bool).values
df_1h['daily_bear'] = df_1d['daily_bear'].reindex(df_1h.index.normalize(), method='ffill').fillna(False).astype(bool).values

# ==========================================
# 3단계: VSA 기반 양방향 FVG 및 CHOCH 로직
# ==========================================
# 상승(Long) 진입 로직
df_1h['fvg_bull'] = df_1h['low'] > df_1h['high'].shift(2)
df_1h['valid_fvg_bull'] = df_1h['fvg_bull'] & df_1h['vsa_valid'].shift(1)
df_1h['fvg_bull_top'] = df_1h['low'].where(df_1h['valid_fvg_bull']).ffill(limit=24)
df_1h['fvg_bull_bottom'] = df_1h['high'].shift(2).where(df_1h['valid_fvg_bull']).ffill(limit=24)

df_1h['mitigation_bull'] = (df_1h['low'] <= df_1h['fvg_bull_top']) & (df_1h['close'] > df_1h['fvg_bull_bottom'])
df_1h['choch_bull'] = df_1h['close'] > df_1h['high'].shift(1).rolling(window=3).max()
entries = (df_1h['mitigation_bull'] & df_1h['choch_bull'] & df_1h['daily_bull']).fillna(False)

# 하락(Short) 진입 로직
df_1h['fvg_bear'] = df_1h['high'] < df_1h['low'].shift(2)
df_1h['valid_fvg_bear'] = df_1h['fvg_bear'] & df_1h['vsa_valid'].shift(1)
df_1h['fvg_bear_bottom'] = df_1h['high'].where(df_1h['valid_fvg_bear']).ffill(limit=24)
df_1h['fvg_bear_top'] = df_1h['low'].shift(2).where(df_1h['valid_fvg_bear']).ffill(limit=24)

df_1h['mitigation_bear'] = (df_1h['high'] >= df_1h['fvg_bear_bottom']) & (df_1h['close'] < df_1h['fvg_bear_top'])
df_1h['choch_bear'] = df_1h['close'] < df_1h['low'].shift(1).rolling(window=3).min()
short_entries = (df_1h['mitigation_bear'] & df_1h['choch_bear'] & df_1h['daily_bear']).fillna(False)

# ==========================================
# [오류 해결] 튜플 반환값 언패킹 적용
# ==========================================
entries_cleaned, exits_cleaned = entries.vbt.signals.clean(short_entries)
short_entries_cleaned, short_exits_cleaned = short_entries.vbt.signals.clean(entries)

# ==========================================
# 4단계: 동적 손절 및 3배 레버리지 포트폴리오 설정
# ==========================================
sl_pct_bull = (df_1h['close'] - df_1h['fvg_bull_bottom']) / df_1h['close']
sl_pct_bear = (df_1h['fvg_bear_top'] - df_1h['close']) / df_1h['close']

# 정제된 시그널 변수(Series) 적용
df_1h['sl_pct'] = np.where(entries_cleaned, sl_pct_bull, np.where(short_entries_cleaned, sl_pct_bear, np.nan))
df_1h['sl_pct'] = df_1h['sl_pct'].ffill().clip(lower=0.01, upper=0.05)

print("바이낸스 선물 3배 레버리지 백테스트 실행 중...")
portfolio = vbt.Portfolio.from_signals(
    close=df_1h['close'],
    entries=entries_cleaned,
    exits=exits_cleaned,                  # 언패킹된 종료 신호 적용
    short_entries=short_entries_cleaned,
    short_exits=short_exits_cleaned,      # 언패킹된 종료 신호 적용
    sl_stop=df_1h['sl_pct'].values,      
    sl_trail=True,
    init_cash=10000,
    size=3.0,                   # 레버리지 3배 설정 (자본금의 300%)
    size_type='percent',
    accumulate=False,           # 중복 진입 방지
    fees=0.0005,                # 바이낸스 선물 수수료 반영
    slippage=0.0002,            # 슬리피지 반영
    freq='1h'
)

# ==========================================
# 5단계: 성과 출력
# ==========================================
if portfolio.trades.count() == 0:
    print("\n[경고] 조건에 맞는 거래가 발생하지 않았습니다.")
else:
    print("\n--- 백테스트 핵심 성과 요약 (SMC + 3배 레버리지) ---")
    print(f"총 수익률(Total Return): {portfolio.total_return() * 100:.2f}%")
    print(f"승률(Win Rate): {portfolio.trades.win_rate() * 100:.2f}%")
    print(f"최대 낙폭(Max Drawdown): {portfolio.max_drawdown() * 100:.2f}%")
    print(f"손익비(Profit Factor): {portfolio.trades.profit_factor():.2f}")
    print(f"총 거래 횟수(Total Trades): {portfolio.trades.count()}")
    
    print("\n--- 개별 거래 내역 ---")
    trade_log = portfolio.trades.records_readable
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    
    try:
        summary_log = trade_log[['Entry Timestamp', 'Exit Timestamp', 'Direction', 'Avg Entry Price', 'Avg Exit Price', 'Return']].copy()
    except KeyError:
        summary_log = trade_log.copy()
        
    if 'Return' in summary_log.columns:
        summary_log['Return'] = (summary_log['Return'] * 100).round(2).astype(str) + '%'
    print(summary_log)