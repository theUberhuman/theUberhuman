"""
BTC Kelly Trading Strategy
==========================
- Detects asymmetric probability windows (BTC != 50/50)
- Enters only when estimated edge > 65%
- Sizes positions using Kelly Criterion (with fractional Kelly for safety)
- Avoids volatility spikes via ATR-based filter
- Updates win probability after each trade via Bayesian inference
"""

import math
from dataclasses import dataclass, field
from typing import Optional
from collections import deque
import statistics


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Candle:
    """OHLCV candle."""
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class Signal:
    """Trade signal with probability estimate and Kelly size."""
    direction: str          # "long" or "short"
    win_prob: float         # estimated probability of winning
    edge: float             # win_prob - 0.5 (how far from coin-flip)
    kelly_fraction: float   # recommended position fraction of capital
    reason: str             # human-readable explanation


@dataclass
class TradeResult:
    """Outcome of a closed trade."""
    direction: str
    won: bool
    pnl_pct: float          # profit/loss as fraction of position


# ---------------------------------------------------------------------------
# Probability indicators
# ---------------------------------------------------------------------------

def _ema(prices: list[float], period: int) -> list[float]:
    """Exponential moving average."""
    k = 2 / (period + 1)
    result = []
    for i, p in enumerate(prices):
        if i == 0:
            result.append(p)
        else:
            result.append(p * k + result[-1] * (1 - k))
    return result


def _rsi(closes: list[float], period: int = 14) -> float:
    """RSI of the last `period` bars (requires at least period+1 closes)."""
    if len(closes) < period + 1:
        return 50.0
    gains, losses = [], []
    for i in range(-period, 0):
        delta = closes[i] - closes[i - 1]
        if delta >= 0:
            gains.append(delta)
            losses.append(0.0)
        else:
            gains.append(0.0)
            losses.append(abs(delta))
    avg_gain = statistics.mean(gains) if gains else 0
    avg_loss = statistics.mean(losses) if losses else 1e-9
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def _atr(candles: list[Candle], period: int = 14) -> float:
    """Average True Range."""
    if len(candles) < 2:
        return 0.0
    trs = []
    for i in range(1, len(candles)):
        tr = max(
            candles[i].high - candles[i].low,
            abs(candles[i].high - candles[i - 1].close),
            abs(candles[i].low - candles[i - 1].close),
        )
        trs.append(tr)
    return statistics.mean(trs[-period:])


def _volume_ratio(candles: list[Candle], lookback: int = 20) -> float:
    """Current volume vs average volume (ratio)."""
    if len(candles) < lookback + 1:
        return 1.0
    recent_vols = [c.volume for c in candles[-(lookback + 1):-1]]
    avg_vol = statistics.mean(recent_vols) if recent_vols else 1.0
    if avg_vol == 0:
        return 1.0
    return candles[-1].volume / avg_vol


# ---------------------------------------------------------------------------
# Bayesian probability tracker
# ---------------------------------------------------------------------------

class BayesianProbabilityTracker:
    """
    Maintains a Beta-distributed prior over win probability.
    Prior starts at Beta(2, 2) — weakly informative, centered at 0.5.
    After each trade the posterior is updated via conjugate Beta update.
    """

    def __init__(self, alpha: float = 2.0, beta: float = 2.0):
        self._alpha = alpha  # successes + 1
        self._beta = beta    # failures + 1

    @property
    def mean(self) -> float:
        """Posterior mean win probability."""
        return self._alpha / (self._alpha + self._beta)

    @property
    def confidence(self) -> float:
        """Pseudo-count: higher = more confident estimate."""
        return self._alpha + self._beta

    def update(self, won: bool) -> None:
        """Update posterior with the outcome of one trade."""
        if won:
            self._alpha += 1
        else:
            self._beta += 1

    def reset_soft(self, decay: float = 0.9) -> None:
        """Decay counts toward prior — useful for regime changes."""
        center = 2.0
        self._alpha = center + (self._alpha - center) * decay
        self._beta = center + (self._beta - center) * decay


# ---------------------------------------------------------------------------
# Volatility filter
# ---------------------------------------------------------------------------

class VolatilityFilter:
    """
    Flags volatility spikes using ATR relative to its own rolling average.
    A spike is flagged when current ATR > spike_multiplier * baseline ATR.
    """

    def __init__(self, atr_period: int = 14, baseline_period: int = 50,
                 spike_multiplier: float = 2.0):
        self.atr_period = atr_period
        self.baseline_period = baseline_period
        self.spike_multiplier = spike_multiplier
        self._atr_history: deque[float] = deque(maxlen=baseline_period)

    def update_and_check(self, candles: list[Candle]) -> tuple[float, bool]:
        """
        Returns (current_atr, is_spike).
        is_spike=True means we should avoid trading.
        """
        current_atr = _atr(candles, self.atr_period)
        self._atr_history.append(current_atr)

        if len(self._atr_history) < 5:
            return current_atr, False  # not enough history — allow trading

        baseline_atr = statistics.mean(list(self._atr_history)[:-1])
        is_spike = current_atr > self.spike_multiplier * baseline_atr
        return current_atr, is_spike


# ---------------------------------------------------------------------------
# Edge detector — combines indicators into a probability estimate
# ---------------------------------------------------------------------------

class EdgeDetector:
    """
    Combines trend, momentum, and volume signals into an estimated
    win probability for a long or short trade.

    Signals used:
      1. EMA trend (fast vs slow)
      2. RSI momentum
      3. Volume confirmation
      4. Price action (close vs recent range midpoint)

    Each signal votes +1 (bullish), -1 (bearish), or 0 (neutral).
    The aggregate vote is mapped to a win probability via a sigmoid-like
    function calibrated around 0.5.
    """

    def __init__(self,
                 ema_fast: int = 9,
                 ema_slow: int = 21,
                 rsi_period: int = 14,
                 rsi_overbought: float = 65.0,
                 rsi_oversold: float = 35.0,
                 volume_threshold: float = 1.3,
                 range_lookback: int = 20):
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow
        self.rsi_period = rsi_period
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold = rsi_oversold
        self.volume_threshold = volume_threshold
        self.range_lookback = range_lookback

    def estimate(self, candles: list[Candle]) -> tuple[Optional[str], float, str]:
        """
        Returns (direction, win_probability, reason_string).
        direction is None when no clear edge exists (< 65%).
        """
        if len(candles) < max(self.ema_slow + 5, self.rsi_period + 5, self.range_lookback):
            return None, 0.5, "insufficient history"

        closes = [c.close for c in candles]
        ema_f = _ema(closes, self.ema_fast)
        ema_s = _ema(closes, self.ema_slow)
        rsi = _rsi(closes, self.rsi_period)
        vol_ratio = _volume_ratio(candles, self.range_lookback)

        recent_highs = [c.high for c in candles[-self.range_lookback:]]
        recent_lows = [c.low for c in candles[-self.range_lookback:]]
        range_mid = (max(recent_highs) + min(recent_lows)) / 2.0
        close = closes[-1]

        # --- vote tallying ---
        bull_votes = 0
        bear_votes = 0
        reasons = []

        # 1. EMA trend
        if ema_f[-1] > ema_s[-1]:
            bull_votes += 1
            reasons.append("EMA bullish")
        elif ema_f[-1] < ema_s[-1]:
            bear_votes += 1
            reasons.append("EMA bearish")

        # 2. EMA slope (momentum of fast EMA)
        ema_slope = (ema_f[-1] - ema_f[-3]) / (ema_f[-3] + 1e-9)
        if ema_slope > 0.002:
            bull_votes += 1
            reasons.append("EMA slope up")
        elif ema_slope < -0.002:
            bear_votes += 1
            reasons.append("EMA slope down")

        # 3. RSI
        if rsi < self.rsi_oversold:
            bull_votes += 1
            reasons.append(f"RSI oversold ({rsi:.1f})")
        elif rsi > self.rsi_overbought:
            bear_votes += 1
            reasons.append(f"RSI overbought ({rsi:.1f})")

        # 4. Volume confirmation (only adds weight, never reverses direction)
        vol_confirmed = vol_ratio >= self.volume_threshold
        if vol_confirmed:
            reasons.append(f"volume spike x{vol_ratio:.1f}")

        # 5. Price vs range midpoint
        if close > range_mid * 1.002:
            bull_votes += 1
            reasons.append("price above range mid")
        elif close < range_mid * 0.998:
            bear_votes += 1
            reasons.append("price below range mid")

        total_votes = bull_votes + bear_votes
        if total_votes == 0:
            return None, 0.5, "no clear direction"

        # Map net votes to probability: each net vote worth ~8% edge over 50%
        # Volume confirmation adds an extra boost (counts as half a vote)
        if bull_votes > bear_votes:
            direction = "long"
            net = bull_votes - bear_votes
        else:
            direction = "short"
            net = bear_votes - bull_votes

        base_prob = 0.5 + net * 0.08
        if vol_confirmed:
            base_prob += 0.04
        base_prob = min(base_prob, 0.90)  # cap at 90% — stay humble

        reason_str = ", ".join(reasons)
        return direction, base_prob, reason_str


# ---------------------------------------------------------------------------
# Kelly sizing
# ---------------------------------------------------------------------------

def kelly_fraction(win_prob: float, win_loss_ratio: float = 1.0,
                   fraction: float = 0.5) -> float:
    """
    Full Kelly: f* = (p*b - q) / b  where b = win/loss ratio.
    Returns fractional Kelly (default half-Kelly) clamped to [0, 0.25].

    Parameters
    ----------
    win_prob : float
        Estimated probability of winning the trade (0–1).
    win_loss_ratio : float
        Average win size / average loss size (reward:risk ratio).
    fraction : float
        Kelly fraction — 0.5 = half Kelly (recommended for real trading).
    """
    q = 1.0 - win_prob
    b = win_loss_ratio
    if b <= 0 or win_prob <= 0:
        return 0.0
    full_kelly = (win_prob * b - q) / b
    if full_kelly <= 0:
        return 0.0
    return min(full_kelly * fraction, 0.25)


# ---------------------------------------------------------------------------
# Main strategy engine
# ---------------------------------------------------------------------------

EDGE_THRESHOLD = 0.65   # minimum win_prob to enter a trade
MIN_KELLY = 0.005       # ignore negligible sizes (< 0.5% of capital)


class BTCKellyStrategy:
    """
    Stateful BTC trading strategy engine.

    Usage
    -----
    strategy = BTCKellyStrategy()
    for candle in live_feed:
        strategy.add_candle(candle)
        signal = strategy.evaluate()
        if signal:
            # execute signal.direction with signal.kelly_fraction * capital
            result = TradeResult(direction=signal.direction, won=..., pnl_pct=...)
            strategy.record_trade(result)
    """

    def __init__(self,
                 kelly_fraction_param: float = 0.5,
                 win_loss_ratio: float = 1.5,
                 volatility_spike_multiplier: float = 2.0,
                 edge_threshold: float = EDGE_THRESHOLD):
        self.kelly_fraction_param = kelly_fraction_param
        self.win_loss_ratio = win_loss_ratio
        self.edge_threshold = edge_threshold

        self._candles: list[Candle] = []
        self._edge_detector = EdgeDetector()
        self._vol_filter = VolatilityFilter(spike_multiplier=volatility_spike_multiplier)
        self._bayes = BayesianProbabilityTracker()

        self._trade_count = 0
        self._win_count = 0
        self._total_pnl = 0.0
        self._last_signal: Optional[Signal] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_candle(self, candle: Candle) -> None:
        """Append a new OHLCV candle to the internal history."""
        self._candles.append(candle)

    def evaluate(self) -> Optional[Signal]:
        """
        Evaluate current market state. Returns a Signal if conditions
        are met (edge > threshold, no volatility spike), else None.
        """
        candles = self._candles

        # 1. Volatility spike guard
        current_atr, is_spike = self._vol_filter.update_and_check(candles)
        if is_spike:
            return None

        # 2. Detect edge from price/volume indicators
        direction, indicator_prob, reason = self._edge_detector.estimate(candles)
        if direction is None:
            return None

        # 3. Blend indicator probability with Bayesian posterior
        #    Weight: indicators 70%, Bayesian history 30%
        bayesian_prob = self._bayes.mean
        # Align Bayesian prior with direction
        if direction == "short":
            bayesian_prob = 1.0 - bayesian_prob  # flip for short trades
        blended_prob = 0.70 * indicator_prob + 0.30 * bayesian_prob

        # 4. Apply edge threshold
        if blended_prob < self.edge_threshold:
            return None

        # 5. Kelly position size
        size = kelly_fraction(blended_prob, self.win_loss_ratio,
                              self.kelly_fraction_param)
        if size < MIN_KELLY:
            return None

        edge = blended_prob - 0.5
        signal = Signal(
            direction=direction,
            win_prob=blended_prob,
            edge=edge,
            kelly_fraction=size,
            reason=f"{reason} | ATR={current_atr:.2f} | Bayes={bayesian_prob:.2f}",
        )
        self._last_signal = signal
        return signal

    def record_trade(self, result: TradeResult) -> None:
        """
        Call after a trade closes to update Bayesian probabilities and stats.
        Applies a soft decay to prevent stale data dominating the prior.
        """
        self._trade_count += 1
        self._total_pnl += result.pnl_pct

        if result.won:
            self._win_count += 1
            # If the last signal was short, Bayesian tracks "short wins"
            # We always track from the signal direction's perspective
            self._bayes.update(won=True)
        else:
            self._bayes.update(won=False)

        # Decay counts every 20 trades to adapt to regime shifts
        if self._trade_count % 20 == 0:
            self._bayes.reset_soft(decay=0.85)

    @property
    def stats(self) -> dict:
        """Summary statistics."""
        win_rate = self._win_count / self._trade_count if self._trade_count else 0.0
        return {
            "trades": self._trade_count,
            "win_rate": round(win_rate, 4),
            "total_pnl_pct": round(self._total_pnl * 100, 2),
            "bayesian_win_prob": round(self._bayes.mean, 4),
            "bayesian_confidence": round(self._bayes.confidence, 1),
        }


# ---------------------------------------------------------------------------
# Demo / sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import random

    random.seed(42)

    def _random_candles(n: int, start_price: float = 50_000.0) -> list[Candle]:
        """Generate synthetic BTC-like candles with a mild upward drift."""
        candles = []
        price = start_price
        for _ in range(n):
            change = random.gauss(0.001, 0.02)  # slight positive drift
            open_ = price
            close = price * (1 + change)
            high = max(open_, close) * (1 + abs(random.gauss(0, 0.005)))
            low = min(open_, close) * (1 - abs(random.gauss(0, 0.005)))
            volume = random.uniform(500, 2000)
            candles.append(Candle(open=open_, high=high, low=low, close=close, volume=volume))
            price = close
        return candles

    strategy = BTCKellyStrategy(
        kelly_fraction_param=0.5,
        win_loss_ratio=1.5,
        edge_threshold=0.65,
    )

    candles = _random_candles(200)
    signals_fired = 0

    print("BTC Kelly Strategy — demo run")
    print("=" * 60)

    for i, candle in enumerate(candles):
        strategy.add_candle(candle)

        if i < 30:
            continue  # let indicators warm up

        signal = strategy.evaluate()
        if signal:
            signals_fired += 1
            won = random.random() < signal.win_prob  # simulated outcome
            pnl = signal.kelly_fraction * (1.5 if won else -1.0)
            result = TradeResult(direction=signal.direction, won=won, pnl_pct=pnl)
            strategy.record_trade(result)

            print(f"[Bar {i:3d}] {signal.direction.upper():5s} | "
                  f"edge={signal.edge:.3f} | "
                  f"Kelly={signal.kelly_fraction:.3f} | "
                  f"{'WIN' if won else 'LOSS':4s} | "
                  f"{signal.reason}")

    print("=" * 60)
    print(f"Total signals: {signals_fired}")
    print(f"Final stats:   {strategy.stats}")
