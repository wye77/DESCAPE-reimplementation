"""Scalar implementation of the scoring equations in DESCAPE Section 4.2."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DecoderConfig:
    """Paper defaults, with the length offset taken from the released code."""

    # 保存超参数并检查是否合法

    beam_width: int = 5
    candidates_per_beam: int = 12
    alpha: float = 0.5
    gamma: float = 0.3
    tau: float = 3.0
    tau_fact: float = 0.5
    length_penalty: float = 0.6
    length_offset: float = 5.0

    def __post_init__(self):
        if self.beam_width < 1 or self.candidates_per_beam < 1:
            raise ValueError("B and K must be positive")
        values = (
            self.alpha,
            self.gamma,
            self.tau,
            self.tau_fact,
            self.length_penalty,
            self.length_offset,
        )
        for value in values:
            if not math.isfinite(value):
                raise ValueError("Configuration values must be finite")
        if self.alpha < 0 or self.gamma < 0 or self.length_penalty < 0:
            raise ValueError("Penalty and bonus weights must be nonnegative")
        if self.tau_fact >= self.tau or self.length_offset <= 0:
            raise ValueError("Require tau_fact < tau and a positive length offset")


def risk_penalty(signal, config=DecoderConfig()):
    """Equation (5): penalize only the amount above the risk threshold."""
    excess = max(0.0, signal - config.tau)
    return config.alpha * excess


def factual_bonus(signal, config=DecoderConfig()):
    """Equation (6): reward the half-open interval [tau_fact, tau)."""
    if config.tau_fact <= signal < config.tau:
        return config.gamma
    return 0.0


def token_score(log_probability, signal, config=DecoderConfig()):
    """Equation (7): log probability minus penalty plus bonus."""
    if math.isnan(log_probability) or log_probability > 0:
        raise ValueError("Expected a natural log probability <= 0")
    if not math.isfinite(signal):
        raise ValueError("Attribution signals must be finite")
    penalty = risk_penalty(signal, config)
    bonus = factual_bonus(signal, config)
    return log_probability - penalty + bonus


def normalized_score(score, length, config=DecoderConfig()):
    """Appendix E, Eq. (10), using the repository's constant denominator.

    The generated length includes EOS when present, and excludes the prompt.
    """
    if length < 0:
        raise ValueError("Length cannot be negative")
    factor = (config.length_offset + length) / (config.length_offset + 1)
    divisor = factor**config.length_penalty
    return score / divisor
