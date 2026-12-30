from enum import StrEnum


class ScorerKind(StrEnum):
    kl_divergence = "kl_divergence"
    keyword_rate = "keyword_rate"
    bert_classifier = "bert_classifier"
    perplexity = "perplexity"
    compression_ratio = "compression_ratio"
    label_pipeline = "label_pipeline"
    response_length = "response_length"
    benchmark_score = "benchmark_score"


class ThresholdKind(StrEnum):
    fixed = "fixed"
    baseline = "baseline"
    deviation = "deviation"


class ScoringKind(StrEnum):
    label = "label"
    confidence = "confidence"


class Scale(StrEnum):
    linear = "linear"
    log = "log"
