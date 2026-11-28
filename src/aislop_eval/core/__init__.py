"""Core evaluation data models, preprocessors, and analyzers."""

from aislop_eval.core.diversity import compute_corpus_criterion_means, evaluate_homogenization
from aislop_eval.core.evaluator import compute_mattr, evaluate_document
from aislop_eval.core.models import (
    CorpusReport,
    CriterionScore,
    DocumentReport,
    EvalTask,
    Genre,
    Grade,
    Language,
    LeaderboardEntry,
    QualityGateResult,
    Severity,
    SpanFinding,
    score_to_grade,
)
from aislop_eval.core.preprocess import ParsedDocument, detect_language, parse_document

__all__ = [
    "CorpusReport",
    "CriterionScore",
    "DocumentReport",
    "EvalTask",
    "Genre",
    "Grade",
    "Language",
    "LeaderboardEntry",
    "ParsedDocument",
    "QualityGateResult",
    "Severity",
    "SpanFinding",
    "compute_corpus_criterion_means",
    "compute_mattr",
    "detect_language",
    "evaluate_document",
    "evaluate_homogenization",
    "parse_document",
    "score_to_grade",
]
