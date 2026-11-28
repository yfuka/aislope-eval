"""Data models for AI-likeness evaluation reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Language = Literal["ja", "en"]
Genre = Literal["general", "tech", "business_email", "casual", "essay"]
Grade = Literal["good", "warn", "bad"]
Severity = Literal["info", "warning", "high"]


def score_to_grade(score: float) -> Grade:
    """Convert a 0.0-2.0 rubric score (higher = more natural) into a traffic-light grade."""
    if score >= 1.5:
        return "good"
    if score >= 0.8:
        return "warn"
    return "bad"


@dataclass
class SpanFinding:
    """A concrete span in the text exhibiting an AI-like pattern."""

    criterion_id: str
    rule_id: str
    label: str
    excerpt: str
    line: int
    message: str
    suggestion: str = ""
    severity: Severity = "warning"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QualityGateResult:
    """Prerequisite check (length constraints, empty text, LLM factuality/instruction check)."""

    passed: bool = True
    issues: list[str] = field(default_factory=list)
    source: Literal["local", "llm_judge"] = "local"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CriterionScore:
    """Evaluation result for one of the 7 criteria (0.0-2.0 scale; 2.0 = natural)."""

    criterion_id: str
    name: str
    scope: Literal["universal", "japanese", "corpus"]
    score: float
    grade: Grade
    slop_intensity: float  # 0.0 (none) to 100.0 (severe)
    source: Literal["local", "llm_judge", "hybrid"]
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)
    findings_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentReport:
    """Full evaluation report for a single output text."""

    doc_id: str
    language: Language
    genre: Genre
    audience: str
    char_count: int
    prose_char_count: int
    word_count: int
    sentence_count: int
    paragraph_count: int
    quality_gate: QualityGateResult
    criteria: dict[str, CriterionScore]
    raw_metrics: dict[str, Any] = field(default_factory=dict)
    findings: list[SpanFinding] = field(default_factory=list)
    llm_judge: dict[str, Any] | None = None

    @property
    def min_criterion_score(self) -> float:
        if not self.criteria:
            return 2.0
        return min(c.score for c in self.criteria.values())

    @property
    def mean_criterion_score(self) -> float:
        if not self.criteria:
            return 2.0
        return round(sum(c.score for c in self.criteria.values()) / len(self.criteria), 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "language": self.language,
            "genre": self.genre,
            "audience": self.audience,
            "char_count": self.char_count,
            "prose_char_count": self.prose_char_count,
            "word_count": self.word_count,
            "sentence_count": self.sentence_count,
            "paragraph_count": self.paragraph_count,
            "summary_stats": {
                "mean_criterion_score": self.mean_criterion_score,
                "min_criterion_score": self.min_criterion_score,
                "note": (
                    "Scores are 0.0-2.0 per criterion (higher = more natural). "
                    "Inspect individual criteria rather than relying on a single composite number."
                ),
            },
            "quality_gate": self.quality_gate.to_dict(),
            "criteria": {k: v.to_dict() for k, v in self.criteria.items()},
            "raw_metrics": self.raw_metrics,
            "findings": [f.to_dict() for f in self.findings],
            "llm_judge": self.llm_judge,
        }


@dataclass
class CorpusReport:
    """Evaluation report across multiple texts (includes U4 collective homogenization)."""

    documents: list[DocumentReport]
    homogenization: CriterionScore | None = None
    corpus_metrics: dict[str, Any] = field(default_factory=dict)
    pairwise_comparison: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_count": len(self.documents),
            "homogenization": self.homogenization.to_dict() if self.homogenization else None,
            "corpus_metrics": self.corpus_metrics,
            "pairwise_comparison": self.pairwise_comparison,
            "documents": [d.to_dict() for d in self.documents],
        }
