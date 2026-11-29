"""Data models for tasks, native readability reports, and leaderboard entries."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Language = Literal["ja", "en"]
Genre = Literal["general", "business", "business_email", "tech", "casual", "essay"]
TaskType = Literal["generation", "revision"]
Grade = Literal["good", "warn", "bad"]
Severity = Literal["info", "warning", "high"]
CriterionScope = Literal["core", "conditional", "diagnostic", "universal", "japanese", "corpus"]


def score_to_grade(score: float) -> Grade:
    """Convert a 0.0-2.0 rubric score (higher = easier/more natural to read) into a grade."""
    if score >= 1.5:
        return "good"
    if score >= 0.8:
        return "warn"
    return "bad"


@dataclass
class EvalTask:
    """A benchmark generation or revision prompt task with context and prerequisite gates."""

    task_id: str
    prompt: str
    genre: Genre = "general"
    subgenre: str = ""
    pair_group: str = ""
    audience: str = ""
    language: Language | None = None
    must_include: list[str] = field(default_factory=list)
    min_chars: int | None = None
    max_chars: int | None = None
    task_type: TaskType = "generation"
    source_text: str = ""
    evaluate_p1: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SpanFinding:
    """A concrete span in the text causing reading friction or pragmatic mismatch."""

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
    """Prerequisite check (length constraints, required facts, instruction compliance)."""

    passed: bool = True
    issues: list[str] = field(default_factory=list)
    source: Literal["local", "llm_judge"] = "local"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CriterionScore:
    """Evaluation result for one criterion (0.0-2.0 scale; 2.0 = easy/natural to read)."""

    criterion_id: str
    name: str
    scope: CriterionScope
    score: float
    grade: Grade
    slop_intensity: float
    source: Literal["local", "llm_judge", "hybrid"]
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)
    findings_count: int = 0

    @property
    def friction_intensity(self) -> float:
        return self.slop_intensity

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["friction_intensity"] = self.slop_intensity
        return d


@dataclass
class DocumentReport:
    """Full native-readability evaluation report for a single output text."""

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
    diagnostic_signals: dict[str, Any] = field(default_factory=dict)
    raw_metrics: dict[str, Any] = field(default_factory=dict)
    findings: list[SpanFinding] = field(default_factory=list)
    llm_judge: dict[str, Any] | None = None
    generation_meta: dict[str, Any] | None = None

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
        payload: dict[str, Any] = {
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
                    "Scores are 0.0-2.0 per criterion (higher = easier and more natural to read). "
                    "Inspect L1-L4 (+ conditional P1) individually rather than relying on one composite number."
                ),
            },
            "quality_gate": self.quality_gate.to_dict(),
            "criteria": {k: v.to_dict() for k, v in self.criteria.items()},
            "diagnostic_signals": self.diagnostic_signals,
            "raw_metrics": self.raw_metrics,
            "findings": [f.to_dict() for f in self.findings],
            "llm_judge": self.llm_judge,
        }
        if self.generation_meta is not None:
            payload["generation_meta"] = self.generation_meta
        return payload


@dataclass
class CorpusReport:
    """Evaluation report across multiple texts (includes U4 diversity diagnostic)."""

    documents: list[DocumentReport]
    homogenization: CriterionScore | None = None
    corpus_metrics: dict[str, Any] = field(default_factory=dict)
    pairwise_comparison: dict[str, Any] | None = None
    model_summaries: dict[str, dict[str, Any]] | None = None
    dataset_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "dataset_name": self.dataset_name,
            "document_count": len(self.documents),
            "homogenization": self.homogenization.to_dict() if self.homogenization else None,
            "corpus_metrics": self.corpus_metrics,
            "pairwise_comparison": self.pairwise_comparison,
            "documents": [d.to_dict() for d in self.documents],
        }
        if self.model_summaries is not None:
            payload["model_summaries"] = self.model_summaries
        return payload


@dataclass
class LeaderboardEntry:
    """Persistent benchmark record for a single model run."""

    entry_id: str
    recorded_at: str
    dataset: str
    trials: int
    temperature: float | None
    judge_used: str
    model_label: str
    provider: str
    model_name: str
    document_count: int
    quality_gate_pass_rate: float
    criterion_means: dict[str, float]
    u4_homogenization_score: float | None
    mean_chars: float
    mean_latency_ms: int
    notes: str = ""
    inference_params: dict[str, Any] = field(default_factory=dict)

    @property
    def reference_mean(self) -> float:
        # Average the 4 core readability axes (L1-L4); keep U4 diversity independent.
        if any(k in self.criterion_means for k in ("L1", "L2", "L3", "L4")):
            vals = [self.criterion_means[k] for k in ("L1", "L2", "L3", "L4") if k in self.criterion_means]
            return round(sum(vals) / len(vals), 2) if vals else 0.0
        vals = list(self.criterion_means.values())
        if self.u4_homogenization_score is not None:
            vals.append(self.u4_homogenization_score)
        return round(sum(vals) / len(vals), 2) if vals else 0.0

    def weighted_score(self, weights: dict[str, float]) -> float:
        total_w = 0.0
        acc = 0.0
        for cid, w in weights.items():
            if w <= 0:
                continue
            val: float | None = None
            if cid == "U4":
                val = self.u4_homogenization_score
            elif cid in self.criterion_means:
                val = self.criterion_means[cid]
            if val is not None:
                acc += val * w
                total_w += w
        return round(acc / total_w, 2) if total_w > 0 else self.reference_mean

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["reference_mean"] = self.reference_mean
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LeaderboardEntry:
        valid_fields = set(cls.__dataclass_fields__.keys())
        clean = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**clean)
