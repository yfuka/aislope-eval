"""Persistent leaderboard storage, sorting, weight-sensitivity analysis, and Markdown export."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from aislop_eval.core.models import CorpusReport, LeaderboardEntry
from aislop_eval.reporting.markdown import render_leaderboard_markdown

DEFAULT_LEADERBOARD_PATH = Path("results/leaderboard.json")


class LeaderboardStore:
    """Manages persistent JSON + Markdown leaderboard records across benchmark runs."""

    def __init__(self, path: str | Path = DEFAULT_LEADERBOARD_PATH) -> None:
        self.path = Path(path)

    def load_entries(self, dataset_filter: str = "") -> list[LeaderboardEntry]:
        if not self.path.exists():
            return []
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        items = raw.get("entries", []) if isinstance(raw, dict) else raw
        entries = [LeaderboardEntry.from_dict(x) for x in items]
        if dataset_filter and dataset_filter != "all":
            entries = [e for e in entries if e.dataset == dataset_filter]
        return entries

    def save_entries(self, entries: list[LeaderboardEntry]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "entries": [e.to_dict() for e in entries],
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def record_corpus_report(
        self,
        corpus: CorpusReport,
        *,
        dataset: str,
        trials: int,
        temperature: float | None = None,
        judge_used: str = "none",
        notes: str = "",
        replace_same_model_dataset: bool = True,
    ) -> list[LeaderboardEntry]:
        """Append or upsert per-model benchmark summaries into the leaderboard store."""
        if not corpus.model_summaries:
            return []

        existing = self.load_entries()
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        added: list[LeaderboardEntry] = []

        for m_label, info in corpus.model_summaries.items():
            # Infer provider/model_name/inference_params from matching document metadata if available
            prov, m_name = "", m_label
            model_temp = temperature
            model_inf_params: dict = {}
            for doc in corpus.documents:
                if doc.generation_meta and doc.generation_meta.get("model_label") == m_label:
                    prov = str(doc.generation_meta.get("provider", ""))
                    m_name = str(doc.generation_meta.get("model", m_label))
                    if "temperature" in doc.generation_meta:
                        model_temp = doc.generation_meta.get("temperature")
                    if isinstance(doc.generation_meta.get("inference_params"), dict):
                        model_inf_params = dict(doc.generation_meta["inference_params"])
                    break

            entry = LeaderboardEntry(
                entry_id=uuid.uuid4().hex[:10],
                recorded_at=now_iso,
                dataset=dataset or "custom",
                trials=trials,
                temperature=model_temp,
                judge_used=judge_used,
                model_label=m_label,
                provider=prov,
                model_name=m_name,
                document_count=int(info.get("document_count", 0)),
                quality_gate_pass_rate=float(info.get("quality_gate_pass_rate", 1.0)),
                criterion_means=dict(info.get("criterion_means", {})),
                u4_homogenization_score=(
                    float(info["u4_homogenization_score"])
                    if info.get("u4_homogenization_score") is not None
                    else None
                ),
                mean_chars=float(info.get("mean_chars", 0.0)),
                mean_latency_ms=int(info.get("mean_latency_ms", 0)),
                notes=notes,
                inference_params=model_inf_params,
            )
            if replace_same_model_dataset:
                existing = [
                    e
                    for e in existing
                    if not (e.model_label == entry.model_label and e.dataset == entry.dataset)
                ]
            existing.append(entry)
            added.append(entry)

        sorted_all = sort_leaderboard(existing, sort_by="mean")
        self.save_entries(sorted_all)
        return added

    def export_markdown(self, md_path: str | Path | None = None, dataset_filter: str = "") -> Path:
        entries = sort_leaderboard(self.load_entries(dataset_filter=dataset_filter), sort_by="mean")
        target = Path(md_path) if md_path else self.path.with_name("LEADERBOARD.md")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_leaderboard_markdown(entries), encoding="utf-8")
        return target


def sort_leaderboard(
    entries: list[LeaderboardEntry],
    *,
    sort_by: str = "mean",
    weights: dict[str, float] | None = None,
) -> list[LeaderboardEntry]:
    def _key(e: LeaderboardEntry) -> tuple[float, float]:
        if weights is not None:
            return (e.weighted_score(weights), e.quality_gate_pass_rate)
        if sort_by == "gate":
            return (e.quality_gate_pass_rate, e.reference_mean)
        if sort_by == "U4":
            return (e.u4_homogenization_score if e.u4_homogenization_score is not None else -1.0, e.reference_mean)
        if sort_by in e.criterion_means:
            return (e.criterion_means[sort_by], e.reference_mean)
        return (e.reference_mean, e.quality_gate_pass_rate)

    return sorted(entries, key=_key, reverse=True)
