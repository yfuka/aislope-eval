"""Benchmark evaluation datasets, generation runner, multi-stage suites, and leaderboard."""

from aislop_eval.benchmark.datasets import (
    DATASET_CATALOG,
    get_dataset_tasks,
    list_datasets_metadata,
    load_tasks_from_file,
)
from aislop_eval.benchmark.leaderboard import LeaderboardStore
from aislop_eval.benchmark.pairwise import (
    DEFAULT_PAIRWISE_PANEL_SPECS,
    PairingMode,
    PairwiseTournamentReport,
    build_judge_panel_configs,
    compute_bradley_terry_elos,
    load_outputs_for_tournament,
    records_from_corpora,
    render_close_calls_markdown,
    render_pairwise_markdown,
    run_pairwise_tournament,
)
from aislop_eval.benchmark.runner import (
    DEFAULT_MAX_WORKERS,
    BenchmarkCancelledError,
    BenchmarkProgress,
    run_generation_benchmark,
)
from aislop_eval.benchmark.suite import (
    SUITE_CATALOG,
    BenchmarkSuiteSpec,
    SuiteRunReport,
    get_suite_spec,
    list_suites_metadata,
    render_suite_markdown,
    run_benchmark_suite,
)

__all__ = [
    "BenchmarkCancelledError",
    "BenchmarkProgress",
    "BenchmarkSuiteSpec",
    "DATASET_CATALOG",
    "DEFAULT_MAX_WORKERS",
    "DEFAULT_PAIRWISE_PANEL_SPECS",
    "LeaderboardStore",
    "PairingMode",
    "PairwiseTournamentReport",
    "SUITE_CATALOG",
    "SuiteRunReport",
    "build_judge_panel_configs",
    "compute_bradley_terry_elos",
    "get_dataset_tasks",
    "get_suite_spec",
    "list_datasets_metadata",
    "list_suites_metadata",
    "load_outputs_for_tournament",
    "load_tasks_from_file",
    "records_from_corpora",
    "render_close_calls_markdown",
    "render_pairwise_markdown",
    "render_suite_markdown",
    "run_benchmark_suite",
    "run_generation_benchmark",
    "run_pairwise_tournament",
]
