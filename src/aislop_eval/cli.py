"""Command-line interface for aislop-eval."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

from aislop_eval.benchmark.datasets import (
    DATASET_CATALOG,
    get_dataset_tasks,
    list_datasets_metadata,
    load_tasks_from_file,
)
from aislop_eval.benchmark.leaderboard import (
    DEFAULT_LEADERBOARD_PATH,
    LeaderboardStore,
    sort_leaderboard,
)
from aislop_eval.benchmark.pairwise import (
    DEFAULT_PAIRWISE_PANEL_SPECS,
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
    list_suites_metadata,
    render_suite_markdown,
    run_benchmark_suite,
)
from aislop_eval.core.diversity import evaluate_homogenization
from aislop_eval.core.evaluator import evaluate_document
from aislop_eval.core.models import CorpusReport, DocumentReport, EvalTask, Language
from aislop_eval.llm.judge import (
    JudgeConfig,
    apply_llm_judge_to_document,
    evaluate_revision_meaning_preservation,
    judge_pairwise_position_swapped,
)
from aislop_eval.llm.providers import REASONING_EFFORT_CHOICES, ModelEndpointConfig
from aislop_eval.reporting.human_sheet import generate_blind_human_sheet
from aislop_eval.reporting.markdown import (
    render_json_report,
    render_leaderboard_markdown,
    render_markdown_report,
)
from aislop_eval.reporting.terminal import (
    render_datasets_terminal,
    render_leaderboard_terminal,
    render_terminal_report,
)

SUBCOMMANDS = ("check", "run", "suite", "tournament", "compare", "leaderboard", "datasets", "sheet", "web")


def _configure_utf8_stdio() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def _load_inputs(
    targets: list[str],
    inline_text: str | None,
    text_field: str = "text",
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    if inline_text is not None:
        records.append({"id": "inline_text", "text": inline_text})

    for target in targets:
        if target == "-":
            stdin_data = sys.stdin.read()
            records.append({"id": "stdin", "text": stdin_data})
            continue

        path = Path(target)
        if not path.exists():
            raise FileNotFoundError(f"入力ファイルが見つかりません: {target}")

        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file() and child.suffix.lower() in (".md", ".txt"):
                    records.append(
                        {
                            "id": str(child.relative_to(path)),
                            "text": child.read_text(encoding="utf-8"),
                        }
                    )
        elif path.suffix.lower() == ".jsonl":
            for idx, raw_line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if not raw_line.strip():
                    continue
                obj = json.loads(raw_line)
                txt = obj.get(text_field) or obj.get("response") or obj.get("output") or ""
                doc_id = str(obj.get("id") or obj.get("doc_id") or f"{path.stem}#{idx}")
                records.append(
                    {
                        "id": doc_id,
                        "text": str(txt),
                        "prompt": obj.get("prompt"),
                    }
                )
        else:
            records.append(
                {
                    "id": path.name,
                    "text": path.read_text(encoding="utf-8"),
                }
            )

    if not records:
        raise ValueError("評価対象のテキストが指定されていません（ファイルパスまたは --text を指定してください）。")
    return records


def evaluate_batch_records(
    records: list[dict[str, Any]],
    *,
    language: Language | None = None,
    task_prompt: str = "",
    judge_config: JudgeConfig | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> CorpusReport:
    if max_workers < 1:
        raise ValueError("--max-workers は 1 以上を指定してください。")

    total = len(records)
    effective_workers = min(int(max_workers), max(total, 1))
    cb_lock = threading.Lock()
    done_counter = {"n": 0}

    def _eval_one(idx: int, rec: dict[str, Any]) -> tuple[int, DocumentReport, str]:
        txt = str(rec["text"])
        rec_id = str(rec["id"])
        rec_prompt = str(rec.get("prompt") or task_prompt)

        doc_rep = evaluate_document(
            txt,
            doc_id=rec_id,
            language=language,
        )
        if judge_config is not None:
            doc_rep = apply_llm_judge_to_document(
                txt,
                doc_rep,
                judge_config,
                task_prompt=rec_prompt,
            )
        if progress_callback is not None:
            with cb_lock:
                done_counter["n"] += 1
                progress_callback(done_counter["n"], total, f"完了: {rec_id}")
        return idx, doc_rep, txt

    ordered: list[tuple[DocumentReport, str] | None] = [None] * total
    if effective_workers > 1 and total > 1:
        with ThreadPoolExecutor(max_workers=effective_workers, thread_name_prefix="aislop-eval") as pool:
            futs = [pool.submit(_eval_one, i, rec) for i, rec in enumerate(records)]
            for fut in as_completed(futs):
                idx, doc_rep, txt = fut.result()
                ordered[idx] = (doc_rep, txt)
    else:
        for i, rec in enumerate(records):
            idx, doc_rep, txt = _eval_one(i, rec)
            ordered[idx] = (doc_rep, txt)

    docs = [item[0] for item in ordered if item is not None]
    raw_texts = [item[1] for item in ordered if item is not None]

    homogenization = None
    corpus_metrics: dict[str, Any] = {}
    if len(docs) >= 2:
        homogenization, corpus_metrics = evaluate_homogenization(docs, raw_texts)

    return CorpusReport(
        documents=docs,
        homogenization=homogenization,
        corpus_metrics=corpus_metrics,
    )


def _add_judge_and_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--judge",
        choices=["auto", "gemini", "openai", "anthropic", "openrouter", "ollama"],
        default=None,
        help="オプションでLLM自動採点を有効化（中身の薄さ・直訳調・距離感も統合採点）",
    )
    parser.add_argument("--judge-model", default=None, help="LLM採点に使うモデル名")
    parser.add_argument("--judge-base-url", default=None, help="LLM採点用のカスタムエンドポイントURL")
    parser.add_argument("--judge-temperature", type=float, default=None, help="LLM採点時のTemperature（未指定でモデル既定）")
    parser.add_argument("--judge-max-tokens", type=int, default=None, help="LLM採点時の最大トークン数（未指定でモデル既定）")
    parser.add_argument(
        "--judge-reasoning-effort",
        choices=list(REASONING_EFFORT_CHOICES),
        default=None,
        help="LLM採点時の推論の深さ（未指定でモデル既定）",
    )
    parser.add_argument(
        "--format",
        choices=["terminal", "json", "markdown"],
        default="terminal",
        help="レポート出力形式（既定: terminal）",
    )
    parser.add_argument("-o", "--output", default=None, help="レポートの保存先ファイルパス")


def _add_context_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--lang",
        choices=["auto", "ja", "en"],
        default="auto",
        help="対象言語（既定: auto 自動判定）",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aislop-eval",
        description="日本語ビジネス文書・技術文書の『読みやすさ（コア4軸 L1〜L4）』を生成・評価・比較・可視化する基盤",
    )
    sub = parser.add_subparsers(dest="command")

    # 1. check
    p_check = sub.add_parser("check", help="既存のテキスト・ファイル・JSONLの『読みやすさ』を評価する")
    p_check.add_argument("targets", nargs="*", help="評価対象ファイル（.md/.txt/.jsonl）、ディレクトリ、または '-'")
    p_check.add_argument("-t", "--text", default=None, help="直接評価するテキスト文字列")
    p_check.add_argument("--text-field", default="text", help="JSONL入力時の本文キー名")
    p_check.add_argument("--prompt", default="", help="元の指示プロンプト")
    p_check.add_argument("--fail-under", type=float, default=None, help="基準スコア下限（CI用）")
    p_check.add_argument(
        "-j",
        "--max-workers",
        "--concurrency",
        dest="max_workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=f"複数文書評価・LLM採点の並列実行数（既定: {DEFAULT_MAX_WORKERS}、1で直列）",
    )
    _add_context_args(p_check)
    _add_judge_and_output_args(p_check)

    # 2. run
    p_run = sub.add_parser("run", help="モデルAPIで文章を生成し、評価・リーダーボード記録を行う")
    p_run.add_argument(
        "-m",
        "--target",
        action="append",
        required=True,
        help=(
            "生成対象モデル（複数回指定可。例: gemini:gemini-3.8-flash, openai:gpt-6.2-sol, "
            "anthropic:claude-sonnet-5-5, openrouter:openai/gpt-6.1-terra または openai/gpt-6.1-terra, "
            "ollama:qwen2.5:7b）"
        ),
    )
    p_run.add_argument(
        "-d",
        "--dataset",
        default=None,
        help=f"評価データセット名 ({', '.join(DATASET_CATALOG.keys())}) または .jsonl ファイルパス",
    )
    p_run.add_argument("--preset", default=None, help="--dataset の別名（互換用）")
    p_run.add_argument("--prompts", default=None, help="自作タスク定義 .jsonl / .json パス")
    p_run.add_argument("-p", "--prompt", default=None, help="単発で生成・評価するプロンプト文字列")
    p_run.add_argument("-n", "--trials", type=int, default=1, help="1課題あたりの反復生成回数")
    p_run.add_argument(
        "-j",
        "--max-workers",
        "--concurrency",
        dest="max_workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=f"API生成・評価の並列実行数（既定: {DEFAULT_MAX_WORKERS}、1で直列。Ollamaは1〜2推奨）",
    )
    p_run.add_argument("--temperature", type=float, default=None, help="生成時のTemperature（未指定でモデル既定値）")
    p_run.add_argument("--top-p", type=float, default=None, help="生成時のTop-P（未指定でモデル既定値）")
    p_run.add_argument("--top-k", type=int, default=None, help="生成時のTop-K（未指定でモデル既定値）")
    p_run.add_argument("--max-tokens", type=int, default=None, help="最大生成トークン数（未指定でモデル既定値）")
    p_run.add_argument(
        "--reasoning-effort",
        choices=list(REASONING_EFFORT_CHOICES),
        default=None,
        help="推論・思考の深さ（未指定でモデル既定値）",
    )
    p_run.add_argument("--seed", type=int, default=None, help="乱数シード（未指定でモデル既定値）")
    p_run.add_argument("--frequency-penalty", type=float, default=None, help="Frequency Penalty（未指定でモデル既定値）")
    p_run.add_argument("--presence-penalty", type=float, default=None, help="Presence Penalty（未指定でモデル既定値）")
    p_run.add_argument("--timeout", type=float, default=120.0, help="APIタイムアウト秒数（既定: 120）")
    p_run.add_argument("--system-prompt", default="", help="生成モデルに渡すシステムプロンプト")
    p_run.add_argument("--base-url", default=None, help="生成モデルのカスタムURL")
    p_run.add_argument("--api-key-env", default=None, help="APIキー環境変数名の指定")
    p_run.add_argument("--save-outputs", default=None, help="生成テキストを保存する .jsonl パス")
    p_run.add_argument(
        "--no-leaderboard",
        action="store_true",
        help="リーダーボード（results/leaderboard.json）への自動記録を無効化する",
    )
    p_run.add_argument("--leaderboard-file", default=str(DEFAULT_LEADERBOARD_PATH), help="リーダーボード保存先JSON")
    p_run.add_argument("--notes", default="", help="リーダーボードに残すメモ")
    _add_context_args(p_run)
    _add_judge_and_output_args(p_run)

    # 2b. suite (curated multi-stage capability benchmark)
    p_suite = sub.add_parser(
        "suite",
        help="生成＋推敲・意味保持＋弁別力診断を統合した OpenRouter 能力比較スイートを実行する",
    )
    p_suite.add_argument(
        "name",
        nargs="?",
        default=None,
        help=f"スイート名 ({', '.join(SUITE_CATALOG.keys())})。省略または --list で一覧表示",
    )
    p_suite.add_argument("--list", action="store_true", help="利用可能なベンチマークスイート一覧を表示")
    p_suite.add_argument(
        "-m",
        "--target",
        action="append",
        default=None,
        help="対象モデルを上書き指定（複数指定可。未指定時はスイート既定モデル群を使用）",
    )
    p_suite.add_argument("--gen-dataset", default=None, help="生成フェーズのデータセットを上書き指定")
    p_suite.add_argument("--rev-dataset", default=None, help="推敲フェーズのデータセットを上書き指定")
    p_suite.add_argument(
        "--with-judge",
        action="store_true",
        help="最小限の意味的欠陥チェック用 LLM Judge を追加有効化する（既定はオフ＝モデル非依存ローカル単独評価）",
    )
    p_suite.add_argument(
        "--judge-spec",
        default=None,
        help="LLM Judge モデルを明示指定（例: openrouter:qwen/qwen3.8-flash。指定時は自動で Judge 有効化）",
    )
    p_suite.add_argument("--no-judge", action="store_true", help="LLM Judge を明示的に無効化（既定）")
    p_suite.add_argument(
        "--pairwise-judge",
        action="append",
        default=None,
        help=(
            "ペアワイズ比較トーナメント用の審判モデル指定（複数回指定でクロスファミリーパネル化。"
            "例: --pairwise-judge openrouter:anthropic/claude-haiku-5.5 --pairwise-judge openrouter:openai/gpt-6-luna）"
        ),
    )
    p_suite.add_argument(
        "--no-exclude-self-judge",
        action="store_true",
        help="ペアワイズ審判で自社ファミリー除外を無効化する（既定は自己優遇防止のため自動除外）",
    )
    p_suite.add_argument(
        "--pairwise-pairing",
        choices=["round_robin", "swiss"],
        default="round_robin",
        help="ペアワイズ対戦の組合せ方式（既定: round_robin 総当たり）",
    )
    p_suite.add_argument(
        "--pairwise-only",
        action="store_true",
        help="生成APIを呼ばず、output-dir 内の保存済み JSONL 出力に対してペアワイズ対戦とローカル再集計のみ実行する",
    )
    p_suite.add_argument("--max-tokens", type=int, default=16384, help="生成・Judge の最大トークン上限（既定: 16384、0 で未指定）")
    p_suite.add_argument("--resume", action="store_true", help="出力ディレクトリに保存済みの JSONL 出力を再利用して再開する")
    p_suite.add_argument("-n", "--trials", type=int, default=1, help="1課題あたりの反復生成回数（既定: 1）")
    p_suite.add_argument("-j", "--max-workers", type=int, default=None, help="並列実行数（未指定時はスイート推奨値）")
    p_suite.add_argument("-o", "--output-dir", default=None, help="レポート・生出力・ブラインドシートの保存先ディレクトリ")
    p_suite.add_argument("--no-leaderboard", action="store_true", help="リーダーボードへの自動記録を無効化")
    p_suite.add_argument("--leaderboard-file", default=str(DEFAULT_LEADERBOARD_PATH), help="リーダーボード保存先JSON")
    p_suite.add_argument("--format", choices=["markdown", "json"], default="markdown", help="標準出力形式（既定: markdown）")

    # 2c. tournament (standalone pairwise tournament on saved JSONL outputs)
    p_tour = sub.add_parser(
        "tournament",
        help="保存済みベンチマーク出力（JSONL）に対して5観点ペアワイズ総当たり対戦・クセ集計・接戦抽出を実行する",
    )
    p_tour.add_argument(
        "inputs",
        nargs="+",
        help="対戦対象の生成出力 JSONL ファイル（例: results/frontier_poc/generation_outputs.jsonl ...）",
    )
    p_tour.add_argument(
        "--judge-spec",
        action="append",
        default=None,
        help=(
            "審判モデル指定（複数回指定でクロスファミリーパネル化。未指定時は既定3ファミリー軽量パネル: "
            + ", ".join(DEFAULT_PAIRWISE_PANEL_SPECS)
            + "）"
        ),
    )
    p_tour.add_argument(
        "--no-exclude-self-judge",
        action="store_true",
        help="自社ファミリー審判の自動除外を無効化する",
    )
    p_tour.add_argument(
        "--pairing",
        choices=["round_robin", "swiss"],
        default="round_robin",
        help="対戦組合せ方式（既定: round_robin 総当たり）",
    )
    p_tour.add_argument(
        "-m",
        "--model",
        action="append",
        default=None,
        help="対戦に含めるモデルラベルを絞り込み（複数指定可）",
    )
    p_tour.add_argument(
        "-t",
        "--task",
        action="append",
        default=None,
        help="対戦に含めるタスクIDを絞り込み（複数指定可）",
    )
    p_tour.add_argument("-j", "--max-workers", type=int, default=6, help="並列対戦実行数（既定: 6）")
    p_tour.add_argument("-o", "--output-dir", default=None, help="レポート・接戦シート・キャッシュの保存先ディレクトリ")
    p_tour.add_argument("--format", choices=["markdown", "json"], default="markdown", help="標準出力形式（既定: markdown）")

    # 3. compare
    p_cmp = sub.add_parser("compare", help="2つのテキストを読みやすさ軸で横並び比較する（--revision で意味保持ゲートも実行）")
    p_cmp.add_argument("file_a", help="比較元ファイル A（推敲比較時は原文）")
    p_cmp.add_argument("file_b", help="比較先ファイル B（推敲比較時は推敲文）")
    p_cmp.add_argument("--prompt", default="", help="元の指示プロンプト")
    p_cmp.add_argument(
        "--revision",
        action="store_true",
        help="推敲前後（原文→推敲文）として yomiyasu_diff（＋任意でLLM）による意味保持ゲートも検証する",
    )
    _add_context_args(p_cmp)
    _add_judge_and_output_args(p_cmp)

    # 4. leaderboard
    p_lb = sub.add_parser("leaderboard", help="保存済みモデル評価リーダーボードを表示・書き出す")
    p_lb.add_argument("--dataset", default="all", help="データセット名で絞り込み（既定: all）")
    p_lb.add_argument(
        "--sort-by",
        choices=["mean", "L1", "L2", "L3", "L4", "U4"],
        default="mean",
        help="並び替え基準列（既定: mean）",
    )
    p_lb.add_argument("--leaderboard-file", default=str(DEFAULT_LEADERBOARD_PATH), help="リーダーボードJSONパス")
    p_lb.add_argument("--format", choices=["terminal", "markdown", "json"], default="terminal")
    p_lb.add_argument("-o", "--output", default=None, help="Markdown/JSONの出力先パス")

    # 5. datasets
    p_ds = sub.add_parser("datasets", help="組み込みの評価データセット一覧・課題内容を表示する")
    p_ds.add_argument("name", nargs="?", default=None, help="詳細を表示するデータセット名（例: ja-biz-24, ja-tech-24）")

    # 6. sheet
    p_sheet = sub.add_parser("sheet", help="人間評価用のブラインド（匿名・ランダム順）採点シートを生成する")
    p_sheet.add_argument("targets", nargs="+", help="採点シートに含めるファイルまたはJSONL")
    p_sheet.add_argument("--prompt", default="", help="元の依頼プロンプト")
    p_sheet.add_argument("--seed", type=int, default=42, help="シャッフル用の乱数シード")
    p_sheet.add_argument("-o", "--output", default="human_eval_sheet.md", help="シート出力先Markdown")
    p_sheet.add_argument("--key-file", default="human_eval_key.json", help="匿名ID対応表JSON保存先")

    # 7. web (NiceGUI)
    p_web = sub.add_parser("web", help="NiceGUIによるインタラクティブWeb画面を起動する")
    p_web.add_argument("--host", default="127.0.0.1", help="バインドホスト（既定: 127.0.0.1）")
    p_web.add_argument("--port", type=int, default=8080, help="ポート番号（既定: 8080）")
    p_web.add_argument("--open", action="store_true", help="起動時にブラウザを自動で開く")
    p_web.add_argument("--leaderboard-file", default=str(DEFAULT_LEADERBOARD_PATH), help="リーダーボードJSONパス")

    return parser


def _write_or_print(corpus: CorpusReport, fmt: str, output_path: str | None) -> None:
    if fmt == "json":
        content = render_json_report(corpus)
        if output_path:
            Path(output_path).write_text(content, encoding="utf-8")
        else:
            print(content)
    elif fmt == "markdown":
        content = render_markdown_report(corpus)
        if output_path:
            Path(output_path).write_text(content, encoding="utf-8")
        else:
            print(content)
    else:
        render_terminal_report(corpus)
        if output_path:
            ext = Path(output_path).suffix.lower()
            if ext == ".json":
                Path(output_path).write_text(render_json_report(corpus), encoding="utf-8")
            else:
                Path(output_path).write_text(render_markdown_report(corpus), encoding="utf-8")


def _build_judge_cfg(args: argparse.Namespace) -> JudgeConfig | None:
    if not args.judge:
        return None
    return JudgeConfig(
        provider=args.judge,
        model=args.judge_model,
        base_url=args.judge_base_url,
        temperature=getattr(args, "judge_temperature", None),
        max_tokens=getattr(args, "judge_max_tokens", None),
        reasoning_effort=getattr(args, "judge_reasoning_effort", None),
    )


def run_cli(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    args_list = list(sys.argv[1:] if argv is None else argv)

    if args_list and args_list[0] not in (*SUBCOMMANDS, "-h", "--help"):
        args_list = ["check", *args_list]

    parser = build_parser()
    if not args_list:
        parser.print_help()
        return 0

    args = parser.parse_args(args_list)

    try:
        if args.command == "check":
            lang: Language | None = None if args.lang == "auto" else args.lang
            j_cfg = _build_judge_cfg(args)
            records = _load_inputs(args.targets, args.text, text_field=args.text_field)
            if args.format == "terminal" and (len(records) >= 2 or j_cfg is not None):
                err_con = Console(stderr=True)
                with Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    MofNCompleteColumn(),
                    TimeElapsedColumn(),
                    console=err_con,
                ) as progress:
                    mode_lbl = (
                        f"並列{min(args.max_workers, len(records))}"
                        if args.max_workers > 1 and len(records) > 1
                        else "直列"
                    )
                    ptask = progress.add_task(
                        f"評価中 ({mode_lbl})...",
                        total=len(records),
                    )
                    corpus = evaluate_batch_records(
                        records,
                        language=lang,
                        task_prompt=args.prompt,
                        judge_config=j_cfg,
                        max_workers=args.max_workers,
                        progress_callback=lambda done, _tot, msg: progress.update(
                            ptask,
                            completed=done,
                            description=f"評価中 ({mode_lbl}) — {msg}",
                        ),
                    )
            else:
                corpus = evaluate_batch_records(
                    records,
                    language=lang,
                    task_prompt=args.prompt,
                    judge_config=j_cfg,
                    max_workers=args.max_workers,
                )
            _write_or_print(corpus, args.format, args.output)

            if args.fail_under is not None:
                threshold = float(args.fail_under)
                for doc in corpus.documents:
                    if doc.char_count == 0 or doc.min_criterion_score < threshold:
                        return 1
                if corpus.homogenization and corpus.homogenization.score < threshold:
                    return 1
            return 0

        if args.command == "run":
            lang = None if args.lang == "auto" else args.lang
            tasks: list[EvalTask] = []
            ds_name = "custom"

            chosen_ds = args.dataset or args.preset
            if chosen_ds:
                ds_name, ds_tasks = get_dataset_tasks(chosen_ds)
                tasks.extend(ds_tasks)
            if args.prompts:
                ds_name = Path(args.prompts).stem
                tasks.extend(load_tasks_from_file(args.prompts))
            if args.prompt:
                tasks.append(
                    EvalTask(
                        task_id="prompt_01",
                        prompt=args.prompt,
                        language=lang,
                    )
                )
            if not tasks:
                raise ValueError(
                    "評価課題が指定されていません。--dataset ja-biz-24（または ja-biz-quick-6 / ja-biz-revision-12 / ja-tech-24）や -p '...' を指定してください。"
                )

            target_cfgs = [
                ModelEndpointConfig.from_target_spec(
                    spec,
                    base_url=args.base_url,
                    api_key_env=args.api_key_env,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_tokens=args.max_tokens,
                    reasoning_effort=args.reasoning_effort,
                    seed=args.seed,
                    frequency_penalty=args.frequency_penalty,
                    presence_penalty=args.presence_penalty,
                    system_prompt=args.system_prompt,
                    timeout_seconds=args.timeout,
                )
                for spec in args.target
            ]
            j_cfg = _build_judge_cfg(args)
            if args.format == "terminal":
                err_con = Console(stderr=True)
                total_jobs = len(target_cfgs) * len(tasks) * max(args.trials, 1)
                with Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    MofNCompleteColumn(),
                    TimeElapsedColumn(),
                    console=err_con,
                ) as progress:
                    ptask = progress.add_task("準備中...", total=total_jobs)

                    def _on_status(snap: BenchmarkProgress) -> None:
                        mode_tag = f"並列{snap.max_workers}" if snap.max_workers > 1 else "直列"
                        if snap.phase == "done":
                            desc = f"[green]完了 ({mode_tag})[/green]"
                        elif snap.phase == "aggregating":
                            desc = f"集計・保存中 ({mode_tag})..."
                        else:
                            active_txt = f"実行中 {snap.in_flight}件"
                            detail = snap.message or snap.current_doc_id
                            desc = f"[{mode_tag} | {active_txt}] {detail}"
                        progress.update(
                            ptask,
                            total=snap.total,
                            completed=snap.completed,
                            description=desc,
                        )

                    corpus = run_generation_benchmark(
                        target_cfgs,
                        tasks,
                        dataset_name=ds_name,
                        trials=args.trials,
                        judge_config=j_cfg,
                        save_outputs_path=args.save_outputs,
                        record_leaderboard=not args.no_leaderboard,
                        leaderboard_path=args.leaderboard_file,
                        notes=args.notes,
                        max_workers=args.max_workers,
                        status_callback=_on_status,
                    )
            else:
                corpus = run_generation_benchmark(
                    target_cfgs,
                    tasks,
                    dataset_name=ds_name,
                    trials=args.trials,
                    judge_config=j_cfg,
                    save_outputs_path=args.save_outputs,
                    record_leaderboard=not args.no_leaderboard,
                    leaderboard_path=args.leaderboard_file,
                    notes=args.notes,
                    max_workers=args.max_workers,
                )
            _write_or_print(corpus, args.format, args.output)
            return 0

        if args.command == "suite":
            from rich import box
            from rich.table import Table

            if args.list or not args.name:
                tbl = Table(title="組み込み能力測定ベンチマークスイート一覧", box=box.ROUNDED)
                tbl.add_column("スイート名", style="bold cyan")
                tbl.add_column("対象モデル数", justify="right")
                tbl.add_column("生成 / 推敲", justify="center")
                tbl.add_column("任意Judge候補 (既定OFF)")
                tbl.add_column("設計意図")
                for sid, info in list_suites_metadata().items():
                    tbl.add_row(
                        sid,
                        str(len(info["targets"])),
                        f"{info['generation_dataset']} + {info['revision_dataset']}",
                        str(info["default_judge_spec"]),
                        str(info["description"]),
                    )
                Console().print(tbl)
                return 0

            err_con = Console(stderr=True)
            suite_rep = run_benchmark_suite(
                args.name,
                targets_override=args.target,
                generation_dataset_override=args.gen_dataset,
                revision_dataset_override=args.rev_dataset,
                judge_spec=None if args.no_judge else args.judge_spec,
                use_default_judge=(args.with_judge and not args.no_judge),
                pairwise_judge_specs=args.pairwise_judge,
                exclude_self_judge=not args.no_exclude_self_judge,
                pairwise_pairing=args.pairwise_pairing,
                pairwise_only=args.pairwise_only,
                max_tokens=None if args.max_tokens == 0 else args.max_tokens,
                resume=args.resume,
                trials=args.trials,
                max_workers=args.max_workers,
                output_dir=args.output_dir,
                record_leaderboard=not args.no_leaderboard,
                leaderboard_path=args.leaderboard_file,
                progress_callback=lambda msg: err_con.print(f"[dim]{msg}[/dim]"),
            )
            if args.format == "json":
                print(json.dumps(suite_rep.to_summary_dict(), ensure_ascii=False, indent=2))
            else:
                print(render_suite_markdown(suite_rep))
            return 0

        if args.command == "tournament":
            err_con = Console(stderr=True)
            pw_rep = run_pairwise_tournament(
                jsonl_paths=args.inputs,
                judge_specs=args.judge_spec,
                exclude_self_judge=not args.no_exclude_self_judge,
                pairing=args.pairing,
                models_filter=args.model,
                tasks_filter=args.task,
                max_workers=args.max_workers,
                output_dir=args.output_dir,
                progress_callback=lambda msg: err_con.print(f"[dim]{msg}[/dim]"),
            )
            if args.format == "json":
                print(json.dumps(pw_rep.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(render_pairwise_markdown(pw_rep))
            return 0

        if args.command == "compare":
            lang = None if args.lang == "auto" else args.lang
            j_cfg = _build_judge_cfg(args)
            rec_a = _load_inputs([args.file_a], None)[0]
            rec_b = _load_inputs([args.file_b], None)[0]

            def _do_compare() -> CorpusReport:
                txt_a, txt_b = str(rec_a["text"]), str(rec_b["text"])
                if j_cfg is None:
                    cmp_corpus = evaluate_batch_records(
                        [rec_a, rec_b],
                        language=lang,
                        task_prompt=args.prompt,
                        judge_config=None,
                    )
                    pw_payload: dict[str, Any] = {"doc_a": rec_a["id"], "doc_b": rec_b["id"]}
                    if args.revision:
                        pw_payload["meaning_preservation"] = evaluate_revision_meaning_preservation(
                            txt_a,
                            txt_b,
                            config=None,
                        )
                    cmp_corpus.pairwise_comparison = pw_payload
                    return cmp_corpus

                # Run local evaluation + parallel LLM judging (A, B, pairwise, optional meaning preservation)
                base_corpus = evaluate_batch_records(
                    [rec_a, rec_b],
                    language=lang,
                    task_prompt=args.prompt,
                    judge_config=None,
                )
                doc_a, doc_b = base_corpus.documents[0], base_corpus.documents[1]
                with ThreadPoolExecutor(max_workers=4, thread_name_prefix="aislop-cmp") as pool:
                    fa = pool.submit(apply_llm_judge_to_document, txt_a, doc_a, j_cfg, args.prompt)
                    fb = pool.submit(apply_llm_judge_to_document, txt_b, doc_b, j_cfg, args.prompt)
                    fpw = pool.submit(
                        judge_pairwise_position_swapped,
                        txt_a,
                        txt_b,
                        j_cfg,
                        task_prompt=args.prompt,
                        parallel=True,
                    )
                    fmp = (
                        pool.submit(
                            evaluate_revision_meaning_preservation,
                            txt_a,
                            txt_b,
                            config=j_cfg,
                        )
                        if args.revision
                        else None
                    )
                    base_corpus.documents = [fa.result(), fb.result()]
                    pw_res = fpw.result()
                    mp_res = fmp.result() if fmp is not None else None
                pw_dict: dict[str, Any] = {
                    "doc_a": rec_a["id"],
                    "doc_b": rec_b["id"],
                    "llm_pairwise": pw_res,
                }
                if mp_res is not None:
                    pw_dict["meaning_preservation"] = mp_res
                base_corpus.pairwise_comparison = pw_dict
                return base_corpus

            if args.format == "terminal" and j_cfg is not None:
                with Console(stderr=True).status("LLM個別採点・順序入替ペア判定を並列実行中..."):
                    corpus = _do_compare()
            else:
                corpus = _do_compare()
            _write_or_print(corpus, args.format, args.output)
            return 0

        if args.command == "leaderboard":
            store = LeaderboardStore(args.leaderboard_file)
            entries = sort_leaderboard(
                store.load_entries(dataset_filter=args.dataset),
                sort_by=args.sort_by,
            )
            if args.format == "json":
                out = json.dumps([e.to_dict() for e in entries], ensure_ascii=False, indent=2)
                if args.output:
                    Path(args.output).write_text(out, encoding="utf-8")
                else:
                    print(out)
            elif args.format == "markdown":
                out = render_leaderboard_markdown(entries)
                if args.output:
                    Path(args.output).write_text(out, encoding="utf-8")
                else:
                    print(out)
            else:
                render_leaderboard_terminal(entries, sort_by=args.sort_by)
                if args.output:
                    Path(args.output).write_text(render_leaderboard_markdown(entries), encoding="utf-8")
            return 0

        if args.command == "datasets":
            meta = list_datasets_metadata()
            if args.name:
                ds_name, tasks = get_dataset_tasks(args.name)
                render_datasets_terminal(meta, tasks=tasks, selected_name=ds_name)
            else:
                render_datasets_terminal(meta)
            return 0

        if args.command == "sheet":
            records = _load_inputs(args.targets, None)
            items = [(str(r["id"]), str(r["text"])) for r in records]
            md_sheet, mapping = generate_blind_human_sheet(
                items,
                task_prompt=args.prompt,
                seed=args.seed,
            )
            Path(args.output).write_text(md_sheet, encoding="utf-8")
            Path(args.key_file).write_text(
                json.dumps(mapping, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            Console().print(
                f"[green]✓ ブラインド採点シートを生成しました:[/green] {args.output} ({len(items)}件)\n"
                f"[dim]✓ 匿名IDの対応表（評価者には見せないでください）:[/dim] {args.key_file}"
            )
            return 0

        if args.command == "web":
            from aislop_eval.web.app import launch_web_app

            Console().print(
                f"[bold green]🌐 aislop-eval Web UI を起動します:[/bold green] http://{args.host}:{args.port}"
            )
            launch_web_app(
                host=args.host,
                port=args.port,
                open_browser=args.open,
                leaderboard_path=args.leaderboard_file,
            )
            return 0

    except BenchmarkCancelledError as exc:
        Console(stderr=True).print(f"[yellow]中断:[/yellow] {exc}")
        return 130
    except Exception as exc:
        Console(stderr=True).print(f"[bold red]エラー:[/bold red] {exc}")
        return 2

    return 0
