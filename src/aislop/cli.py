"""Command-line interface for the aislop evaluation toolkit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rich.console import Console

from aislop.diversity import evaluate_homogenization
from aislop.evaluator import evaluate_document
from aislop.llm_judge import (
    JudgeConfig,
    apply_llm_judge_to_document,
    judge_pairwise_position_swapped,
)
from aislop.models import CorpusReport, DocumentReport, Genre, Language
from aislop.report import (
    generate_blind_human_sheet,
    render_json_report,
    render_markdown_report,
    render_terminal_report,
)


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
    """Load input records from inline --text, stdin ('-'), .jsonl, directories, or text/md files."""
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
                        "genre": obj.get("genre"),
                        "audience": obj.get("audience"),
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
    genre: Genre = "general",
    audience: str = "",
    task_prompt: str = "",
    min_chars: int | None = None,
    max_chars: int | None = None,
    judge_config: JudgeConfig | None = None,
) -> CorpusReport:
    """Evaluate 1 or N input records, including multi-output homogenization (U4) and optional LLM judge."""
    docs: list[DocumentReport] = []
    raw_texts: list[str] = []

    for rec in records:
        txt = str(rec["text"])
        rec_genre: Genre = rec.get("genre") or genre
        rec_aud = str(rec.get("audience") or audience)
        rec_prompt = str(rec.get("prompt") or task_prompt)

        doc_rep = evaluate_document(
            txt,
            doc_id=str(rec["id"]),
            language=language,
            genre=rec_genre,
            audience=rec_aud,
            min_chars=min_chars,
            max_chars=max_chars,
        )
        if judge_config is not None:
            doc_rep = apply_llm_judge_to_document(
                txt,
                doc_rep,
                judge_config,
                task_prompt=rec_prompt,
            )
        docs.append(doc_rep)
        raw_texts.append(txt)

    homogenization = None
    corpus_metrics: dict[str, Any] = {}
    if len(docs) >= 2:
        homogenization, corpus_metrics = evaluate_homogenization(docs, raw_texts)

    return CorpusReport(
        documents=docs,
        homogenization=homogenization,
        corpus_metrics=corpus_metrics,
    )


def _add_common_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--lang",
        choices=["auto", "ja", "en"],
        default="auto",
        help="対象言語（既定: auto 自動判定）",
    )
    parser.add_argument(
        "--genre",
        choices=["general", "tech", "business_email", "casual", "essay"],
        default="general",
        help="想定ジャンル（箇条書き許容度や敬語チェックの基準を調整）",
    )
    parser.add_argument(
        "--audience",
        default="",
        help="想定する相手・場面（例: '親しい同僚へのチャット', '取引先への納期変更連絡'）",
    )
    parser.add_argument(
        "--prompt",
        default="",
        help="元の指示プロンプト（LLM自動採点時の指示遵守チェックに使用）",
    )
    parser.add_argument(
        "--judge",
        choices=["auto", "gemini", "openai", "anthropic", "ollama"],
        default=None,
        help="オプションでLLM自動採点を有効化（中身の薄さ・直訳調・距離感も統合採点）",
    )
    parser.add_argument("--model", default=None, help="LLM採点に使うモデル名")
    parser.add_argument("--base-url", default=None, help="OpenAI互換APIやOllamaのURL")
    parser.add_argument(
        "--format",
        choices=["terminal", "json", "markdown"],
        default="terminal",
        help="出力形式（既定: terminal）",
    )
    parser.add_argument("-o", "--output", default=None, help="レポートの保存先ファイルパス")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aislop",
        description="出力の『AIっぽさ』を言語共通4基準＋日本語特有3基準で評価するオールインワンツール",
    )
    sub = parser.add_subparsers(dest="command")

    # 1. aislop check
    p_check = sub.add_parser(
        "check",
        help="1本または複数のテキスト・ファイル・JSONLの『AIっぽさ』を評価する",
    )
    p_check.add_argument(
        "targets",
        nargs="*",
        help="評価対象のファイル（.md/.txt/.jsonl）、ディレクトリ、または '-' (標準入力)",
    )
    p_check.add_argument("-t", "--text", default=None, help="直接評価するテキスト文字列")
    p_check.add_argument(
        "--text-field",
        default="text",
        help="JSONL入力時に本文が格納されているキー名（既定: text）",
    )
    p_check.add_argument("--min-chars", type=int, default=None, help="前提条件の最小文字数")
    p_check.add_argument("--max-chars", type=int, default=None, help="前提条件の最大文字数")
    p_check.add_argument(
        "--fail-under",
        type=float,
        default=None,
        help="いずれかの基準スコアがこの値（0.0〜2.0）未満なら終了コード 1 を返す（CI用）",
    )
    _add_common_eval_args(p_check)

    # 2. aislop compare
    p_cmp = sub.add_parser(
        "compare",
        help="2つのテキスト（モデルA vs B、または推敲前 vs 推敲後）を基準別に比較する",
    )
    p_cmp.add_argument("file_a", help="比較元ファイル A")
    p_cmp.add_argument("file_b", help="比較先ファイル B")
    _add_common_eval_args(p_cmp)

    # 3. aislop sheet
    p_sheet = sub.add_parser(
        "sheet",
        help="人間評価用のブラインド（匿名・ランダム順）採点シートを生成する",
    )
    p_sheet.add_argument("targets", nargs="+", help="採点シートに含めるファイルまたはJSONL")
    p_sheet.add_argument("--genre", default="general", help="想定ジャンル")
    p_sheet.add_argument("--audience", default="", help="想定読者・関係性")
    p_sheet.add_argument("--prompt", default="", help="元の依頼プロンプト")
    p_sheet.add_argument("--seed", type=int, default=42, help="シャッフル用の乱数シード")
    p_sheet.add_argument(
        "-o",
        "--output",
        default="human_eval_sheet.md",
        help="採点シートの出力先Markdownパス（既定: human_eval_sheet.md）",
    )
    p_sheet.add_argument(
        "--key-file",
        default="human_eval_key.json",
        help="匿名IDと元のファイル名の対応表JSONの保存先（既定: human_eval_key.json）",
    )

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


def run_cli(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    args_list = list(sys.argv[1:] if argv is None else argv)

    # Convenience shorthand: if user passes a file directly (`aislop sample.md`), route to `check`
    if args_list and args_list[0] not in ("check", "compare", "sheet", "-h", "--help"):
        args_list = ["check", *args_list]

    parser = build_parser()
    if not args_list:
        parser.print_help()
        return 0

    args = parser.parse_args(args_list)

    try:
        if args.command == "check":
            lang: Language | None = None if args.lang == "auto" else args.lang
            j_cfg = (
                JudgeConfig(provider=args.judge, model=args.model, base_url=args.base_url)
                if args.judge
                else None
            )
            records = _load_inputs(args.targets, args.text, text_field=args.text_field)
            corpus = evaluate_batch_records(
                records,
                language=lang,
                genre=args.genre,
                audience=args.audience,
                task_prompt=args.prompt,
                min_chars=args.min_chars,
                max_chars=args.max_chars,
                judge_config=j_cfg,
            )
            _write_or_print(corpus, args.format, args.output)

            if args.fail_under is not None:
                threshold = float(args.fail_under)
                for doc in corpus.documents:
                    if not doc.quality_gate.passed or doc.min_criterion_score < threshold:
                        return 1
                if corpus.homogenization and corpus.homogenization.score < threshold:
                    return 1
            return 0

        if args.command == "compare":
            lang = None if args.lang == "auto" else args.lang
            j_cfg = (
                JudgeConfig(provider=args.judge, model=args.model, base_url=args.base_url)
                if args.judge
                else None
            )
            recs_a = _load_inputs([args.file_a], None)
            recs_b = _load_inputs([args.file_b], None)
            rec_a, rec_b = recs_a[0], recs_b[0]

            corpus = evaluate_batch_records(
                [rec_a, rec_b],
                language=lang,
                genre=args.genre,
                audience=args.audience,
                task_prompt=args.prompt,
                judge_config=j_cfg,
            )

            pw_info: dict[str, Any] = {
                "doc_a": rec_a["id"],
                "doc_b": rec_b["id"],
            }
            if j_cfg is not None:
                pw_info["llm_pairwise"] = judge_pairwise_position_swapped(
                    str(rec_a["text"]),
                    str(rec_b["text"]),
                    j_cfg,
                    genre=args.genre,
                    audience=args.audience,
                    task_prompt=args.prompt,
                )
            corpus.pairwise_comparison = pw_info
            _write_or_print(corpus, args.format, args.output)
            return 0

        if args.command == "sheet":
            records = _load_inputs(args.targets, None)
            items = [(str(r["id"]), str(r["text"])) for r in records]
            md_sheet, mapping = generate_blind_human_sheet(
                items,
                genre=args.genre,
                audience=args.audience,
                task_prompt=args.prompt,
                seed=args.seed,
            )
            Path(args.output).write_text(md_sheet, encoding="utf-8")
            Path(args.key_file).write_text(
                json.dumps(mapping, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            con = Console()
            con.print(
                f"[green]✓ ブラインド採点シートを生成しました:[/green] {args.output} ({len(items)}件)\n"
                f"[dim]✓ 匿名IDの対応表（評価者には見せないでください）:[/dim] {args.key_file}"
            )
            return 0

    except Exception as exc:
        Console(stderr=True).print(f"[bold red]エラー:[/bold red] {exc}")
        return 2

    return 0
