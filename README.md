# aislop-eval — 日本語ビジネス・技術文書の「読みやすさ」生成・評価・比較・Web基盤

**「文法としてはおかしくないのに、わかりづらい・よみづらい・くどい」**ビジネス文書・技術文書の認知負荷を測る、オールインワン評価ツールです。

多層読解モデル・自動読みやすさ評価（ARA）・ISO 24495-1（Plain Language）等の先行研究と、[nanaism/yomiyasu](https://github.com/nanaism/yomiyasu)（MIT License、無改変同梱）・`SudachiPy`・文書統計（リズム・言葉遣い含む）を主軸（**モデル非依存・\$0・完全再現**）に、必要時のみ最小限の `LLM-as-a-Judge` を併用し、**純粋なコア4軸（L1 語句・言葉遣い / L2 文構造・リズム / L3 つながり・流れ / L4 簡潔さ・くどさの排除）**で評価します（文字数足切り・前提 Gate・P1 場面適合は評価ノイズを避けるため撤去済み）。

* 評価基準の設計・一次文献・ルールと Judge の役割分担は [readability_evaluation_guide.md](./readability_evaluation_guide.md) を参照してください。
* 従来の「AIっぽさ（AI Slop）」整理は [ai_likeness_evaluation_guide.md](./ai_likeness_evaluation_guide.md) に残しています。

---

## ディレクトリ・モジュール構成

```text
src/aislop_eval/
├── vendor/yomiyasu/       # nanaism/yomiyasu v3.4.1 無改変同梱 (MIT License / lint・diff・辞書)
├── core/                  # 評価モデル・前処理・yomiyasuアダプタ・Sudachi解析・L1〜L4評価・多様性(U4)
│   ├── models.py
│   ├── preprocess.py
│   ├── lexicon.py
│   ├── ja_nlp.py
│   ├── yomiyasu_adapter.py
│   ├── evaluator.py
│   └── diversity.py
├── llm/                   # Gemini / OpenAI互換 / Anthropic / OpenRouter / Ollama クライアント & 最小限LLM Judge
│   ├── providers.py
│   └── judge.py
├── benchmark/             # ビジネス・技術文書評価データセット・API生成/推敲ベンチ・スイート・リーダーボード
│   ├── data/
│   │   ├── ja_biz_24.jsonl
│   │   ├── ja_biz_revision_12.jsonl
│   │   ├── ja_tech_24.jsonl
│   │   ├── ja_tech_revision_12.jsonl
│   │   └── en_tech_12.jsonl
│   ├── datasets.py
│   ├── runner.py
│   ├── suite.py
│   └── leaderboard.py
├── reporting/             # Richターミナル・Markdown/JSON・人手用ブラインド採点シート出力
│   ├── terminal.py
│   ├── markdown.py
│   └── human_sheet.py
├── web/                   # NiceGUI 5タブ構成インタラクティブWebダッシュボード
│   └── app.py
└── cli.py                 # CLIエントリポイント (check / run / suite / compare / leaderboard / datasets / sheet / web)
```

---

## 組み込みの評価データセット（`datasets`）

企画書・稟議・報告書・業務メール・顧客案内・マニュアルといった**実務ビジネス文書**を中心に、技術文書（仕様書・ADR・手順書）も併せてカバーしています。全データセットで文字数制限・キーワード合否（Gate）・P1 を撤去し、**純粋にコア4軸（L1〜L4：リズム・言葉遣い込み）**を比較できます。

| データセット名 | 言語 | 種別 | 課題数 | 内容と設計のポイント |
|---|:---:|:---:|---:|---|
| **`ja-biz-24`** | 日本語 | 生成 | 24問 | **日本語ビジネス文書・標準ベンチマーク（推奨）**。企画・提案・稟議（6問）、報告・振り返り・共有（6問）、依頼・調整・社外メール（6問）、解説・FAQ・マニュアル（6問）。 |
| **`ja-biz-quick-6`** | 日本語 | 生成 | 6問 | `ja-biz-24` から稟議書・比較検討メモ・誤送信トラブル報告・見積遅延お詫びメール・価格改定案内・経費精算マニュアルを抜粋した高速診断セット。 |
| **`ja-biz-revision-12`** | 日本語 | 推敲 | 12問 | **ビジネス文書・推敲ベンチマーク**。バズワード・二重敬語・漢字密集・名詞詰め込み・過長お詫びメール・単調リズム/文体混在・接続詞連発・`させていただく`/過剰クッション等を含む原文12問の推敲と改善幅（`Δ`）を計測。 |
| **`ja-biz-revision-quick-6`** | 日本語 | 推敲 | 6問 | `ja-biz-revision-12` から L1/L2/L3/L4 の代表ドラフトを抜粋した高速推敲セット。 |
| **`ja-tech-24`** | 日本語 | 生成 | 24問 | **日本語技術文書ベンチマーク**。仕様書・条件分岐（5問）、設計比較ADR（5問）、手順書・ランブック（4問）、実務技術文書（4問）、読者レベル別解説（6問）。 |
| **`ja-tech-quick-6`** | 日本語 | 生成 | 6問 | `ja-tech-24` から代表6問を抜粋した技術文書・高速診断セット。 |
| **`ja-tech-revision-12`** | 日本語 | 推敲 | 12問 | **技術文書・推敲ベンチマーク**。L1〜L4 の読みづらさを含む技術ドラフト12問の推敲と改善幅（`Δ`）を計測。 |
| **`ja-tech-revision-quick-6`** | 日本語 | 推敲 | 6問 | `ja-tech-revision-12` から厳選6問を抜粋した技術文書・高速推敲セット。 |
| **`en-tech-12`** | 英語 | 生成 | 12問 | **英語技術文書ベンチマーク**。API仕様（3問）・ADR/トレードオフ（3問）・ランブック（1問）・PR/リリース/ポストモーテム（3問）・読者レベル別解説（2問）。 |

```sh
# データセットの一覧と各プロンプト内容の確認
uv run aislop-eval datasets
uv run aislop-eval datasets ja-biz-24
uv run aislop-eval datasets ja-biz-revision-12
```

---

## セットアップと環境変数の配置（`uv` 対応・OS非依存）

APIキーやカスタムエンドポイントURLは、プロジェクト直下の **`.env` ファイル** に配置します（CLI・NiceGUI Web画面のどちらからでも起動時に自動で読み込まれ、`.gitignore` によりGit管理から除外されます）。

```sh
uv sync
cp .env.example .env   # 利用するプロバイダのAPIキーを .env に記入
uv run aislop-eval --help
```

主な設定項目（[.env.example](./.env.example) 参照）：
- `GEMINI_API_KEY`（または `GOOGLE_API_KEY`）
- `OPENAI_API_KEY` / `OPENAI_BASE_URL`（OpenAI本家、または vLLM・LM Studio 等の互換サーバー利用時）
- `ANTHROPIC_API_KEY`
- `OPENROUTER_API_KEY`（OpenRouter 経由で各社モデルを使う場合。`openrouter:openai/gpt-6.1-terra` またはスラッグそのまま `openai/gpt-6.1-terra` で指定でき、OpenAI本家と併用可能。従来の `OPENAI_BASE_URL=https://openrouter.ai/api/v1`＋`OPENAI_API_KEY` 構成も互換維持）
- `OLLAMA_BASE_URL`（ローカルの既定値 `http://localhost:11434` から変更する場合のみ。APIキーは不要）

※ Web UI 起動中に `.env` を編集・保存した場合も再起動なしで差分が自動反映されます。OSやシェル側ですでに環境変数がエクスポートされている場合は既定でシェル側が優先されますが、Web UI 上で上書き状態を確認・`.env` 優先へ切り替えることもできます。

> **補足**：Windowsのアプリケーション制御ポリシー（Smart App Control等）で `.venv` 内のスクリプト実行ラッパーがブロックされる環境では、`uv run python -m aislop_eval` で全OS共通動作します。

---

## 使い方

### 1. NiceGUI Webダッシュボードを起動する（`web`）

ブラウザ上で **①テキスト診断、②A/B比較、③モデルAPI生成＆ベンチマーク、④重みシミュレーター付きリーダーボード、⑤評価データセット閲覧** が使えます。

- **最新主要モデルのGUI選択**: Google (`Gemini 4 Carbon / Neon / Argon / Hydrogen`, `Gemini 3.8 / 3.6 Flash`, `Gemini 3.5 Flash-Lite`)、OpenAI (`GPT-6.2 Astra / Sol`, `GPT-6.1 Terra`, `GPT-6 Luna`)、Anthropic (`Claude Fable 5.2`, `Claude Opus / Sonnet / Haiku 5.5`)、**OpenRouter**（上記3社の全15モデルをベンダー別に同構成で収録＋Qwen / DeepSeek / Grok / Llama / Mistral、ワンクリックの「OpenRouter 3社バランス／フラッグシップ」や「選択中の3社をOpenRouterへ切替」にも対応）をチェックボックス／ドロップダウンから直接選択でき、Ollama や任意モデルID（OpenRouterスラッグの直入力含む）の併用も可能です。
- **接続先・`.env` 状態の可視化**: 各プロバイダカードに現在の接続先ホストと認証キーの読み込み元（`.env` / シェル環境変数）を表示し、`.env` 再読み込みやシェル上書きの検知に対応しています。
- **並列実行＆リアルタイム実行ステータス表示**: 複数モデル・複数課題の API 生成および LLM 採点を並列実行（既定 `max_workers=4`、GUI・CLI から `1〜16` で調整可能。クラウド API 推奨: 4〜8、ローカル Ollama 推奨: 1〜2）でき、全体進捗バー・経過時間・残り時間目安・モデル別進捗・同時実行中タスク・リアルタイムログ表示および実行中断ボタンに対応しています。
- **推論パラメータの既定値維持＆カスタマイズ**: 推論パラメータ（`Reasoning / Thinking Effort`, `Temperature`, `Top-P`, `Top-K`, `Max Tokens`, `Seed`, `Penalty`, `System Prompt`, 追加JSON）は基本すべて **各モデルの既定値**（未送信）で動作し、必要な項目だけGUI・CLIから自由にカスタマイズできます。

```sh
uv run aislop-eval web --port 8080 --open
```

### 2. モデルAPIで生成して評価し、リーダーボードに記録する（`run`）

実行結果はデフォルトで `results/leaderboard.json` および `results/LEADERBOARD.md` に自動蓄積されます（`--no-leaderboard` で無効化可能）。

```sh
# ビジネス文書・高速6問セットで複数モデルをモデル既定値のまま並列比較（既定4並列・-j で変更可）
uv run aislop-eval run -m gemini:gemini-3.8-flash -m openai:gpt-6.2-sol -m anthropic:claude-sonnet-5-5 --dataset ja-biz-quick-6 -n 2 -j 6 --save-outputs results/runs.jsonl

# ビジネス文書の推敲ベンチマーク（12問）を実行
uv run aislop-eval run -m gemini:gemini-4-neon -m anthropic:claude-sonnet-5-5 --dataset ja-biz-revision-12

# 推論パラメータをカスタマイズして実行する例
uv run aislop-eval run -m gemini:gemini-4-neon --reasoning-effort medium --max-tokens 2048 --dataset ja-biz-quick-6

# OpenRouter 経由で評価する例（openrouter: プレフィックス、または vendor/model スラッグ直指定）
uv run aislop-eval run -m openrouter:openai/gpt-6.1-terra -m anthropic/claude-sonnet-5.5 --dataset ja-biz-quick-6

# 日本語ビジネス文書・標準24問セットでローカルOllamaモデルを評価
uv run aislop-eval run -m ollama:qwen2.5:7b --dataset ja-biz-24
```

### 2b. OpenRouter 能力比較スイートを実行する（`suite`）

生成ベンチ＋推敲ベンチ＋弁別力（スコアレンジ・天井効果・実測コスト）診断をワンコマンドで実行し、`report.md` / `summary.json` / 生出力 JSONL / 人手検証用ブラインドシートを一括出力します。**既定はモデル非依存のローカル単独評価（Judge 課金ゼロ・完全再現）**で、必要時のみ `--with-judge` で最小限の意味的欠陥チェック（軽量 LLM Judge）を追加できます。

```sh
# 組み込みスイート一覧（openrouter-calibration / openrouter-frontier / openrouter-cost / openrouter-tech）を確認
uv run aislop-eval suite --list

# 推奨ビジネス文書キャリブレーションベンチ（既定: ローカル単独 L1〜L4 採点）を実行
uv run aislop-eval suite openrouter-calibration -o results/openrouter_calibration

# 技術文書特化スイートを実行
uv run aislop-eval suite openrouter-tech -o results/openrouter_tech

# 最小限の意味的欠陥チェック（軽量 Judge）も併用する場合
uv run aislop-eval suite openrouter-calibration --with-judge -o results/openrouter_calibration
```

### 3. リーダーボードを表示・出力する（`leaderboard`）

```sh
# ターミナルでリーダーボードを表示（任意の基準列 L1〜L4 / U4 でソート可能）
uv run aislop-eval leaderboard
uv run aislop-eval leaderboard --dataset ja-biz-24 --sort-by L2

# Markdownファイルとして書き出す
uv run aislop-eval leaderboard --format markdown -o LEADERBOARD.md
```

### 4. 既存テキストの評価・推敲前後のA/B比較・ブラインド採点シート作成

```sh
# 単一または複数ファイル・JSONLの評価（ビジネス文書 / 業務メール / 技術文書）
uv run aislop-eval check proposal.md --genre business
uv run aislop-eval check reply.txt --genre business_email

# 2つのファイルの比較（--revision 指定時は yomiyasu_diff による意味保持チェックも実行）
uv run aislop-eval compare before.md after.md --genre business --revision

# 人間評価用の匿名・ランダム順ブラインド採点シート生成
uv run aislop-eval sheet results/runs.jsonl -o human_eval_sheet.md
```

---

## テストの実行

```sh
uv run pytest
```
