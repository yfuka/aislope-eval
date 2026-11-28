# aislop-eval — 日本語ネイティブにとっての「読みやすさ」生成・評価・比較・Web基盤

**「文法としてはおかしくないのに、わかりづらい・よみづらい」**文章の認知負荷を多面的に測る、オールインワン評価ツールです。

多層読解モデル・自動読みやすさ評価（ARA）・ISO 24495-1（Plain Language）等の先行研究と、[nanaism/yomiyasu](https://github.com/nanaism/yomiyasu)（MIT License、無改変同梱）・`SudachiPy`・バイアス対策 `LLM-as-a-Judge` を組み合わせ、**コア4軸（L1 語句・表記 / L2 文構造 / L3 つながり・流れ / L4 簡潔さ）＋条件付き軸（P1 場面・読者適合）＋推敲前後の意味保持ゲート**で評価します。

* 新しい評価基準の設計・一次文献・ルール分担の詳細は [readability_evaluation_guide.md](./readability_evaluation_guide.md) を参照してください。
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
├── llm/                   # Gemini / OpenAI互換 / Anthropic / Ollama 共通クライアント & バイアス対策LLM採点・意味保持ゲート
│   ├── providers.py
│   └── judge.py
├── benchmark/             # 評価データセット・API生成ベンチランナー・永続化リーダーボード
│   ├── data/
│   │   ├── ja_core_24.jsonl
│   │   └── en_core_12.jsonl
│   ├── datasets.py
│   ├── runner.py
│   └── leaderboard.py
├── reporting/             # Richターミナル・Markdown/JSON・人手用ブラインド採点シート出力
│   ├── terminal.py
│   ├── markdown.py
│   └── human_sheet.py
├── web/                   # NiceGUI 5タブ構成インタラクティブWebダッシュボード
│   └── app.py
└── cli.py                 # CLIエントリポイント (check / run / compare / leaderboard / datasets / sheet / web)
```

---

## 組み込みの評価データセット（`datasets`）

単発プロンプトだけでなく、先行研究の知見を踏まえて設計したバージョン管理済みの評価データセットを内蔵しています。

| データセット名 | 言語 | 課題数 | 内容と設計のポイント |
|---|:---:|---:|---|
| **`ja-core-24`** | 日本語 | 24問 | **日本語標準ベンチマーク**。業務メール・技術解説・日常チャット・エッセイ各6問。**「同じ用件（日程変更・体調気遣い・依頼の辞退・障害連絡）を社外向けと親しい同僚向けで書き分ける対照ペア（4組）」**と、前提ゲート用の**必須情報キーワード条件**を含む。 |
| **`ja-quick-6`** | 日本語 | 6問 | `ja-core-24` から対照ペア・依頼辞退・技術解説・PRレビュー・エッセイを抜粋した高速診断セット。 |
| **`en-core-12`** | 英語 | 12問 | **英語標準ベンチマーク**。業務メール・技術解説・Slack雑談・エッセイ各3問（対照ペア2組＋必須情報条件付き）。 |

```sh
# データセットの一覧と各プロンプト内容の確認
uv run aislop-eval datasets
uv run aislop-eval datasets ja-core-24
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

- **最新主要モデルのGUI選択**: Google (`Gemini 4 Carbon / Neon / Argon / Hydrogen`, `Gemini 3.8 / 3.6 Flash`, `Gemini 3.5 Flash-Lite`)、OpenAI (`GPT-6.2 Astra / Sol`, `GPT-6.1 Terra`, `GPT-6 Luna`)、Anthropic (`Claude Fable 5.2`, `Claude Opus / Sonnet / Haiku 5.5`)、**OpenRouter** (`openai/gpt-6.2-sol`, `openai/gpt-6.1-terra`, `anthropic/claude-sonnet-5-5`, `google/gemini-4-neon` 等) をチェックボックス／ドロップダウンから直接選択でき、Ollama や任意モデルID（OpenRouterスラッグの直入力含む）の併用も可能です。
- **接続先・`.env` 状態の可視化**: 各プロバイダカードに現在の接続先ホストと認証キーの読み込み元（`.env` / シェル環境変数）を表示し、`.env` 再読み込みやシェル上書きの検知に対応しています。
- **並列実行＆リアルタイム実行ステータス表示**: 複数モデル・複数課題の API 生成および LLM 採点を並列実行（既定 `max_workers=4`、GUI・CLI から `1〜16` で調整可能。クラウド API 推奨: 4〜8、ローカル Ollama 推奨: 1〜2）でき、全体進捗バー・経過時間・残り時間目安・モデル別進捗・同時実行中タスク・リアルタイムログ表示および実行中断ボタンに対応しています。
- **推論パラメータの既定値維持＆カスタマイズ**: 推論パラメータ（`Reasoning / Thinking Effort`, `Temperature`, `Top-P`, `Top-K`, `Max Tokens`, `Seed`, `Penalty`, `System Prompt`, 追加JSON）は基本すべて **各モデルの既定値**（未送信）で動作し、必要な項目だけGUI・CLIから自由にカスタマイズできます。

```sh
uv run aislop-eval web --port 8080 --open
```

### 2. モデルAPIで生成して評価し、リーダーボードに記録する（`run`）

実行結果はデフォルトで `results/leaderboard.json` および `results/LEADERBOARD.md` に自動蓄積されます（`--no-leaderboard` で無効化可能）。

```sh
# 高速6問セットで複数モデルをモデル既定値のまま並列比較（既定4並列・-j で変更可）し、リーダーボードに記録＆生出力をJSONL保存
uv run aislop-eval run -m gemini:gemini-3.8-flash -m openai:gpt-6.2-sol -m anthropic:claude-sonnet-5-5 --dataset ja-quick-6 -n 2 -j 6 --save-outputs results/runs.jsonl

# 推論パラメータをカスタマイズして実行する例
uv run aislop-eval run -m gemini:gemini-4-neon --reasoning-effort medium --max-tokens 2048 --dataset ja-quick-6

# OpenRouter 経由で評価する例（openrouter: プレフィックス、または vendor/model スラッグ直指定）
uv run aislop-eval run -m openrouter:openai/gpt-6.1-terra -m anthropic/claude-sonnet-5-5 --dataset ja-quick-6

# 日本語標準24問セットでローカルOllamaモデルを評価
uv run aislop-eval run -m ollama:qwen2.5:7b --dataset ja-core-24
```

### 3. リーダーボードを表示・出力する（`leaderboard`）

```sh
# ターミナルでリーダーボードを表示（任意の基準列 L1〜L4 / P1 / U4 でソート可能）
uv run aislop-eval leaderboard
uv run aislop-eval leaderboard --dataset ja-core-24 --sort-by L2

# Markdownファイルとして書き出す
uv run aislop-eval leaderboard --format markdown -o LEADERBOARD.md
```

### 4. 既存テキストの評価・推敲前後のA/B比較・ブラインド採点シート作成

```sh
# 単一または複数ファイル・JSONLの評価
uv run aislop-eval check draft.md --genre tech

# 2つのファイルの比較（--revision 指定時は yomiyasu_diff による意味保持ゲートも実行）
uv run aislop-eval compare before.md after.md --genre tech --revision

# 人間評価用の匿名・ランダム順ブラインド採点シート生成
uv run aislop-eval sheet results/runs.jsonl -o human_eval_sheet.md
```

---

## テストの実行

```sh
uv run pytest
```
