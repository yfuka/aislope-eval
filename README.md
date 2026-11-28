# aislop — 出力の「AIっぽさ」オールインワン評価ツール

先行研究の一次論文に基づき、AI生成テキストの「AIっぽさ（AI臭さ／AI Slop）」を **言語共通の4基準** と **日本語特有の3基準** で多面的に評価するCLI＆Pythonライブラリです。

評価基準の背景と既存研究の詳細は [ai_likeness_evaluation_guide.md](./ai_likeness_evaluation_guide.md) を参照してください。

---

## カバーする7つの評価基準 ＋ 前提ゲート

| 区分 | ID | 評価基準 | ローカル解析（API不要） | LLM採点併用（`--judge`） |
|---|:---:|---|:---:|:---:|
| **前提** | Gate | 事実の正しさ・指示条件（文字数等）の確認 | 文字数・空文チェック | 指示違反・矛盾の検出 |
| **言語共通** | **U1** | 定番フレーズ・『AではなくB』型・太字箇条書き依存 | **◎**（文字数正規化・ジャンル別補正） | ◎（ハイブリッド統合） |
| **言語共通** | **U2** | 言葉選びと文の長さ・拍数リズムの単調さ | **◎**（コード・見出し除外の散文CV・モーラCV・MATTR） | ◎（ハイブリッド統合） |
| **言語共通** | **U3** | よけいな愛想（持ち上げ）と中身の薄さ・水増し | **○**（愛想・枠組み宣言・隣接文重複） | **◎**（具体性・水増し判定） |
| **言語共通** | **U4** | 何回出しても似る「金太郎飴感」（※2本以上で自動算出） | **◎**（冒頭類似・POS構文型重複・語彙/内容類似・ジャンル平坦化） | — |
| **日本語特有** | **J1** | 英語の直訳調（モノ主語＋可能にする・代名詞/接続詞過多） | **◎**（構文パターン・代名詞密度・文頭接続詞率） | **◎**（文脈込みの直訳調） |
| **日本語特有** | **J2** | 漢字の名詞詰め込み・曖昧な比喩動詞・文末/助詞のクセ | **◎**（Sudachi形態素解析・『名詞＋の』連鎖・同一文末連続） | ◎（ハイブリッド統合） |
| **日本語特有** | **J3** | 敬語と「相手との距離感」のズレ | **○**（敬体/常体混在・『させていただく』過多・場面不一致） | **◎**（対人距離・配慮の空気感） |

> 各基準は **0.00〜2.00点**（**高いほど自然でAI臭さがない**：`1.50以上 = ◎ 自然`、`0.80〜1.49 = △ ややAI風`、`0.80未満 = × 強いAI臭`）で個別に報告されます。重み付け次第で順位が変動する「単一の総合スコア」に潰さず、項目別プロファイルと具体的な問題箇所を表示する設計です。

---

## セットアップ

```powershell
# 仮想環境でテスト・CLIを実行
.\.venv\Scripts\python.exe -m aislop --help
```

（エントリーポイント `aislop` または `python -m aislop` で実行できます）

---

## CLIの使い方

### 1. 単一テキスト・ファイルの評価（`check`）

```powershell
# テキストを直接評価
.\.venv\Scripts\python.exe -m aislop check --text "素晴らしいご質問ですね！この機能は単なる効率化ツールではなく、担当者に創造的な業務への集中を可能にする架け橋です。"

# ジャンルと相手を指定してファイルを評価（メール・雑談・技術記事などで基準を自動調整）
.\.venv\Scripts\python.exe -m aislop check draft.md --genre casual --audience "親しい同僚へのチャット"

# JSON形式やMarkdownレポートとして保存
.\.venv\Scripts\python.exe -m aislop check draft.md --format markdown -o report.md
.\.venv\Scripts\python.exe -m aislop check draft.md --format json -o report.json

# CI用の品質ゲート（いずれかの基準が 1.0 未満なら終了コード 1）
.\.venv\Scripts\python.exe -m aislop check draft.md --fail-under 1.0
```

### 2. 複数出力の「金太郎飴感（U4）」評価

複数のファイル、ディレクトリ、または `.jsonl`（各行に `{"id": "...", "text": "...", "genre": "..."}`）を渡すと、個別評価に加えて **共通④（複数出力間の書き出し重複・構文テンプレート重複・ジャンル間の口調平坦化）** が自動計算されます。

```powershell
.\.venv\Scripts\python.exe -m aislop check outputs.jsonl
.\.venv\Scripts\python.exe -m aislop check sample_01.md sample_02.md sample_03.md
```

### 3. 2つの文章の比較（`compare`：モデルA vs B ／ 推敲前 vs 推敲後）

```powershell
# ローカル指標による基準別比較
.\.venv\Scripts\python.exe -m aislop compare before.md after.md --genre tech

# LLM-as-a-Judge 併用（自動で (A,B) と (B,A) の2回判定し、順番バイアスを検知・除去）
.\.venv\Scripts\python.exe -m aislop compare model_a.md model_b.md --judge gemini --genre business_email --audience "取引先への納期変更連絡"
```

### 4. オプション：LLM自動採点（`--judge`）の連携

ローカル統計だけでは見抜きにくい「中身の薄さ（U3）」「文脈上の直訳調（J1）」「相手との距離感（J3）」をLLMで統合採点できます。

- `--judge gemini`：環境変数 `GEMINI_API_KEY` または `GOOGLE_API_KEY` を使用
- `--judge openai`：環境変数 `OPENAI_API_KEY` を使用（`--base-url` でOpenAI互換サーバーも可）
- `--judge anthropic`：環境変数 `ANTHROPIC_API_KEY` を使用
- `--judge ollama`：ローカルの Ollama（既定 `http://localhost:11434`、APIキー不要）を使用

### 5. 人手評価用の「ブラインド採点シート」生成（`sheet`）

モデル名を伏せてランダム順に並べ替えた人間評価用Markdownシートと、集計用の匿名ID対応表JSONを自動生成します。

```powershell
.\.venv\Scripts\python.exe -m aislop sheet model_a.md model_b.md human.md `
  --genre business_email `
  --audience "取引先の担当者" `
  --prompt "資料送付が翌日になるお詫びメール" `
  -o eval_sheet.md `
  --key-file eval_key.json
```

---

## Pythonライブラリとしての使い方

```python
from aislop import evaluate_text, evaluate_batch, compare_texts

# 1本のテキストを評価
report = evaluate_text(
    "本日はご多忙の折、急なご相談にご対応いただき誠にありがとうございました。",
    genre="casual",
    audience="親しい同僚へのチャット",
)
for cid, score_obj in report.criteria.items():
    print(cid, score_obj.name, score_obj.score, score_obj.grade)

# 複数出力の金太郎飴感（U4）を評価
batch_report = evaluate_batch([
    "ご質問ありがとうございます。遅延対応においては迅速な連絡が不可欠です。",
    "ご質問ありがとうございます。トラブル対応においては早期の共有が不可欠です。",
    "ご質問ありがとうございます。障害対応においては素早い報告が不可欠です。",
])
print("U4 Homogenization:", batch_report.homogenization.score)
```
