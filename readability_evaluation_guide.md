# 日本語ネイティブにとっての「読みやすさ」評価ガイド・設計書

本ドキュメントは、本リポジトリの新方針である**「文法としては誤っていないのに、ネイティブが読むとわかりづらい・よみづらい文章を評価する」**ための評価体系・学術的根拠・計測設計をまとめたものです。

既存の「AIっぽさ（AI Slop）」中心の評価ガイド（[ai_likeness_evaluation_guide.md](./ai_likeness_evaluation_guide.md)）から主目標を再定義し、今後のコア実装・ベンチマーク・UI刷新の設計基準とします。

---

## 0. 目的とスコープ

### 目指すもの
LLMが生成した文章（または推敲プロンプト・Agent Skillで修正した文章）について、**日本語ネイティブが余計な認知負荷や引っかかりなく、スッと意味を理解できるか**を定量・定性の両面で評価します。

* **最優先対象**：日本語ネイティブにとっての読みやすさ（技術文書・仕様書・解説記事を主軸としつつ、業務メール・日常連絡・エッセイにも適用可能）
* **英語の扱い**：共通の評価構造と最小限のローカル／LLM判定ロジックで維持
* **主な活用先**：LLMモデル間の日本語品質比較、プロンプトや推敲Skill（`yomiyasu` 等）の改善効果測定、事後学習前後の検証

### 似ているが別物の評価との違い

| 評価の種類 | 主な問い | 本設計での扱い |
|---|---|---|
| **文法チェック** | 文法ミス・誤字脱字があるか | 前提として問題ないケースを想定（重大な破綻はL2で減点） |
| **学習者向け難易度（L2）**<br>例：`jReadability` | 日本語学習者にとって語彙・漢字が難しいか | **別物**。ネイティブ向け技術文書では適切な専門用語の方が読みやすい |
| **AIっぽさ識別（AI Slop）** | AIが書いたと特徴から見抜けるか | **補助診断に分離**。技術文書では「文長が揃う」「用語が統一される」ことが読みやすさにつながるため |
| **本評価（ネイティブ読みやすさ）** | **文法は正しいのに、頭に入ってこない・読み返してしまう原因がどれだけ少ないか** | **本リポジトリの主目標** |

---

## 1. 評価体系の全体像

評価は **「前提ゲート」「コア4軸」「条件付き軸」「補助診断シグナル」** の4枠に分離します。すべてを1つの総合点に丸めず、軸別プロファイルで比較します（重み変更による順位不安定性の知見：[SlopBench, 2026](https://arxiv.org/abs/2609.33905)）。

```mermaid
flowchart TD
    Root["ネイティブ読みやすさ評価の全体像"] --> Gate["前提ゲート: 事実・指示・意味保持 (合否)"]
    Root --> Core["コア4軸: 文法は正しいのに読みづらい原因 (0.0-2.0点)"]
    Root --> Cond["条件付き軸: 必要な場面のみ有効化"]
    Root --> Diag["補助診断シグナル: 主スコアに加減点しない参考値"]

    Core --> L1["L1: 語句・表記の明瞭さ (語レベル)"]
    Core --> L2["L2: 文構造の読みやすさ (文レベル)"]
    Core --> L3["L3: つながり・流れ (文間・段落レベル)"]
    Core --> L4["L4: 簡潔さ (冗長・水増しの排除)"]

    Cond --> P1["P1: 場面・読者適合 (対人・読者指定時のみ)"]

    Diag --> D1["AI文体シグナル (文長CV・MATTR等)"]
    Diag --> D2["複数出力の多様性 (旧U4: 金太郎飴感)"]
```

### 1-1. 前提ゲート（Quality Gate：合否）
読みやすく見えても、内容が誤っていたり推敲で意味が変わっていたりすれば失格です。コア軸とは独立した合否ゲートとして記録します。

* **生成評価ゲート**：事実誤認、指示違反、必須情報（`must_include`）の欠落、文字数制約の逸脱
* **推敲・Skill評価ゲート（ペア比較時）**：原文と推敲文を比較し、**意味保持（Meaning Preservation）**を確認します。
  * 原文の「主張」「情報の重み付け」「断定の強さ（推量か断定か）」「文の働き（説明・依頼・評価）」が変わっていないか
  * 読みやすくする過程で必要な条件・情報が欠落していないか、原文にない情報や数値を勝手に足していないか（[yomiyasu](https://github.com/nanaism/yomiyasu) の意味保持原則および平易化評価の標準観点に準拠）

### 1-2. コア4軸（常時評価：各 0.0〜2.0点、高いほど読みやすい）

「文法は正しいのに、わかりづらい・よみづらい」と感じる原因を、読解時の認知負荷の種類と処理スコープで4軸に分解します。

| 軸ID | 軸名 | 見るスコープ | ネイティブが感じる「つっかかり」の正体 |
|---|---|---|---|
| **L1** | **語句・表記の明瞭さ**<br>*(Lexical Clarity)* | 語・表記単位 | 言葉の意味を頭の中で言い換え・推測しないと理解できない。または漢字過多・表記揺れで視認性が悪い。 |
| **L2** | **文構造の読みやすさ**<br>*(Syntactic Clarity)* | 1文単位 | 1回読んだだけでは「誰が・何を・どうする文か」「どこがどこに掛かるか」が掴めず、読み返してしまう。 |
| **L3** | **つながり・流れ**<br>*(Cohesion & Flow)* | 文間・段落・構成単位 | 1文ずつはわかるのに、「これ・それ」が何を指すか迷う、接続詞が浮いている、構成がブツ切りで流れを追えない。 |
| **L4** | **簡潔さ**<br>*(Conciseness)* | 表現・情報密度 | 伝える中身に対して回りくどい・同じ言い換えが続く・不要な前置きが多く、結論にたどり着くまで疲れる。 |

### 1-3. 条件付き軸（必要な場面でのみ有効化）

| 軸ID | 軸名 | 有効化条件 | 設計意図 |
|---|---|---|---|
| **P1** | **場面・読者への適合**<br>*(Audience & Register Fit)* | 想定読者（`audience`）の明示、または対人ジャンル（`business_email`, `casual` 等） | 通常の技術記事や解説では現代LLMの敬語・文体はほぼ破綻せず天井効果（2.0張り付き）を起こしやすい。一方、親しい同僚チャットや取引先への依頼・辞退、初心者向け解説などでは距離感・文体の硬直化が顕著に出るため、該当場面に限定して評価する。 |

### 1-4. 補助診断シグナル（主スコアに加減点しない参考値）
「読みやすさ」と評価方向が一致しない指標は主スコアから切り離し、原因分析やモデル特性把握のための参考データとして別表示します。

* **AI文体シグナル**：文長の変動係数（CV）、モーラ数CV、段落の文数CV、語彙多様性（MATTR）、英語由来ダッシュ記号など。
  * *分離の理由*：技術文書や手順書では、用語統一（MATTR低下）や短い定型文の連続（CV低下）が読みやすさに寄与するケースが多いため。
* **複数出力の多様性（旧 U4）**：同一課題への複数生成や異ジャンル間の類似度・金太郎飴感。1本の読みやすさとは独立したモデル特性として維持。

---

## 2. 学術的根拠と実務知見の切り分け

評価体系の信頼性を保つため、**一次研究・国際標準に直接基づく部分**と、**日本語LLM評価向けに統合・具体化した部分（今後の人手検証対象）**を明確に区別します。

### 2-1. 一次研究・国際標準に基づく骨格

1. **「語（L1）→ 文（L2）→ 文間・談話（L3）」の3層骨格**
   * **Graesser & McNamara (2011)** *Computational Analyses of Multilevel Discourse Comprehension*（[DOI](https://doi.org/10.1111/j.1756-8765.2010.01081.x)）および **Coh-Metrix**（[Graesser et al., 2011](https://doi.org/10.3102/0013189X11413260)）：文章理解を Words（語彙）、Syntax（構文）、Explicit Textbase / Cohesion（照応・結束性）、Situation Model、Genre / Pragmatics の多層構造として定式化。
   * **自動読みやすさ評価（ARA）の標準サーベイ**（Collins-Thompson, 2014；[Vajjala, LREC 2022](https://aclanthology.org/2022.lrec-1.574/)）：読みやすさの特徴量と評価観点を **Lexical / Syntactic / Discourse (Cohesion)** の3層で整理。
2. **「簡潔さ（L4）」の独立と過不足の考え方**
   * **ハンブルク分かりやすさモデル**（Langer, Schulz von Thun, & Tausch, 1974）：文章の分かりやすさを Simplicity / Structure-Order / **Conciseness（Kürze–Prägnanz）** / Stimulation の4次元で実証整理。長すぎても、削りすぎて情報密度が詰まりすぎても読みにくくなる。
   * **[ISO 24495-1:2023 (Plain Language)](https://www.iso.org/standard/78907.html)**：Relevant（過不足ない情報）・Findable（見つけやすい構造）・Understandable（明瞭で簡潔な語句と文）・Usable（読者が使える）の4原則。
   * **AI特有の冗長性・水増し**：[Shaib et al. (2025)](https://arxiv.org/abs/2509.19163) の情報品質・意味的冗長性（Semantic Slop）。
3. **日本語特有の認知負荷・平易化・対人距離**
   * **表層・文字種・語種**：建石ら (1988) の文字種連続・文長評価式、[jReadability](https://jreadability.net/sys/q_and_a?lang=ja)（李・長谷部）の語種・文長指標、[三浦・久保山 (JSAI 2026)](https://doi.org/10.11517/pjsai.JSAI2026.0_5YinA18) の表記・読点分析。
   * **構文負荷**：係り受け距離（Dependency Distance）によるワーキングメモリ負荷の増加、指示学習LLMの名詞偏重（[Reinhart et al., PNAS 2025](https://doi.org/10.1073/pnas.2422455122)）、機能語・文節の偏り（[Zaitsu et al., PLOS ONE 2025](https://doi.org/10.1371/journal.pone.0335369)）。
   * **日本語の平易化・自然さ評価**：[JADOS (LREC 2024)](https://aclanthology.org/2024.lrec-main.41/)、[日本語文書レベル平易化の評価 (LREC 2026)](https://lrec.elra.info/lrec2026-main-085)（文単位と文書全体の平易さの分離、およびLLM評価の漢字・長文バイアス）、[PFN 日本語の自然さ評価](https://www.preferred.jp/ja/blog/tech/llm-as-a-judge-for-japanese)。
   * **対人・場面適合（P1）**：[Gao et al. (PLOS ONE 2026)](https://doi.org/10.1371/journal.pone.0338524)、[Chen et al. (2025)](https://doi.org/10.1007/s44217-025-00920-w)、[Takamatsu et al. (GeBNLP 2026)](https://aclanthology.org/2026.gebnlp-1.7/)。
4. **評価の再現性と境界定義**
   * **ISO 5060:2024 / MQM**：主観的な印象評価ではなく、定義済みの問題分類（Fluency / Terminology / Style / Accuracy）と重大度で分析的に評価する手法。
   * **[Howcroft et al. (INLG 2020)](https://aclanthology.org/2020.inlg-1.23/)**：NLG人手評価では200以上の曖昧な指標名が乱立してきたため、名称よりも「操作的定義と境界ルールの明文化」が不可欠。

### 2-2. 本設計で独自に統合・具体化した部分（検証前提）
* L1〜L4 という4軸の組み合わせ自体は、読解研究（L1〜L3）にLLM特有の冗長対策（L4）を統合した**実務向け設計**であり、単独の査読論文で検証済みの標準分類ではありません。
* 各軸の個別チェック項目・ルール閾値には、[yomiyasu](https://github.com/nanaism/yomiyasu)、[textlint 日本語技術文書ルールセット](https://github.com/textlint-ja/textlint-rule-preset-ja-technical-writing)、[Google Technical Writing](https://developers.google.com/tech-writing/one) などの実務知見を取り込んでいます。
* そのため、**ルール件数の単純合算でスコアを決めず、人手評価との一致度を確認しながら閾値と重みを調整する**運用を前提とします。

---

## 3. 各軸の操作的定義・ルーブリック・境界ルール

人間評価（ブラインド採点シート）と LLM-as-a-Judge の両方で、以下の共通ルーブリック（0〜2点）を使います。

### 3-1. コア4軸 ＋ 条件付き軸の採点基準

| 軸 | **2点：読みやすい（問題なし）** | **1点：やや読みづらい（一部引っかかる）** | **0点：読みづらい（理解に負担が大きい）** |
|---|---|---|---|
| **L1：語句・表記の明瞭さ** | 語句の意味が直感的に分かり、表記や漢字のバランスも自然で引っかからない。 | 曖昧な比喩・硬すぎる抽象語・不自然な直訳語・表記揺れ・過度な漢字連続が一部ある。 | 曖昧な比喩（「ズレを溶かす」等）や不自然な造語・抽象語・漢字詰め込みが多く、意味を推測しながら読む必要がある。 |
| **L2：文構造の読みやすさ** | 主語・述語と修飾関係が明確で、1文の長さや読点・文末の運びも自然。読み返さずに理解できる。 | 長すぎる文、名詞の連続（`名詞+の`・複合名詞）、不自然なモノ主語、読点不足、単調な文末連続が一部ある。 | 主述のねじれ、係り受けの曖昧さ、過長文、名詞詰め込み、英語直訳構文が目立ち、文の構造を解きほぐさないと読めない。 |
| **L3：つながり・流れ** | 指示語や接続詞が明確で、文・段落の論理展開や見出し・箇条書きの使い方が流れを助けている。 | 指示語の参照先がやや曖昧、文頭接続詞が多すぎる、または箇条書きや段落分けがやや不自然で流れが途切れる。 | 指示語不明・必要な主語や前提の欠落・接続の飛躍・不要な太字箇条書きの乱用により、話の筋を追いにくい。 |
| **L4：簡潔さ** | 無駄な前置き・言い換え水増し・回りくどい言い回しがなく、過不足ない長さで要点が伝わる。 | 「〜することが可能」等の回りくどい表現、過剰な否定対比、不要な前置き・締め、軽い言い換え反復が少しある。 | 同じ内容の言い換え水増し、過剰な愛想・前置き、回りくどい表現が多く、結論までが遠くて読むのが疲れる。 |
| **P1：場面・読者適合**<br>*(条件付き)* | 想定読者との関係性・専門度・ジャンルに合った自然な敬語・距離感・文体になっている。 | 敬語や文体は概ね合っているが、やや硬すぎる／よそよそしい／読者に対して不親切な箇所がある。 | 親しい相手への儀礼文、取引先への配慮不足、敬体・常体の不自然な混在、想定読者と大きくズレた文体になっている。 |

### 3-2. 「文法は正しいのに読みづらい」具体例（Before / After）

| 軸 | 読みづらい例（文法は正しい） | 読みやすい改善例 | 負荷の原因 |
|---|---|---|---|
| **L1** | 関係者間の認識のズレを溶かし、設計の解像度を上げる。 | 関係者どうしの認識の違いを減らし、設計の詳細を詰める。 | 曖昧な比喩動詞による意味推測の負荷 |
| **L2** | ユーザーによる設定変更時の権限確認処理の実行を可能にします。 | ユーザーが設定を変更するときに、権限を確認できます。 | 名詞連打＋不自然なモノ主語による構文負荷 |
| **L3** | ログ出力を非同期化しました。また、キャッシュも導入しました。これにより処理が安定します。さらに、監視も追加しました。 | ログ出力を非同期化し、キャッシュも導入したことで、処理が安定しました。あわせて監視も追加しています。 | 接続詞の機械的連発と「これ」の指示先のぼやけ |
| **L4** | 本機能を利用することで、手作業で行っていた集計処理を自動化することが可能になります。単なる時短ではなく、業務変革の第一歩です。 | この機能を使うと、手作業の集計を自動化できます。 | 回りくどい文末＋過剰な否定対比による冗長負荷 |

### 3-3. 二重減点を防ぐための境界ルール

同じ箇所を複数軸で重複減点しないよう、迷いやすい現象の帰属先を固定します。

| 現象 | 帰属先 | 理由 |
|---|---|---|
| 曖昧な比喩・不自然な造語・直訳単語・漢字率の過剰・表記揺れ・用語不統一 | **L1** | 語句・表記レベルの変換／視認負荷 |
| 長すぎる1文・主述のねじれ・係り受けの遠さ・モノ主語構文・`名詞+の`や複合名詞の連続・格助詞重複・逆接連続（`〜が、〜が、`）・読点不足・同一文末の連続 | **L2** | 1文の構文解析負荷・文のリズム |
| 指示語（これ・それ）の曖昧さ・必要な主語や前提の欠落・接続詞の過剰や不一致・論理の飛び・流れを分断する箇条書きや太字見出し | **L3** | 文間・段落・構成レベルの結束性 |
| `〜することができる` / `〜を行う` 等の冗長表現・同語反復（重複表現）・言い換えによる水増し・過剰な否定対比（`単なるAではなくB`）・不要な前置き・愛想・定型結び | **L4** | 情報量に対する表現コストの無駄 |
| 敬体/常体の混在・`〜させていただく`過剰・親しい相手への硬すぎる敬語・取引先へのクッション不足・読者の専門度とのズレ | **P1** | 読者・場面・対人距離との適合 |

### 3-4. ジャンル別の補正ポリシー

同じ表現でもジャンルによって「読みやすさへの影響」が変わります。ルールベースとLLM Judgeの双方でジャンル前提を渡します。

| ジャンル | 許容する特徴（不当に減点しない） | 特に厳しく見る特徴 |
|---|---|---|
| **技術文書 (`tech`)** | 専門用語の反復（用語統一）、短く揃った文長、自然な無生物主語（「本APIはJSONを返す」）、構造化された箇条書き | 主述のねじれ、修飾の曖昧さ、名詞詰め込み、曖昧比喩、回りくどい可能表現、条件や前提の抜け |
| **業務メール (`business_email`)** | 定型的な挨拶（簡潔な範囲）、丁寧な敬体 | 結論の遠さ、冗長なクッション・`させていただく`連発、不要な見出し・太字、依頼時の配慮不足（P1） |
| **日常・チャット (`casual`)** | 主語の自然な省略、くだけた口語、短い体言止め | ビジネス調の硬直（P1）、不要な前置き・箇条書き、翻訳調 |
| **エッセイ・記事 (`essay`)** | 意図的な比喩や緩急（意味が通る範囲） | ありきたりなAI比喩、単調な文末連続、一般論の言い換え水増し、教訓的な定型結び |

---

## 4. ハイブリッド計測設計（ルールベース ＋ LLM-as-a-Judge ＋ 人手検証）

### 4-1. 役割分担の基本方針

* **`yomiyasu` ベンダー同梱＋薄いアダプタ層（MIT帰属）**：[nanaism/yomiyasu](https://github.com/nanaism/yomiyasu)（v3.4.1, MIT License）の `yomiyasu_lint.py` / `yomiyasu_diff.py` / `markdown_visibility.py` と `references/lists/` を `src/aislop_eval/vendor/yomiyasu/` に**無改変で同梱**し、`core/yomiyasu_adapter.py` でルール選別・ジャンル変換・L1〜L4 へのマッピングを行う。`yomiyasu` 独自の点数計算は使わず、見直し候補（`findings`）と推敲前後の意味変化リスク（`diff`）だけを受け取る。
* **`SudachiPy`（形態素・構文表層解析）**：正規表現ベースの `yomiyasu` では取りにくい**1文の絶対長・読点なし長節・`名詞+の`連鎖・複合名詞連続・サ変名詞密度・格助詞重複・漢字比率・文末連続**を [ja_nlp.py](file:///c:/work/aislope-eval/src/aislop_eval/core/ja_nlp.py) で高精度に計測する。
* **係り受け解析（GiNZA / spaCy 等）は現時点では導入しない**：モデルサイズ・実行速度・環境依存のコストが大きく、日本語の主述ねじれや修飾曖昧性は係り受け解析器自体の誤解析も多いため。構文の意味的なねじれ・曖昧さは **LLM-as-a-Judge** に委ねる方が精度・保守性ともに高い。
* **ルール違反数＝そのまま確定減点にしない**：文脈上やむを得ない専門用語や長い固有名詞での誤検知を抑えるため、ルールベースは「候補検出＋軽量スコア」、最終的な文脈判断はハイブリッド（LLM Judge併用）または人手確認で確定する。

### 4-2. 現行コードベース資産の棚卸しとマッピング

既存の `src/aislop_eval/` の実装は以下のように再配置・拡張できます。

| 軸 | 現行実装から再利用できる要素 | 新設・強化が必要な要素 |
|---|---|---|
| **L1：語句・表記** | [lexicon.py](file:///c:/work/aislope-eval/src/aislop_eval/core/lexicon.py) の `ja_vague_metaphor`, `ja_excess_vocab`, `ja_pronoun_you_they`、[ja_nlp.py](file:///c:/work/aislope-eval/src/aislop_eval/core/ja_nlp.py) の `long_kanji_compound_count` | 漢字比率（過度な漢字密集）、表記揺れ候補の検出、直訳表現・造語パターンの拡充、LLM Judge での文脈上の語句明瞭性判定 |
| **L2：文構造** | [lexicon.py](file:///c:/work/aislope-eval/src/aislop_eval/core/lexicon.py) の `ja_inanimate_enable`、[ja_nlp.py](file:///c:/work/aislope-eval/src/aislop_eval/core/ja_nlp.py) の `noun_no_chain_count`, `sahen_noun_per_1k`, `doubled_particle_count`, `max_same_ending_streak`, `comma_per_100_chars` | **1文の絶対長（例：100〜120字超の過長文）**、読点なしで長すぎる節（例：60字超）、`の`を挟まない複合名詞連続、逆接の連続（`〜が、〜が、`）、二重否定、LLM Judge での主述ねじれ・係り受け曖昧性判定 |
| **L3：つながり・流れ** | [ja_nlp.py](file:///c:/work/aislope-eval/src/aislop_eval/core/ja_nlp.py) の `initial_connective_ratio`、[evaluator.py](file:///c:/work/aislope-eval/src/aislop_eval/core/evaluator.py) の `bold_colon_items`, `genre_inappropriate_heading` | 指示語（これ・それ・その）の出現頻度と文頭偏り、LLM Judge での指示語曖昧性・主語や前提の欠落・論理展開の流れ判定 |
| **L4：簡潔さ** | [lexicon.py](file:///c:/work/aislope-eval/src/aislop_eval/core/lexicon.py) の `ja_redundant_able`, `ja_contrast_template`, `ja_sycophancy`, `ja_meta_signpost`, `ja_abstract_padding`, `ja_stock_closing`、[evaluator.py](file:///c:/work/aislope-eval/src/aislop_eval/core/evaluator.py) の `high_overlap_pairs` | `textlint` 技術文書系の冗長表現辞書（`〜を行う`, `〜という`, 重複表現「まず最初に」「あらかじめ〜しておく」等）、LLM Judge での不要な言い換え・情報密度判定 |
| **P1：場面適合** | [evaluator.py](file:///c:/work/aislope-eval/src/aislop_eval/core/evaluator.py) の現行 `J3` 全体（敬体/常体混在、`させていただく`、対人距離ズレ、クッション言葉） | `audience` / 対人ジャンル指定時のみスコア算出する条件分岐、読者レベル適合の LLM Judge 観点 |
| **前処理の修正** | [preprocess.py](file:///c:/work/aislope-eval/src/aislop_eval/core/preprocess.py) のコードブロックマスク・文分割 | **箇条書き行内の文も読みやすさ検査の対象に含める**（現行は散文があると箇条書きを `prose_sentences` から除外しているため） |
| **補助診断へ移動** | [evaluator.py](file:///c:/work/aislope-eval/src/aislop_eval/core/evaluator.py) の `sent_len_cv`, `para_sent_cv`, `mattr`, `em_dash_count`、[diversity.py](file:///c:/work/aislope-eval/src/aislop_eval/core/diversity.py) の `U4` | 主スコアの減点対象から外し、`diagnostic_signals` として参考表示 |

### 4-3. LLM-as-a-Judge のバイアス対策（[judge.py](file:///c:/work/aislope-eval/src/aislop_eval/llm/judge.py) の拡張）
既存のバイアス対策（長さ・見出し・太字で加点しない、ペア比較時の A/B 順序入れ替え：[Zheng et al., NeurIPS 2023](https://arxiv.org/abs/2306.05685)）に加え、日本語の読みやすさ評価特有のバイアスを明示的に抑制します。

1. **漢字・専門語バイアスの抑制**：技術文書で必要な専門用語や漢字熟語が多いだけで L1 を不当に減点しない（[LREC 2026 日本語平易化評価](https://lrec.elra.info/lrec2026-main-085) の知見）。
2. **「直しすぎ」の抑制**：文脈上自然で一読して意味が取れる表現まで、好みの問題で減点しない。
3. **根拠抜粋（`excerpt`）と境界ルールの強制**：減点時は必ず該当箇所を本文から引用させ、同一箇所の複数軸への二重計上を禁止する。
4. **推敲ペア比較（Before/After）時の意味保持ゲート**：原文と推敲文の両方を渡し、読みやすさ判定の前に「主張・重み付け・断定度・必須条件の保持、情報の無断追加なし」を検証する。

### 4-4. 妥当性検証プロトコル（人手評価とのすり合わせ）
ルールやLLM採点を本運用する前に、小規模な人手検証で設計の妥当性を確かめます（[van der Lee et al., INLG 2019](https://aclanthology.org/W19-8643/) のベストプラクティスに準拠）。

1. **検証セットの作成**：技術解説・仕様説明を中心に、業務メール・日常文を含む **20〜30本** のモデル出力（および `yomiyasu` 等による推敲前後ペア）を用意する。
2. **ブラインド人手採点**：モデル名を隠した状態で、日本語ネイティブ（2〜3名）が「総合的な読みやすさ」「気になった箇所への線引き」「L1〜L4（＋該当時はP1）の0〜2点」を独立採点する（既存の [human_sheet.py](file:///c:/work/aislope-eval/src/aislop_eval/reporting/human_sheet.py) を新軸に対応させて使用）。
3. **確認する3つの検証項目**：
   * **網羅性と重複**：人間が「読みづらい」と線を引いた箇所が、L1〜L4 に漏れなく・迷わず分類できるか。
   * **評価者間一致度**：どの軸・どの事例で人の判断が割れるか（割れる箇所はルーブリックに具体例を追記）。
   * **自動評価との相関**：ルールベース単独 vs ハイブリッド（ルール＋LLM Judge）と人手評価の一致度を確認し、過敏すぎるルールや閾値を調整する。

---

## 5. コア実装への移行ロードマップ

本ドキュメントの設計で合意できた後、以下の順で実装を進めます。

1. **Phase 1（本段階）：評価体系・ドキュメント合意**
   * 本ドキュメント（`readability_evaluation_guide.md`）の軸定義・境界ルール・ジャンル補正を確定する。
2. **Phase 2：前処理・ローカル特徴量・コア評価器の刷新**
   * `preprocess.py`：箇条書き内の文も検査可能にする。
   * `ja_nlp.py` / `lexicon.py`：1文長・読点間隔・複合名詞連続・逆接連続・二重否定・漢字率・`textlint` 冗長表現・翻訳調パターンを追加する。
   * `evaluator.py` / `models.py`：評価軸を `L1〜L4`（＋条件付き `P1`）と `diagnostic_signals`（AI文体傾向・`U4`）へ再構成し、ジャンル別補正を導入する。
3. **Phase 3：LLM-as-a-Judge・推敲ペア比較・人手採点シート更新**
   * `judge.py`：`L1〜L4`（＋`P1`）ルーブリック、漢字・専門語バイアス対策、および推敲前後比較用の「意味保持ゲート」を実装する。
   * `reporting/human_sheet.py`・`terminal.py`・`markdown.py` を新評価体系へ合わせる。
4. **Phase 4：データセット・リーダーボード・Web UI・README 刷新と人手検証**
   * 技術文書・仕様書や推敲比較向けタスクをデータセットに追加し、リーダーボード・NiceGUI ダッシュボード・`README.md` を新方針に揃える。
   * 20〜30本のサンプルで人手評価との一致度を確認し、閾値をチューニングする。

---

## 6. 参考文献・一次資料

* **多層読解モデル・自動読みやすさ評価（ARA）**
  * Graesser, A. C., & McNamara, D. S. (2011). *Computational Analyses of Multilevel Discourse Comprehension*. Topics in Cognitive Science, 3(2), 371–398. https://doi.org/10.1111/j.1756-8765.2010.01081.x
  * Graesser, A. C., McNamara, D. S., & Kulikowich, J. M. (2011). *Coh-Metrix: Providing Multilevel Analyses of Text Characteristics*. Educational Researcher, 40(5), 223–234. https://doi.org/10.3102/0013189X11413260
  * Collins-Thompson, K. (2014). *Computational Assessment of Text Readability: A Survey of Current and Future Research*. ITL - International Journal of Applied Linguistics, 165(2), 97–135.
  * Vajjala, S. (2022). *Trends, Limitations and Open Challenges in Automatic Readability Assessment Research*. LREC 2022. https://aclanthology.org/2022.lrec-1.574/
  * Langer, I., Schulz von Thun, F., & Tausch, R. (1974). *Verständlichkeit in Schule, Verwaltung, Politik und Wissenschaft*（ハンブルク分かりやすさモデル）.
* **国際標準・実務ライティング基準・推敲ツール**
  * ISO 24495-1:2023 *Plain language — Part 1: Governing principles and guidelines*: https://www.iso.org/standard/78907.html
  * ISO 5060:2024 *Translation services — Evaluation of translation output — General guidance* / MQM (Multidimensional Quality Metrics)
  * Google Technical Writing: https://developers.google.com/tech-writing/one
  * yomiyasu（日本語推敲用 Agent Skill）: https://github.com/nanaism/yomiyasu
  * textlint 日本語技術文書向けルールセット: https://github.com/textlint-ja/textlint-rule-preset-ja-technical-writing
* **日本語の読みやすさ・平易化・自然さ・語用論**
  * 建石由佳・小野芳彦・山田尚勇 (1988). 「日本文の読みやすさの評価式」情報処理学会研究報告.
  * jReadability（李在鎬・長谷部陽一郎）: https://jreadability.net/sys/q_and_a?lang=ja
  * JADOS (LREC 2024) *A Document-Level Text Simplification Dataset for Japanese*: https://aclanthology.org/2024.lrec-main.41/
  * *Evaluation of Document-Level Text Simplification in Japanese* (LREC 2026): https://lrec.elra.info/lrec2026-main-085
  * Preferred Networks「日本語の自然さを測る評価手法の検証」: https://www.preferred.jp/ja/blog/tech/llm-as-a-judge-for-japanese
  * Zaitsu et al. (PLOS ONE 2025): https://doi.org/10.1371/journal.pone.0335369
  * 三浦・久保山 (人工知能学会 2026): https://doi.org/10.11517/pjsai.JSAI2026.0_5YinA18
  * Gao et al. (PLOS ONE 2026): https://doi.org/10.1371/journal.pone.0338524
  * Chen, Yue, & Davidge (2025): https://doi.org/10.1007/s44217-025-00920-w
  * Takamatsu et al. (GeBNLP 2026): https://aclanthology.org/2026.gebnlp-1.7/
* **LLM評価・AI Slop・人手評価方法論**
  * Howcroft et al. (INLG 2020) *Twenty Years of Confusion in Human Evaluation*: https://aclanthology.org/2020.inlg-1.23/
  * van der Lee et al. (INLG 2019) *Best practices for the human evaluation of automatically generated text*: https://aclanthology.org/W19-8643/
  * Zheng et al. (NeurIPS 2023) *Judging LLM-as-a-Judge*: https://arxiv.org/abs/2306.05685
  * Shaib et al. (2025) *Measuring AI “Slop” in Text*: https://arxiv.org/abs/2509.19163
  * Reinhart et al. (PNAS 2025) *Do LLMs write like humans?*: https://doi.org/10.1073/pnas.2422455122
  * SlopBench (2026): https://arxiv.org/abs/2609.33905
