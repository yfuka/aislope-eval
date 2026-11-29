# 日本語ネイティブにとっての「読みやすさ」評価ガイド・設計書

本ドキュメントは、本リポジトリの新方針である**「文法としては誤っていないのに、ネイティブが読むとわかりづらい・よみづらい文章を評価する」**ための評価体系・学術的根拠・計測設計をまとめたものです。

既存の「AIっぽさ（AI Slop）」中心の評価ガイド（[ai_likeness_evaluation_guide.md](./ai_likeness_evaluation_guide.md)）から主目標を再定義し、今後のコア実装・ベンチマーク・UI刷新の設計基準とします。

---

## 0. 目的とスコープ

### 目指すもの
LLMが生成した文章（または推敲プロンプト・Agent Skillで修正した文章）について、**日本語ネイティブが余計な認知負荷や引っかかり・くどさなく、リズムよく意味を理解できるか**を定量・定性の両面で評価します。

* **最優先対象**：日本語ネイティブ向けの実務**ビジネス文書全般**（企画書・提案書・稟議・報告書・業務メール・顧客案内・FAQ・社内マニュアル）および**技術文書・実務解説**（仕様書・ADR・手順書）
* **英語の扱い**：共通の評価構造と最小限のローカル／LLM判定ロジックで維持
* **主な活用先**：LLMモデル間の日本語実務文章力の比較、プロンプトや推敲Skill（`yomiyasu` 等）の改善効果測定、事後学習前後の検証

### 似ているが別物の評価との違い

| 評価の種類 | 主な問い | 本設計での扱い |
|---|---|---|
| **文法チェック** | 文法ミス・誤字脱字があるか | 前提として問題ないケースを想定（重大な破綻・二重敬語等は L1/L2 で減点） |
| **学習者向け難易度（L2）**<br>例：`jReadability` | 日本語学習者にとって語彙・漢字が難しいか | **別物**。ネイティブ向け実務文書では適切な専門・業務語彙の方が読みやすい |
| **AIっぽさ識別（AI Slop）** | AIが書いたと特徴から見抜けるか | 単語の多様性（MATTR）・複数出力の均質化（U4）は**補助診断に分離**。一方、ビジネス散文でのロボット的な文長均一化や過剰クッションは読み心地に直結するため L2/L4 へ統合 |
| **本評価（ネイティブ読みやすさ）** | **文法は正しいのに、頭に入ってこない・リズムが悪い・言葉遣いがくどい原因がどれだけ少ないか** | **本リポジトリの主目標** |

---

## 1. 評価体系の全体像

評価は **「コア4軸（L1〜L4）」** と **「補助診断シグナル（非減点）」** の 2 枠に絞ります。文字数足切りや前提 Gate（キーワード合否）・独立した P1（場面適合）は評価ノイズになりやすいため廃止し、ビジネス実務で重要な**リズム**（文長・拍数の緩急、読点テンポ、文末連続、文体混在）と**言葉遣い**（バズワード、二重敬語、`〜させていただく`連発、過剰クッション）を L1・L2・L4 に整理統合しています。すべてを1つの総合点に丸めず軸別プロファイルで比較します（重み変更による順位不安定性の知見：[SlopBench, 2026](https://arxiv.org/abs/2609.33905)）。

```mermaid
flowchart TD
    Root["ビジネス・技術文書のネイティブ読みやすさ評価"] --> Core["コア4軸: 認知負荷・リズム・言葉遣い (0.0-2.0点)"]
    Root --> Diag["補助診断シグナル: 主スコアに加減点しない参考値"]

    Core --> L1["L1: 語句・言葉遣いの明瞭さ (語・表記・敬語・バズワード)"]
    Core --> L2["L2: 文構造・リズムの読みやすさ (構文・文長/拍数CV・読点・文体統一)"]
    Core --> L3["L3: つながり・流れ (指示語・接続詞・話題結束・構成)"]
    Core --> L4["L4: 簡潔さ・くどさの排除 (冗長・言い換え・させていただく・過剰クッション)"]

    Diag --> D1["補助統計 (語彙MATTR・文長平均・yomiyasu検出数)"]
    Diag --> D2["複数出力の多様性 (旧U4: 金太郎飴感)"]
    Diag --> D3["推敲時の差分参考チェック (yomiyasu_diff)"]
```

### 1-1. コア4軸（常時評価：各 0.0〜2.0点、高いほど読みやすい）

「文法は正しいのに、わかりづらい・よみづらい・くどい」と感じる原因を、読解時の認知負荷の種類と処理スコープで4軸に分解します。

| 軸ID | 軸名 | 見るスコープ | ネイティブが感じる「つっかかり」の正体 |
|---|---|---|---|
| **L1** | **語句・言葉遣いの明瞭さ**<br>*(Lexical & Wording Clarity)* | 語・表記・言葉遣い | 曖昧比喩・カタカナバズワード乱用・英語直訳語・二重敬語・漢字密集・表記揺れ・非JIS文字により、一読で意味や自然な語感が掴めない。 |
| **L2** | **文構造・リズムの読みやすさ**<br>*(Syntactic Clarity & Rhythm)* | 1文の構文・リズム・文体 | 過長文・名詞詰め込み・モノ主語・逆接連鎖で読み返してしまう。あるいは文長・拍数が機械的に単調、読点が極端に多い/少ない、同一文末の連続、敬体/常体の混在で読み心地が悪い。 |
| **L3** | **つながり・流れ**<br>*(Cohesion & Flow)* | 文間・段落・構成単位 | 1文ずつはわかるのに、「これ・それ」が何を指すか迷う、文頭接続詞が浮いている、話題がブツ切り、不要な太字箇条書きで流れが分断されている。 |
| **L4** | **簡潔さ・くどさの排除**<br>*(Conciseness)* | 表現・情報密度・くどさ | 回りくどい可能表現、言い換え水増し、過剰な否定対比、不要な前置き/締め、さらにビジネス文書特有の`〜させていただく`連発や過剰クッション言葉で要点にたどり着くまで疲れる。 |

### 1-2. 補助診断シグナル（主スコアに加減点しない参考値）
「読みやすさ」と評価方向が一致しない指標や参考チェックは主スコアから切り離し、原因分析やモデル特性把握のための参考データとして別表示します。

* **語彙多様性（MATTR）・各種基礎統計**：文長平均、語彙多様性（MATTR）、`yomiyasu` 候補総数など。
  * *補足*：文長・拍数の変動係数（CV）は、ビジネス文書・業務メール・エッセイ等では単調リズムの指標として L2 に組み込む一方、定型表現や短い文の連続が読みやすさに寄与する技術文書（`tech`）では減点免除としています。
* **複数出力の多様性（旧 U4）**：同一課題への複数生成や異課題間の類似度・金太郎飴感。1本の読みやすさとは独立したモデル特性として維持。
* **推敲時の差分参考チェック**：`compare --revision` 等で原文と推敲文を比較する際の `yomiyasu_diff` 差分情報（主スコアや合否 Gate には影響させない参考情報）。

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

### 3-1. コア4軸の採点基準

| 軸 | **2点：読みやすい（問題なし）** | **1点：やや読みづらい（一部引っかかる）** | **0点：読みづらい（理解に負担が大きい）** |
|---|---|---|---|
| **L1：語句・言葉遣いの明瞭さ** | 語句の意味が直感的に分かり、敬語・ビジネス語彙・漢字のバランスも自然で引っかからない。 | 曖昧な比喩・バズワード乱用・不自然な直訳語・二重敬語・表記揺れ・過度な漢字連続が一部ある。 | 曖昧な比喩（「ズレを溶かす」等）やカタカナバズワード連発・二重敬語・漢字詰め込みが多く、意味を言い換えながら読む必要がある。 |
| **L2：文構造・リズムの読みやすさ** | 主語・述語と修飾関係が明確で、1文の長さに自然な緩急があり、読点・文末・文体（敬体/常体）も整っている。 | 長すぎる文、名詞連続（`名詞+の`・複合名詞）、モノ主語、読点の過不足、単調な文長・文末連続、文体混在が一部ある。 | 主述のねじれ、過長文、名詞詰め込み、逆接連鎖、機械的に均一なリズム、敬体/常体の不自然な混在が目立つ。 |
| **L3：つながり・流れ** | 指示語や接続詞が明確で、文・段落の論理展開や見出し・箇条書きの使い方が流れを助けている。 | 指示語の参照先がやや曖昧、文頭接続詞が多すぎる、または箇条書きや段落分けがやや不自然で流れが途切れる。 | 指示語不明・必要な主語や前提の欠落・話題の断絶・不要な太字箇条書きの乱用により、話の筋を追いにくい。 |
| **L4：簡潔さ・くどさの排除** | 無駄な前置き・言い換え水増し・回りくどい言い回し・過剰クッションがなく、過不足ない長さで要点が伝わる。 | 「〜することが可能」等の回りくどい表現、`〜させていただく`反復、過剰なクッション言葉、不要な前置き・締めが少しある。 | 同じ内容の言い換え水増し、`〜させていただく`連発、過剰な愛想・クッション・回りくどい表現が多く、結論までが遠くて疲れる。 |

### 3-2. 「文法は正しいのに読みづらい」具体例（Before / After）

| 軸 | 読みづらい例（文法は正しい） | 読みやすい改善例 | 負荷の原因 |
|---|---|---|---|
| **L1** | 関係者間の認識のズレを溶かし、アジェンダとスキームの解像度を上げる。/ 部長がおっしゃられました資料を拝見させていただきました。 | 関係者どうしの認識の違いを減らし、進行と仕組みを具体化する。/ 部長がおっしゃった資料を拝見しました。 | 曖昧比喩・バズワード乱用・二重敬語による引っかかり |
| **L2** | ユーザーによる設定変更時の権限確認処理の実行を可能にします。/ 各文45字で「〜します。」が6連発＋途中で常体が混在。 | ユーザーが設定を変更するときに、権限を確認できます。/ 要点を短文で言い切り、敬体を統一して長短のメリハリを付ける。 | 名詞連打・モノ主語・単調リズム・文体混在による負荷 |
| **L3** | ログ出力を非同期化しました。また、キャッシュも導入しました。これにより処理が安定します。さらに、監視も追加しました。 | ログ出力を非同期化し、キャッシュも導入したことで、処理が安定しました。あわせて監視も追加しています。 | 接続詞の機械的連発と「これ」の指示先のぼやけ |
| **L4** | 大変恐れ入りますが、本資料を事前に共有させていただき、ご確認のほどよろしくお願いいたします。単なる時短ではなく、業務変革の第一歩です。 | 本資料を事前に共有します。ご確認をお願いします。手作業の集計を自動化できます。 | `させていただく`連発・過剰クッション・否定対比によるくどさ |

### 3-3. 二重減点を防ぐための境界ルール

同じ箇所を複数軸で重複減点しないよう、迷いやすい現象の帰属先を固定します（旧 P1 軸の要素のうち、文体混在は L2、二重敬語は L1、`〜させていただく`・過剰クッションは L4 に吸収しました）。

| 現象 | 帰属先 | 理由 |
|---|---|---|
| 曖昧な比喩・不自然な造語・直訳単語・カタカナバズワード乱用（2語以上）・二重敬語・漢字率の過剰・表記揺れ・非JIS文字 | **L1** | 語句・言葉遣い・表記レベルの変換／視認負荷 |
| 長すぎる1文・主述のねじれ・モノ主語構文・`名詞+の`や複合名詞連続・サ変名詞過多・格助詞重複・逆接連続・二重否定・**文長/拍数CVの単調さ（非tech）**・**読点過不足**・同一文末連続・**敬体/常体の混在** | **L2** | 1文の構文解析負荷・文のリズムと文体統一 |
| 指示語（これ・それ）の曖昧さ・段落頭孤立指示語・必要な主語や前提の欠落・文頭接続詞の過剰・隣接文の話題断絶・流れを分断する太字箇条書きや見出し | **L3** | 文間・段落・構成レベルの結束性 |
| `〜することができる` / `〜を行う` 等の冗長表現・言い換え水増し（隣接/非隣接）・過剰な否定対比・不要な前置き/愛想/定型結び・**`〜させていただく`連発（2回以上）**・**過剰ビジネスクッション（2回以上）** | **L4** | 情報量に対する表現コストとくどさ |

### 3-4. ジャンル別の補正ポリシー

同じ表現でもジャンルによって「読みやすさへの影響」が変わります。ルールベースとLLM Judgeの双方でジャンル前提を渡します。

| ジャンル | 許容する特徴（不当に減点しない） | 特に厳しく見る特徴 |
|---|---|---|
| **ビジネス文書 (`business`)** | 適度な見出し・箇条書き、業務上必要な固有名詞・数値、単発のビジネス語彙・クッション | カタカナバズワード連発、曖昧比喩、二重敬語、単調なロボットリズム（文長/拍数CV）、敬体/常体混在、太字箇条書き乱用、`させていただく`連発・過剰クッション |
| **業務メール (`business_email`)** | 簡潔な挨拶・結語、丁寧な敬体（単発のクッション） | 結論の遠さ、過長な1文、二重敬語、`させていただく`連発・過剰クッション、不要な見出し・太字箇条書き、文体混在 |
| **技術文書 (`tech`)** | 専門用語の反復（用語統一）、短く揃った文長（文長/拍数CV免除）、自然な無生物主語（「本APIはJSONを返す」）、構造化された箇条書き、専門カタカナ語 | 主述のねじれ、過長文・読点なし長節、名詞詰め込み、曖昧比喩、回りくどい可能表現、条件や前提の抜け |
| **日常・チャット (`casual`)** | 主語の自然な省略、くだけた口語、短い体言止め | 過剰なビジネス調・クッション、不要な前置き・箇条書き、翻訳調 |
| **エッセイ・記事 (`essay`)** | 意図的な比喩や緩急（意味が通る範囲） | ありきたりなAI比喩、単調な文長・文末連続、一般論の言い換え水増し、教訓的な定型結び |

---

## 4. ハイブリッド計測設計（ルールベース ＋ LLM-as-a-Judge ＋ 人手検証）

### 4-1. 役割分担と採点式（モデル非依存ローカル主軸・単一 MQM 方式）

* **採点式は仮定を最小化した単一の MQM エラー密度式（日英・L1〜L4 共通）**：
  * **指摘の重みは 3 段階の整数のみ**：`high = 3`（重大）、`warning = 2`（中）、`info = 1`（軽微）
  * **画面に表示される指摘（`findings`）だけから算出**し、裏での隠し減点や個別のマジック重み・複雑な逓減定数は持たない（指摘 0 件なら必ず `2.00` 点）。
  * **計算式（全軸共通）**：
    $$\text{unit} = \max(\text{文字数} / 500,\; 1.0), \quad \text{score} = \max\!\left(0.0,\; 2.0 - 0.1 \times \frac{\sum_{f \in \text{軸}} w(f)}{\text{unit}}\right)$$
    * 500字以下は `unit = 1.0`（`high: -0.30` / `warning: -0.20` / `info: -0.10`）、500字超は 500字あたりの密度へ線形正規化。
    * 判定：`good >= 1.50` / `warn >= 0.80` / `bad < 0.80`。
* **モデル非依存のローカル計測を主軸（既定・\$0・完全再現）とする**：
  * **`yomiyasu` ベンダー同梱＋薄いアダプタ層（MIT帰属）**：[nanaism/yomiyasu](https://github.com/nanaism/yomiyasu)（v3.4.1, MIT License）の `yomiyasu_lint.py` / `yomiyasu_diff.py` と辞書を無改変同梱し、表層の AI クセ・曖昧比喩・翻訳調・冗長前置き・不要装飾を 3 段階重大度付きの指摘として L1〜L4 へマッピングする。
  * **`SudachiPy`（形態素・構文・文書統計解析）**：正規表現ベースの `yomiyasu` では取りにくい **非JIS/文字化け漢字・同一文書内の表記揺れ（L1）、1文長・読点なし長節・`名詞+の`連鎖・複合名詞・格助詞重複・逆接連続・文末連続・文体混在（L2）、隣接文の話題断絶率・段落頭孤立指示語・文頭接続詞/指示語率（L3）、非隣接を含む全文ペアの言い換え水増し（L4）** を [ja_nlp.py](file:///c:/work/aislope-eval/src/aislop_eval/core/ja_nlp.py) / [evaluator.py](file:///c:/work/aislope-eval/src/aislop_eval/core/evaluator.py) で決定的に計測する。
  * **係り受け解析（GiNZA / spaCy 等）は導入しない**：モデルサイズ・速度・誤解析コストの観点から見送り。
* **LLM-as-a-Judge は「最低限の意味的欠陥チェック」に限定（任意オプション）**：
  * 既定のベンチマーク実行では Judge をオフ（完全ローカル・追加課金ゼロ）とする。
  * Judge を併用する場合も、L1〜L4 の全体採点を Judge へ丸投げせず、**ルールでは原理的に測れない意味的欠陥（辞書外の文脈誤用・主述のねじれ・意味的な係り受け曖昧さ・参照先不明の指示語・暗黙前提の欠落）だけ**を最大 5 件の根拠抜粋（`excerpt`）付きで抽出させ、ローカルスコアからの上限付き減点補正（`minor: -0.15` / `major: -0.35`、1軸最大 `-0.60`）にとどめる。問題がなければローカルスコアをそのまま維持する。

### 4-2. 実装済みモジュールと役割マッピング

| 軸 | 主な実装モジュール | 主な検出・計測項目 |
|---|---|---|
| **L1：語句・言葉遣い** | [yomiyasu_adapter.py](file:///c:/work/aislope-eval/src/aislop_eval/core/yomiyasu_adapter.py), [lexicon.py](file:///c:/work/aislope-eval/src/aislop_eval/core/lexicon.py), [ja_nlp.py](file:///c:/work/aislope-eval/src/aislop_eval/core/ja_nlp.py) | 曖昧比喩、翻訳調、`ja_biz_buzzword`（非techで2語以上）、`ja_double_honorific`（二重敬語）、非JIS/文字化け漢字、同一文書内の表記揺れ、冗長英語併記、見出し日英混在、長大漢語、過度な漢字率 |
| **L2：文構造・リズム** | [yomiyasu_adapter.py](file:///c:/work/aislope-eval/src/aislop_eval/core/yomiyasu_adapter.py), [ja_nlp.py](file:///c:/work/aislope-eval/src/aislop_eval/core/ja_nlp.py), [evaluator.py](file:///c:/work/aislope-eval/src/aislop_eval/core/evaluator.py) | 1文長（100/130字超＋平均文長・準長文連続負荷）、読点なし長節、`名詞+の`連鎖、複合名詞連続、モノ主語、サ変名詞過多、格助詞重複、逆接連続、二重否定、同一文末連続、**文長・拍数CV単調リズム（非tech）**、**読点過不足**、**敬体/常体混在** |
| **L3：つながり・流れ** | [yomiyasu_adapter.py](file:///c:/work/aislope-eval/src/aislop_eval/core/yomiyasu_adapter.py), [ja_nlp.py](file:///c:/work/aislope-eval/src/aislop_eval/core/ja_nlp.py), [evaluator.py](file:///c:/work/aislope-eval/src/aislop_eval/core/evaluator.py) | 文頭接続詞率、文頭指示語率、段落頭孤立指示語、隣接文間の話題断絶率、過剰な太字ラベル箇条書き、メールでの不要見出し・記号過多 |
| **L4：簡潔さ・くどさ** | [yomiyasu_adapter.py](file:///c:/work/aislope-eval/src/aislop_eval/core/yomiyasu_adapter.py), [lexicon.py](file:///c:/work/aislope-eval/src/aislop_eval/core/lexicon.py), [evaluator.py](file:///c:/work/aislope-eval/src/aislop_eval/core/evaluator.py) | 冗長可能表現・重複表現、隣接・非隣接の言い換え水増し、過剰な否定対比、愛想・前置き・定型結び、**`〜させていただく`連発（2回以上）**、**過剰ビジネスクッション（2回以上）** |
| **前処理・補助診断** | [preprocess.py](file:///c:/work/aislope-eval/src/aislop_eval/core/preprocess.py), [diversity.py](file:///c:/work/aislope-eval/src/aislop_eval/core/diversity.py) | 文書全体の Markdown コードフェンス解除、コードブロックマスク、箇条書き内文の検査対象化、語彙多様性（MATTR）・複数出力多様性（U4）・`yomiyasu_diff` 差分チェック |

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

## 5. 実装状況・運用チェックリスト

1. **コア評価器（完了）**：`preprocess.py` / `yomiyasu_adapter.py` / `lexicon.py` / `ja_nlp.py` / `evaluator.py` により、モデル非依存の純粋 `L1〜L4`（リズム・ビジネス言葉遣い込み）と補助診断（`MATTR`・`U4`・`yomiyasu_diff`）を実装済み。
2. **最小限 LLM Judge（完了・任意オプション）**：`judge.py` で根拠抜粋付きの上限付き意味欠陥減点（`minor: -0.15` / `major: -0.35`、1軸最大 `-0.60`）と順序入替ペア判定を実装済み。
3. **データセット・スイート・UI（完了）**：ビジネス文書主軸の `ja-biz-24` / `ja-biz-quick-6` / `ja-biz-revision-12` / `ja-biz-revision-quick-6` と技術文書向けの `ja-tech-*` / `en-tech-12`、OpenRouter スイート（`openrouter-calibration` / `openrouter-frontier` / `openrouter-cost` / `openrouter-tech`）、CLI・NiceGUI Web ダッシュボードを整備済み。
4. **継続的な人手キャリブレーション**：`aislop-eval sheet` / スイート出力の `human_eval_sheet.md` を用い、実務サンプルの人手評価と照合しながら閾値・重みを継続調整する。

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
