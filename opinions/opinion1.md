# **AI slop・日本語文章品質の先行研究と評価体系**

2026年11月28日時点の公開論文、ベンチマーク、実装、推敲ツールを対象に整理しました。

結論として、既存研究を組み合わせれば、日本語のAI slopを多面的に評価する体系は構築できます。ただし、英語圏のSlop Scoreを日本語に移植するだけでは不十分です。日本語固有の構文、機能語、語用論、翻訳調などを独立して評価する必要があります。

以下では、先行研究で実際に使われた評価方法と、それを踏まえた新しい評価方法の提案を区別します。

## **1. そもそも何を評価するのか**

AI slopに関する研究は、評価目的によって4種類に分かれます。

| 研究領域                    | 評価対象          | 代表例                   |
| ----------------------- | ------------- | --------------------- |
| AI Slop Detection       | AI特有の望ましくない表現 | SlopBench、Antislop    |
| AI Authorship Detection | AIが書いた文章かどうか  | Zaitsuらの文体計量研究        |
| Writing Quality         | 文章の自然さ・品質・表現力 | PFN、pfgen-bench       |
| Humanization            | AI生成文の推敲・改善   | yomiyasu、humanizer-jp |

この区別は重要です。AI生成文だと識別できることと、人間にとって読みにくいことは同じではありません。

評価目的を整理するための概念図。実測によるモデルの分布ではない。

Shaibらの *Measuring AI “Slop” in Text*（2025）は、専門家への聞き取りからAI slopを情報品質、文体品質などの複数の観点に分類しています。AI slopに合意された単一の定義がないことも指摘しています。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



本整理でも、AIらしさ・文章品質・表現力を分離する方針を採用します。

## **2. 評価観点：言語共通のもの**

ここでいう言語共通とは、英語、日本語、中国語などに共通して適用できる評価概念を指します。具体的な辞書や判定方法まで共通化できるという意味ではありません。

### **2.1 語彙・構文・文体**

| ID  | 評価観点      | 評価方法                | 依拠する研究                     |
| --- | --------- | ------------------- | -------------------------- |
| C01 | 過剰頻出語彙    | 人間のコーパスとの語彙出現率の比    | Antislop、EQ-Bench          |
| C02 | 頻出フレーズ    | n-gramの過剰出現率        | Antislop、林・相澤              |
| C03 | 定型構文      | 品詞列・構文テンプレートの出現率    | Shaibら（2024）               |
| C04 | 語彙の多様性    | MATTR、MTLD、語彙エントロピー | 言語多様性研究、Antislop           |
| C05 | 文章内の反復    | 重複n-gram、反復表現の比率    | Measuring AI Slop          |
| C06 | 文章間の反復    | 同一課題の複数出力間の類似度      | SlopBench、林・相澤             |
| C07 | 書き出しの画一性  | 導入文のパターン重複率         | SlopBench                  |
| C08 | 結論の画一性    | 定型的な締めくくりの出現率       | AI Text Slop               |
| C09 | 文・段落のリズム  | 文長の変動係数、burstiness  | Rhythmic Fingerprints      |
| C10 | ジャンル適合性   | ジャンル別の文体分布との比較      | Do LLMs write like humans? |
| C11 | 装飾・書式への依存 | 見出し、太字、箇条書きの密度      | AI Text Slop、yomiyasu      |
| C12 | 文体の均質化    | 複数課題・ジャンル間の文体分布の距離  | 言語多様性研究、SlopBench          |

根拠となる主要研究は、Antislop、構文テンプレート研究、PNASの文体変異研究、Nature Human Behaviourの言語多様性研究です。

[image](https://www.google.com/s2/favicons?domain=https://proceedings.iclr.cc\&sz=32)

proceedings.iclr.cc+3



### **2.2 意味・情報品質・語用論**

単なる頻出語の分析では測れない部分です。特に、流暢なのに中身が薄い文章を評価するために必要です。

| ID  | 評価観点      | 評価方法                | 依拠する研究・事例                      |
| --- | --------- | ------------------- | ------------------------------ |
| C13 | 意味的冗長性    | 同一内容を言い換えた文の割合      | Measuring AI Slop、humanizer-jp |
| C14 | 情報密度      | 単位文字数・単語数当たりの有効な命題数 | Measuring AI Slop              |
| C15 | 関連性       | 質問・課題に寄与する情報の割合     | Measuring AI Slop              |
| C16 | 具体性       | 抽象的な主張と具体的な説明の比率    | Measuring AI Slopを基にした提案       |
| C17 | 談話の一貫性    | 文・段落間の論理関係の評価       | Measuring AI Slop              |
| C18 | 不要な前置き    | 削除しても内容が変わらない導入の割合  | SlopBench、yomiyasu             |
| C19 | 過剰な同調・称賛  | 文脈上不要な肯定や共感の出現率     | AI Text Slop、Measuring AI Slop |
| C20 | 語調・対人距離   | 読者・目的に応じた適切さの人手評価   | Measuring AI Slop、PFN          |
| C21 | 比喩・修辞の妥当性 | 慣用性、具体性、意味の通りやすさ    | yomiyasuを基にした一般化               |
| C22 | 事実性       | 根拠資料との照合、主張単位の検証    | Measuring AI Slop              |
| C23 | 意味の保持     | 推敲・要約・翻訳前後の意味比較     | yomiyasu                       |
| C24 | 表現の独自性    | 人間による創造性・陳腐さの評価     | 日本語創造性ベンチマーク等                  |

Shaibらの研究では、情報の有用性、情報の品質、文体の品質を分類し、自動評価と専門家による評価を組み合わせています。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



なお、C16、C21などの具体的な定量化手法は本整理での提案です。既存研究で標準化された指標ではありません。

## **3. 評価観点：日本語に特有、または日本語で特に重要なもの**

日本語固有という表現は、他の言語に全く存在しないという意味ではなく、日本語の言語構造に合わせた実装・評価基準が必要なものを指します。

### **3.1 語彙・形態・表記**

| ID  | 評価観点         | 評価方法             | 依拠する研究・事例                      |
| --- | ------------ | ---------------- | ------------------------------ |
| J01 | 日本語固有のAI頻出語  | 形態素単位の出現率・人間との差  | AI Text Slop、Excess Vocabulary |
| J02 | 助詞の選択・頻度     | 「は」「が」「を」「の」等の分布 | Zaitsuら                        |
| J03 | 助動詞・機能語      | 機能語のn-gram分析     | Zaitsuら                        |
| J04 | 品詞連接パターン     | 形態素解析後の品詞n-gram  | Zaitsuら                        |
| J05 | 文節パターン       | 文節構造・連接頻度        | Zaitsuら                        |
| J06 | 漢語・和語・外来語の選択 | 語種別の分布と文脈適合性     | jReadability、yomiyasu          |
| J07 | 漢字・ひらがなの選択   | 文字種の比率、表記揺れ      | 三浦・久保山、humanizer-jp            |
| J08 | 自然な語の共起      | コーパス共起頻度、母語話者評価  | PFNを基にした提案                     |
| J09 | 他言語の語彙の混入    | 中国語・英語等の不適切な混入率  | PFN                            |

### **3.2 構文・翻訳調**

| ID  | 評価観点      | 評価方法             | 依拠する研究・事例       |
| --- | --------- | ---------------- | --------------- |
| J10 | 主述関係      | 主語・述語・意味役割の適合性   | yomiyasu        |
| J11 | 修飾関係      | 係り受け解析と修飾先の曖昧性判定 | yomiyasu        |
| J12 | 主語の省略     | 不要な明示・必要な主語の欠落   | 日本語の言語特性を基にした提案 |
| J13 | 非生物主語     | 不自然な擬人化・使役表現の判定  | yomiyasu        |
| J14 | 名詞化・漢語の連続 | 名詞連接、サ変名詞の使用率    | yomiyasu、文体変異研究 |
| J15 | 英語的な翻訳調   | 直訳的構文・語の組み合わせの判定 | PFN、yomiyasu    |
| J16 | 曖昧な比喩動詞   | 動詞と目的語の意味的な適合性   | yomiyasu        |
| J17 | 指示語の明確性   | 「これ」「それ」「その」の参照先 | yomiyasu        |

### **3.3 文末・リズム・語用論**

| ID  | 評価観点       | 評価方法              | 依拠する研究・事例                 |
| --- | ---------- | ----------------- | ------------------------- |
| J18 | 文末の単調さ     | 文末n-gram、連続同一文末率  | Fingerprints、humanizer-jp |
| J19 | 体言止め       | 出現率とジャンル適合性       | Fingerprints              |
| J20 | 常体・敬体      | 文体の一貫性と切り替えの妥当性   | yomiyasu、PFN              |
| J21 | 敬語・対人関係    | 尊敬語・謙譲語・丁寧語の適切さ   | PFN、日本語語用論                |
| J22 | モーラのリズム    | 拍数による文長・リズム変動     | Fingerprints、Rhythm Lens  |
| J23 | 読点の配置      | 位置・密度・係り受けとの関係    | 三浦・久保山、yomiyasu           |
| J24 | 接続詞の過剰使用   | 「また」「さらに」「一方」等の密度 | Zaitsuら、humanizer-jp      |
| J25 | 省略・含意・婉曲表現 | 文脈付きの母語話者評価       | 日本語語用論に基づく提案              |
| J26 | オノマトペ・語感   | 文脈適合性、語の選択の自然さ    | 日本語表現力に関する提案              |

日本語の機能語や品詞の分析についてはZaitsuら、文字種や読点については三浦・久保山、モーラや文末については井本氏の研究が直接的な根拠になります。

[image](https://www.google.com/s2/favicons?domain=https://journals.plos.org\&sz=32)

PLOS+2



yomiyasu由来の項目は、実務的な推敲原則を評価観点へ転用したものです。日本語母語話者が実際に不自然と感じる頻度との相関は、別途検証する必要があります。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



### **日本語で評価を追加する意味**

**翻訳調・非生物主語**

問題のある例

この仕組みは、開発者に効率的な作業を行うことを可能にします。

自然な例

この仕組みを使えば、開発者は効率よく作業できます。

**意味的に曖昧な比喩動詞**

問題のある例

設計の解像度を上げ、認識のズレを溶かします。

改善例

設計の詳細を明確にし、関係者間の認識の違いを減らします。

**文末・主語の反復**

問題のある例

私は資料を読みました。私は内容を確認しました。私は修正案を作成しました。

自然な例

資料の内容を確認し、修正案を作成しました。

**文脈に不適切な敬語**

問題のある例（友人への返信）

ご体調が優れないとのこと、心よりお見舞い申し上げます。

自然な例

大丈夫？ 無理しないでね。

これらは説明用に作成した例文であり、実際のモデル出力や既存ベンチマークの収録問題ではありません。

英語圏の頻出語辞書だけでは、このような日本語の不自然さを十分に検出できません。

## **4. 具体的な評価方法と実装**

評価方法は、大きく5種類に分けられます。単一の方法ですべてを評価することは難しいため、組み合わせて使用します。

**ルールベース評価**

正規表現・辞書・静的解析

頻出語彙、定型句、装飾、文末、読点を検出。安価で再現性が高い。

**コーパス統計評価**

人間とAIの言語特徴の比較

語彙分布、構文、リズム、文字種、文体の均質化を定量化する。

**自然言語処理による評価**

形態素解析・係り受け解析・埋め込み

助詞、主述関係、構文、共起、意味的冗長性などを分析する。

**LLM-as-a-Judge**

評価基準を与えたAIによる判定

自然さ、情報密度、語用論、比喩、意味の保持を評価する。ただし評価モデル自身の文体の好みに注意が必要。

**人間による盲検評価**

母語話者・専門家による評価

自動評価の妥当性を検証し、人間が実際に感じる違和感や表現力を測る。

### **4.1 過剰頻出語彙の計測**

**依拠：Antislop、Excess Vocabulary、林・相澤**

ある語彙やフレーズが、人間の文章よりAIの文章でどれほど頻繁に使われているかを測ります。

\\[ R(w)=\frac{P\_{\mathrm{AI}}(w)+\epsilon} {P\_{\mathrm{human}}(w)+\epsilon} \\]

- \\(R(w)\\)：語彙の過剰出現比
- \\(P(w)\\)：その語彙の出現率
- \\(\epsilon\\)：ゼロ除算などを防ぐ平滑化項

### **過剰出現率の計算例**

仮想コーパス10,000文書当たりの出現文書数

人間の文章

**8件**

AIの文章

**40件**

過剰出現比（平滑化なし）

# **5.00倍**

出現率の差

# **0.32pt**

説明用の計算例。実際には信頼区間、最低出現件数、多重検定補正を併用する。

井本氏の後続研究では、単語の総出現数だけでなく、出現した文書数を使う分析に修正し、多重検定補正やブートストラップ信頼区間を導入しています。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



### **4.2 リズムの計測**

**依拠：Rhythmic Fingerprints、Rhythm Lens、humanizer-jp**

文の長さの平均だけでなく、文ごとの長さの変動を評価します。

\\[ CV=\frac{\sigma}{\mu} \\]

\\[ Burstiness=\frac{\sigma-\mu}{\sigma+\mu} \\]

ここで \\(\mu\\) は平均文長、\\(\sigma\\) は文長の標準偏差です。

### **文章リズムの違い**

各文の文字数を比較した仮想例

緩急のある文章

均一な文章

日本語では、文字数に加えてモーラ（拍）数でも評価できます。ただし、CVやBurstinessが高いほど優れた文章というわけではありません。ジャンル別の人間の分布との比較が必要です。

### **4.3 構文テンプレートの計測**

**依拠：Shaibら（EMNLP 2024）、Zaitsuら、yomiyasu**

例えば、表面的な単語が異なっていても、以下は同じ構文です。

> 単なる技術ではなく、未来への架け橋です。
>
> 単なる機能ではなく、組織を変える仕組みです。

品詞列や構文木を使って抽象化すると、単語の置換では回避できない定型構文を検出できます。

Shaibらの研究では、LLMは人間の参照文章よりも構文テンプレートを多用する傾向が観測されています。

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

ACLアントロジー



### **4.4 意味的冗長性と情報密度**

**依拠：Measuring AI Slop、humanizer-jp**

実装方法としては、文章を命題単位に分解し、重複している内容を数える方法が考えられます。

\\[ \text{情報密度}= \frac{\text{重複しない有効な命題数}} {\text{文字数}}\times1000 \\]

\\[ \text{意味的冗長率}= \frac{\text{新しい意味を追加しない命題数}} {\text{全命題数}} \\]

文埋め込みによる類似度、自然言語推論（NLI）、LLMによる命題抽出を組み合わせます。

ただし、強調・説明・文学的反復まで機械的に冗長とみなすべきではありません。また、この計算式は既存研究の考え方を基にした実装案であり、検証済みの標準指標ではありません。

### **4.5 日本語解析に利用するツール**

| ツール                                                                                    | 用途           |
| -------------------------------------------------------------------------------------- | ------------ |
| [MeCab](https://taku910.github.io/mecab/?utm_source=chatgpt.com)・UniDic                | 形態素・品詞・読み・語種 |
| [SudachiPy](https://github.com/WorksApplications/SudachiPy?utm_source=chatgpt.com)     | 語彙・複合語の解析    |
| [GiNZA](https://github.com/megagonlabs/ginza?utm_source=chatgpt.com)                   | 係り受け・主述関係    |
| [Rhythm Lens](https://github.com/kenimo49/rhythm-lens?utm_source=chatgpt.com)          | 日本語文章のリズム    |
| [jReadability関連研究](https://waseda.repo.nii.ac.jp/records/35923?utm_source=chatgpt.com) | 日本語文章の難易度    |
| [yomiyasu](https://github.com/nanaism/yomiyasu?utm_source=chatgpt.com)                 | 不自然な表現の検出・推敲 |
| [BCCWJ](https://clrd.ninjal.ac.jp/bccwj/?utm_source=chatgpt.com)                       | 人間の日本語の参照分布  |

これらはベンチマークそのものではなく、評価基盤として利用する候補です。jReadabilityも本来は日本語学習者向けの文章難易度を評価するものであり、AI slopを直接測るものではありません。

[image](https://www.google.com/s2/favicons?domain=https://waseda.repo.nii.ac.jp\&sz=32)

waseda.repo.nii.ac.jp+2



## **5. ベンチマークの整備状況**

### **5.1 海外のAI slopベンチマーク**

| 研究・ベンチマーク                                                                                   | 評価内容          | 整備状況              | 根拠の種類     |
| ------------------------------------------------------------------------------------------- | ------------- | ----------------- | --------- |
| [EQ-Bench Slop Score](https://eqbench.com/slop-score?utm_source=chatgpt.com)                | 頻出語・定型構文      | 公開ランキング・計測ツール     | 公開ベンチ     |
| [EQ-Bench Creative Writing v3](https://eqbench.com/creative_writing?utm_source=chatgpt.com) | 創作・文体・Slop    | 公開ランキング・生成例       | 公開ベンチ     |
| [SlopBench](https://arxiv.org/abs/2609.33905?utm_source=chatgpt.com)                        | 反復・リズム・文章構造   | 18モデル・112課題・約2万出力 | プレプリント    |
| [The Slop Index](https://theslopindex.com/?utm_source=chatgpt.com)                          | 統計的特徴・人間による比較 | 公開ランキング・Arena     | 民間プロジェクト  |
| [Antislop](https://arxiv.org/abs/2510.15061?utm_source=chatgpt.com)                         | 過剰語彙・生成時の抑制   | 評価・抑制手法           | ICLR 2026 |
| [Measuring AI Slop](https://arxiv.org/abs/2509.19163?utm_source=chatgpt.com)                | 意味・文体・情報品質    | 評価分類・実験           | 研究論文      |
| [SciSlopBench](https://arxiv.org/abs/2610.00531?utm_source=chatgpt.com)                     | AI生成科学論文の品質   | 390件のAI生成論文と参照論文  | プレプリント    |

[image](https://www.google.com/s2/favicons?domain=https://eqbench.com\&sz=32)

EQ-Bench+5

### **5.2 日本語のAI slop・文体計量研究**

| 研究・ツール                                                                                                           | 評価対象         | 整備状況             | 根拠の種類      |
| ---------------------------------------------------------------------------------------------------------------- | ------------ | ---------------- | ---------- |
| [AI Text Slop](https://github.com/kenimo49/ai-text-slop?utm_source=chatgpt.com)                                  | 16種類の文体特徴    | コード・データ・6モデルの比較  | Zenodo公開研究 |
| [Excess Vocabulary](https://doi.org/10.5281/zenodo.19233934?utm_source=chatgpt.com)                              | 過剰頻出語彙       | 語彙分析・モデル比較       | Zenodo公開研究 |
| [Lexical and Rhythmic Fingerprints](https://github.com/kenimo49/llm-text-fingerprints-ja?utm_source=chatgpt.com) | 語彙・リズム・文末    | 7モデル・コード・データ     | Zenodo公開研究 |
| [Rhythmic Monotonization](https://github.com/kenimo49/llm-rhythm-crosslingual?utm_source=chatgpt.com)            | 言語間のリズム比較    | 日・英・葡の比較         | Zenodo公開研究 |
| [Zaitsuら（2025）](https://doi.org/10.1371/journal.pone.0335369?utm_source=chatgpt.com)                             | 機能語・品詞・文節    | 人間と7モデルの比較       | 査読済み論文     |
| [林・相澤（2026）](https://www.anlp.jp/proceedings/annual_meeting/2026/pdf_dir/B9-17.pdf?utm_source=chatgpt.com)       | モデル固有表現      | モデル・推論設定の分類実験    | 言語処理学会     |
| [三浦・久保山（2026）](https://doi.org/10.11517/pjsai.JSAI2026.0_5YinA18?utm_source=chatgpt.com)                         | 文体の均質化       | Web小説・LLM文体の比較   | 人工知能学会     |
| [humanizer-jp](https://github.com/yourbright-jp/humanizer-jp?utm_source=chatgpt.com)                             | リズム・語彙・談話    | 人間・AI各1,105記事の分析 | 企業の公開研究    |
| [yomiyasu](https://github.com/nanaism/yomiyasu?utm_source=chatgpt.com)                                           | 主述関係・比喩・意味保持 | 推敲スキル・検査・内部評価    | OSS実装      |
| [stop-ai-slop-jp](https://github.com/iKora128/stop-ai-slop-jp?utm_source=chatgpt.com)                            | 日本語の定型表現     | 推敲スキル・修正例        | OSS実装      |

この中で、AI Text Slopはモデル間のSlop Score比較を直接行っていますが、後続のFingerprintsなどは主として文体計量・AI生成文識別を目的としています。

### **5.3 日本語の文章品質・自然さのベンチマーク**

| ベンチマーク・研究                                                                                                           | 主な評価対象      | Slop評価への活用    |
| ------------------------------------------------------------------------------------------------------------------- | ----------- | ------------- |
| [PFN 日本語の自然さの評価](https://www.preferred.jp/ja/blog/tech/llm-as-a-judge-for-japanese?utm_source=chatgpt.com)          | 日本語の自然さ     | 直接的に活用可能      |
| [pfgen-bench](https://github.com/pfnet-research/pfgen-bench?utm_source=chatgpt.com)                                 | 流暢さ・真実性・有用性 | 品質を独立して評価     |
| ELYZA-tasks-100                                                                                                     | 指示追従・回答品質   | 自然さの評価基準を追加   |
| Japanese MT-Bench                                                                                                   | マルチターン対話    | 語用論・対話の自然さを追加 |
| [日本語創造性ベンチマーク](https://www.anlp.jp/proceedings/annual_meeting/2025/pdf_dir/C1-2.pdf?utm_source=chatgpt.com)         | 創造性・発想      | 表現力の補助評価      |
| [日本語を対象としたLLMの大規模人手評価](https://www.anlp.jp/proceedings/annual_meeting/2025/pdf_dir/P7-6.pdf?utm_source=chatgpt.com) | 人間による回答評価   | 自動評価の妥当性検証    |
| [Swallow LLM Leaderboard](https://swallow-llm.github.io/evaluation/?utm_source=chatgpt.com)                         | 日本語総合能力     | 基礎能力の対照評価     |

pfgen-benchは事前学習モデルの生成性能を対象とし、流暢さ、真実性、有用性を分けて評価しています。一般的な日本語LLMベンチマークは公開されていますが、Slop Scoreを中心としたものではありません。

[image](https://www.google.com/s2/favicons?domain=https://jxiv.jst.go.jp\&sz=32)

Jxiv, JSTプレプリントサーバ+2



## **6. 既存ベンチマークでの評価例**

### **6.1 EQ-Bench：評価指標の構成**

### **EQ-Bench Slop Score**

過剰頻出単語

**60%**

否定対比構文

**25%**

頻出3語フレーズ

**15%**

公式Slop Scoreの配点。

[image](https://www.google.com/s2/favicons?domain=https://eqbench.com\&sz=32)

EQ-Bench

再現しやすい一方、意味的冗長性、情報の正確さ、日本語特有の文法的な問題などは直接評価していません。

### **6.2 SlopBench：モデル順位の不安定性**

評価モデル数

# **18**

生成文章数

# **19,928**

評価課題

# **112**

重み付けの感度分析

# **500通り**

| モデル           | Slop Score（低いほど良い） |
| ------------- | ------------------ |
| Kimi K2.6     | 21.1               |
| Mistral Large | 40.6               |

固定された重み付けでは上記の結果でしたが、重みを変更すると中間順位が大きく入れ替わりました。500通りの重み付けで18モデルすべての順位が維持されたケースはありませんでした。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



日本語版のベンチマークでも、総合順位だけを重視するべきではないという根拠になります。

### **6.3 AI Text Slop：日本語のモデル間比較**

初期版の未補正Slop Score（低いほど定型的特徴が少ない）

Claude Sonnet 4

**21.5**

GPT-4o

**19.8**

Qwen 3.5 4B

**16.7**

Qwen 3.5 9B

**15.6**

gpt-oss 20B

**15.2**

Llama 3.2 1B

**10.3**

出典：公式リポジトリの初期評価。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub

**この順位はそのまま採用できない。**

2026年8月に、文字数の違いを考慮しない人間との比較について著者が結論を撤回しています。また、指示に従えない小型モデルが低スコアを得る問題もあります。

商用モデルとオープンウェイトモデルの点数の違いだけから、RLHFがslopを引き起こすと因果的に結論づけることもできません。

### **6.4 後続研究：日本語の語彙とリズム**

### **AI生成文の識別性能**

文字数の影響を補正したAUC

語彙＋リズム

**0.980**

語彙のみ

**0.974**

リズムのみ

**0.810**

### **リズムにおける人間との違い**

Cohen's d（AI − 人間）

文字数によるBurstiness

**-0.96**

モーラによるBurstiness

**-0.80**

段落の文数のCV

**-0.67**

文長のCV

**-0.56**

井本氏（2026）、Lexical and Rhythmic Fingerprints。負の効果量はAIのリズムの変動が小さいことを示す。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub

語彙とリズムは、独立した評価項目として採用するだけの実証的根拠があります。ただし、識別性能と自然さの相関は別途測る必要があります。

### **6.5 PFN：日本語の自然さのモデル間比較**

人間が書いた回答との比較による自然さの評価（5点満点）

Qwen3-235B-A22B

**3.84**

gpt-oss-120B

**3.54**

PLaMo-2.2-Prime

**3.25**

Qwen3-32B 非推論

**2.85**

Qwen3-32B 推論

**2.50**

3点が人間の参照回答と同等。GPT-5-Instantによる評価。

[image](https://www.google.com/s2/favicons?domain=https://www.preferred.jp\&sz=32)

株式会社Preferred Networks

通常の回答品質の評価とは別に、日本語の自然さを独立して評価する試みです。

ただし、PFN自身も人間の評価との一致度について、さらなる定量的な検証が必要だと述べています。

## **7. 日本語版Slop Benchmarkの統合設計案**

以上を踏まえると、次の5軸に分けて評価するのが望ましいと考えます。

## **A**

**Lexical & Structural Slop**

語彙・構文の定型化

頻出語彙、定型句、反復構文、書き出し、書式

依拠：Antislop、EQ-Bench、SlopBench

## **B**

**Rhythm & Diversity**

リズム・文体の多様性

文長、モーラ、文末、語彙多様性、文章間の類似度

依拠：Fingerprints、Rhythm Lens、言語多様性研究

## **C**

**Semantic Slop**

意味の空疎さ・冗長性

情報密度、具体性、意味的反復、不要な前置き

依拠：Measuring AI Slop、humanizer-jp

## **D**

**Japanese Naturalness**

日本語固有の自然さ

主述関係、翻訳調、助詞、共起、敬語、省略、語用論

依拠：PFN、yomiyasu、Zaitsuら

## **E**

**Expressiveness**

積極的な表現力

語感、比喩、文体選択、独自性、創造性、余韻

依拠：日本語創造性研究・人間による評価を基にした拡張案

加えて、正確性・意味の保持・指示追従を品質保証指標として測定します。

A〜Cは低いほうが望ましい欠陥・偏りを中心に、D〜Eは高いほうが望ましい言語能力を中心に評価します。Bのように単調増加が望ましいとは限らない特徴は、人間の適切な文体分布からの逸脱として評価するのがよいでしょう。

### **7.1 ジャンル別の評価**

| ジャンル   | 特に重要な評価観点      |
| ------ | -------------- |
| 技術記事   | 情報密度、正確性、主述関係  |
| ビジネス文書 | 簡潔さ、敬語、意味の明確さ  |
| メール    | 対人距離、自然な挨拶、冗長性 |
| 日常会話   | 省略、含意、語用論、口語   |
| SNS    | 短文の自然さ、個性、定型句  |
| エッセイ   | 語感、リズム、視点、独自性  |
| 小説     | 描写、比喩、余韻、人物の口調 |
| 評論     | 談話構造、論理、具体性    |
| 翻訳     | 意味保持、翻訳調の少なさ   |

この分類は、SlopBenchの複数ジャンル設計と、LLMのジャンル別文体適合性に関するPNAS掲載研究を踏まえた提案です。

[image](https://www.google.com/s2/favicons?domain=https://pmc.ncbi.nlm.nih.gov\&sz=32)

PubMed Central (PMC)



### **7.2 人間の参照コーパス**

| コーパス候補              | 用途        |
| ------------------- | --------- |
| BCCWJ第1部            | 日本語書き言葉全般 |
| 2022年以前のQiita・Zenn等 | 技術記事      |
| 青空文庫                | 文学的表現     |
| AI普及前のWeb小説         | 現代的な小説文体  |
| AI普及前のブログ           | 日常的な文章    |
| 日本語話し言葉コーパス         | 口語・対話     |

BCCWJ第1部は2011年に公開された約1億語の日本語均衡コーパスであり、生成AI普及以前の参照データとして有用です。

[image](https://www.google.com/s2/favicons?domain=https://kotoba.ninjal.ac.jp\&sz=32)

国立国語研究所



ただし、著作権、利用規約、文章の年代、ジャンル、翻訳文の混入などを考慮する必要があります。

### **7.3 実験規模の設計例**

### **ベンチマーク規模シミュレーター**

ジャンル数

ジャンル当たりの課題数

評価モデル数

各課題の生成回数

評価プロンプト数

# **200件**

総生成文章数

# **12,000本**

研究設計の試算。必要サンプル数を統計的検定力から求めたものではない。

対象モデルにはGemini、Gemma 4、GPT、Claude、Qwen、DeepSeek、PLaMo、Swallowなどを含めます。

また、可能であればBaseとInstructの比較、Thinkingの有無、Temperature、システムプロンプトの違いも実験条件に含めるべきです。モデル自体の特性とサービス側の出力制約を分離するためです。

## **8. yomiyasuを評価にどう活用するか**

yomiyasuを単独の評価者として使うより、推敲前後の比較とエラー分類に活用することを推奨します。

**各LLMによる原稿生成**

**原稿を直接評価**

語彙・構文・品質

**yomiyasuで推敲**

問題箇所と修正内容を記録

**人間による修正の妥当性判定**

必要な修正か、過剰修正か、意味を変えていないか

**モデル別・問題分類別の発生率を算出**

追加する指標としては、次のものが考えられます。

| 指標      | 評価内容               |
| ------- | ------------------ |
| 必要修正率   | 人間が妥当と判断した修正の密度    |
| 構文修正率   | 主述・修飾関係を修正した割合     |
| 語彙修正率   | 不自然な語彙・共起の修正割合     |
| 冗長表現削除率 | 不要な情報を削除した割合       |
| 意味改変率   | 修正によって内容が変わった割合    |
| 過剰修正率   | 元の自然な表現を不必要に変更した割合 |

yomiyasuは元の意味を保ちながら読みにくい箇所を修正する設計です。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



したがって、単純な編集距離ではなく、人間が必要と判断した修正だけを数えることが重要になります。

## **9. 先行研究から見た未整備領域**

◎：比較的整備されている　○：関連する評価研究がある　△：部分的・検証不足

| 評価領域          | 海外 | 日本語 | 主な課題         |
| ------------- | -- | --- | ------------ |
| AI頻出語彙        | ◎  | ◎   | ジャンル・モデル依存   |
| 定型構文          | ◎  | ○   | 日本語構文の抽象化    |
| 語彙多様性         | ◎  | ○   | 形態素単位の統一     |
| リズム           | ◎  | ◎   | 自然さとの相関      |
| 文体均質化         | ◎  | ○   | 複数ジャンルの比較    |
| 情報密度          | ○  | △   | 有効な命題の定義     |
| 意味的冗長性        | ○  | △   | 意図的反復との区別    |
| 主述・修飾関係       | ○  | △   | 日本語での大規模定量評価 |
| 翻訳調           | ○  | △   | 日本語特有の判定基準   |
| 語用論・対人距離      | ○  | △   | 文脈付き評価データ    |
| 比喩・語感         | △  | △   | 人間の評価との一致    |
| 表現力           | ○  | △   | 品質と多様性の統合    |
| 総合Slopリーダーボード | ◎  | △   | 現行モデルの横断評価   |

この整備状況は今回確認した研究に基づく私の判断であり、体系的な文献レビューによる確定評価ではありません。

## **10. 優先して読むべき参考文献**

研究やベンチマーク開発を始めるなら、以下の10件を優先するとよいと思います。

| 優先 | 文献・実装                                                                                                                                | 採用したい考え方        |
| -- | ------------------------------------------------------------------------------------------------------------------------------------ | --------------- |
| 1  | [Measuring AI “Slop” in Text（2025）](https://arxiv.org/abs/2509.19163?utm_source=chatgpt.com)                                         | Slopの定義・評価分類    |
| 2  | [SlopBench（2026）](https://arxiv.org/abs/2609.33905?utm_source=chatgpt.com)                                                           | 実験設計・順位の不確実性    |
| 3  | [Antislop（ICLR 2026）](https://arxiv.org/abs/2510.15061?utm_source=chatgpt.com)                                                       | 過剰語彙の抽出と抑制      |
| 4  | [Lexical and Rhythmic Fingerprints（2026）](https://doi.org/10.5281/zenodo.21413035?utm_source=chatgpt.com)                            | 日本語の語彙・リズム評価    |
| 5  | [Zaitsu et al.（PLOS ONE 2025）](https://doi.org/10.1371/journal.pone.0335369?utm_source=chatgpt.com)                                  | 日本語の機能語・品詞・文節   |
| 6  | [Detection and Measurement of Syntactic Templates（EMNLP 2024）](https://aclanthology.org/2024.emnlp-main.368/?utm_source=chatgpt.com) | 構文テンプレート        |
| 7  | [Do LLMs write like humans?（PNAS 2025）](https://doi.org/10.1073/pnas.2422455122?utm_source=chatgpt.com)                              | 文体・ジャンル・指示学習    |
| 8  | [PFN 日本語の自然さの評価（2026）](https://www.preferred.jp/ja/blog/tech/llm-as-a-judge-for-japanese?utm_source=chatgpt.com)                     | 日本語の自然さの評価基準    |
| 9  | [yomiyasu](https://github.com/nanaism/yomiyasu?utm_source=chatgpt.com)                                                               | 日本語の不自然な表現の分類   |
| 10 | [humanizer-jp](https://github.com/yourbright-jp/humanizer-jp?utm_source=chatgpt.com)                                                 | 大規模な日本語文体分析の実装例 |

## **総括**

既存研究を統合した場合、日本語のAI slop評価の研究的な新規性は、次の4点にあると考えます。

- **言語共通のSlop評価と日本語固有の自然さの評価を分離する。**
- 語彙・構文・リズムだけでなく、意味の空疎さや語用論まで測定する。
- Slopの少なさと積極的な表現力を独立して評価する。
- 人間の盲検評価によって自動評価指標の妥当性を検証する。

今回、評価観点を言語共通24項目、日本語固有・日本語重視26項目の計50項目に整理しました。ただし、これは先行研究と実装事例を統合した分類案であり、50項目すべてが既に独立した評価指標として検証されているわけではありません。項目間の重複も、実験を通じて整理する必要があります。

Gemma 4やGeminiの日本語表現の良さを調べるという当初の目的なら、特に **文体の多様性、意味的冗長性、翻訳調、語の共起、主述関係、語用論** の6領域が重要な研究対象になると思います。

現時点では、それらを統合して主要モデルを比較した日本語専用の十分に検証されたベンチマークは確認できていません。また、今回は文献・公開仕様の調査であり、独立した再実験やGemma 4・Geminiの実測は行っていません。