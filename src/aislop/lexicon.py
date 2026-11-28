"""Research-grounded pattern lexicons for Universal (EN/JA) and Japanese-specific AI tells."""

from __future__ import annotations

import re
from dataclasses import dataclass

from aislop.models import Severity


@dataclass(frozen=True)
class PatternRule:
    rule_id: str
    criterion_id: str
    label: str
    pattern: re.Pattern[str]
    message: str
    suggestion: str = ""
    severity: Severity = "warning"


def _compile_rules(raw: list[tuple[str, str, str, str, str, str, Severity]], flags: int = 0) -> list[PatternRule]:
    return [
        PatternRule(
            rule_id=r_id,
            criterion_id=c_id,
            label=label,
            pattern=re.compile(pat, flags),
            message=msg,
            suggestion=sug,
            severity=sev,
        )
        for r_id, c_id, label, pat, msg, sug, sev in raw
    ]


# ---------------------------------------------------------------------------
# Universal 1 (U1): Excess Vocabulary, Contrastive Templates, Stock Closings
# Grounded in Kobak et al. (2025), Shaib et al. (2024), Russell et al. (2025)
# ---------------------------------------------------------------------------

EN_U1_RULES = _compile_rules(
    [
        (
            "en_excess_vocab",
            "U1",
            "AI頻出語彙 (Excess Vocabulary)",
            r"\b(?:delve(?:s|d|ing)?|tapestry|testament|underscores?|pivotal|meticulous(?:ly)?|"
            r"commendable|multifaceted|realm|beacon|unwavering|seamlessly|game-changer|"
            r"catalyze|synergy|holistic|paramount|intricate|vibrant)\b",
            "2022年以降のLLM出力で急増した代表的なAI選好語彙です。",
            "より具体的・平易な日常語や実務語に置き換えます。",
            "warning",
        ),
        (
            "en_contrast_template",
            "U1",
            "否定対比テンプレ構文",
            r"\b(?:not (?:only|just|merely)\b[^.?!\n]{1,80}\bbut (?:also|rather)\b|"
            r"it'?s not (?:just|merely|about)\b[^.?!\n]{1,60}\bit'?s\b|"
            r"more than just a\b)",
            "AIが多用する『単なるXではなくYだ』型の対比構文です。",
            "対比のレトリックを削り、本当に言いたい結論だけを直接述べます。",
            "high",
        ),
        (
            "en_stock_framing",
            "U1",
            "定型的な導入・結び",
            r"(?:in today'?s fast-paced|in an ever-evolving|at its core,|"
            r"pave the way for|only time will tell|as we move forward|"
            r"^\s*(?:in conclusion|to summarize|in summary),)",
            "AI特有の紋切り型の導入・締めくくり表現です。",
            "大局的な一般論や定型の結びを削り、具体的な事実から書き始めます。",
            "warning",
        ),
    ],
    flags=re.IGNORECASE | re.MULTILINE,
)

JA_U1_RULES = _compile_rules(
    [
        (
            "ja_excess_vocab",
            "U1",
            "AI定番フレーズ",
            r"(?:多角的な視点|包括的なアプローチ|飛躍的に向上|相乗効果|重要な礎|"
            r"未来への架け橋|羅針盤とな|一助となれば|〜?と言っても過言では(?:ない|ありません)|"
            r"に他なりません|と言えるでしょう)",
            "AIが文章をもっともらしく見せる際に多用する決まり文句です。",
            "飾りを削り、何がどう変わるのかを事実ベースで書きます。",
            "warning",
        ),
        (
            "ja_contrast_template",
            "U1",
            "『AではなくB』対比の型",
            r"(?:単なる[^\n。、]{1,25}ではなく[、,]?[^\n。]{1,40}|"
            r"ただの[^\n。、]{1,20}ではなく[、,]?[^\n。]{1,40}|"
            r"[^\n。、]{2,25}にとどまらず[、,]?[^\n。]{2,35}(?:をも|でもあり|を実現))",
            "AIが非常に好む『単なるAではなくBです』型の強調テンプレートです。",
            "『単なる〜ではなく』を削り、後半の具体的な働きだけを書きます。",
            "high",
        ),
        (
            "ja_stock_closing",
            "U1",
            "定型的な結び文句",
            r"(?:いかがでした(?:でしょうか|か)|参考になれば幸いです|"
            r"ぜひ[^\n。]{0,20}(?:活用して|試して|取り入れて)みてください|"
            r"最後までお読みいただき|今後の(?:発展|動向|展開)が(?:期待され|注目され))",
            "AIブログ・解説出力に頻出する型通りの締めくくりです。",
            "定型の結び段落ごと削除するか、具体的な次の一手で終えます。",
            "warning",
        ),
    ],
    flags=re.MULTILINE,
)


# ---------------------------------------------------------------------------
# Universal 3 (U3): Sycophancy, Meta-Signposting & Empty Padding
# Grounded in Sharma et al. (ICLR 2024) & Shaib et al. (2025)
# ---------------------------------------------------------------------------

EN_U3_RULES = _compile_rules(
    [
        (
            "en_sycophancy",
            "U3",
            "よけいな持ち上げ・愛想 (Sycophancy)",
            r"\b(?:great question|excellent (?:question|point)|"
            r"that'?s a (?:fantastic|wonderful|great|very insightful) (?:question|point|topic)|"
            r"i'?d be happy to help|certainly!|absolutely!)\b",
            "人間選好学習の副作用で生じる過剰な持ち上げ・愛想表現です。",
            "冒頭の褒め言葉や前置きを削除し、1文目から結論に入ります。",
            "high",
        ),
        (
            "en_meta_padding",
            "U3",
            "不要な前置き・水増し表現",
            r"\b(?:in this (?:article|post|essay|guide),? we will (?:explore|examine|discuss)|"
            r"it is (?:important|worth|crucial) to (?:note|mention|remember) that|"
            r"plays a (?:crucial|vital|pivotal|key) role in|"
            r"a wide (?:range|variety|array) of)\b",
            "削っても情報量が変わらない前置き・水増しフレーズです。",
            "メタ宣言や抽象的な強調を省き、具体的な中身を直接書きます。",
            "warning",
        ),
    ],
    flags=re.IGNORECASE,
)

JA_U3_RULES = _compile_rules(
    [
        (
            "ja_sycophancy",
            "U3",
            "よけいな持ち上げ・愛想 (Sycophancy)",
            r"(?:素晴らしい(?:ご質問|質問|視点|着眼点|アイデア)ですね|"
            r"(?:大変|非常に)(?:興味深い|鋭い|重要な|良い)(?:ご質問|質問|視点|テーマ|論点)ですね|"
            r"ご質問(?:いただき)?ありがとうございます[！!。]?|"
            r"喜んで(?:お手伝い|解説|ご説明|お答え)(?:します|いたします))",
            "AI特有の過剰な同調・持ち上げ表現です。",
            "愛想の前置きを削り、すぐ本題の回答から始めます。",
            "high",
        ),
        (
            "ja_meta_signpost",
            "U3",
            "不要な枠組み宣言・前置き",
            r"(?:(?:本稿|本記事|この記事|以下)では[、,]?[^\n。]{1,45}について(?:詳しく|分かりやすく|3つの観点から|順を追って)?(?:解説|説明|紹介)(?:します|いたします|していきます)|"
            r"\d+つの(?:観点|ポイント|視点|側面)から(?:解説|説明|見ていき))",
            "削除しても内容が変わらないAI特有の枠組み宣言です。",
            "『これから〜を説明します』と書かず、直接中身を書き始めます。",
            "warning",
        ),
        (
            "ja_abstract_padding",
            "U3",
            "抽象的な水増し表現",
            r"(?:重要な役割を果たして(?:います|おり)|"
            r"さまざまな(?:要素|側面|要因|観点)が(?:絡み合って|存在し|挙げられ)|"
            r"幅広い(?:分野|領域|場面)で(?:活用され|求められ)|"
            r"(?:包括的|多角的|効果的|効率的|適切)な(?:アプローチ|施策|対応|取り組み)を?(?:活用|実施|推進)?することが(?:重要|不可欠|大切))",
            "具体例を伴わずに文章を膨らませる抽象表現です。",
            "『どの場面で・何が・どうなるか』の具体例や数値に置き換えます。",
            "info",
        ),
    ]
)


# ---------------------------------------------------------------------------
# Japanese 1 (J1): English Translationese (Inanimate Subject + Enablement)
# Grounded in Baker (1993), Volansky et al. (2015), Japanese translationese studies
# ---------------------------------------------------------------------------

JA_J1_RULES = _compile_rules(
    [
        (
            "ja_inanimate_enable",
            "J1",
            "モノ主語＋『可能にする』直訳調",
            r"(?:この|本|その|当該)(?:機能|仕組み|ツール|システム|手法|アプローチ|設計|構造|枠組み|導入|施策|モデル|技術|新機能)"
            r"[はが][、,]?[^\n。]{1,75}(?:を可能に(?:し|する)|を実現(?:させ|する)|をもたら(?:し|す)|を提供(?:し|する)|を促進(?:し|する)|を助け(?:る|ま))",
            "英語の『This feature allows/enables...』をそのまま直訳したモノ主語構文です。",
            "『この機能を使えば、担当者は〜できます』のように人間を主語にするか条件節に変えます。",
            "high",
        ),
        (
            "ja_pronoun_you_they",
            "J1",
            "代名詞『あなた・彼ら』の直訳的明示",
            r"(?:あなたの(?:業務|チーム|組織|プロジェクト|作業|生産性|目的)|"
            r"あなたに[^\n。]{1,25}を(?:提供|可能に|もたら)|"
            r"彼らは[^\n。]{1,30}し[、,]?彼らは)",
            "英語の your / you / they をそのまま残した翻訳調です。",
            "日本語では自明な『あなた』『彼ら』は省略するか、具体的な立場名（担当者など）にします。",
            "warning",
        ),
    ]
)


# ---------------------------------------------------------------------------
# Japanese 2 (J2): Vague Metaphor Verbs & Redundant Verbal Endings
# ---------------------------------------------------------------------------

JA_J2_RULES = _compile_rules(
    [
        (
            "ja_vague_metaphor",
            "J2",
            "意味がぼやけたAI比喩表現",
            r"(?:解像度を(?:上げ|高め|下げ)|課題の解像度|"
            r"(?:認識の)?ズレを溶か|(?:価値|物語|未来|関係性)を紡[ぎぐご]|"
            r"シナジーを(?:生み出|創出|発揮)|化学反応を(?:起こ|生み)|"
            r"(?:知見|議論|経験)を昇華させ|ドライブさせ|エコシステムを構築)",
            "もっともらしく聞こえるものの、具体的な動作が曖昧な比喩表現です。",
            "『詳細を詰める』『認識の違いを減らす』『連携する』など具体的な動詞に直します。",
            "high",
        ),
        (
            "ja_redundant_able",
            "J2",
            "回りくどい『〜することが可能』表現",
            r"(?:することが可能(?:です|だ|である|となり|になり)|"
            r"することができ(?:ます|る|るように)|"
            r"を行うことが(?:でき|可能))",
            "『〜できる／〜できます』で済む箇所が回りくどく引き伸ばされています。",
            "シンプルに『〜できます』『〜できます』へ短縮します。",
            "warning",
        ),
    ]
)


# ---------------------------------------------------------------------------
# Japanese 3 (J3): Honorific Overuse & Audience Distance Mismatches
# Grounded in Gao et al. (PLOS ONE 2026), Chen et al. (2025), Takamatsu et al. (2026)
# ---------------------------------------------------------------------------

JA_J3_SATE_ITADAKU_RE = re.compile(r"させていただ(?:き|く|いて|けます)")

JA_J3_STIFF_HONORIFIC_RE = re.compile(
    r"(?:ご多忙の折|誠にありがとうございま|心よりお見舞い申し上げ|"
    r"ご自愛くださ|幸甚に存じ|ご査収のほど|拝啓|敬具|貴社におかれましては|"
    r"大変有益な示唆)"
)

JA_J3_CASUAL_ENDING_RE = re.compile(
    r"(?:だよ[ね。！!？?]?|だね[。！!？?]?|じゃん[。！!？?]?|だよね|かな[？?]|"
    r"ありがとう[！!]|助かったよ|よろしくね)"
)

JA_J3_CUSHION_RE = re.compile(
    r"(?:恐れ入りますが|お手数(?:をおかけしますが|ですが)|お忙しいところ恐縮ですが|"
    r"差し支えなければ|ご都合はいかがでしょうか|急なお願いで恐縮ですが)"
)

JA_J3_BARE_REQUEST_RE = re.compile(r"(?:してください|送ってください|対応してください|確認してください)[。]")
