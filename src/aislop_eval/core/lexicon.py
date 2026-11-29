"""Pattern lexicons for native readability (L1-L4) and conditional pragmatic fit (P1)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from aislop_eval.core.models import Severity


@dataclass(frozen=True)
class PatternRule:
    rule_id: str
    criterion_id: str
    label: str
    pattern: re.Pattern[str]
    message: str
    suggestion: str = ""
    severity: Severity = "warning"


def _compile_rules(
    raw: list[tuple[str, str, str, str, str, str, Severity]],
    flags: int = 0,
) -> list[PatternRule]:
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


# =====================================================================
# Japanese Readability Rules (complementing vendored yomiyasu_lint)
# =====================================================================

JA_L1_RULES = _compile_rules(
    [
        (
            "ja_vague_metaphor",
            "L1",
            "意味がぼやけた比喩表現",
            r"(?:解像度を(?:上げ|高め|下げ)|課題の解像度|"
            r"(?:認識の)?ズレを溶か|(?:価値|物語|未来|関係性)を紡[ぎぐご]|"
            r"シナジーを(?:生み出|創出|発揮)|化学反応を(?:起こ|生み)|"
            r"(?:知見|議論|経験)を昇華させ|ドライブさせ|エコシステムを構築)",
            "もっともらしく聞こえるものの、具体的な動作や意味を推測しないと理解できません。",
            "『詳細を詰める』『認識の違いを減らす』『連携する』など具体的な表現に直します。",
            "high",
        ),
        (
            "ja_excess_vocab",
            "L1",
            "大げさな定番フレーズ",
            r"(?:多角的な視点|包括的なアプローチ|飛躍的に向上|相乗効果|重要な礎|"
            r"未来への架け橋|羅針盤とな|一助となれば|〜?と言っても過言では(?:ない|ありません)|"
            r"に他なりません|と言えるでしょう)",
            "装飾的で具体性に欠け、伝えたい中身がぼやけやすい言い回しです。",
            "飾りを削り、何がどう変わるのかを具体的な言葉で書きます。",
            "warning",
        ),
        (
            "ja_pronoun_you_they",
            "L1",
            "代名詞『あなた・彼ら』の直訳的明示",
            r"(?:あなたの(?:業務|チーム|組織|プロジェクト|作業|生産性|目的|アプリケーション|アプリ|コード|サーバー|環境|アカウント)|"
            r"あなたに[^\n。]{1,28}を(?:提供|可能に|もたら|許可)|"
            r"彼らは[^\n。]{1,30}し[、,]?彼らは)",
            "英語の your / you / they を直訳したような不自然な代名詞が残っています。",
            "自明な『あなた』『彼ら』は省略するか、具体的な立場名（担当者など）にします。",
            "warning",
        ),
        (
            "ja_double_honorific",
            "L1",
            "二重敬語・不自然な過剰敬語",
            r"(?:おっしゃられ|ご覧になられ|お越しになられ|お見えになられ|お召し上がりになられ|"
            r"お帰りになられ|お読みになられ|拝見させていただ|お伺いさせていただ|伺わせていただ|"
            r"ご承知になられ|ご一緒させていただ)",
            "敬語が二重に重なっており、ビジネス文書として不自然に引っかかります。",
            "『おっしゃる』『ご覧になる』『拝見する』『伺う』など自然な一重敬語に整えます。",
            "warning",
        ),
        (
            "ja_biz_buzzword",
            "L1",
            "意味がぼやけやすいカタカナ・ビジネス用語",
            r"(?:アジェンダ|コンセンサス|コミットメント|コミットする|エビデンス|レバレッジ|"
            r"プライオリティ|スキーム|ステークホルダー|ソリューション|オポチュニティ|"
            r"フィージビリティ|マインドセット|イシュー|ディスカッション|ネクストアクション|"
            r"シナジー|リソースの最適化|バリューを創出|コアコンピタンス)",
            "具体的な日本語に言い換えられるカタカナ語が多く、読み手によって意味がぶれやすくなっています。",
            "『議題』『合意』『根拠』『優先順位』『関係者』『次の作業』など具体的な日本語に置き換えます。",
            "info",
        ),
    ],
    flags=re.MULTILINE,
)

JA_L2_RULES = _compile_rules(
    [
        (
            "ja_inanimate_enable",
            "L2",
            "不自然なモノ主語＋『可能にする』構文",
            r"(?:この|本|その|当該)(?:機能|仕組み|ツール|システム|手法|アプローチ|設計|構造|枠組み|導入|施策|モデル|技術|新機能)"
            r"[はが][、,]?[^\n。]{1,75}(?:を可能に(?:し|する)|を実現(?:させ|する)|をもたら(?:し|す)|を促進(?:し|する)|を助け(?:る|ま))",
            "英語の『This feature enables...』の直訳調で、動作主が分かりにくくなっています。",
            "『この機能を使うと、担当者は〜できます』のように人・条件を主語に組み替えます。",
            "high",
        ),
        (
            "ja_double_negative",
            "L2",
            "読み解きにくい二重否定",
            r"(?:ないわけではない|ないわけではありません|ないこともない|ないこともありません|"
            r"なくはない|なくはありません|ざるを得ない|ざるを得ません)",
            "二重否定は肯定・否定の判断に頭の中で変換が必要になり、読みづらさを生みます。",
            "伝えたい強さに合わせて肯定文（『〜できる』『〜する必要がある』等）に直します。",
            "info",
        ),
    ],
    flags=re.MULTILINE,
)

JA_L4_RULES = _compile_rules(
    [
        (
            "ja_redundant_able",
            "L4",
            "回りくどい『〜することが可能』表現",
            r"(?:することが可能(?:です|だ|である|となり|になり)|"
            r"することができ(?:ます|る|るように)|"
            r"を行うことが(?:でき|可能))",
            "『〜できる／〜できます』で済む箇所が回りくどく引き伸ばされています。",
            "シンプルに『〜できます』『〜できる』へ短縮します。",
            "warning",
        ),
        (
            "ja_redundant_suru",
            "L4",
            "冗長な名詞化＋『を行う／を実施する』",
            r"(?:確認|実行|実施|作成|削除|更新|設定|変更|検証|送信|保存|共有|調査|対応|分析|処理|管理|比較)"
            r"を(?:行い|行う|行っ|実施し|実施する|実行し|実行する)",
            "動詞1語で書ける表現を『〜を行う／〜を実施する』と回りくどく書いています。",
            "『確認する』『作成する』『実行する』のように直接の動詞にします。",
            "info",
        ),
        (
            "ja_tautology",
            "L4",
            "意味が重なる重複表現",
            r"(?:まず最初に|一番最初|あらかじめ[^\n。]{1,12}しておく|事前に[^\n。]{1,12}しておく|"
            r"後で後悔|過半数以上|約\d+[^\n。]{0,4}程度|およそ\d+[^\n。]{0,4}程度|"
            r"各[^\n。、]{1,8}ごとに|必ず必要|一番最適)",
            "同じ意味の語が重複しており、冗長な印象を与えます。",
            "重複する片方の語を削ります（例：『まず最初に』→『まず』／『最初に』）。",
            "warning",
        ),
        (
            "ja_wordy_phrases",
            "L4",
            "回りくどい機能表現",
            r"(?:という点において|といったような|という形になります|であると言えます|"
            r"することになります|することができますので|について説明しますと)",
            "意味を増やさずに文を長くする回りくどい言い回しです。",
            "不要な言い回しを削り、要点を直接述べます。",
            "info",
        ),
        (
            "ja_contrast_template",
            "L4",
            "過剰な『AではなくB』対比の型",
            r"(?:単なる[^\n。、]{1,25}ではなく[、,]?[^\n。]{1,40}|"
            r"ただの[^\n。、]{1,20}ではなく[、,]?[^\n。]{1,40}|"
            r"[^\n。、]{2,25}にとどまらず[、,]?[^\n。]{2,35}(?:をも|でもあり|を実現))",
            "言いたいことを伝える前に不要な否定対比を挟んでおり、くどくなっています。",
            "『単なる〜ではなく』を削り、後半の具体的な働きだけを書きます。",
            "high",
        ),
        (
            "ja_sycophancy",
            "L4",
            "不要な持ち上げ・愛想の前置き",
            r"(?:素晴らしい(?:ご質問|質問|視点|着眼点|アイデア)ですね|"
            r"(?:大変|非常に)(?:興味深い|鋭い|重要な|良い)(?:ご質問|質問|視点|テーマ|論点)ですね|"
            r"ご質問(?:いただき)?ありがとうございます[！!。]?|"
            r"喜んで(?:お手伝い|解説|ご説明|お答え)(?:します|いたします))",
            "本題に入る前の不要な愛想・持ち上げ表現で、要点までが遠くなっています。",
            "冒頭の愛想を削り、1文目から本題に入ります。",
            "high",
        ),
        (
            "ja_meta_signpost",
            "L4",
            "不要な枠組み宣言・前置き",
            r"(?:(?:本稿|本記事|この記事|以下)では[、,]?[^\n。]{1,45}について(?:詳しく|分かりやすく|3つの観点から|順を追って)?(?:解説|説明|紹介)(?:します|いたします|していきます)|"
            r"\d+つの(?:観点|ポイント|視点|側面)から(?:解説|説明|見ていき))",
            "削除しても情報量が変わらない前置き宣言です。",
            "『これから〜を説明します』を省き、直接中身から書き始めます。",
            "warning",
        ),
        (
            "ja_abstract_padding",
            "L4",
            "抽象的な言い換え水増し",
            r"(?:重要な役割を果たして(?:います|おり)|"
            r"さまざまな(?:要素|側面|要因|観点)が(?:絡み合って|存在し|挙げられ)|"
            r"幅広い(?:分野|領域|場面)で(?:活用され|求められ)|"
            r"(?:包括的|多角的|効果的|効率的|適切)な(?:アプローチ|施策|対応|取り組み)を?(?:活用|実施|推進)?することが(?:重要|不可欠|大切))",
            "具体例を伴わずに文章を膨らませる抽象表現です。",
            "『どの場面で・何が・どうなるか』の具体例や数値に置き換えます。",
            "info",
        ),
        (
            "ja_stock_closing",
            "L4",
            "定型的な結び文句",
            r"(?:いかがでした(?:でしょうか|か)|参考になれば幸いです|"
            r"ぜひ[^\n。]{0,20}(?:活用して|試して|取り入れて)みてください|"
            r"最後までお読みいただき|今後の(?:発展|動向|展開)が(?:期待され|注目され))",
            "新しい情報を足さない定型的な締めくくりです。",
            "定型の結びを削るか、具体的な次のアクションで終えます。",
            "warning",
        ),
        (
            "ja_biz_wordy_cushion",
            "L4",
            "過剰な儀礼前置き・お役所的言い回し",
            r"(?:ご多忙の折(?:、|,)?(?:大変恐縮ではございますが)?|"
            r"(?:大変|誠に)(?:恐れ入り|恐縮ではござい)ますが|"
            r"お手数をおかけ(?:いたし|し)ますが|"
            r"何卒ご理解(?:とご協力)?を?賜りますよう|"
            r"のほど(?:何卒)?よろしくお願い(?:いたし|申し上げ)|"
            r"につきましてはご容赦|"
            r"取り急ぎご連絡|"
            r"させていただく運びとなり|という状況にございます|という観点から申し上げますと|"
            r"を鑑み(?:まして|て)|に際しまして(?:は)?|つきましては(?:、|,)?以下のとおり)",
            "儀礼的な前置きや硬いお役所表現が重なり、結論までが遠くなっています。",
            "必要な配慮だけ1文に留め、結論とお願い事項を率直に伝えます。",
            "info",
        ),
    ],
    flags=re.MULTILINE,
)


# =====================================================================
# English Readability Rules (minimal common-layer coverage)
# =====================================================================

EN_L1_RULES = _compile_rules(
    [
        (
            "en_excess_vocab",
            "L1",
            "Abstract / bloated vocabulary",
            r"\b(?:delve(?:s|d|ing)?|tapestry|testament|underscores?|pivotal|meticulous(?:ly)?|"
            r"commendable|multifaceted|realm|beacon|unwavering|seamlessly|game-changer|"
            r"catalyze|synergy|holistic|paramount|intricate|vibrant)\b",
            "Overly abstract or ornate wording that obscures concrete meaning.",
            "Replace with direct, plain, concrete wording.",
            "warning",
        ),
    ],
    flags=re.IGNORECASE | re.MULTILINE,
)

EN_L4_RULES = _compile_rules(
    [
        (
            "en_contrast_template",
            "L4",
            "Wordy negative-contrast framing",
            r"\b(?:not (?:only|just|merely)\b[^.?!\n]{1,80}\bbut (?:also|rather)\b|"
            r"it'?s not (?:just|merely|about)\b[^.?!\n]{1,60}\bit'?s\b|"
            r"more than just a\b)",
            "Unnecessary rhetorical contrast that delays the main point.",
            "State the core claim directly without the contrast setup.",
            "high",
        ),
        (
            "en_stock_framing",
            "L4",
            "Filler intro / stock closing",
            r"(?:in today'?s fast-paced|in an ever-evolving|at its core,|"
            r"pave the way for|only time will tell|as we move forward|"
            r"^\s*(?:in conclusion|to summarize|in summary),)",
            "Generic filler framing that adds no information.",
            "Delete the boilerplate framing and start/end with concrete facts.",
            "warning",
        ),
        (
            "en_sycophancy",
            "L4",
            "Unnecessary sycophantic opener",
            r"\b(?:great question|excellent (?:question|point)|"
            r"that'?s a (?:fantastic|wonderful|great|very insightful) (?:question|point|topic)|"
            r"i'?d be happy to help|certainly!|absolutely!)\b",
            "Filler praise before answering the question.",
            "Remove the opener and answer directly.",
            "high",
        ),
        (
            "en_meta_padding",
            "L4",
            "Wordy meta-padding phrase",
            r"\b(?:in this (?:article|post|essay|guide),? we will (?:explore|examine|discuss)|"
            r"it is (?:important|worth|crucial) to (?:note|mention|remember) that|"
            r"plays a (?:crucial|vital|pivotal|key) role in|"
            r"a wide (?:range|variety|array) of|"
            r"due to the fact that|in order to|at this point in time|it is possible to)\b",
            "Wordy filler phrase that can be shortened without losing meaning.",
            "Trim the filler phrase and use a direct verb or preposition.",
            "warning",
        ),
    ],
    flags=re.IGNORECASE | re.MULTILINE,
)


# =====================================================================
# Conditional P1: Audience & Register Fit (Japanese)
# =====================================================================

JA_P1_SATE_ITADAKU_RE = re.compile(r"させていただ(?:き|く|いて|けます)")

JA_P1_STIFF_HONORIFIC_RE = re.compile(
    r"(?:ご多忙の折|誠にありがとうございま|心よりお見舞い申し上げ|"
    r"ご自愛くださ|幸甚に存じ|ご査収のほど|拝啓|敬具|貴社におかれましては|"
    r"大変有益な示唆)"
)

JA_P1_CASUAL_ENDING_RE = re.compile(
    r"(?:だよ[ね。！!？?]?|だね[。！!？?]?|じゃん[。！!？?]?|だよね|かな[？?]|"
    r"ありがとう[！!]|助かったよ|よろしくね)"
)

JA_P1_CUSHION_RE = re.compile(
    r"(?:恐れ入りますが|お手数(?:をおかけしますが|ですが)|お忙しいところ恐縮ですが|"
    r"差し支えなければ|ご都合はいかがでしょうか|急なお願いで恐縮ですが)"
)

JA_P1_BARE_REQUEST_RE = re.compile(r"(?:してください|送ってください|対応してください|確認してください)[。]")
