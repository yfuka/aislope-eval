# Upstream Source: nanaism/yomiyasu

このディレクトリには、[nanaism/yomiyasu](https://github.com/nanaism/yomiyasu) の一部ファイルを**無改変**で同梱しています。

- **リポジトリ**: https://github.com/nanaism/yomiyasu
- **バージョン**: `3.4.1`
- **取得元コミット**: `3979c750b5e1fe9892bd47bb354f0fb51d534ff2` (`2026-11-25T08:20:22Z`)
- **ライセンス**: MIT License（同梱の [LICENSE](./LICENSE) および [UNICODE-LICENSE.txt](./UNICODE-LICENSE.txt) を参照）

## 保守ルール

1. `scripts/` および `references/lists/` 配下のファイルは**直接編集しない**こと。
2. 評価軸（L1〜L4）へのマッピング、除外ルール、重み調整、ジャンル変換はすべて `src/aislop_eval/core/yomiyasu_adapter.py` 側で行うこと。
3. 本家の更新へ追従する際は、対象ファイルを新しいタグ／コミットから再取得し、本ファイルのバージョンとコミットハッシュを更新すること。
