# デザインフォーマット(N0A アプリデザイン)

N0A Studio の配色・配置・部品を、ほかのアプリでも使えるようにまとめたもの。新しく作るアプリの標準の見た目とする。

| ファイル | 内容 |
|---|---|
| [`skills/n0a-app-design/SKILL.md`](skills/n0a-app-design/SKILL.md) | 仕様書(配色、配置、形、守ること) |
| [`skills/n0a-app-design/n0a.css`](skills/n0a-app-design/n0a.css) | 色の変数と部品 |
| [`skills/n0a-app-design/template.html`](skills/n0a-app-design/template.html) | 画面のひな形(ブラウザで開けばそのまま動く) |

## 使い方
- **アプリに使う**: `n0a.css` と `template.html` をアプリのフォルダへコピーし、中身を書き換える。
- **Claude に使わせる**: このフォルダは Claude のプラグインの形になっている。claude.ai に登録するか、`skills/n0a-app-design` を `~/.claude/skills/` へ置く。

## ライセンス
- このフォルダ全体(仕様書・CSS・ひな形): [Apache License 2.0](LICENSE)。複製・改変・商用利用ができる。配布するときは、ライセンスの全文と著作権表示を残す。
- このデザインで作ったアプリのライセンスは、作った人が自由に決めてよい。
- 「N0A Studio」「AmaN0zA」の名前と3本棒のロゴを、自分のアプリの名前や印として使うことは、このライセンスには含まれない。
- 矢印のアイコンは Feather Icons(MIT License): [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## 更新するとき
このフォルダを元データとする。直したら `plugin.json` の `version` を上げ、`~/.claude/skills/n0a-app-design/` と claude.ai の両方へ写す。
