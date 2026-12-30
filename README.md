# AmaN0zA ― 量子に着想を得た Pixel 方式言語モデルの研究

[English](README.en.md) | 日本語

Pixel 方式(UTF-8 を 3 バイトずつ RGB の「ピクセル」に詰める、トークナイザー無し)の言語モデル **AmaN0zA SYSTEM** を土台に、
qubit / qutrit / qudit の考え方を部品として組み込み、1 バイト = 8 量子ビットの量子回路シミュレーションまで含めて比べる研究。
専用の実行アプリ **N0A Studio** つき。すべて RTX 3060 12GB 1 枚で学習・実行できる規模。

いまは次の3本立てで進めている。

1. **自前モデル**: Pixel 方式の 92M モデルを一から学習(事前学習 → 会話学習、どちらも完了)
2. **量子の性質に近づける研究**: qubit / qutrit / qudit の考え方を部品にして、モデルに組み込み比較する(案の台帳は案0〜185)
3. **大きなモデルの Pixel 化**: 公開モデル(Qwen3.5)を土台に、入口と出口を Pixel 方式へ付け替える(準備中)

## 使い方

| ファイル | 役割 |
|---|---|
| `N0A_Studio.exe` | 実行サーバー(127.0.0.1:8780)を起動し、チャット画面を開く。ウィンドウを閉じると停止 |
| `N0A_Train.exe` | `train_config.json` に従い、データ準備 → 事前学習 → 会話学習 を実行。途中で閉じても再実行で続きから |

exe は `aman0za` フォルダの隣に置く(`launcher\build.ps1` で再ビルド)。

## 学習済みモデル

| 名前 | 中身 | 大きさ | 評価(bits/byte) |
|---|---|---|---|
| `aman0za-base` | 事前学習(20,000 ステップ、約 6.5 億ピクセル) | 91.8M | 0.895 |
| `aman0za-chat` | `aman0za-base` から会話学習(2,000 ステップ) | 91.8M | 0.687 |

文脈は 1,024 ピクセル(日本語ならほぼ 1,024 文字)。日本語は流暢に出るが、繰り返しや作り話が多い規模。

## モデルの特徴(本家 [Pixel](https://github.com/Summer110622/Pixel) からの改良)

本家: [Summer110622/Pixel](https://github.com/Summer110622/Pixel)

- 文字境界を揃えて詰める(日本語 1 文字 = 1 ピクセル。空きは 0xFF)
- 制御ピクセル `(0xFE, 0x00, id)` で BOS / system / user / assistant / EOT を表現
- バイト埋め込み入力 + RMSNorm + RoPE + SwiGLU + KV キャッシュ
- 出力は R → G|R → B|R,G の条件付き予測(本家の独立 3 ヘッドの弱点を解消)

## 量子の性質に近づける研究

案の台帳は [research/qubit/ideas.md](research/qubit/ideas.md)。1案ごとに「分類(qubit / qutrit / qudit)・中身・狙う性質・限界・状態」を記録している。

- 案は部品になっていて、`+` でつなげば自由に組み合わせられる(例: `blend+tri+half+ripple`)。
  - 土台: `swiglu`(普通の FFN)/ `blend`(画像編集の合成モードを使う層)/ `none`(FFN なし)
  - 部品の例: 3状態・4状態の確定(`tri` / `quad`)、確定と未確定を半々(`half`)、ねじれ(`twist_angle` / `twist_depth`)、未来の結果を砕く(`shatter`)、折りたたみ(`fold` / `thick`)、確定を未確定で包む(`wrap`)、揺らぎの影(`shadow`)、観測の揺らぎの波及と衝突(`ripple`)、殻を剥いて内部を観測(`peel`)、強い定義での観測(`define`)、1バイトを8 qubit の本物の量子回路として計算する出口(`qbyte`)と、その回路の中での観測・確定の案の量子版(`qhalf` `qzeno` `qwrap` `qdefine` `qpeel`、色どうしをつなぐ `qlink`)など
- どの組み合わせも、次の3つを自動テストで確かめてから実験する。
  - 損失と勾配が有限であること
  - 未来の文字が過去の計算に漏れないこと
  - 1文字ずつ生成しても、全体計算と同じ結果になること
- 中間結果(2026-12-22、183 回の学習): 近くの文字を Attention とは別の道で混ぜると、通常の FFN だけのモデルより良くなった。最も良かったのは普通の畳み込み(`conv`、6 回の平均 −0.059 bits/byte)で、量子ウォーク(`qwalk`、−0.030)とトンネル効果(`tunnel`、−0.026)を上回った。ねじれが通常の FFN を上回るという初版の結果は、再現しなかったので撤回した。量子回路の出口は、この規模では成績を改善していない。詳細は[第4部](docs/papers/pdf/04_experiments.pdf)と[報告A](docs/papers/pdf/10_report_a_verification.pdf)、統計は `app/experiments/stats.py`。
- 学習の手法(2026-12-31): 同じ小さいモデル(swiglu+conv、3000 ステップ)で、最適化を AdamW から Muon に替えて学習率を上げると、評価の bpb は種 3 つの平均で 1.7393 から **1.3135**(Muon、学習率 5e-3)まで下がった。目標の 1.5 以下を達成した。詳細は[報告B](docs/papers/pdf/11_report_b_proposal_system.pdf)。
- 比較実験は、小さいモデル(tiny)で全種類を同じデータ・同じ手順で学習して比べる。結果は `app/experiments/results/` に保存する。

```powershell
.venv\Scripts\python.exe app\experiments\test_combos.py
```

```powershell
.venv\Scripts\python.exe app\experiments\blend_compare.py --kinds all
```

## 大きなモデルの Pixel 化(準備中)

- 土台: Qwen3.5(0.8B で試し、問題なければ 2B)。中身の層はそのまま使い、入口と出口を Pixel 用に付け替えて学習する。
- 新しい入口は、元のモデルのトークンの重ね合わせから始める(案50)。元のモデルを先生にして答えを寄せる(案51)。
- 層ごとの追加の入口を R・G・B の3つの基底で持つ部品(案52)は `app/convert/rgb_ple.py` に用意済み。
- ダウンロードした土台モデルは `models/_hf/` に置き(git 対象外)、学習が終わったら削除する。

## フォルダ構成

```
aman0za/
  app/                 プログラム
    pixellm/           モデル本体(codec.py: 文字⇔ピクセル, model.py: ネットワーク)
    studio/            N0A Studio(server.py + static/index.html)
    experiments/       量子案の部品と比較実験(blend_ffn.py, blend_compare.py, test_combos.py, results/)
    convert/           大きなモデルの Pixel 化の部品
    prepare_data.py    データセット作成
    train.py           学習(--resume で再開)
    pipeline.py        N0A_Train.exe の一括処理
  research/qubit/      量子案の台帳と研究メモ
  design-format/       アプリの標準デザイン(配色、CSS、ひな形)
  datasets/<名前>/     学習データ(pretrain.bin, sft.bin, manifest.json)
  datasets/_hf_cache/  Hugging Face のダウンロードキャッシュ
  models/<名前>/       AmaN0zA SYSTEM のモデル(config.json, model.pt, card.json, train_log.jsonl)
  models/_others/<名前>/  他の Pixel 系モデル(インストール先。N0A Studio では別枠に表示)
  models/_hf/<名前>/   Pixel 化の土台にする公開モデル(一時置き場)
  userdata/            チャット履歴・Studio 設定
  launcher/            exe のソースとビルドスクリプト
  train_config.json    N0A_Train.exe の設定
```

## デザインフォーマット

N0A Studio の配色と画面デザインを、ほかのアプリでも使える形にまとめたもの: [`design-format/`](design-format/README.md)

## AmaN0zA SYSTEM と N0A Studio(双子の組)

N0A Studio は AmaN0zA SYSTEM の専用実行アプリで、2つで1組。

- このプロジェクトで学習したモデル(`config.json` の `arch` が `aman0za-pixellm-v1`)は、「AmaN0zA SYSTEM」の枠に表示される。
- 他の Pixel 系モデルは、フォルダごと `models/_others/` に置くと、「その他の Pixel モデル」の枠に追加される。
- 読み込み方が分からない形式は「未対応」と表示される。`app/studio/server.py` の `LOADERS` に読み込み関数を登録すると使えるようになる。

## API

OpenAI 互換: `GET /v1/models`, `POST /v1/chat/completions`(`stream: true` 対応)。
`max_tokens` はピクセル数として扱う(日本語ならほぼ文字数)。

## 参考

- 本家 Pixel: https://github.com/Summer110622/Pixel

## 作業者

| 作業者 | 担当 |
|---|---|
| AmaN0zA プロジェクト(リポジトリの持ち主・皇杞 禱璃) | 構想、案(皇杞 禱璃 案)、方針の決定、検証の指示 |
| Claude Opus 5.5(Anthropic) | 設計と実装、案(Claude 案)、実験の実行と集計、研究台帳と論文の執筆 |

コミットには `Co-Authored-By: Claude Opus 5.5` を付けている。案ごとの提案者は研究台帳(`research/qubit/ideas.md`)に「皇杞 禱璃 案」「Claude 案」として記録している。

## 論文(研究報告シリーズ)

`docs/papers/pdf/` に、日本語の研究報告を置いている。第0〜6部のシリーズ(第0部 総覧から読むとよい)と、報告A(部品の比較の総括)・報告B(学習の手法 Muon と目標 bpb 1.5)。原稿は `docs/papers/src/`、作成は `python docs/papers/build.py`。数値は結果ファイルから自動で入る。

## ライセンス

- プログラム: [Apache License 2.0](LICENSE)
- デザインフォーマット(`design-format/` の全体): [Apache License 2.0](design-format/LICENSE)
- 文書(README・研究台帳・論文の原稿と PDF): [CC BY 4.0](docs/LICENSE-docs.md)
- アイコンの一部: Feather Icons(MIT License)。[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照
- 本家 Pixel(MIT License)の考え方に基づくが、コードは独自に実装したもの。学習データと学習済みの重みの扱いは [NOTICE](NOTICE) を参照(重みはこのリポジトリに含まない)。


## 公開版について

このリポジトリは、AmaN0zA の研究用の非公開リポジトリから、手元の環境にだけ関わるものを除いて作った公開版です(履歴は含みません)。
除いたもの: 夜間検証の実行ログ、この研究に使った PC でだけ動く運用の台本(夜間の自動実行・進捗ページへの写し)、旧・論文公開リポジトリ用の道具。
学習データとモデルの重みは含みません(`datasets/*/manifest.json` と `models/*/card.json` に中身と出所を記録しています)。
