<!-- title: 第6部 付録:再現手順・部品一覧・ファイル構成 -->
<!-- subtitle: 本シリーズの結果を追試するための手順 -->
<!-- out: 06_appendix_reproduction -->

> **公開版についての注記**: 本シリーズを公開した時点(2026-12-28)では、プログラムは公開していない。本付録の手順とファイル構成は、研究の記録として残す。論文の数値の元になった結果ファイルは、公開版の `results/` に入れてある(元のリポジトリでは `app/experiments/results/`)。

# 環境

| 項目 | 本研究での値 |
|---|---|
| GPU | NVIDIA GeForce RTX 3060(VRAM 12 GB) |
| OS | Windows 11 |
| Python | 3.10(仮想環境 `.venv`) |
| 主なライブラリ | PyTorch(CUDA)、NumPy、Hugging Face datasets / huggingface_hub、PyMuPDF(報告書の作成) |
| 報告書の印刷 | Microsoft Edge のヘッドレス印刷(HTML → PDF) |

# ファイル構成

```
aman0za/
  app/pixellm/            モデル本体(codec.py: 文字とピクセル、model.py: ネットワーク)
  app/train.py            事前学習・会話学習
  app/prepare_data.py     学習データの作成
  app/experiments/
    blend_ffn.py          全部品(合成モード層、各案の部品、量子回路の出口)
    blend_compare.py      比較実験(--kinds, --window, --resume, --seed, --save-models)
    test_combos.py        全組み合わせの自動検査(有限性・未来の漏れ・逐次生成の一致)
    test_qbyte.py         量子回路の検査(確率の総和・密度行列との一致)
    test_active.py        部品を動かした状態での検査
    ideas_more.py         追加の部品(案1・2・7・8・9・11・12・15・19・21・23・26・28・31・33・34・37・39・41・46〜48・54・56)
    analyze.py            相互作用の地図、量子状態の解析(トモグラフィー・ベルの不等式・信号を送れない試験)
    superpose_gen.py      重ね合わせの文字による生成(案24)
    arch_mixers.py        注目の代替(RetNet・Gated DeltaNet・Mamba・Mamba-2・RWKV・Hyena・minGRU・Griffin・xLSTM・TTT・FNet・QSANN)
    formats.py            内部の形式(案77: fmt_phase・fmt_unit・fmt_cmul・fmt_vq・fmt_vqn)
    stats.py              シードの統計(乱塊法の t 検定・Holm の補正・対照の実験・対応のある t 検定)
    qcheck.py             高速化の正確さの検査(高速化を切った計算と夜間の設定を CPU の fp32 で比べる)
    qfast_mode.txt        量子回路の高速化の設定(kron4 / q4=kron / expm=auto / mix=kron / recompute=off)
    recall_probe.py       離れた場所の一節を写す力の試験(保存済みのモデル、CPU)
    night_queue2.sh       夜間の起動(種類の一覧を毎晩読み直す)
    autorun.ps1           Windows のタスクから毎晩起動し、起動スクリプトの見張りと、終了後の解析・報告書の作り直しを行う
    planner.py            結果を見て、SwiGLU に迫る部品×各アーキテクチャと、アーキテクチャごとに相性のよい組み合わせを予約に自動で足す
    scale_probe.py        大きさを変えた学習とべき乗則の外挿
    night_queue.sh        夜間だけ比較を回す起動スクリプト
    results/              結果(blend_*.json、ログ、予約の一覧)
  app/convert/rgb_ple.py  公開モデルの Pixel 化の部品(案52)
  app/convert/parts.py    公開モデル用の部品(案44・45・49・50・51・53)
  app/convert/qwen35.py   Qwen3.5 の本体(transformers を使わない PyTorch だけの実装)
  app/convert/pixel_qwen.py  Qwen3.5 の Pixel 化の学習(入口と出口を付け替え、本体は固定)
  research/qubit/         研究台帳(ideas.md)
  docs/papers/            本報告書(src: 原稿、pdf: 完成品、build.py: 作成)
```

# 再現手順

## 1. データの作成と本番モデルの学習

```
python app/prepare_data.py --hf wiki-ja --hf code --hf oasst2-ja --hf dolly-ja --hf-limit-mb 1500 --name main
python app/train.py pretrain --name aman0za-base --dataset main --preset base --steps 20000 --batch 8 --accum 4
python app/train.py sft --name aman0za-chat --dataset main --init aman0za-base --steps 2000 --batch 8 --accum 4
```

学習率は省略時に事前学習 3 × 10<sup>−4</sup>、会話学習 5 × 10<sup>−5</sup>、立ち上げは 500 ステップである。中断した学習は `--resume` で続きから再開できる。同じ処理は `N0A_Train.exe` と `train_config.json` でも一括で実行できる。

## 2. 自動検査

```
python app/experiments/test_combos.py           全種類
python app/experiments/test_combos.py swiglu+twist_depth blend+tri+half
python app/experiments/test_qbyte.py            量子回路と量子操作
```

## 3. 比較実験

```
python app/experiments/blend_compare.py --kinds all
python app/experiments/blend_compare.py --kinds swiglu,swiglu+twist_depth,swiglu+qbyte --seed 1
bash app/experiments/night_queue.sh app/experiments/results/<結果>.json <種類の一覧ファイル> 23-7
```

`--kinds` には `base`(単独の案 18 種類)、`combos`(組み合わせ)、`all`、または種類名のカンマ区切りを与える。結果は 1 種類ごとに JSON へ保存され、`--resume` で続きから再開できる。

## 4. 統計と検査

```
python app/experiments/stats.py                  シードの統計(results/seed_stats.json)
python app/experiments/qcheck.py                 高速化の正確さの検査(不合格の種類は qfast_block.txt へ)
python app/experiments/analyze.py quantum        学習後の量子状態の解析(results/quantum_analysis.json)
python app/experiments/recall_probe.py models/_exp/swiglu_qbyte@s1.pt   一節を写す力
```

量子回路の高速化の設定は `app/experiments/qfast_mode.txt` にある(環境変数による切り替えは `blend_ffn.py` の説明を参照)。

## 5. 規模の外挿

```
python app/experiments/scale_probe.py --kinds swiglu,swiglu+twist_depth --presets tiny,small --seeds 0,1,2
```

## 6. 報告書の作成

```
python docs/papers/build.py           全部
python docs/papers/build.py 04        第4部だけ
```

# 部品の一覧

| 部品名 | 案 | 種類 | 説明 |
|---|---|---|---|
| `swiglu` / `blend` / `none` | 案0 | 土台 | 通常の FFN / 合成モード層 / FFN なし |
| `neg` | 案3 | 合成 | 打ち消し合う負のレイヤー |
| `bin` / `tri` / `quad` | 案6・10 | 合成 | 不透明度の 2・3・4 状態 |
| `op` / `soft` | 案6・8 | 合成 | 不透明度を自由に / 状態を確定させない |
| `membrane` | 案18 | 合成 | 画素の間の膜 |
| `hue` | 案13 | 合成 | 色相の回転(qutrit の X ゲートに相当) |
| `half` | 案27 | 合成 | 確定と未確定を半々 |
| `grav` / `gravh` / `repel` | 案20・22 | 外側 | 重力点(横と縦 / 横だけ)、反発点 |
| `aux_mid` / `aux_top` / `aux_all` / `noise_top` | 案4 | 外側 | 別の入力口、乱数の入力 |
| `zeno` | 案25 | 外側 | 観測で凍らせる |
| `ternary` | 案17 | 外側 | 重みを −1 / 0 / +1 |
| `born` | 案5 | 出口 | ボルンの規則の出口 |
| `twist_angle` / `twist_depth` | 案29・30 | 外側 | ねじれの角度 / 深さを読む |
| `twist3` | 案70 | 外側 | 3 次元のねじれ(チャンネルの 3 つ組を軸のまわりに回す) |
| `shatter` | 案32 | 外側 | 未来の結果の粉砕と差の抽出 |
| `fold` / `thick` | 案35・36 | 外側 | 引き延ばして折る / 折り重ねて厚くする |
| `wrap` | 案38 | 外側 | 確定を未確定で包む |
| `shadow` | 案40 | 外側 | 揺らぎの影 |
| `ripple` | 案55 | 外側 | 観測の揺らぎの波及と衝突 |
| `peel` | 案57 | 外側 | 殻を剥いて内部を観測 |
| `define` | 案59 | 外側 | 強い定義での観測 |
| `qbyte` | 案61 | 出口 | 8 量子ビットの回路シミュレーション |
| `qhalf` / `qzeno` / `qwrap` / `qdefine` / `qpeel` | 案9・25・27・38・57・59・60 | 量子 | 回路内の量子操作 |
| `qlink` / `qgb` / `q4` | 案62・66・68 | 量子 | 色をつなぐ共有量子ビット / G・B だけ量子 / 4 つの ququart |
| `qtwist` | 案69 | 量子 | ねじれの回転角を量子回路の位相に書き込む |
| `diffattn` / `bornattn` | 案1・12 | 注目 | 打ち消し合う注目 / 2 乗のスコアで選ぶ注目 |
| `tt` / `rev` | 案2・7 | 土台 | テンソルトレインの FFN / 元に戻せる FFN |
| `amp` / `anneal` | 案8・26 | 合成 | 状態を振幅で運ぶ / 確定の割合を 0→1 に上げる |
| `midobs` / `bsplit` / `qec` / `cshadow` | 案9・11・28・41 | 外側 | 途中観測 / ビームスプリッター / 繰り返し符号 / 古典シャドウ |
| `kick` / `eswap` / `epr` / `qwalk` | 案46・34・15・19 | 外側 | 位相キックバック / もつれの交換 / 対の鍵 / 量子ウォーク |
| `wrapkey` / `thickq` / `ripplecone` | 案39・37・56 | 外側 | 鍵を渡して開く / 山折り谷折り / 光円錐 |
| `twist_pe` / `twist_diff` / `twist3` | 案31・47・70 | 外側 | 倍々の回転 / 位相の差 / 3 次元のねじれ |
| `horizon` / `worm` | 案21・23 | 外側 | 事象の地平面 / ワームホール(`grav` と使う) |
| `twin` / `born_res` / `ckpt` | 案33・54・48 | その他 | 未来を読む双子 / ボルンの補正 / 途中の値を保持しない |
| `qgrover` / `qqft` | 案14・16 | 量子 | 振幅増幅 / 量子フーリエ変換で読む |
| `qmeta` / `qab` | 案72・73 | 量子 | 観測点をさらに観測(量子消しゴム型のフィードフォワード)/ アハラノフ=ボーム効果(磁束を囲む量子ビットの輪) |
| `tunnel` | 案74 | 外側 | トンネル効果(2 つ前のピクセル・2 つ下の層から WKB の透過率で受け取る) |
| `conv` / `tunopen` | 対照 | 外側 | 普通の因果的な畳み込み(案19 の対照)/ 壁のないトンネル(案74 の対照) |
| `qfault` / `qblur` | 案75・76 | 量子 | 損傷した観測者の誤認識で確定する / 損傷した観測者の認識で確定が不確定に戻る |
| `fmt_phase` / `fmt_unit` / `fmt_cmul` / `fmt_vq` | 案77 | 内部の形式 | 回転だけの形式 / 半径一定の振幅の形式 / 複素数の掛け算の形式 / 学習した符号による離散の形式 |
| `arch_retnet` / `arch_deltanet` / `arch_mamba` / `arch_rwkv` / `arch_hyena` | ― | 注目の代替 | RetNet / Gated DeltaNet / Mamba / RWKV-5 / Hyena(注目をこの方式に置き換える) |
| `hyb` | ― | 注目の代替 | 4 層に 1 層だけ本物の注目を残す(3 : 1、Qwen3.5 と同じ比) |
| `arch_qsann` / `arch_qrnn` | ― | 量子の注目の代替 | 量子自己注意 QSANN / 量子再帰メモリ(ユニタリだけで変わる量子ビットの記憶) |
| `qffn` | ― | 量子の土台 | FFN を 8 量子ビットの回路にする(`qffn+arch_qrnn+qbyte` で全部が量子回路) |
| `arch_mingru` / `arch_griffin` / `arch_mamba2` | ― | 注目の代替 | minGRU / Griffin(RG-LRU)/ Mamba-2(SSD) |
| `arch_xlstm` / `arch_ttt` / `arch_fnet` | ― | 注目の代替 | xLSTM の mLSTM / TTT-Linear / 因果版 FNet(固定の周波数で過去を積み上げる) |

# 結果ファイルの形式

`blend_*.json` は `{"args": 実行時の引数, "state": 実行の状態, "results": [...]}` の形で、`results` の各要素は種類名 `kind`、パラメータ数 `params`・`ffn_params`、最終の評価値 `final_eval_bpb`、学習時間 `seconds`、最大 VRAM `peak_vram_gb`、学習曲線 `curve`、および部品ごとの報告(例: `twist`、`qubit_heads_RGB`、`define_by_layer`)を持つ。

# ライセンス

プログラムは Apache License 2.0、文書(本報告書を含む)は CC BY 4.0 で提供する。学習データの扱いはリポジトリ直下の `NOTICE` を参照。
