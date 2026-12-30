# qubit / qutrit / qudit 研究

AMAN0ZA PixelLM で、qubit(2状態)・qutrit(3状態)・qudit(4状態以上)などの量子の性質に近づける試みをまとめるフォルダ。

| ファイル | 中身 |
|---|---|
| [ideas.md](ideas.md) | 案の台帳(案0〜)。中身・狙う性質・限界・状態を1案ずつ記録 |
| `app/experiments/results/` | 比較実験の結果(JSON とログ) |

実験コードは `app/experiments/` にある。

- `blend_ffn.py`: 案を部品にしたもの。`+` でつないで組み合わせる(例: `blend+tri+half+ripple`)。
  - 土台: `swiglu` / `blend`(合成モード層) / `none`
  - 合成モード層の部品: `neg` `bin` `tri` `quad` `op` `soft` `membrane` `hue` `half`
  - 外側の部品: `grav` `gravh` `repel` `aux_*` `noise_top` `zeno` `ternary` `born` `twist_angle` `twist_depth` `twist3` `shatter` `fold` `thick` `wrap` `shadow` `ripple` `peel` `define` `qbyte`(量子版: `qhalf` `qzeno` `qwrap` `qdefine` `qpeel` `qlink` `qgb` `q4` `qtwist`)
- `test_combos.py`: 全組み合わせの自動テスト(損失・勾配が有限 / 未来漏れ0 / 逐次生成が全体計算と一致)
- `test_qbyte.py`: 量子回路の部品のテスト(確率の合計が1 / 独立の密度行列の計算と一致)
- `scale_probe.py`: 同じ種類を大きさ・シードを変えて学習し、べき乗則で大きい環境の成績を予想する(案67)
- `blend_compare.py`: tiny モデルで、指定した種類を同じ条件で比べる(`--kinds base|combos|all|カンマ区切り`)

```powershell
.venv\Scripts\python.exe app\experiments\test_combos.py
```

```powershell
.venv\Scripts\python.exe app\experiments\blend_compare.py --kinds all
```

長い比較は電気代の安い夜間(23〜7時)だけ回す: `bash app/experiments/night_queue.sh <結果JSON> <種類の一覧ファイル> 23-7`(7時までに終わる見込みの種類だけ始め、毎晩続きから再開する)。

大きなモデル(Qwen3.5)の Pixel 化に使う部品は `app/convert/` にある。
