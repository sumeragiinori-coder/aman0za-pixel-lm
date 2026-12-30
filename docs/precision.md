# Precision of the quantum circuit simulation (FP16 … FP256)

`app/experiments/hiprec.py` は、qbyte の量子回路(8 qubit、各層で全 qubit に Rz·Ry 回転 + 環状の位相)を
FP16・BF16・FP32・FP64・FP128・FP256 で同じように計算し、FP256 を基準にした誤差を比べる道具です。

| 形式 | 中身 | 仮数部 |
|---|---|---|
| fp16 / bf16 / fp32 / fp64 | torch のネイティブ型(実部と虚部を分けて、その精度のまま計算) | 11 / 8 / 24 / 53 bit |
| fp128(4倍精度相当) | float64 を3つ足し合わせた multi-double | 159 bit 以上(IEEE binary128 は 113 bit) |
| fp256(8倍精度相当) | float64 を5つ足し合わせた multi-double | 265 bit 以上(IEEE binary256 は 237 bit) |

- FP128・FP256 の計算機能は、どの GPU・CPU にもありません。ここでは誤差なしの変換(TwoSum、Dekker 分割による TwoProd)と正規化(Rump–Ogita–Oishi の精密な総和)で、float64 だけを使って作っています。torch のテンソル演算なので、CPU でも GPU でも動きます。
- 指数部の範囲は float64 と同じです(IEEE の binary128/256 より狭い)。確率振幅は 0〜1 なので問題になりません。
- 回転ゲートの cos・sin は、Python の decimal(100桁)で計算してから各形式に丸めます。各形式は、その精度で作れる一番正確なゲートを使います。
- 検証用です。学習には使いません。乗算1回が float64 の数百回の演算になるので遅いです。

```
python app/experiments/hiprec.py --pixels 8 --layers 3,30
python app/experiments/test_hiprec.py        # Fraction による厳密な計算との照合
```

結果の例(8 qubit、8 pixel。FP256 に対するバイト確率の最大誤差):

| 形式 | 3層 | 30層 |
|---|--:|--:|
| fp16 | 7.7e-04 | 2.4e-04 |
| bf16 | 3.7e-03 | 2.3e-03 |
| fp32 | 4.8e-08 | 2.8e-08 |
| fp64 | 9.7e-17 | 4.5e-17 |
| fp128 | 2.1e-49 | 1.2e-49 |

確率の合計のずれ(|Σp − 1|)は、層が深くなるほど低い精度で大きくなります(bf16 では30層で 6e-02)。
学習で使っている complex64(fp32)は、この回路の深さでは誤差 1e-7 程度で十分です。fp16・bf16 で回路を計算すると、確率の合計が崩れてしまいます。

## 将来の GPU の FP128 / FP256 対応

今の GPU と torch には、FP128・FP256 の型がありません(2026年12月時点)。
`hiprec.py` の `native_dtype()` は、torch に FP128・FP256 の型(`FUTURE_DTYPES` に書いた名前、例えば `torch.float128`)が加わり、その装置で計算できるときは、自動でその型を使います。使えないあいだは、multi-double でまねて計算します。
ゲートの値は、float64 を5つ足した形から作るので、将来の型でも、その型の精度のまま使えます。
本物の FP128・FP256 が出たときの速さの調整は、そのときに行います。
