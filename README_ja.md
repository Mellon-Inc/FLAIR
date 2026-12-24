# FLAIR

[![arXiv](https://img.shields.io/badge/arXiv-2605.07222-b31b1b.svg)](https://arxiv.org/abs/2605.07222)
[![PyPI](https://img.shields.io/pypi/v/flaircast)](https://pypi.org/project/flaircast/)
[![Python](https://img.shields.io/pypi/pyversions/flaircast)](https://pypi.org/project/flaircast/)
<a href="https://pepy.tech/projects/flaircast"><img src="https://static.pepy.tech/personalized-badge/flaircast?period=total&units=INTERNATIONAL_SYSTEM&left_color=GRAY&right_color=RED&left_text=downloads" alt="PyPI Downloads"></a>
[![CI](https://github.com/Mellon-Inc/FLAIR/actions/workflows/ci.yml/badge.svg)](https://github.com/Mellon-Inc/FLAIR/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/Mellon-Inc/FLAIR)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mellon-Inc/FLAIR/blob/main/examples/quickstart.ipynb)

[English](README.md)

**Factored Level And Interleaved Ridge**: 単一方程式の時系列予測手法

ハイパーパラメータ 0。Ridge 1回。CPU のみ。

> **論文:** *Don't Learn the Shape: Forecasting Periodic Time Series by Rank-1 Decomposition* (Takato Honda, 2026)
> [arXiv:2605.07222](https://arxiv.org/abs/2605.07222) · [PDF](https://arxiv.org/pdf/2605.07222) · 研究で FLAIR を使うときは、[Citation](#citation) の論文を引用してください。

- **[Chronos Benchmark II](https://github.com/amazon-science/chronos-forecasting)**（ゼロショット 27 データセット）: 事前学習なしで Agg. Rel. MASE **0.844**、Rel. WQL **0.707**。MASE は Chronos-Bolt-Tiny (0.845) と並び、AutoTheta (0.859)、AutoARIMA (0.869)、AutoETS (0.943) より低い
- **[GIFT-Eval](https://huggingface.co/spaces/Salesforce/GIFT-Eval) で PatchTST より良い値**（97 構成、23 データセット）: relMASE **0.829** (PatchTST 0.849)、relCRPS **0.583** (PatchTST 0.587)
- **カレンダーにない周期も見つける**: 毎時データの 23 時間周期や月次データの 11 か月周期のような周期を、データから探します。M4 Hourly の 414 系列のうち 23 時間周期が見つかった 13 系列では、MASE の中央値が 1.54 から **0.12** に下がりました（[例](#カレンダーにない周期)）
- **NumPy/SciPy だけで実装**。深層学習なし、基盤モデルなし、GPU 不要

## 目次

- [パイプライン](#パイプライン)
- [クイックスタート](#クイックスタート)
- [インストール](#インストール)
- [対応周波数](#対応周波数)
- [カレンダーにない周期](#カレンダーにない周期)
- [アルゴリズム詳細](#アルゴリズム詳細)
- [ベンチマーク結果](#ベンチマーク結果)
- [APIリファレンス](#apiリファレンス)
- [設計原則](#設計原則)
- [制約事項](#制約事項)
- [Citation](#citation)
- [ライセンス](#ライセンス)

## パイプライン

FLAIR は時系列の主周期を、カレンダーから決まる候補かデータそのものから選びます。その周期で系列を行列に並べ替え、*何が起きるか*（Level）と*どう起きるか*（Shape）を分けます：

```
y(位相, 周期) = Level(周期) × Shape(位相)
```

<p align="center">
  <img src="assets/fig_pipeline.png" alt="FLAIR Pipeline" width="100%">
</p>

Shape は学習しない構造的な量なので、過学習しません。Level は、P 個の値を 1 周期につき 1 つの値に圧縮した滑らかな系列で、Ridge 回帰で予測します。このとき 2 つの圧縮が同時に働きます。P 個の位相を 1 つの Level 値に合計するとノイズが約 √P 分の 1 に減り、Level の予測に必要な再帰ステップは H 回から ⌈H/P⌉ 回に減ります。

## クイックスタート

```python
import numpy as np
from flaircast import forecast, forecast_many, FLAIR

y = np.random.rand(500) * 100  # 時系列データ

# ── 関数API ──────────────────────────────────
samples = forecast(y, horizon=24, freq='H')
point   = samples.mean(axis=0)           # (24,)
lo, hi  = np.percentile(samples, [10, 90], axis=0)

# ── 多数の系列を1回で予測（ループより大幅に速い）─
ys   = [np.random.rand(500) * 100 for _ in range(1000)]
outs = forecast_many(ys, horizon=24, freq='H')  # (200, 24) のリスト

# ── クラスAPI ────────────────────────────────
model   = FLAIR(freq='H')
samples = model.predict(y, horizon=24)

# ── 外生変数あり (天候・価格・祝日フラグなど) ─
X_hist   = np.column_stack([temperature, humidity, is_holiday])  # (n, 3)
X_future = np.column_stack([temp_fcst,   hum_fcst,   hol_fcst])  # (24, 3)
samples  = forecast(y, horizon=24, freq='H',
                    X_hist=X_hist, X_future=X_future)

# ── pandas から ──────────────────────────────
import pandas as pd
ts = pd.read_csv('data.csv')['value']
samples = forecast(ts.values, horizon=12, freq='M')
```

## インストール

```bash
pip install flaircast
```

ソースからインストール：

```bash
git clone https://github.com/Mellon-Inc/FLAIR.git
cd FLAIR
pip install .
```

## 対応周波数

`freq` には pandas 形式の文字列を渡します。単位は `S`、`T` / `min`、`H` / `h`、`D`、`W`、`M`、`Q`、`A` / `Y` で、`5T` や `2H` のように数を付けられます。新しい別名（`ME`、`QS`、`YE`）と、`W-SUN` のような起点の指定にも対応しています。

カレンダーの候補は、1 つの規則で決まります。分・時・日・週・年のうち、1 周期が 4 点以上になるものを短いほうから 2 つ取ります。毎時データなら 24 と 168（1 日と 1 週間）、15 分データなら 4 と 96（1 時間と 1 日）、日次データなら 7 と 365、月次データなら 12 です。年次データに候補はありません。営業日（`B`）と、読み取れない文字列にも、カレンダーの候補はありません。

SVD スペクトルに対する BIC で、rank-1 構造が最もよく当てはまる周期を選びます。候補どうしは 1 観測あたりの BIC で比べるので、選ばれる周期は系列の単位に左右されません。P=1 の帰無モデル（平均 + ノイズ）も、同じ BIC で周期的な候補と比べます。rank-1 の当てはまりが Shape のパラメータの増加に見合わないとき、FLAIR は周期性を採用しません。

## カレンダーにない周期

`freq` から決まるのは、時計やカレンダーに沿った周期だけです。機械の動作周期や、毎時データの 23 時間周期のような周期は、系列ごとにデータの中から探します。設定は要りません。いつもどおり `forecast` を呼ぶだけです。

<p align="center">
  <img src="assets/fig_period.png" alt="M4 Hourly の系列を 24 時間と 23 時間で折りたたんだ図と、その予測" width="100%">
</p>

図は M4 Hourly の系列です。24 時間で折りたたむと、パターンの位置が行ごとにずれていきます。23 時間で折りたたむと、位置がそろいます。カレンダーの周期しか使わない flaircast 0.7.0 は、この系列に周期を見つけられませんでした。今の版は P=23 を見つけます。

1. **候補を挙げる**: 系列に当てはめた AR(1) のスペクトルに対する比で見て、ピリオドグラムの最大のピークを 1 つ候補に加えます。周波数の目盛りの間にあるピークの位置は、ピークとその両隣の値から計算します。そのため、長い周期も正しく読み取れます。ピークは、調べた周波数全体でノイズが達しうる高さを超えている必要があります。カレンダーの候補の約数や倍数にあたる周期と、候補に近すぎて区別できない周期は、カレンダーの周期とみなして除きます
2. **探索のコストを加える**: カレンダーの周期や P=1 と同じ BIC で比べます。ただし、M 個の周波数から選んだ分のコスト `2 log(M) / T` を加えます
3. **Shape だけでコストに見合うかを確かめる**: 短い周期は、Level が系列に細かく追従するだけで BIC がよくなることがあります。そこで、線形トレンドを除いた系列で、繰り返しのパターンだけでもコストに見合うことを条件にします

調整が要るしきい値はありません。

折りたたむ周期は 1 つで、その倍数にあたるカレンダーの周期は Level が表します。1 日の周期に 60 時間の周期が重なるような場合、60 時間の周期はどちらにも入りません。そこで、折りたたみで表せる分を引いた残りに、同じ探索と同じ条件をもう一度あてます。条件を満たした周期は系列から引いておき、予測に足し戻します。1 日の周期と 60 時間の周期を重ねた毎時の人工データ（8 週間、ノイズの標準偏差 1）では、MAE が 10.4 から 0.9 に下がります。ノイズだけの場合は 0.8 です。外生変数のある系列では、周期が変数の影響かもしれないので、この手順を行いません。

ベンチマークの系列はほとんどがカレンダーに沿っているので、探索で予測が変わることはまれです。GIFT-Eval で周期が変わるのは 371,330 窓のうち 215 窓で、relMASE は 0.8298 から 0.8295 になります。改善するのは、カレンダーにない周期を実際に持つ系列です。

| データセット | 見つけた周期 | 系列数 | MASE の中央値（0.7.0 → 0.8.0） |
|------------|:----------:|:-----:|:---------------------------:|
| M4 Hourly | 23 時間 | 414 のうち 13 | 1.54 → **0.12** |
| M4 Monthly | 11 か月 | 48,000 のうち 32 | 2.37 → **0.36** |

M4 Monthly では、ほかに 13 系列でも P=11 が見つかりますが、履歴が短く予測に使えないため、予測は変わりません。この 13 系列は表に含めていません。215 窓全体では、予測がよくなるのが 65 窓、悪くなるのが 56 窓、変わらないのが 94 窓です。誤差の変化の中央値は、よくなる窓で −81%、悪くなる窓で +21% です。

## アルゴリズム詳細

1. **MDL 周期選択**: SVD スペクトルに対する 1 観測あたりの BIC で、主周期 P を選びます。候補は、周波数から決まるカレンダーの周期、データから見つけた周期 1 つ、周期性がそもそもあるかどうかを判定する P=1 の帰無モデル（平均 + ノイズ）です。データから見つける周期は、当てはめた AR(1) のスペクトルに対する比で見た、ピリオドグラムの最大のピークです。M 個の周波数を調べたコスト `2 log(M) / T` を BIC に加え、Shape だけでコストに見合うことも条件にします（[詳細](#カレンダーにない周期)）
2. **位置シフト**: 系列を `max(c × std − min, 0)` だけずらします。`c` は固定の格子（0.01〜10）の中から、周期で折りたたんだ行列が rank 1 に最も近くなる値を選びます。乗法的な系列ではシフトはほぼ 0 のままで、加法的な季節パターンでは大きなシフトになります。シフトはデータの大きさに比例するので、単位に左右されません
3. **行列変形**: 系列を (P × n_complete) の行列に並べ替えます。動的な自由度ガード（n_train >= 2p + 2）で、Ridge の当てはめを安定させます
4. **Shape** = 直近 K 周期の周期内比率を平均し、固定したもの。K は、比率のバリオグラム `D_h = mean ‖p_c − p_{c−h}‖²` から決めます。K 周期の平均と次の周期との誤差の期待値 `B(K) = (1/K) Σ_{k≤K} D_k − (1/K²) Σ_{d<K} (K−d) D_d` を最小にする K のうち、最も小さいものです。Shape が安定している系列では窓が長く、Shape がずれていく系列では短くなります（K ≤ 50。周期が 3 つ未満なら K = 2）
5. **Level** = 周期ごとの合計。Gavish-Donoho (2014) の最適 Frobenius 縮小でノイズを除きます（シフトの選択で得た特異値を再利用するので、行列分解は追加しません）
6. **Shape₂** = Level に現れる二次の周期パターン。周期には、P の倍数にあたるカレンダーの周期を使います（P=24 なら 168）。`1 + w × r̄` で推定します。`r̄` は過去の各周期の偏差を平均したもので、`w = max(0, 1 − ノイズ / ‖r̄‖²)` は、周期ごとのばらつきから測ったノイズの分だけ平均を縮める重みです。毎回くり返すパターンは残り、くり返さないパターンは消えます。Level を Shape₂ で割って季節性を除きます
7. **Ridge**（季節性を除いた Level に適用）: Box-Cox → prior を中心にした再パラメータ化（ランダムウォークの prior）→ `ΔL_t = a − δ L_{t−1} + γ (L_{t−s} − L_{t−1})` → LOOCV ソフト平均。δ, γ ≥ 0、δ/2 + γ ≤ 1 に収めるので、2 つのラグの重みの絶対値の和は 1 以下になり、予測を繰り返しても発散しません。時刻の列は使いません
8. **確率的な Level パス**: LOOCV 残差のブートストラップ。予測ステップごとに LWCP のレバレッジでスケールします
9. **位相ノイズ**: rank-1 残差行列から、過去の 1 周期分の列をまとめてサンプリングします（scenario-coherent）。残差は位相ごとに中心化するので、ノイズはばらつきだけを表し、固定した Shape を動かしません。残差はホライゾンに応じて縮めます。Level パスと合成します: `sample = Level_path × Shape × (1 + phase_noise)`
10. **値域**: サンプルを `[floor, 直近の最大値 + 直近のレンジ]` にクリップします。非負の系列では floor は 0 なので、減少していく系列は過去の最小値より下まで予測できます。負の値を含む系列の floor は、全期間の最小値と「直近の最小値 − 直近のレンジ」のうち小さいほうです

## ベンチマーク結果

### Chronos Benchmark II（ゼロショット 27 データセット）

[Chronos](https://github.com/amazon-science/chronos-forecasting) の著者によるゼロショットベンチマークの評価方法 (Ansari et al., 2024) に従いました。データセット、ホライゾン、指標は `zero-shot.yaml` のとおりで、`n_samples=200` です。Agg. Relative Score は、データセットごとの (手法 / Seasonal Naive) の幾何平均です。低いほど良い値です。

<p align="center">
  <img src="assets/fig_chronos.png" alt="Chronos Benchmark" width="85%">
</p>

| モデル | パラメータ数 | Agg. Rel. MASE | Agg. Rel. WQL | 事前学習 |
|--------|:-----------:|:--------------:|:-------------:|:--------:|
| Chronos-Bolt-Base | 205M | 0.791 | 0.624 | あり |
| Chronos-T5-Base | 200M | 0.816 | 0.642 | あり |
| Chronos-Bolt-Small | 48M | 0.819 | 0.636 | あり |
| Chronos-T5-Large | 710M | 0.821 | 0.650 | あり |
| Chronos-Bolt-Mini | 21M | 0.822 | 0.644 | あり |
| Chronos-T5-Small | 46M | 0.830 | 0.665 | あり |
| Chronos-T5-Mini | 20M | 0.841 | 0.689 | あり |
| **FLAIR** | **0 HP** | **0.844** | **0.707** | **なし** |
| Chronos-Bolt-Tiny | 9M | 0.845 | 0.668 | あり |
| AutoTheta | — | 0.859 | 0.793 | なし |
| AutoARIMA | — | 0.869 | 0.741 | なし |
| Chronos-T5-Tiny | 8M | 0.870 | 0.711 | あり |
| AutoETS | — | 0.943 | 0.814 | なし |
| Seasonal Naive | — | 1.000 | 1.000 | なし |

Chronos と Seasonal Naive の値は、[amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) が公開している結果ファイル (`scripts/evaluation/results`) のものです。AutoARIMA、AutoETS、AutoTheta は [autogluon/fev](https://github.com/autogluon/fev) が公開している結果 (`benchmarks/chronos_zeroshot`) です。FLAIR は事前学習なしで、MASE では Chronos-T5-Mini と Chronos-Bolt-Tiny の間に入ります。WQL では、Chronos-T5-Tiny を除く事前学習モデルのほうが良い値です。

### GIFT-Eval（97 構成、23 データセット）

[GIFT-Eval](https://huggingface.co/spaces/Salesforce/GIFT-Eval)。7 ドメイン、short/medium/long のホライゾン。FLAIR の行は公式の評価コードで測った値です（`examples/gift_eval_reproduction.py` を参照）：

<p align="center">
  <img src="assets/fig_benchmark.png" alt="GIFT-Eval Benchmark" width="100%">
</p>

| モデル | タイプ | relMASE | relCRPS | パラメータ数 | GPU |
|--------|--------|:-------:|:-------:|:-----------:|:---:|
| Chronos-Bolt-Base | 基盤モデル | 0.808 | 0.574 | 205M | 要 |
| **FLAIR** | **統計** | **0.829** | **0.583** | **0 HP** | **不要** |
| PatchTST | 深層学習 | 0.849 | 0.587 | ~1M | 要 |
| Chronos-Large | 基盤モデル | 0.870 | 0.647 | 710M | 要 |
| Moirai-Large | 基盤モデル | 0.875 | 0.599 | 311M | 要 |
| Chronos-Small | 基盤モデル | 0.892 | 0.663 | 46M | 要 |
| iTransformer | 深層学習 | 0.893 | 0.620 | ~5M | 要 |
| TFT | 深層学習 | 0.915 | 0.605 | ~10M | 要 |
| N-BEATS | 深層学習 | 0.938 | 0.816 | ~10M | 要 |
| Seasonal Naive | ベースライン | 1.000 | 1.000 | 0 | 不要 |
| DLinear | 深層学習 | 1.061 | 0.846 | ~0.1M | 要 |
| AutoARIMA | 統計 | 1.074 | 0.912 | ~5 | 不要 |
| TimesFM | 基盤モデル | 1.077 | 0.680 | 200M | 要 |
| AutoTheta | 統計 | 1.090 | 1.244 | ~5 | 不要 |
| DeepAR | 深層学習 | 1.343 | 0.853 | ~10M | 要 |
| Prophet | 統計 | 1.540 | 1.061 | ~20 | 不要 |

### Long-term Forecasting（8 データセット）

PatchTST、iTransformer、DLinear、Autoformer で使われている Long-term のベンチマークです。変数ごとに単変量で予測し、学習区間の平均と標準偏差で標準化した系列の MSE を測ります。ホライゾンは {96, 192, 336, 720} です。

FLAIR の列は `examples/longterm_reproduction.py` で、通常の学習・検証・テストの分割を使って測りました。FLAIR には look-back のパラメータがないので、各予測では予測する窓より前の系列をすべて使い、200 本のサンプルパスの中央値を点予測にしています。CPU での実行を短く収めるため（4 コアで 10 分未満）、ホライゾンごとに等間隔に選んだ約 200 個のテスト窓で評価し、ECL と Traffic は等間隔に選んだ 50 変数で評価しています。ETTh1、ETTh2、Exchange では、すべてのテスト窓で評価しても平均は小数 3 桁まで同じでした。ほかの列は iTransformer の論文（Liu et al., ICLR 2024）に載っている look-back 96 の結果で、すべてのテスト窓とすべての変数で評価した値です。評価の条件がそろっていないので、比較は目安として見てください。

4 ホライゾンの平均 MSE：

| データセット | FLAIR | iTransformer | PatchTST | DLinear | GPU要否 |
|-------------|:-----:|:------------:|:--------:|:-------:|:------:|
| **Weather** | **0.239** | 0.258 | 0.259 | 0.265 | **不要** |
| ECL | 0.198 | **0.178** | 0.205 | 0.212 | 要 |
| ETTh1 | 0.466 | **0.454** | 0.469 | 0.456 | 要 |
| ETTh2 | 0.394 | **0.383** | 0.387 | 0.559 | 要 |
| ETTm1 | 0.438 | 0.407 | **0.387** | 0.403 | 要 |
| ETTm2 | 0.306 | 0.288 | **0.281** | 0.350 | 要 |
| Exchange | 0.500 | 0.360 | 0.366 | **0.354** | 要 |
| Traffic | 0.449 | **0.428** | 0.481 | 0.625 | 要 |

FLAIR は **Weather** で MSE が最も低く、ECL と Traffic では iTransformer と PatchTST の間の 2 番手です。ETT の 4 データセットでは最良のモデルとの差が 0.01〜0.05 で、周期性のない Exchange では 0.15 の差があります。

### なぜ FLAIR は機能するのか

3 つの圧縮が同時に働きます。

1. **ノイズ低減**: P 個の位相を 1 つの Level 値に合計すると、ノイズが約 √P 分の 1 に減ります
2. **ホライゾン圧縮**: Level の予測は H ステップではなく ⌈H/P⌉ ステップで済み、誤差の蓄積が減ります
3. **Shape は固定**: Shape は構造的な平均で、学習するパラメータではないので、過学習しません

## APIリファレンス

### `forecast(y, horizon, freq, n_samples=200, seed=None, X_hist=None, X_future=None)`

単変量時系列の確率的予測を生成します。

| パラメータ | 型 | 説明 |
|-----------|------|------|
| `y` | array-like (n,) | 過去の観測値 |
| `horizon` | int | 予測ステップ数 |
| `freq` | str | 周波数文字列（[対応周波数](#対応周波数)参照） |
| `n_samples` | int | サンプルパス数（デフォルト: 200） |
| `seed` | int or None | 再現性のための乱数シード（デフォルト: None） |
| `X_hist` | array-like (n, k) または (n,) または None | `y` と位置をそろえた過去の外生変数。`X_future` と一緒に指定します |
| `X_future` | array-like (horizon, k) または (horizon,) または None | 予測区間に対応する将来の外生変数。`X_hist` と一緒に指定します |

**戻り値**: shape `(n_samples, horizon)` の `ndarray`。確率予測のサンプルパスです。

```python
from flaircast import forecast
samples = forecast(y, horizon=24, freq='H')
point   = samples.mean(axis=0)
median  = np.median(samples, axis=0)
lo, hi  = np.percentile(samples, [10, 90], axis=0)

# 外生変数あり
samples = forecast(y, horizon=24, freq='H',
                   X_hist=X_hist, X_future=X_future)
```

`X_hist=None`（デフォルト）のとき、結果は外生変数の引数を渡さない呼び出しとビット単位で一致します。

### `forecast_many(ys, horizon, freq, n_samples=200, seeds=None, X_hist=None, X_future=None)`

多数の系列を 1 回の呼び出しで予測します。各系列は独立に予測します。`out[i]` は `ys[i]` と `seeds[i]` を `forecast` に渡した結果と同じで、一緒に渡したほかの系列には左右されません。

| パラメータ | 型 | 説明 |
|-----------|------|------|
| `ys` | array-like の列 | 予測する系列。長さは系列ごとに違ってもかまいません |
| `horizon`, `freq`, `n_samples` | | `forecast` と同じ。全系列に共通です |
| `seeds` | int または None の列、int、None | 系列ごとの乱数シード。1 つの値を渡すと全系列に使います |
| `X_hist`, `X_future` | 列または None | `forecast` と同じ外生変数を系列ごとに 1 つずつ渡します（ない系列は `None`）。2 つ一緒に指定します |

**戻り値**: `ndarray` のリスト。各要素の shape は `(n_samples, horizon)` です。

```python
from flaircast import forecast_many
out = forecast_many([y1, y2, y3], horizon=24, freq='H', seeds=[0, 1, 2])
out[0].shape   # (200, 24)
```

系列が多いときはこちらを使ってください。Chronos のゼロショット 27 データセットにある 190,674 系列（1 スレッド、サンプルパス 200 本）の予測は、`forecast_many` で 78 秒、`forecast` を 1 系列ずつ呼ぶと 678 秒です。短い系列が多いほど差が大きく（M4 Yearly で 17 倍）、長い系列が少数のときは小さくなります（ERCOT で 1.4 倍）。1 系列だけの予測は速くなりません。

### `FLAIR(freq, n_samples=200, seed=None)`

周波数、サンプルパス数、シードを保持するクラスラッパー。1 回の呼び出しで 1 系列を予測します。系列が多いときは `forecast_many` を使ってください。

| メソッド | 説明 |
|---------|------|
| `predict(y, horizon, n_samples=None, seed=None, X_hist=None, X_future=None)` | `forecast()` と同じ。インスタンスのデフォルト値を使います |

```python
from flaircast import FLAIR
model = FLAIR(freq='D', n_samples=500)
for series, X_h, X_f in dataset:
    samples = model.predict(series, horizon=7, X_hist=X_h, X_future=X_f)
```

### 外生変数

FLAIR は、ステップごとの外生変数を何列でも受け取れます。各列を周期ごとの平均で Level の時間スケールにまとめ、訓練窓の統計量で z-score に変換してから、1 周期前からの変化と 1 周期前の値の 2 つ、`θ Δx_t + φ x_{t−1}` として Level の Ridge に加えます。Level を外生変数に回帰する式を、誤差修正の形で書いたものです。**新しいハイパーパラメータも、モデル選択もありません**。正則化は `_ridge_sa` の中の LOOCV ソフト平均 Ridge が担うので、明示的に選別する手順がなくても、ノイズにすぎない外生変数の影響は小さく抑えられます。"One Ridge" はそのままです。

- **推奨する設定**: 係数を安定して推定できるよう、訓練データには少なくとも数十周期分を用意します（例: 日次の外生変数なら 60〜90 日、毎時の外生変数なら 60 日以上）
- **検証した改善**: rolling-origin のベンチマークを `validation/` に置いています。UCI Bike Sharing（日次）は 12 origin で MASE −9.9%（8 で改善）、117 origin に増やすと変化なし。Jena Climate（毎時）で MASE −18.7%（24 origin 中 20 で改善、0.8.0 での値）
- **ノイズを渡したときの劣化**: 純粋なノイズを外生変数として渡しても、MASE の悪化は平均で 1〜3% です（Bike Sharing の 117 origin で、ノイズ 3 列なら +1.8%、7 列なら +3.1%）
- **制約**: 外生変数は Level（周期単位）の因子にだけ結び付きます。周期内での `X` の変動（例: 1 日周期の中での時間ごとの気温）は周期平均でならされ、予測に反映されません

UCI Bike Sharing データセットを使った一通りの手順: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mellon-Inc/FLAIR/blob/main/examples/exogenous_variables.ipynb)

## 設計原則

FLAIR は、あらゆるスケールで**最小記述長 (MDL)** の原理を使います：

| スケール | 仕組み | MDL での役割 |
|---------|--------|-------------|
| 周期 P | SVD スペクトルに対する 1 観測あたりの BIC + P=1 の帰無モデル。FFT で見つけた周期には探索のコストも加える | 最も単純な rank-1 構造を選ぶか、周期性を採用しない |
| 位置シフト | std に比例する格子の中で rank-1 残差が最小のもの | 乗法的な構造として扱うか、加法的な構造として扱うかを選ぶ |
| Rank-1 σ₁ | Gavish-Donoho 縮小 | 第 1 特異値のミニマックス最適なノイズ除去 |
| Shape | K 周期の平均を固定。K はバリオグラムから決める | 構造的（学習しない）なので過学習しない |
| Shape₂ | 測ったノイズによる縮小 | 周期どうしが一致する分だけ残す |
| Ridge α | LOOCV ソフト平均 | 交差検証でモデルの複雑さを選ぶ |
| 自由度ガード | n_train >= 2p + 2 | LOOCV のレバレッジを安定させる（2 周期分の余裕を含む） |

## 制約事項

- **非周期的な系列**: 周期性がないとき（例: 為替レート）、Level × Shape の分解に圧縮の利点はありません。非周期的な系列向けのモデルを使ってください
- **間欠需要**: ゼロが 30% を超える系列は、乗法的な構造に合いません。Croston 系の手法のほうが向いています
- **外生変数の解像度が粗い**: `X_hist` / `X_future` は、周期ごとの平均で Level の時間スケールにまとめられます。周期内での変動（例: 1 日周期の中での時間ごとの天候）は、設計上、予測に使われません
- **短い系列**: 完全な周期が 7 つ未満だと（外生変数 1 列につき 4 つ増えます）、折りたたまずに元の系列をそのまま Ridge で予測します（P=1）。これほど周期が少ないとレバレッジが大きくなり、予測区間の信頼性が落ちるためです
- **周期の探索**: データから探す周期は、整数ステップに限ります。23.5 ステップの周期は正確に表せません。次の場合も、周期を見逃すことがあります
  - 履歴の中での繰り返しが 7 回に満たない場合。折りたたむ周期としては、見つかっても使いません（「短い系列」を参照）。折りたたむ周期に重なる周期なら、3 回の繰り返しで使えます
  - カレンダーの周期に近い場合。上の M4 Hourly の系列では、23 時間と 24 時間を区別するのに 12 日分のデータが必要でした
  - カレンダーの周期の倍数にあたる場合（日次データの 14 日周期など）。探索の対象に入りません
  - 最大のピークが高調波になる場合

## Citation

研究で FLAIR を使うときは、次の論文を引用してください。

```bibtex
@misc{honda2026flair,
  title         = {Don't Learn the Shape: Forecasting Periodic Time Series by Rank-1 Decomposition},
  author        = {Honda, Takato},
  year          = {2026},
  eprint        = {2605.07222},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2605.07222},
  url           = {https://arxiv.org/abs/2605.07222}
}
```

## ライセンス

Apache License 2.0
