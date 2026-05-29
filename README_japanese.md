# SHL Challenge 2026 — MLパイプラインチュートリアル

この4つのノートブックからなるチュートリアルシリーズは、[SHL Challenge 2026](http://www.shl-dataset.org/) データセットを用いて、Human Activity Recognition (HAR) のための古典的な機械学習パイプラインの基礎を学ぶものです。

---

## 概要

このシリーズでは、スマートフォンの慣性センサデータを4つの身体位置で収集したものを用い、未加工のセンサファイルから学習済み・評価済みの分類器に至るまで、HAR パイプラインの各段階を端から端まで解説します。

| ノートブック | 内容 | 主な出力 |
|---|---|---|
| `01_data_loading.ipynb` | データ読み込みと前処理 | 前処理済みの `.npy` 配列 |
| `02_visualization.ipynb` | データ可視化 | 信号プロット、FFTスペクトル、PCA |
| `03_feature_extraction.ipynb` | 特徴量抽出 | 特徴行列 `(N, F)` |
| `04_model_training.ipynb` | モデル学習と評価 | 学習済みモデル、結果比較 |

---

## データセット

このノートブック群では **SHL Challenge 2026** データセットを使用します。公式サイトから個別にダウンロードする必要があります。

> 🔗 [http://www.shl-dataset.org/](http://www.shl-dataset.org/)

このデータセットは、このリポジトリには **含まれていません**。

### 想定ディレクトリ構成

ダウンロード後、プロジェクトのルートが次のようになるようにデータを配置してください。

```text
SHL-Tutorial/
├── Data/
│   ├── train/
│   │   └── Bag/
│   │       ├── Acc_x.txt
│   │       ├── Acc_y.txt
│   │       ├── Acc_z.txt
│   │       ├── Gyr_x.txt
│   │       ├── Gyr_y.txt
│   │       ├── Gyr_z.txt
│   │       ├── Mag_x.txt
│   │       ├── Mag_y.txt
│   │       ├── Mag_z.txt
│   │       └── Label.txt
│   ├── train 2/
│   │   └── Hand/  (同じファイル)
│   ├── train 3/
│   │   └── Hips/  (同じファイル)
│   ├── train 4/
│   │   └── Torso/ (同じファイル)
│   └── validation/
│       ├── Bag/   (同じファイル)
│       ├── Hand/  (同じファイル)
│       ├── Hips/  (同じファイル)
│       └── Torso/ (同じファイル)
├── 01_data_loading.ipynb
├── 02_visualization.ipynb
├── 03_feature_extraction.ipynb
├── 04_model_training.ipynb
└── README.md
```

### データ形式

各センサファイルは、形状 `(N_frames, 500)` のプレーンテキスト行列です。
- **行** — 時間ウィンドウ（フレーム）
- **列** — 1フレームあたり 500 個の生サンプル（5秒 × 100 Hz）

| 分割 | ユーザー | フレーム数 | ラベル |
|---|---|---|---|
| Train | User 1 | 196,072 | ✓ |
| Validation | Users 2 & 3 | 28,789 | ✓ |
| Test | Users 2 & 3 | 92,726 | ✗（チャレンジ提出用） |

**センサ:** 加速度計、ジャイロスコープ、磁力計（各3軸 = 9チャンネル）  
**装着位置:** Bag, Hand, Hips, Torso

**活動クラス:**

| コード | 活動 | コード | 活動 |
|---|---|---|---|
| 1 | Still | 5 | Car |
| 2 | Walking | 6 | Bus |
| 3 | Run | 7 | Train |
| 4 | Bike | 8 | Subway |

---

## 前処理済みデータ

Notebook 1 は、`.npy` 配列からなる `preprocessed/` ディレクトリを生成します。このフォルダもリポジトリには **含まれていません**。まず `01_data_loading.ipynb` を実行して生成してください。

```text
preprocessed/
├── X_train_Bag.npy         X_val_Bag.npy
├── X_train_Hand.npy        X_val_Hand.npy
├── X_train_Hips.npy        X_val_Hips.npy
├── X_train_Torso.npy       X_val_Torso.npy
├── y_train_{position}.npy  y_val_{position}.npy
│
│   (Notebook 3 により生成)
├── X_feat_train_Hips.npy   X_feat_val_Hips.npy
├── y_feat_train_Hips.npy   y_feat_val_Hips.npy
└── feature_names_Hips.txt
```

配列の形状とおおよそのサイズは次のとおりです。

| ファイル | 形状 | サイズ |
|---|---|---|
| `X_train_{position}.npy` | (196072, 9, 500) | 約 3.5 GB / 個 |
| `X_val_{position}.npy` | (28789, 9, 500) | 約 520 MB / 個 |
| `X_feat_train_Hips.npy` | (196072, ~219) | 約 170 MB |
| `X_feat_val_Hips.npy` | (28789, ~219) | 約 25 MB |

> **保存容量の注意:** 4つすべての位置について完全に前処理を行うには、約 **17 GB** の空きディスク容量が必要です。

---

## インストール

### 必要条件

- Python ≥ 3.10
- Conda または virtualenv を推奨

### セットアップ

```bash
# リポジトリをクローン
git clone https://github.com/<your-username>/SHL-Tutorial.git
cd SHL-Tutorial

# 環境を作成して有効化
conda create -n shl-tutorial python=3.11
conda activate shl-tutorial

# 依存関係をインストール
pip install -r requirements.txt

# Jupyter を起動
jupyter notebook
```

### 依存パッケージ

```text
numpy>=1.26
pandas>=2.0
matplotlib>=3.7
scipy>=1.11
scikit-learn>=1.4
tqdm
jupyter
```

または、直接次のようにインストールできます。

```bash
pip install numpy pandas matplotlib scipy scikit-learn tqdm jupyter
```

---

## ノートブックガイド

### 01 — データ読み込みと前処理

**推定実行時間:** 15〜30分（全データ、4つの位置すべて）

生の `.txt` センサファイルを読み込み、NaN/Inf/分散ゼロのフレームをチェックし、サンプルごとの z-score 正規化を適用して、結合した `(N, 9, 500)` 配列を保存します。

学べる主な概念:
- 時系列のスライディングウィンドウ表現
- サンプル単位と全体単位の正規化の違い
- 遷移ウィンドウに対する多数決によるラベル付け

> **クイック実行:** フル実行の前に数秒でパイプラインを試すには、該当セルで `MAX_FRAMES = 5000` に設定してください。

---

### 02 — データ可視化

**推定実行時間:** 5〜10分（前処理済み配列から読み込み）

モデル化の前にセンサ信号への理解を深めるための、8つの可視化セクションがあります。すべてのプロットは、再利用可能なパラメータ化関数として実装されています。

| セクション | 表示内容 |
|---|---|
| 生信号プロット | 任意のセンサ軸に対するクラス別波形 |
| クラス内変動 | クラス内のばらつきを示すフレーム重ね描き |
| センサ比較 | 同じ活動に対する Acc vs Gyr vs Mag |
| 位置比較 | 4つの携帯位置すべてにおける同じ活動 |
| 統計ボックスプロット | クラスごとの Mean, Std, RMS, Peak-to-peak |
| 相関ヒートマップ | クラス別の軸間 Pearson 相関 |
| FFTスペクトル | クラスごとの支配的な周波数成分 |
| PCA投影 | 単純な特徴量によるクラスの2次元分離性 |

---

### 03 — 特徴量抽出

**推定実行時間:** 5〜10分（全データ）

各 `(9, 500)` の生フレームを、3種類の特徴グループを使って平坦な特徴ベクトルに変換します。

| グループ | 個数 | 例 |
|---|---|---|
| 時間領域 | 13 × 9 = 117 | mean, std, RMS, skewness, kurtosis, ZCR |
| 周波数領域 | 10 × 9 = 90 | dominant frequency, spectral entropy, band energies |
| 軸間特徴 | 12 | SMA, vector magnitude, Acc–Gyr correlation |
| **合計** | **約 219** | （分散ゼロ除去後） |

さらに、特徴品質チェック（NaN/Inf 補完、分散ゼロ除去、外れ値クリッピング）と、軽量な Random Forest による特徴重要度ランキングも含まれます。

---

### 04 — モデル学習と評価

**推定実行時間:** 30〜90分（主に SVM による。下記注意参照）

Notebook 3 の特徴行列を使って、4つの分類器を学習・評価します。

| モデル | 学習データ | 注記 |
|---|---|---|
| Random Forest | 未スケーリング | 200 trees, balanced class weight |
| KNN | スケーリング済み | k=11, distance weighting |
| SVM | スケーリング済み（サブサンプル） | RBF kernel, C=10 — **実用性のため約 30K にサブサンプルすること** |
| HistGradientBoosting | 未スケーリング | 300 rounds, early stopping |

報告される結果: Accuracy、Macro F1、Weighted F1、クラスごとの F1、混同行列、学習時間、推論時間。

> **SVM の警告:** `sklearn.svm.SVC` の RBF カーネルは O(n²)〜O(n³) でスケールします。196K 件すべてのサンプルでの学習は、ほとんどのノートPCでは現実的ではありません。ノートブックには層化サブサンプルのセルが含まれているので、それを使用してください。

---

## 評価に関する注意

SHL Challenge 2026 の **テストセットにはラベルがありません**。これは公式リーダーボード提出専用です。このチュートリアル全体では、ラベル付きの **validation セット**（Users 2 & 3）を擬似テストセットとして使用します。

これは次のことを意味します。
- ここで報告される validation 指標はやや楽観的です。なぜなら、ハイパーパラメータや特徴量の選択が validation 性能の観察に基づいて行われているためです。
- 実運用のパイプラインでは、ハイパーパラメータ調整は訓練データの一部を保持して行い、validation セットは最終評価専用にするべきです。

---

## 結果（Hips 位置、全 train → validation）

以下は参考結果です。正確な数値は、ハードウェア、NumPy/sklearn のバージョン、そして SVM をサブサンプルで学習するかどうかによって変わります。

| モデル | Accuracy | Macro F1 | 学習時間 |
|---|---|---|---|
| Random Forest | 約 75〜80% | 約 70〜75% | 約 3〜5 分 |
| KNN (k=11) | 約 65〜70% | 約 60〜65% | 約 2 分（推論） |
| SVM (subsample) | 約 65〜70% | 約 60〜65% | 約 5〜10 分 |
| HistGradientBoosting | 約 78〜83% | 約 72〜78% | 約 3〜6 分 |

Car、Bus、Train、Subway のような車両移動モードは区別が最も難しく、姿勢は似ている一方で、主に振動周波数のプロファイルが異なります。
