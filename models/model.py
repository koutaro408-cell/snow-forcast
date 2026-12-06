# %% [markdown]
# # 降雪量の2027年予測（LSTM）
# データを「学習用 / 検証用 / テスト用」に分けて、2027年の月別降雪量を予測します。
# 
# - テスト用 : その他 = 20 : 80
# - 検証用 : 学習用 = 30 : 70（「その他」の中での割合）
# - 時系列データなので、シャッフルせず**古い順**に分けます（`shuffle=False`）
# - 平均値や標準化の基準は学習用データだけで作ります（検証用・テスト用の情報を使わないため）
# - RMSE・MAEは計算して変数に保存するだけで、画面には表示しません（実行して表示されるのは予測した降雪量だけ）

# %%
import os
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import metrics

# %% [markdown]
# ## データの読み込み

# %%
# データの読み込み
df = pd.read_excel('最終課題.xlsx', sheet_name='Sheet1')
df.head(3)

# %%
# データの形を確認
df.shape

# %% [markdown]
# 時系列データなので年月順に並べ、季節を表す列（月・sin・cos）を追加します。

# %%
# 年月順に並べ替え
df = df.sort_values('年月').reset_index(drop=True)

# 季節を表す列の追加
df['月'] = df['年月'].dt.month
df['month_sin'] = np.sin(2 * np.pi * df['月'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['月'] / 12)

# %% [markdown]
# ## 欠損値の確認

# %%
# 欠損値の確認
df.isnull().sum()

# %% [markdown]
# 風向は文字なので、ダミー変数に変換します。

# %%
# 風向のダミー変数化
df = pd.get_dummies(df, columns=['風向'], dtype=float)
df.head(3)

# %% [markdown]
# ## 入力変数と出力変数の切り分け

# %%
# 入力変数と出力変数の切り分け
t = df['降雪量合計(cm)'].values
x = df.drop(['年月', '降雪量合計(cm)'], axis=1)

# 月（あとで使う）
months = df['月'].values

# %% [markdown]
# ## データの分割
# 1. 与えられたデータを「テスト用 : その他 = 20 : 80」に分割
# 2. 「その他」を「検証用 : 学習用 = 30 : 70」に分割
# 
# 時系列なので `shuffle=False` にして、古い順に 学習用 → 検証用 → テスト用 となるようにします。

# %%
# テスト用データセット : その他 = 20 : 80
x_train_val, x_test, t_train_val, t_test = train_test_split(x, t, test_size=0.2, shuffle=False)

# 検証用データセット : 学習用データセット = 30 : 70
x_train, x_val, t_train, t_val = train_test_split(x_train_val, t_train_val, test_size=0.3, shuffle=False)

# %%
x_train.shape, x_val.shape, x_test.shape

# %% [markdown]
# ## 欠損値の補完
# 平均値で補完します。平均値は**学習用データだけ**で計算し、検証用・テスト用にも同じ値を使います。

# %%
# 学習用データの平均値
train_mean = x_train.mean()

# 欠損値を平均値で補完
x_train = x_train.fillna(train_mean)
x_val = x_val.fillna(train_mean)
x_test = x_test.fillna(train_mean)

# %%
# 欠損値の確認
x_train.isnull().sum().sum(), x_val.isnull().sum().sum(), x_test.isnull().sum().sum()

# %% [markdown]
# ## 標準化
# 学習用データで `fit` し、検証用・テスト用は `transform` だけします。

# %%
# 入力変数の標準化
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_val = scaler.transform(x_val)
x_test = scaler.transform(x_test)

# 降雪量（出力変数）の標準化
t_scaler = StandardScaler()
t_scaler.fit(t_train.reshape(-1, 1))

# %% [markdown]
# ## シーケンスの作成
# 「過去12ヶ月 → 翌月」の形にデータを並べます。最後の列が降雪量です。

# %%
# 全期間を1つに並べ直す（学習用 → 検証用 → テスト用）
x_all = np.vstack([x_train, x_val, x_test])
t_all = t_scaler.transform(t.reshape(-1, 1))
series = np.hstack([x_all, t_all])

seq_len = 12

# 各データセットの境目
train_end = len(x_train)
val_end = len(x_train) + len(x_val)
n_all = len(series)
series.shape

# %%
# 直前12ヶ月を入力、その翌月を正解にする（正解は start〜end の月）
def make_sequences(series, start, end):
    xs, ys = [], []
    for i in range(max(start, seq_len), end):
        xs.append(series[i - seq_len:i])
        ys.append(series[i])
    xs = torch.tensor(np.array(xs), dtype=torch.float32)
    ys = torch.tensor(np.array(ys), dtype=torch.float32)
    return xs, ys

# %% [markdown]
# ## モデルの宣言

# %%
class SnowLSTM(nn.Module):
    def __init__(self, n_features, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, n_features),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])  # 最後の時点の出力から翌月を予測

# %%
# ハイパーパラメータ
hidden_dim = 64
epochs = 200


# モデルの学習
def train_model(x_seq, y_seq):
    # 乱数の固定
    np.random.seed(42)
    torch.manual_seed(42)

    # モデルの宣言
    net = SnowLSTM(x_seq.shape[2], hidden_dim)

    # 損失関数の選択
    loss_fn = nn.MSELoss()

    # 最適化手法の選択
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-4)

    # データローダー
    loader = DataLoader(TensorDataset(x_seq, y_seq), batch_size=16, shuffle=True)

    for epoch in range(epochs):
        net.train()
        for bx, by in loader:
            optimizer.zero_grad()
            loss = loss_fn(net(bx), by)
            loss.backward()
            optimizer.step()
    return net

# %% [markdown]
# ## 学習（学習用データ）

# %%
# 学習用データのシーケンス
x_seq_train, y_seq_train = make_sequences(series, 0, train_end)

# 学習
net = train_model(x_seq_train, y_seq_train)

# %% [markdown]
# ## 検証用・テスト用データでの評価
# RMSE・MAEは計算して変数に保存するだけで、画面には表示しません。
# （確認したいときは `rmse_val` などを実行してください）

# %%
no_snow_months = [5, 6, 7, 8, 9, 10]  # 降雪量を0にする月


# 推論（start〜end の各月を、実際の過去12ヶ月から予測する）
def predict_snow(net, start, end):
    x_seq, _ = make_sequences(series, start, end)

    net.eval()
    with torch.no_grad():
        y_pred = net(x_seq)[:, -1].numpy()

    # cmに戻す
    y_pred = t_scaler.inverse_transform(y_pred.reshape(-1, 1)).ravel()

    # 降雪のない月・マイナスの値は0にする
    y_pred = np.where(np.isin(months[start:end], no_snow_months) | (y_pred < 0), 0, y_pred)
    return y_pred

# %%
# 検証用データ
y_pred_val = predict_snow(net, train_end, val_end)
rmse_val = np.sqrt(metrics.mean_squared_error(t_val, y_pred_val))
mae_val = metrics.mean_absolute_error(t_val, y_pred_val)

# テスト用データ
y_pred_test = predict_snow(net, val_end, n_all)
rmse_test = np.sqrt(metrics.mean_squared_error(t_test, y_pred_test))
mae_test = metrics.mean_absolute_error(t_test, y_pred_test)

# %% [markdown]
# ## 全データで学習し直し

# %%
# 全データのシーケンス
x_seq_all, y_seq_all = make_sequences(series, seq_len, n_all)

# 学習
net = train_model(x_seq_all, y_seq_all)

# %% [markdown]
# ## 学習したモデルの保存
# `models` フォルダを作り、その中に `model.pkl` として保存します。
# `pickle` はモデルの重みをファイルに書き出して保存するためのライブラリです。

# %%
# models フォルダの作成（すでにある場合はそのまま）
os.makedirs('models', exist_ok=True)

# 学習したモデルをファイルに保存
# 'wb' は書き込みモードを意味します（binary write mode）
with open('models/model.pkl', 'wb') as f:
    pickle.dump(net, f)

# %%
# 保存できたか確認
os.listdir('models')

# %%
# 保存したモデルの読み込み（確認用）
# 'rb' は読み込みモードを意味します（binary read mode）
with open('models/model.pkl', 'rb') as f:
    loaded_net = pickle.load(f)

loaded_net

# %% [markdown]
# ## 2027年の予測（推論）
# 2026年1月から1ヶ月ずつ予測していきます。
# 前の月の予測を次の入力に使うため、2027年を出すには2026年分も計算が必要です（出力は2027年のみ）。

# %%
# 月・sin・cos を正しい値（標準化済み）にするための関数
cols = list(x.columns)

def scale_value(col, value):
    i = cols.index(col)
    return (value - scaler.mean_[i]) / scaler.scale_[i]


future_dates = pd.date_range('2026-01-01', '2027-12-01', freq='MS')
window = torch.tensor(series[-seq_len:], dtype=torch.float32).unsqueeze(0)  # 直近12ヶ月
n_features = series.shape[1]
predictions = []

net.eval()
with torch.no_grad():
    for date in future_dates:
        # 翌月の予測
        next_step = net(window).squeeze(0).numpy()

        # 月・sin・cos は正しい値で上書き（季節がズレないように）
        m = date.month
        next_step[cols.index('月')] = scale_value('月', m)
        next_step[cols.index('month_sin')] = scale_value('month_sin', np.sin(2 * np.pi * m / 12))
        next_step[cols.index('month_cos')] = scale_value('month_cos', np.cos(2 * np.pi * m / 12))

        # 降雪量をcmに戻して補正（降雪のない月・マイナスの値は0）
        snow_cm = t_scaler.inverse_transform([[next_step[-1]]])[0, 0]
        if m in no_snow_months or snow_cm < 0:
            snow_cm = 0.0
        predictions.append(snow_cm)

        # 補正後の降雪量を標準化し直して、次の入力に追加
        next_step[-1] = t_scaler.transform([[snow_cm]])[0, 0]
        next_row = torch.tensor(next_step, dtype=torch.float32).view(1, 1, n_features)
        window = torch.cat([window[:, 1:, :], next_row], dim=1)

# %% [markdown]
# ## 2027年の降雪量

# %%
df_future = pd.DataFrame({
    '年月': future_dates.strftime('%Y-%m'),
    '年': future_dates.year,
    '予測_降雪量合計(cm)': np.round(predictions, 2),
})

# 2027年だけ取り出す
df_2027 = df_future[df_future['年'] == 2027][['年月', '予測_降雪量合計(cm)']]

df_2027

artifact = {
    "state_dict": net.state_dict(),
    "n_features": series.shape[1],
    "hidden_dim": hidden_dim,
    "seq_len": seq_len,
    "cols": cols,
    "scaler": scaler,
    "t_scaler": t_scaler,
    "series": series,
    "no_snow_months": no_snow_months,
}
with open("models/model.pkl", "wb") as f:
    pickle.dump(artifact, f)