import pickle
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

st.set_page_config(page_title="2027年 降雪量予測アプリ", layout="wide")


class SnowLSTM(nn.Module):
    def __init__(self, n_features: int, hidden_dim: int):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, hidden_dim, num_layers=2, batch_first=True, dropout=0.2
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, n_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


@st.cache_resource
def load_model_and_data(pkl_path: str = "models/model.pkl"):
    with open(pkl_path, "rb") as f:
        artifact = pickle.load(f)

    model = SnowLSTM(
        n_features=artifact["n_features"],
        hidden_dim=artifact["hidden_dim"],
    )
    model.load_state_dict(artifact["state_dict"])
    model.eval()
    return model, artifact


def predict_2027(model: nn.Module, artifact: dict, clip_zero: bool = True) -> pd.DataFrame:
    cols = artifact["cols"]
    scaler = artifact["scaler"]
    t_scaler = artifact["t_scaler"]
    series = artifact["series"]
    seq_len = artifact["seq_len"]
    no_snow_months = set(artifact["no_snow_months"])

    def scale_value(col_name: str, val: float) -> float:
        idx = cols.index(col_name)
        return (val - scaler.mean_[idx]) / scaler.scale_[idx]

    future_dates = pd.date_range("2026-01-01", "2027-12-01", freq="MS")
    window = torch.tensor(series[-seq_len:], dtype=torch.float32).unsqueeze(0)
    n_features = series.shape[1]
    predictions = []

    with torch.no_grad():
        for dt in future_dates:
            next_step = model(window).squeeze(0).numpy().copy()

            m = dt.month
            next_step[cols.index("月")] = scale_value("月", m)
            next_step[cols.index("month_sin")] = scale_value(
                "month_sin", np.sin(2 * np.pi * m / 12)
            )
            next_step[cols.index("month_cos")] = scale_value(
                "month_cos", np.cos(2 * np.pi * m / 12)
            )

            snow_cm = float(t_scaler.inverse_transform([[next_step[-1]]])[0, 0])
            if clip_zero and (m in no_snow_months or snow_cm < 0):
                snow_cm = 0.0
            predictions.append(snow_cm)

            next_step[-1] = float(t_scaler.transform([[snow_cm]])[0, 0])
            next_row = torch.tensor(next_step, dtype=torch.float32).view(1, 1, n_features)
            window = torch.cat([window[:, 1:, :], next_row], dim=1)

    df_future = pd.DataFrame(
        {
            "年月": future_dates.strftime("%Y-%m"),
            "年": future_dates.year,
            "月": future_dates.month,
            "予測_降雪量合計(cm)": np.round(predictions, 2),
        }
    )
    return df_future[df_future["年"] == 2027][["年月", "月", "予測_降雪量合計(cm)"]].reset_index(
        drop=True
    )


st.title("2027年 月別降雪量予測（LSTM）")
st.write("学習済みLSTMモデルを使って、2027年の月別降雪量合計（cm）を予測します。")

try:
    model, artifact = load_model_and_data()
except FileNotFoundError:
    st.error("models/model.pkl が見つかりません。先に models/model.py を実行してください。")
    st.stop()

# ユーザー操作UI（要件②）
selected_months = st.multiselect(
    "表示する月を選択",
    options=list(range(1, 13)),
    default=[1, 2, 3, 11, 12],
    format_func=lambda m: f"{m}月",
)
clip_zero = st.checkbox("降雪のない月（5〜10月）やマイナス値を 0 cm に補正する", value=True)

if st.button("予測を実行"):
    df_2027 = predict_2027(model, artifact, clip_zero=clip_zero)
    df_view = df_2027[df_2027["月"].isin(selected_months)] if selected_months else df_2027

    st.subheader("予測結果（表）")
    st.dataframe(df_view[["年月", "予測_降雪量合計(cm)"]], use_container_width=True)

    st.subheader("予測結果（グラフ）")
    st.bar_chart(df_view.set_index("年月")["予測_降雪量合計(cm)"])