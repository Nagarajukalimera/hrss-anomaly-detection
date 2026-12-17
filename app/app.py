"""Gradio demo:  python app/app.py   (in Colab: run the cell in 05_demo.ipynb)
Upload a CSV of sensor readings (same columns as the dataset) and get a per-row
anomaly score plus a timeline plot."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from src.predict import predict_frame


def run(file):
    raw = pd.read_csv(file.name if hasattr(file, "name") else file)
    res = predict_frame(raw)
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(res.index, res["anomaly_score"], lw=0.8, label="anomaly score")
    ax.fill_between(res.index, 0, res["anomaly_flag"], alpha=0.25, color="red", label="flagged")
    if "Labels" in res:
        ax.fill_between(res.index, 0, -res["Labels"] * 0.1, color="black", alpha=0.5, label="true anomaly")
    ax.set_xlabel("row"); ax.set_ylabel("score"); ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    summary = f"{int(res.anomaly_flag.sum())} of {len(res)} rows flagged ({res.anomaly_flag.mean():.1%})"
    return summary, fig, res[["Timestamp", "anomaly_score", "anomaly_flag"]].head(200)


demo = gr.Interface(
    fn=run, inputs=gr.File(label="Sensor readings CSV", file_types=[".csv"]),
    outputs=[gr.Textbox(label="Summary"), gr.Plot(label="Timeline"), gr.Dataframe(label="First 200 rows")],
    title="HRSS anomaly detector", description="Upload readings from the high-rack storage system.",
)

if __name__ == "__main__":
    demo.launch()
