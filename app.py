from __future__ import annotations

from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.interpret import (
    load_dataset_for_reverse_task,
    make_class_spectra_plot,
    make_importance_plot,
    summarize_results,
    train_rf_for_center,
)
from src.predict import load_models, predict_from_file


st.set_page_config(page_title="Raman Inference", layout="centered")

st.title("Raman Inference")
st.write("1. Загрузите файл. 2. Выберите center. 3. Выберите region. 4. Нажмите Predict.")


@st.cache_resource
def _load_models_cached():
    return load_models()


try:
    models = _load_models_cached()
    st.success(f"Модели загружены из: {models['models_dir']}")
except Exception as exc:
    st.error(f"Ошибка загрузки моделей: {exc}")
    st.stop()


infer_tab, reverse_tab = st.tabs(["Inference", "Reverse Task"])

with infer_tab:
    uploaded = st.file_uploader("Upload Raman TXT file", type=["txt"])
    center_choice = st.selectbox("Center", ["Auto detect", "1500", "2900"], index=0)
    region_choice = st.selectbox("Region", ["Auto detect", "cortex", "striatum", "cerebellum"], index=0)

    if st.button("Predict", type="primary"):
        if uploaded is None:
            st.error("Сначала загрузите TXT-файл.")
            st.stop()

        center = None if center_choice == "Auto detect" else int(center_choice)
        region = None if region_choice == "Auto detect" else region_choice

        try:
            with st.status("Running inference...", expanded=True) as status:
                st.write("Parsing file and preprocessing point spectra...")
                t0 = time.perf_counter()
                result = predict_from_file(
                    file_path_or_buffer=uploaded,
                    filename=uploaded.name,
                    center=center,
                    region=region,
                    models=models,
                )
                elapsed = time.perf_counter() - t0
                status.update(label=f"Inference completed in {elapsed:.2f}s", state="complete")

            st.subheader("Prediction")
            st.write(f"**Predicted class:** `{result['predicted_label']}`")
            st.write(f"Center used: `{result['center_used']}`")
            st.write(f"Region used: `{result['region_used']}`")
            st.write(f"Map points used: `{result['n_points']}`")

            st.subheader("Point-wise vote distribution")
            st.json(result["point_distribution"])

            st.subheader("Mean Spectrum (preprocessed points average)")
            mean_spectrum = np.asarray(result["mean_spectrum"])
            wave_axis = result.get("wave_axis")

            fig, ax = plt.subplots(figsize=(9, 4))
            x = np.asarray(wave_axis) if wave_axis is not None and len(wave_axis) == len(mean_spectrum) else np.arange(len(mean_spectrum))
            ax.plot(x, mean_spectrum, lw=1.6)
            ax.set_xlabel("Wave" if wave_axis is not None and len(wave_axis) == len(mean_spectrum) else "Index")
            ax.set_ylabel("Intensity")
            ax.set_title(f"Mean spectrum (center={result['center_used']})")
            ax.grid(alpha=0.3)
            st.pyplot(fig)

        except Exception as exc:
            st.error(f"Inference error: {exc}")

with reverse_tab:
    st.subheader("Обратная задача: важные спектральные области")

    default_data_path = str((Path(__file__).resolve().parent.parent / "data"))
    data_root = st.text_input("Data folder path", value=default_data_path)
    use_region_ohe = st.checkbox("Use region_group one-hot", value=True)
    top_k = st.slider("Top-k important indices", min_value=5, max_value=30, value=10, step=1)
    q_thr = st.slider("Importance quantile for ranges", min_value=0.70, max_value=0.99, value=0.90, step=0.01)

    if st.button("Run reverse analysis"):
        try:
            with st.spinner("Loading and preprocessing dataset..."):
                df = load_dataset_for_reverse_task(data_root)

            st.write(f"Loaded files: {len(df)}")
            st.dataframe(
                df.groupby(["center", "label"]).size().rename("count").reset_index(),
                use_container_width=True,
            )

            results = []
            for center_value in [1500, 2900]:
                df_center = df[df["center"].astype(int) == center_value].copy()
                if df_center.empty:
                    st.warning(f"No files for center={center_value}")
                    continue

                with st.spinner(f"Training RF interpretation model for center={center_value}..."):
                    res = train_rf_for_center(
                        df_center=df_center,
                        center_value=center_value,
                        use_region_ohe=use_region_ohe,
                        group_col="group",
                        top_k=top_k,
                        quantile_threshold=q_thr,
                        random_state=42,
                    )
                results.append(res)

                st.markdown(f"### Center {center_value}")
                st.write(f"Accuracy: `{res['test_accuracy']:.4f}` | Macro F1: `{res['test_macro_f1']:.4f}`")
                st.code(res["classification_report"])
                st.dataframe(res["top_df"], use_container_width=True)
                st.write("Important ranges:", res["important_ranges"])

                st.pyplot(make_importance_plot(res))
                st.pyplot(make_class_spectra_plot(res))

            if results:
                st.markdown("### Summary")
                st.dataframe(summarize_results(results), use_container_width=True)
            else:
                st.warning("No reverse-task results were produced.")

        except Exception as exc:
            st.error(f"Reverse-task error: {exc}")
