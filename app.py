import streamlit as st
import skrf as rf
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import tempfile
import io
import re

st.set_page_config(page_title="📡 Advanced Antenna S-Parameter Analyzer", layout="wide")
st.title("📡 Advanced Antenna S-Parameter Analyzer")

uploaded_file = st.file_uploader(
    "📤 Upload S-parameter file (.s1p, .s2p, .s3p, .s4p, .csv)",
    type=["s1p", "s2p", "s3p", "s4p", "csv"]
)

if uploaded_file is not None:
    filename = uploaded_file.name.lower()

    # ==========================
    # CSV HANDLING
    # ==========================
    if filename.endswith(".csv"):
        try:
            raw = uploaded_file.getvalue().decode("utf-8", errors="ignore")
            raw = re.sub(r'["“”‘’]', '', raw)  # remove quotes

            # Detect separator automatically
            for sep in [",", ";", "\t"]:
                df = pd.read_csv(io.StringIO(raw), sep=sep)
                if df.shape[1] > 1:
                    break

            # Clean column names
            df.columns = df.columns.str.strip().str.replace(r"[^A-Za-z0-9_]", "", regex=True)

            # Convert all to numeric, coerce errors
            df = df.apply(pd.to_numeric, errors='coerce')

            st.success("✅ CSV Loaded Successfully")
            st.write("**Detected Columns:**", list(df.columns))

            # Detect Theta/Frequency column
            possible_x = [c for c in df.columns if re.search(r"(theta|freq|angle)", c, re.IGNORECASE)]
            if not possible_x:
                st.error("⚠️ Could not detect 'Theta' or 'Frequency' column.")
                st.stop()

            x_col = possible_x[0]
            y_cols = [c for c in df.columns if c != x_col]

            # Drop rows with NaNs in x_col
            df = df.dropna(subset=[x_col])
            df_filtered = df.copy()

            # Slider for x range
            x_min, x_max = float(df[x_col].min()), float(df[x_col].max())
            x_min, x_max = st.slider(f"Select {x_col} range:", x_min, x_max, (x_min, x_max))
            df_filtered = df[(df[x_col]>=x_min) & (df[x_col]<=x_max)]

            # Scale option
            scale_option = st.radio("Select scale:", ["Linear", "dB"], index=1, horizontal=True)

            # Multi-select S-parameters
            selected_params = st.multiselect("Select S-parameters to visualize:", y_cols, default=y_cols)

            # Plot CSV S-parameters
            if selected_params:
                plot_df = df_filtered.copy()
                if scale_option == "dB":
                    for col in selected_params:
                        plot_df[col] = 20 * np.log10(np.abs(plot_df[col]))
                fig = px.line(plot_df, x=x_col, y=selected_params, title=f"S-Parameters ({scale_option})")
                fig.update_layout(template="plotly_white", yaxis_title="|S| (dB)" if scale_option=="dB" else "|S| (Linear)")
                st.plotly_chart(fig, use_container_width=True)

            # Convert CSV to dummy .s2p
            convert_checkbox = st.checkbox("Convert CSV to dummy .s2p (for skrf plotting)")
            if convert_checkbox:
                if len(y_cols) < 2:
                    st.warning("Need at least 2 S-parameters to convert to 2-port .s2p")
                else:
                    mags = df[y_cols[:2]].values  # take first 2 columns as 2-port example
                    phases = np.zeros_like(mags)
                    s_complex = mags * np.exp(1j * np.deg2rad(phases))
                    freq_hz = df[x_col].values * 1e9

                    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".s2p")
                    with open(temp_file.name, "w") as f:
                        f.write("# GHz S RI R 50\n")
                        for i in range(len(freq_hz)):
                            f.write(f"{freq_hz[i]/1e9:.6f} "
                                    f"{s_complex[i,0].real:.6f} {s_complex[i,0].imag:.6f} "
                                    f"{s_complex[i,1].real:.6f} {s_complex[i,1].imag:.6f} "
                                    f"0 0 0 0\n")
                    st.success(f"CSV converted to .s2p: {temp_file.name}")
                    uploaded_file = temp_file.name  # update for skrf plotting

        except Exception as e:
            st.error(f"❌ Error processing CSV: {e}")
            st.stop()

    # ==========================
    # TOUCHSTONE FILE HANDLING
    # ==========================
    try:
        net = rf.Network(uploaded_file)
        n_ports = net.nports
        st.write(f"Detected {n_ports}-port network")
        st.write(f"Frequency range: {net.f[0]/1e9:.2f} GHz – {net.f[-1]/1e9:.2f} GHz")

        # Frequency slider
        freq_min, freq_max = st.slider(
            "Select frequency range (GHz):",
            float(net.f[0]/1e9),
            float(net.f[-1]/1e9),
            (float(net.f[0]/1e9), float(net.f[-1]/1e9))
        )
        idx_min = np.argmin(np.abs(net.f/1e9 - freq_min))
        idx_max = np.argmin(np.abs(net.f/1e9 - freq_max)) + 1

        # Multi-select S-parameters
        options = [f"S{i+1}{j+1}" for i in range(n_ports) for j in range(n_ports)]
        selected_params = st.multiselect("Select S-parameters to plot (Touchstone):", options, default=[options[0]])

        scale_option = st.radio("Select scale (Touchstone):", ["Linear", "dB"], index=1, key="ts_scale")

        if selected_params:
            fig = go.Figure()
            for param in selected_params:
                i = int(param[1]) - 1
                j = int(param[2]) - 1
                if i >= net.nports or j >= net.nports:
                    continue  # skip invalid
                y = np.abs(net.s[idx_min:idx_max, i, j])
                if scale_option=="dB":
                    y = 20*np.log10(y)
                fig.add_trace(go.Scatter(x=net.f[idx_min:idx_max]/1e9, y=y, mode="lines", name=param))

            fig.update_layout(
                title=f"S-Parameters vs Frequency ({scale_option})",
                xaxis_title="Frequency (GHz)",
                yaxis_title="|S| (dB)" if scale_option=="dB" else "Magnitude |S| (Linear)",
                template="plotly_white"
            )
            st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"❌ Error reading Touchstone file: {e}")
