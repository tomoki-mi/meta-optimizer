import streamlit as st
import pandas as pd
import torch
import os
import json
from meta_optimizer.registry import load_available_functions
from meta_optimizer.optimizer import BayesianOptimizer
from meta_optimizer.utils import dataframe_to_excel_bytes, excel_bytes_to_dataframe
from meta_optimizer.agent import ResearchAgent
from langchain_google_genai import ChatGoogleGenerativeAI


# --- Page Configuration ---
st.set_page_config(
    page_title="Meta-Optimizer",
    layout="wide",
)

# --- State Management ---
if 'optimization_history' not in st.session_state:
    st.session_state.optimization_history = None
if 'uploaded_data' not in st.session_state:
    st.session_state.uploaded_data = None

# --- UI Layout ---
st.title("ベイズ最適化による物性探索システム (Meta-Optimizer)")
st.write(
    "最適化したい計算手法を選択し、各パラメータの探索範囲と実行回数を指定してください。"
    "システムが最適なパラメータの組み合わせを自動的に探索します。"
)
st.divider()

# --- AI Agent Section ---
with st.expander("AIエージェントによる計算手法の自動探索・実装", expanded=False):
    st.write(
        "最適化したい物性を入力すると、AIエージェントが関連する計算手法をWebから調査し、"
        "最適化のためのダミー関数を自動で生成・登録します。"
    )

    google_api_key = st.text_input(
        "Google APIキー",
        type="password",
        help="Gemini APIを利用するために、ご自身のGoogle APIキーを入力してください。"
    )

    property_name_to_research = st.text_area(
        "調査する物性名",
        placeholder="例: 触媒活性、吸着エネルギー、バンドギャップ"
    )

    run_agent_button = st.button("調査・実装を開始", key="run_agent")

    if run_agent_button:
        if not google_api_key:
            st.error("Google APIキーを入力してください。")
        elif not property_name_to_research:
            st.error("調査する物性名を入力してください。")
        else:
            try:
                with st.spinner(f"「{property_name_to_research}」について調査し、実装しています..."):
                    # Initialize the LLM with grounding enabled
                    llm = ChatGoogleGenerativeAI(
                        model="gemini-1.5-flash",
                        google_api_key=google_api_key,
                        grounding_source="web"
                    )

                    # Initialize and run the agent
                    agent = ResearchAgent(llm)
                    agent.run(property_name=property_name_to_research)

                st.success("新しい計算手法が正常に登録されました。ページをリロードしてドロップダウンから選択してください。")
                st.rerun()

            except Exception as e:
                st.exception(e)


# --- Load available functions ---
available_functions = load_available_functions()
function_names = list(available_functions.keys())


# --- Main Application Area ---
left_column, right_column = st.columns(2)

# --- Left Column: Configuration ---
with left_column:
    st.header("1. 設定")

    # Step 1: Select Calculation Method
    st.subheader("計算手法の選択")
    selected_function_name = st.selectbox(
        label="最適化する計算手法を選択してください。",
        options=function_names,
        format_func=lambda name: available_functions[name]["metadata"].get("name", name),
    )

    if selected_function_name:
        selected_function_callable = available_functions[selected_function_name]["callable"]
        selected_function_metadata = available_functions[selected_function_name]["metadata"]
        # Attach metadata to the callable for the optimizer to use
        selected_function_callable.metadata = selected_function_metadata

        st.info(f'**説明:** {selected_function_metadata["description"]}')

        # Step 2: Configure Search Space
        st.subheader("探索空間の設定")
        st.write("各パラメータの探索範囲（最小値と最大値）を指定してください。")

        params_config = {}
        bounds_list = []
        for param in selected_function_metadata["parameters"]:
            param_name = param["name"]
            min_val, max_val = float(param["min"]), float(param["max"])

            selected_range = st.slider(
                label=f'{param["label"]} ({param_name})',
                min_value=min_val,
                max_value=max_val,
                value=(min_val, max_val),
                key=f"slider_{selected_function_name}_{param_name}" # Unique key
            )
            params_config[param_name] = selected_range
            bounds_list.append(list(selected_range))

        # Convert bounds to the torch tensor format required by BoTorch
        bounds = torch.tensor(bounds_list, dtype=torch.double).T


        # Step 3: Set Iteration Count
        st.subheader("実行設定")
        num_iterations = st.number_input(
            label="最適化のイテレーション回数（試行回数）",
            min_value=1,
            value=20,
            step=1,
        )

        # Step 4: Progress Management
        st.subheader("進捗の保存・復旧")

        uploaded_file = st.file_uploader(
            "既存の実験データ（Excel）をアップロードして最適化を再開できます。",
            type=["xlsx"]
        )
        if uploaded_file:
            st.session_state.uploaded_data = excel_bytes_to_dataframe(uploaded_file.getvalue())
            if st.session_state.uploaded_data is not None:
                st.success("ファイルが正常に読み込まれました。実行ボタンを押すとこのデータを初期値として使用します。")
                st.dataframe(st.session_state.uploaded_data.head(), use_container_width=True)
            else:
                st.error("ファイルの読み込みに失敗しました。形式を確認してください。")

        # Button to start optimization
        run_button = st.button("最適化を実行", type="primary", use_container_width=True)
    else:
        st.warning("計算手法が登録されていません。AIエージェントを使って新しい手法を登録してください。")
        run_button = False


# --- Right Column: Results & Monitoring ---
with right_column:
    st.header("2. 実行結果")

    if run_button:
        with st.spinner("最適化を実行中..."):
            try:
                optimizer = BayesianOptimizer(
                    objective_function=selected_function_callable,
                    bounds=bounds,
                    initial_data=st.session_state.uploaded_data
                )
                history = optimizer.run_optimization(num_iterations=num_iterations)
                st.session_state.optimization_history = history
                st.rerun() # Rerun the script to update the UI immediately
            except Exception as e:
                st.exception(e)

    st.subheader("探索履歴")
    if st.session_state.optimization_history is not None:
        history_df = st.session_state.optimization_history
        st.dataframe(history_df, use_container_width=True)

        excel_data = dataframe_to_excel_bytes(history_df)
        st.download_button(
           label="履歴をExcelにダウンロード",
           data=excel_data,
           file_name='optimization_history.xlsx',
           mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
           use_container_width=True
        )
    else:
        st.info("最適化を実行すると、ここに探索の履歴が表示されます。")

    st.subheader("最適化の進捗")
    if st.session_state.optimization_history is not None:
        history_df = st.session_state.optimization_history
        # Find the best value at each step
        best_values = history_df['objective'].expanding().min().reset_index(drop=True)
        st.line_chart(best_values)
    else:
        # Placeholder chart
        st.line_chart()
