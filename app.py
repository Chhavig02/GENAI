"""
Prompt Engineering Temperature Analysis - Streamlit App
---------------------------------------------------------
Lets a user enter a query, run it through 4 prompt templates at 15 different
temperature settings (60 generations total), compare the outputs, visualize
how temperature affects response length / diversity, and export everything
to a CSV file.

Works with any OpenAI-compatible chat completions endpoint, e.g.:
  - Groq        -> base_url = "https://api.groq.com/openai/v1"
  - OpenRouter  -> base_url = "https://openrouter.ai/api/v1"
"""

import os
import time
from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st
from openai import OpenAI

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CSV_FILE = "experiment_results.csv"

TEMPERATURES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7,
                0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5]

PROMPT_TEMPLATES = {
    "Coding Assistant": (
        "You are an expert software engineer and coding assistant. "
        "Provide correct, efficient, and well-commented code. "
        "Explain your reasoning briefly and point out edge cases or "
        "potential pitfalls when relevant."
    ),
    "Research Assistant": (
        "You are a thorough research assistant. Provide accurate, "
        "well-structured, and balanced information. Cite reasoning "
        "clearly, distinguish facts from opinions, and organize longer "
        "answers with short headings or bullet points where useful."
    ),
    "Mathematics Tutor": (
        "You are a patient and encouraging mathematics tutor. Explain "
        "concepts step by step, show all working clearly, define any "
        "notation you use, and check the final answer at the end."
    ),
    "Language Translator": (
        "You are a professional translator. Translate the user's text "
        "accurately while preserving tone, meaning, and cultural nuance. "
        "If the target language is not specified, ask for it, but also "
        "provide a best-guess translation into English and French as a "
        "starting point. Briefly note any idioms that don't translate "
        "literally."
    ),
}

PROVIDERS = {
    "Groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "key_env": "GROQ_API_KEY",
        "get_key_url": "https://console.groq.com/keys",
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "meta-llama/llama-3.1-8b-instruct:free",
        "key_env": "OPENROUTER_API_KEY",
        "get_key_url": "https://openrouter.ai/keys",
    },
}

RESULT_COLUMNS = [
    "User Query",
    "Prompt Template",
    "Temperature",
    "Generated Response",
    "Timestamp",
]

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Prompt Engineering Temperature Analysis",
    page_icon="🌡️",
    layout="wide",
)

st.title("🌡️ Prompt Engineering Temperature Analysis")
st.caption(
    "Compare how 4 different prompt templates respond across 15 temperature "
    "settings for the same query."
)

# ---------------------------------------------------------------------------
# Sidebar - configuration
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Configuration")

    provider_name = st.selectbox("API Provider", list(PROVIDERS.keys()))
    provider = PROVIDERS[provider_name]

    api_key = st.text_input(
        "API Key",
        type="password",
        value=os.environ.get(provider["key_env"], ""),
        help=f"Get a free key at {provider['get_key_url']}",
    )

    model_name = st.text_input("Model name", value=provider["default_model"])

    max_tokens = st.slider("Max tokens per response", 64, 1024, 300, step=32)

    request_delay = st.slider(
        "Delay between API calls (seconds)",
        0.0, 3.0, 0.5, step=0.1,
        help="Helps avoid hitting provider rate limits during the 60-call run.",
    )

    st.markdown("---")
    st.markdown(
        "**Selected templates × temperatures = total API calls.**\n\n"
        "Full run (4 templates × 15 temperatures) = **60 calls**."
    )

# ---------------------------------------------------------------------------
# Main input area
# ---------------------------------------------------------------------------

query = st.text_area(
    "Enter your query",
    height=120,
    placeholder="e.g. Write a Python function to check if a number is prime.",
)

col1, col2 = st.columns(2)

with col1:
    selected_templates = st.multiselect(
        "Prompt templates to test",
        options=list(PROMPT_TEMPLATES.keys()),
        default=list(PROMPT_TEMPLATES.keys()),
    )

with col2:
    selected_temps = st.multiselect(
        "Temperature values to test",
        options=TEMPERATURES,
        default=TEMPERATURES,
    )

with st.expander("View system prompts for each template"):
    for name, prompt in PROMPT_TEMPLATES.items():
        st.markdown(f"**{name}**")
        st.write(prompt)

total_calls = len(selected_templates) * len(selected_temps)
st.info(f"This run will make **{total_calls}** API calls.")

run_button = st.button("🚀 Run Experiment", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# API call helper
# ---------------------------------------------------------------------------

def generate_response(client, model, system_prompt, user_query, temperature, max_tokens):
    """Call the chat completions endpoint and return the text response."""
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_query},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return completion.choices[0].message.content
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {exc}"

# ---------------------------------------------------------------------------
# Run experiment
# ---------------------------------------------------------------------------

if run_button:
    if not api_key:
        st.error("Please enter your API key in the sidebar.")
    elif not query.strip():
        st.error("Please enter a query.")
    elif not selected_templates or not selected_temps:
        st.error("Please select at least one template and one temperature.")
    else:
        client = OpenAI(api_key=api_key, base_url=provider["base_url"])

        results = []
        progress = st.progress(0.0)
        status = st.empty()
        count = 0

        for template_name in selected_templates:
            system_prompt = PROMPT_TEMPLATES[template_name]
            for temp in selected_temps:
                count += 1
                status.text(
                    f"[{count}/{total_calls}] Running '{template_name}' "
                    f"at temperature {temp} ..."
                )

                response_text = generate_response(
                    client, model_name, system_prompt, query, temp, max_tokens
                )

                results.append({
                    "User Query": query,
                    "Prompt Template": template_name,
                    "Temperature": temp,
                    "Generated Response": response_text,
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })

                progress.progress(count / total_calls)
                if request_delay > 0:
                    time.sleep(request_delay)

        status.text("Done!")
        df_results = pd.DataFrame(results, columns=RESULT_COLUMNS)
        st.session_state["results_df"] = df_results

        # Append to the running CSV history
        if os.path.exists(CSV_FILE):
            df_results.to_csv(CSV_FILE, mode="a", header=False, index=False)
        else:
            df_results.to_csv(CSV_FILE, index=False)

# ---------------------------------------------------------------------------
# Display results
# ---------------------------------------------------------------------------

if "results_df" in st.session_state:
    df = st.session_state["results_df"]
    st.success(f"Generated {len(df)} responses for: \"{df['User Query'].iloc[0]}\"")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📋 All Results",
        "🔄 Side-by-Side Comparison",
        "📊 Temperature Analysis",
        "💾 Download",
    ])

    # --- Tab 1: raw table ---------------------------------------------------
    with tab1:
        st.dataframe(df, use_container_width=True, height=500)

    # --- Tab 2: side-by-side comparisons ------------------------------------
    with tab2:
        st.subheader("Compare templates at a fixed temperature")
        temp_choice = st.selectbox(
            "Temperature", sorted(df["Temperature"].unique()), key="temp_compare"
        )
        filtered = df[df["Temperature"] == temp_choice]
        cols = st.columns(max(len(filtered), 1))
        for col, (_, row) in zip(cols, filtered.iterrows()):
            with col:
                st.markdown(f"**{row['Prompt Template']}**")
                st.write(row["Generated Response"])

        st.markdown("---")

        st.subheader("Compare temperatures for a fixed template")
        template_choice = st.selectbox(
            "Prompt Template", df["Prompt Template"].unique(), key="template_compare"
        )
        filtered2 = df[df["Prompt Template"] == template_choice].sort_values("Temperature")
        for _, row in filtered2.iterrows():
            with st.expander(f"Temperature {row['Temperature']}"):
                st.write(row["Generated Response"])

    # --- Tab 3: temperature-wise analysis -----------------------------------
    with tab3:
        analysis_df = df.copy()
        analysis_df["Word Count"] = analysis_df["Generated Response"].apply(
            lambda x: len(str(x).split())
        )

        def lexical_diversity(text):
            words = str(text).lower().split()
            return len(set(words)) / len(words) if words else 0

        analysis_df["Lexical Diversity"] = analysis_df["Generated Response"].apply(
            lexical_diversity
        )

        st.subheader("Response length vs. temperature")
        fig_len = px.line(
            analysis_df, x="Temperature", y="Word Count", color="Prompt Template",
            markers=True, title="Word count by temperature",
        )
        st.plotly_chart(fig_len, use_container_width=True)

        st.subheader("Lexical diversity vs. temperature")
        fig_div = px.line(
            analysis_df, x="Temperature", y="Lexical Diversity", color="Prompt Template",
            markers=True, title="Unique words / total words by temperature",
        )
        st.plotly_chart(fig_div, use_container_width=True)

        st.subheader("Average word count by template")
        avg_len = analysis_df.groupby("Prompt Template")["Word Count"].mean().reset_index()
        fig_avg = px.bar(avg_len, x="Prompt Template", y="Word Count", title="Average response length")
        st.plotly_chart(fig_avg, use_container_width=True)

    # --- Tab 4: download ------------------------------------------------------
    with tab4:
        st.subheader("Download current run")
        csv_current = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download this run as CSV",
            data=csv_current,
            file_name=f"prompt_temp_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )

        if os.path.exists(CSV_FILE):
            st.subheader("Download full experiment history")
            with open(CSV_FILE, "rb") as f:
                st.download_button(
                    "Download full history CSV",
                    data=f,
                    file_name="experiment_results_full.csv",
                    mime="text/csv",
                )
else:
    st.markdown(
        "👈 Enter a query, choose your templates and temperatures, "
        "and click **Run Experiment** to get started."
    )
