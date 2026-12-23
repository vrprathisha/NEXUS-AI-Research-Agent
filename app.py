import streamlit as st
import time
from agent import run_research

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="NEXUS | AI Research Agent",
    page_icon="🔬",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0b1020;
    color: #f1f5f9;
}

h1, h2, h3 {
    color: #e2e8f0;
}

.subtitle {
    color: #94a3b8;
    font-size: 16px;
}

div.stButton > button {
    background: linear-gradient(
        90deg,
        #2563eb,
        #7c3aed
    );
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: bold;
}

div.stButton > button:hover {
    border: 1px solid #60a5fa;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🔬 NEXUS")
st.markdown(
    '<p class="subtitle">'
    'Autonomous AI Research & Intelligence Platform'
    '</p>',
    unsafe_allow_html=True
)

st.divider()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("NEXUS")

    st.write("AI-powered autonomous research.")

    st.divider()

    st.subheader("System Architecture")

    st.write("🧠 Planning Agent")
    st.write("🔎 Research Agent")
    st.write("📚 Retrieval Engine")
    st.write("📊 Analysis Agent")
    st.write("📝 Synthesis Agent")

    st.divider()

    st.caption("Powered by Gemini, LangGraph and Tavily.")

# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

st.subheader("Start a research investigation")

question = st.text_area(
    "Enter your research question",
    placeholder=(
        "Example: Compare traditional machine learning "
        "and deep learning techniques for financial fraud detection."
    ),
    height=130
)

run_button = st.button(
    "🚀 Start Autonomous Research",
    use_container_width=True
)

# --------------------------------------------------
# RESEARCH EXECUTION
# --------------------------------------------------

if run_button:

    if len(question.strip()) < 15:

        st.warning(
            "Please enter a more detailed research question."
        )

    else:

        try:

            with st.spinner(
                "NEXUS is planning your research..."
            ):

                result = run_research(question)

            st.success("Research completed successfully!")

            # --------------------------------------
            # RESEARCH PLAN
            # --------------------------------------

            st.divider()

            st.header("🧠 Research Plan")

            for i, item in enumerate(
                result["research_plan"], 1
            ):

                st.write(f"**{i}.** {item}")

            # --------------------------------------
            # SOURCES
            # --------------------------------------

            st.divider()

            st.header("🔎 Research Sources")

            st.metric(
                "Sources collected",
                len(result["sources"])
            )

            for i, source in enumerate(
                result["sources"], 1
            ):

                with st.expander(
                    f"{i}. {source['title']}"
                ):

                    st.write(source["url"])

                    st.write(
                        source["content"][:1200]
                    )

                    st.link_button(
                        "Open original source",
                        source["url"]
                    )

            # --------------------------------------
            # ANALYSIS
            # --------------------------------------

            st.divider()

            st.header("📊 Research Analysis")

            st.markdown(result["analysis"])

            # --------------------------------------
            # FINAL REPORT
            # --------------------------------------

            st.divider()

            st.header("📑 Final Research Report")

            st.markdown(result["final_report"])

            # --------------------------------------
            # DOWNLOAD REPORT
            # --------------------------------------

            st.download_button(
                label="⬇️ Download Research Report",
                data=result["final_report"],
                file_name="NEXUS_Research_Report.md",
                mime="text/markdown",
                use_container_width=True
            )

            # --------------------------------------
            # EVIDENCE
            # --------------------------------------

            with st.expander(
                "View retrieved evidence and similarity scores"
            ):

                for item in result["evidence"]:

                    st.write(
                        f"**{item['title']}**"
                    )

                    st.write(
                        f"Similarity: {item['score']:.3f}"
                    )

                    st.write(item["text"])

                    st.write(item["url"])

                    st.divider()

        except Exception as error:

            st.error(
                f"Research failed: {str(error)}"
            )

            st.info(
                "Check your API keys, internet connection "
                "and terminal error messages."
            )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "NEXUS AI Research Agent | "
    "An independent AI engineering portfolio project."
)