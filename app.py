import json
import streamlit as st
from src.agent.graph import crag_app

st.set_page_config(page_title="Adaptive Financial CRAG", layout="wide")
st.title("Adaptive Multi-Hop Financial RAG")

with open("data/eval_set.json") as f:
    eval_items = json.load(f)

sample_questions = [item["question"] for item in eval_items]
selected_q = st.selectbox("Select a FinanceBench benchmark question:", sample_questions)
custom_q = st.text_input("Or enter your own financial query:", value=selected_q)

if st.button("Run CRAG Pipeline", type="primary"):
    with st.spinner("Decomposing, retrieving, reranking, and grading..."):
        result = crag_app.invoke({"question": custom_q, "rewrite_count": 0})

    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("Grounded Answer")
        st.markdown(result["generation"])

    with col2:
        st.subheader("Agent Trace Summary")
        st.metric("Query Rewrites Triggered", result["rewrite_count"])
        st.write("**Executed Sub-Queries:**")
        for q in result["sub_queries"]:
            st.code(q, language=None)

    st.subheader(f"Verified Parent Contexts ({len(result['documents'])})")
    for i, doc in enumerate(result["documents"], 1):
        with st.expander(f"Source {i}"):
            st.markdown(doc)