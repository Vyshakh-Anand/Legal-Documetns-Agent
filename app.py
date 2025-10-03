import streamlit as st
from utils import load_document
from agent import run_agent

st.title("📑 AI Legal Document Assistant (Groq + HuggingFace)")

# initialize session state
if "results" not in st.session_state:
    st.session_state["results"] = None
if "last_query" not in st.session_state:
    st.session_state["last_query"] = ""

uploaded_file = st.file_uploader("Upload legal document", type=["pdf", "txt", "docx"])

if uploaded_file:
    file_type = uploaded_file.name.split(".")[-1]
    text = load_document(uploaded_file, file_type)

    # debug / user feedback: show extracted text length
    if not text or text.strip() == "":
        st.error("Failed to extract text from the uploaded file. Try installing PyMuPDF (pip install PyMuPDF) and python-docx (pip install python-docx).")
        st.write(f"Uploaded file size: {uploaded_file.size if hasattr(uploaded_file, 'size') else 'unknown'} bytes")
    else:
        st.write(f"Extracted text length: {len(text)} characters")

    query = st.text_input("Ask a question about this document:", value=st.session_state["last_query"])

    if st.button("Run") and query.strip() != "":
        with st.spinner("Processing..."):
            results = run_agent(query, text)
            st.session_state["results"] = results
            st.session_state["last_query"] = query

    # show results UI even after reruns (selection/checkbox toggles)
    if st.session_state["results"]:
        results = st.session_state["results"]
        st.subheader("🔎 Model Comparisons")

        model_keys = list(results.keys())
        # provide selector: "All" or each model
        show_all = st.checkbox("Show all models", value=False)
        selected = None
        if not show_all and model_keys:
            selected = st.selectbox("Select model to view", ["(choose)"] + model_keys)
        # decide which to iterate
        display_keys = model_keys if show_all else ([selected] if selected and selected != "(choose)" else [])

        if not display_keys:
            st.info("Run finished. Toggle 'Show all models' or pick a model from the dropdown.")
        for model in display_keys:
            answer = results.get(model)
            st.markdown(f"### {model}")

            # normalize answer shape
            parsed = None
            raw = None
            if isinstance(answer, dict):
                parsed = answer.get("result") if "result" in answer else answer
                raw = answer.get("result_raw") or answer.get("note") or answer.get("error")
            else:
                raw = str(answer)

            # If parsed is a structured dict with expected keys, render nicely
            if isinstance(parsed, dict) and any(k in parsed for k in ("important_dates", "relevant_statutes", "overall_summary", "jurisdiction")):
                overall = parsed.get("overall_summary", "")
                jurisdiction = parsed.get("jurisdiction", "")
                if overall:
                    st.write("**Summary:**")
                    st.write(overall)
                if jurisdiction:
                    st.write(f"**Jurisdiction:** {jurisdiction}")

                dates = parsed.get("important_dates")
                if dates:
                    st.write("**Important dates**")
                    st.table(dates)

                statutes = parsed.get("relevant_statutes")
                if statutes:
                    st.write("**Relevant statutes**")
                    st.table(statutes)
            else:
                if raw:
                    with st.expander("Raw model output"):
                        st.code(raw)
                else:
                    st.write(answer)
    else:
        if st.session_state["results"] is None:
            st.info("Upload a document, enter a query and click Run.")
else:
    st.info("Upload a document to get started.")
