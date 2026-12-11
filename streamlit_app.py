"""RegIntel AI — hosted retrieval demo.

Semantic search over 21 U.S. banking regulatory documents (31 CFR Parts 1010 and
1020, FFIEC BSA/AML examination manual sections, FinCEN CDD FAQs). Every result
carries a similarity score, an exact page number, the regulator, the document
type and a link to the source, so any passage can be checked against the text
that produced it.

**Retrieval only, by design.** There is no ANTHROPIC_API_KEY in this deployment
and no code path that would use one. A public URL holding an API key is a public
spend endpoint. Answer generation — the part that turns these passages into a
cited answer, and declines when the evidence does not support one — runs locally;
see the full repository.

Source of truth for the pipeline is github.com/juliechasen-cyber/regintel-ai.
The regintel/ package here is vendored from it unchanged; this file and
regintel/onnx_embeddings.py are the only deployment-specific code.
"""

from __future__ import annotations

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from regintel.config import Config  # noqa: E402
from regintel.onnx_embeddings import OnnxMiniLMEmbedder  # noqa: E402
from regintel.pipeline import RegIntelPipeline  # noqa: E402
from regintel.vectorstore import ChromaVectorStore  # noqa: E402

REPO_URL = "https://github.com/juliechasen-cyber/regintel-ai"

EXAMPLES = [
    "Who is treated as a beneficial owner when a trust owns 25% or more of a legal entity customer?",
    "When must a bank file a suspicious activity report, and how long does it have?",
    "What is the currency transaction report threshold and when does aggregation apply?",
    "What must a customer identification program collect before opening an account?",
    "What records must be kept for funds transfers of $3,000 or more?",
]

st.set_page_config(page_title="RegIntel AI — regulatory search demo",
                   page_icon="§", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model and vector index...")
def get_pipeline():
    """Build a retrieval-only pipeline. Raises rather than degrading silently."""
    config = Config.from_env()
    here = os.path.dirname(os.path.abspath(__file__))
    chroma_path = os.path.join(here, "data", "chroma")

    store = ChromaVectorStore(chroma_path, config.collection_name)
    count = store.count()
    if count == 0:
        raise RuntimeError(
            f"The vector index at {chroma_path} is empty. It is committed to this "
            "repository and should contain 375 chunks across 21 documents."
        )

    # llm_client=None -> pipeline.generator is None -> no generation path exists.
    pipeline = RegIntelPipeline(config, OnnxMiniLMEmbedder(), store, llm_client=None)
    assert pipeline.generator is None, "demo must never construct a generator"
    return pipeline, count


try:
    pipeline, chunk_count = get_pipeline()
except Exception as exc:
    st.error(f"**The demo could not start.** {type(exc).__name__}: {exc}",
             icon=":material/error:")
    st.caption("It fails closed on purpose: search against a missing or mismatched "
               "index would return passages with meaningless similarity scores.")
    st.stop()

library = pipeline.library()

# ------------------------------------------------------------------------ sidebar

with st.sidebar:
    st.title("RegIntel AI")
    st.caption("Evidence-backed search over U.S. banking regulatory documents.")

    st.info(
        "**Retrieval-only demo.** No API key is deployed here, so no visitor can "
        "spend an API budget. Answer generation with citations runs locally — "
        f"[see the repository]({REPO_URL}).",
        icon=":material/search:",
    )

    st.subheader("Index")
    st.text(f"documents: {len(library)}")
    st.text(f"chunks:    {chunk_count}")
    st.text(f"embedder:  {pipeline.embedder.name}")
    st.text(f"store:     {type(pipeline.store).__name__}")

    st.subheader("Retrieval")
    top_k = st.slider("Passages to retrieve (k)", 1, 20, 6)

    regulators = sorted({v.get("regulator") for v in library.values() if v.get("regulator")})
    doc_types = sorted({v.get("document_type") for v in library.values() if v.get("document_type")})
    regulator = st.selectbox("Regulator", ["(any)"] + regulators)
    doc_type = st.selectbox("Document type", ["(any)"] + doc_types)
    regulator = None if regulator == "(any)" else regulator
    doc_type = None if doc_type == "(any)" else doc_type

    st.divider()
    st.caption("Research tool, not legal advice. Always read the cited source "
               "before relying on a passage.")

tab_search, tab_library, tab_how = st.tabs(
    ["Search", "Document library", "How it works"]
)

# ------------------------------------------------------------------------- search

with tab_search:
    st.header("Search the regulatory corpus")
    st.caption("Semantic search, not keyword matching — a question phrased in plain "
               "English finds the provision that governs it.")

    if "question" not in st.session_state:
        st.session_state.question = EXAMPLES[0]

    st.write("**Try one:**")
    cols = st.columns(len(EXAMPLES))
    for col, example in zip(cols, EXAMPLES):
        label = example.split("?")[0][:34].rstrip() + "..."
        if col.button(label, key=f"ex_{hash(example)}", width="stretch",
                      help=example):
            st.session_state.question = example

    question = st.text_area("Question", key="question", height=90)
    go = st.button("Retrieve passages", type="primary")

    if go or question.strip():
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            results = pipeline.retrieve(question, top_k=top_k,
                                        regulator=regulator, document_type=doc_type)
            if not results:
                st.info("Nothing matched those filters.")
            else:
                st.subheader(f"{len(results)} passage(s)")
                for r in results:
                    c = r.chunk
                    title = c.metadata.title or c.doc_id
                    with st.expander(
                        f"[{r.rank + 1}] {title} — page {c.page_number} "
                        f"(similarity {r.score:.3f})",
                        expanded=r.rank == 0,
                    ):
                        meta_line = " · ".join(
                            x for x in [c.metadata.regulator,
                                        c.metadata.document_type, c.section] if x
                        )
                        if meta_line:
                            st.caption(meta_line)
                        if c.metadata.version_note:
                            st.warning(c.metadata.version_note,
                                       icon=":material/history:")
                        st.write(c.text)
                        if c.metadata.source_url:
                            st.markdown(
                                f"[Open source document]({c.metadata.source_url}) "
                                f"— page {c.page_number}"
                            )

# ------------------------------------------------------------------------ library

with tab_library:
    st.header("Document library")
    st.caption(f"{len(library)} documents, {chunk_count} chunks. Every document was "
               "downloaded from the issuing body — govinfo/GPO, FDIC, FinCEN — and "
               "carries the metadata shown here.")
    rows = []
    for doc_id, info in sorted(library.items()):
        rows.append({
            "title": info.get("title") or "(unknown)",
            "regulator": info.get("regulator") or "(unknown)",
            "type": info.get("document_type") or "(unknown)",
            "date": info.get("publication_date") or "(unknown)",
            "chunks": info.get("chunks", 0),
            "vintage warning": "yes" if info.get("version_note") else "",
            "source": info.get("source_url") or "",
        })
    st.dataframe(rows, width="stretch", hide_index=True, height=560)
    st.caption('"(unknown)" means the field was not supplied. RegIntel leaves it '
               "blank rather than inferring it from the document text.")

# --------------------------------------------------------------------- how it works

with tab_how:
    st.header("How it works")
    st.markdown(
        f"""
RegIntel AI is a **RAG application**, not an autonomous agent: a deterministic
pipeline with no tools, no planning loop and no self-directed actions.

```
Question ──► Embed ──► Vector search ──► Top-k passages ──► Claude ──► Cited answer
                            │                                              │
                       ChromaDB                                  every [n] maps to
                    (local, persistent)                          a retrieved page
```

**What this demo runs:** everything up to and including the top-k passages. The
generation step is the part that needs a paid API key, so it is not deployed here.

#### Design decisions worth naming

- **Page-exact citations.** Chunks carry their page number through ingestion, so a
  citation points at a page, not at a document. Citations are then validated
  structurally against what was retrieved — a marker that maps to no retrieved
  passage is caught rather than displayed.
- **It declines.** Asked something the corpus does not cover, the full pipeline
  refuses instead of answering from model memory. Measured on a refusal suite:
  6/6 correct refusals, 0 invented citations.
- **Nothing is inferred.** Metadata fields that the source did not state read
  "(unknown)". Document vintage warnings are shown rather than smoothed over.
- **Documents stay local.** Ingestion, chunking, embedding and vector storage all
  run on the machine; only the question and retrieved passages ever reach an API,
  and only at generation time.
- **Fails closed.** This demo refuses to start on an empty or mismatched index,
  because search returning well-formatted passages with meaningless scores is
  worse than an error.

#### This deployment

The pipeline is vendored unchanged from the main repository. Two things differ:
the query embedder uses ChromaDB's ONNX build of `all-MiniLM-L6-v2` instead of
Sentence Transformers (same model, same vectors, a 79 MB download instead of
~750 MB of PyTorch and transformers), and the vector index is committed so the
container does not re-embed the corpus on every cold start.

**Full source, tests and architecture notes:** [{REPO_URL.split('//')[1]}]({REPO_URL})
"""
    )
