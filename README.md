# RegIntel AI — hosted search demo

**Semantic search over U.S. banking regulatory documents (BSA/AML), where every
result points back to the page it came from.**

Ask a question in plain English — *"who counts as a beneficial owner when a trust
owns 25% or more of a legal entity customer?"* — and get the passages that
actually govern it, each with a similarity score, an exact page number, the
issuing regulator, the document type and a link to the source document.

<!-- LIVE DEMO URL: add the Streamlit Community Cloud URL here once deployed. -->

![RegIntel AI demo](docs/images/demo.gif)

> **This repository is the deployment.** The pipeline, tests and architecture
> notes live in the main repository:
> **[juliechasen-cyber/regintel-ai](https://github.com/juliechasen-cyber/regintel-ai)**.
> The `regintel/` package here is vendored from it unchanged; only
> `streamlit_app.py` and `regintel/onnx_embeddings.py` are specific to hosting.

---

## What you can try in the demo

- **Ask a real question.** Semantic search, not keyword matching. Asking about
  "314(a) information sharing" surfaces the FFIEC *Special Information Sharing
  Procedures to Deter Money Laundering* section — a title that contains none of
  those words, and whose top-ranked passage does not contain "314(a)" either.
- **Check the evidence.** Every passage expands to its full text, page number,
  regulator, document type and section heading, with a link to the source PDF.
- **Filter by authority.** Narrow to a regulator or to `regulation` vs
  `supervisory_guidance` — the distinction a compliance professional cares about,
  because one binds and the other interprets.
- **Turn k up and down.** See how retrieval depth changes what the model would
  have been given.

## The corpus

21 documents, 229 pages, 375 chunks. Every document was downloaded from the body
that issued it.

| Source | Type | Docs |
|---|---|---|
| 31 CFR Parts 1010 & 1020 (govinfo/GPO, 2025 edition) | `regulation` | 2 |
| FFIEC BSA/AML Examination Manual sections | `supervisory_guidance` | 18 |
| FinCEN CDD Rule Consolidated FAQs | `supervisory_guidance` | 1 |

## How it works

A **RAG application**, not an autonomous agent: a deterministic pipeline with no
tools, no planning loop and no self-directed actions.

```
Question ──► Embed ──► Vector search ──► Top-k passages ──► Claude ──► Cited answer
                            │                                              │
                       ChromaDB                                  every [n] maps to
                    (local, persistent)                          a retrieved page
```

This demo runs everything up to and including the top-k passages.

## Why the demo is retrieval-only

There is no `ANTHROPIC_API_KEY` in this deployment and no code path that would
use one. A public URL holding an API key is a public spend endpoint — anyone who
found it could run up the bill.

So the generation step — the part that turns these passages into a cited answer,
and declines when the evidence does not support one — runs locally instead. On a
refusal suite of questions the corpus does not cover, the full pipeline returned
**6/6 correct refusals with 0 invented citations**: asked for the Basel III CET1
ratio, it declined rather than answering from model memory. Measured cost of a
generated answer is roughly **4,885 input and 700 output tokens** (check current
model pricing before converting that to money).

## Design decisions worth naming

- **Page-exact citations.** Chunks carry their page number through ingestion, so
  a citation points at a page, not at a document. Citations are then validated
  structurally against what was retrieved, so a marker that maps to no retrieved
  passage is caught rather than displayed.
- **Nothing is inferred.** Metadata the source did not state reads `(unknown)`
  rather than being guessed from the document text. Document vintage warnings are
  surfaced, not smoothed over.
- **Retrieval ground truth ships unlabelled** in the main repo, on purpose —
  inventing BSA/AML relevance labels would have produced a flattering retrieval
  score that meant nothing.
- **Documents stay local.** Ingestion, chunking, embedding and vector storage all
  run on the machine. Only the question and the retrieved passages ever reach an
  API, and only at generation time — usually the precondition for an institution
  trialling anything like this.
- **This demo fails closed.** It refuses to start on an empty or mismatched
  index. Search that returns well-formatted passages with meaningless similarity
  scores is worse than an error message.

## How this deployment differs from the main repo

Two changes, both to fit a free hosted container:

**1. ONNX query embedder instead of Sentence Transformers.** The index was built
with `all-MiniLM-L6-v2` via Sentence Transformers, which pulls in PyTorch and
transformers — about 750 MB installed. ChromaDB ships the same model as a 79 MB
ONNX build, so the demo uses that.

The two are numerically equivalent, not merely close. `scripts/verify_parity.py`
checks this against the committed index:

```
index: 375 chunks, 21 documents
  cos=1.000000  same top-5=True  Who is a beneficial owner under the CDD rule?
  cos=1.000000  same top-5=True  When must a bank file a SAR?
  cos=1.000000  same top-5=True  currency transaction report threshold
  cos=1.000000  same top-5=True  customer identification program requirements
  cos=1.000000  same top-5=True  What are the recordkeeping rules for funds transfers?
OK — embeddings and rankings match
```

**2. The vector index is committed** (`data/chroma`, ~10 MB). The main repo is
code-only and rebuilds the index from a source manifest, which is right for a
repo but means a hosted container would re-download and re-embed the whole corpus
on every cold start. Committing the index makes the demo start immediately.

## Run this demo locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py          # http://localhost:8501
python scripts/verify_parity.py         # needs sentence-transformers; proves the ONNX swap
```

No API key, and no index build — the index is in the repo.

For the full pipeline, including generation with citations, ingestion of new
PDFs, the evaluation harness and 118 tests, see
**[juliechasen-cyber/regintel-ai](https://github.com/juliechasen-cyber/regintel-ai)**.

---

*Research tool, not legal advice. Always read the cited source before relying on
a passage.*

MIT licensed. Built by [Julie Chasen](https://juliechasen.com).
