"""
Streamlit-App: RAG Agent LangGraph
==================================
PDF hochladen → embedden → dauerhaft in Vector-DB speichern → Fragen stellen,
Retrieval visualisieren. Gespeicherte Dokumente überleben App-Neustarts und
Redeploys (Vector-DB liegt auf einem persistenten Volume).
"""

import os
import re
import sys
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from answer_generation import generate_answer  # noqa: E402
from pdf_text import OCR_ENGINES, chunk_text, extract_text_from_pdf, reindex_poisoned_documents  # noqa: E402
from vector_store import DEFAULT_PERSIST_DIR, HashEmbedder, PersistentVectorStore  # noqa: E402

EMBED_DIM = 256

# Original-PDFs werden neben der Vector-DB auf demselben persistenten
# Volume abgelegt, damit sie im Browser angezeigt oder heruntergeladen
# werden können (die Vector-DB enthält nur Text-Chunks, keine Rohdaten).
DOCS_DIR = Path(DEFAULT_PERSIST_DIR).parent / "documents"
VOLUME_DOCS_DIR = Path(DEFAULT_PERSIST_DIR) / "documents"
DOCS_DIR.mkdir(parents=True, exist_ok=True)
VOLUME_DOCS_DIR.mkdir(parents=True, exist_ok=True)
DOC_SEARCH_DIRS = [DOCS_DIR, VOLUME_DOCS_DIR]

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Agent — LangGraph",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 RAG Agent — LangGraph")
st.markdown("PDF hochladen · Embedding · dauerhafte Speicherung · Fragen stellen · Retrieval visualisieren")

# NVIDIA Build-Modellauswahl. Die Modell-IDs entsprechen dem NVIDIA API Catalog.
NVIDIA_MODELS = {
    "Nemotron 3.5 Super VL 120B A12B (Reasoning & Vision)": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "DeepSeek V4 Flash (schnell, Allround)": "deepseek-ai/deepseek-v4-flash",
    "NVIDIA Nemotron 3 Nano 30B (effizient)": "nvidia/nemotron-3-nano-30b-a3b",
    "Qwen3 Next 80B A3B (starkes Reasoning)": "qwen/qwen3-next-80b-a3b-instruct",
    "Llama 3.3 Nemotron Super 49B": "nvidia/llama-3.3-nemotron-super-49b-v1.5",
    "GPT-OSS 120B": "openai/gpt-oss-120b",
}


@st.cache_resource
def bootstrap():
    """Öffnet die Vector-DB und ersetzt alte PyMuPDF-Fehler-Chunks."""
    store = PersistentVectorStore()
    embedder = HashEmbedder(dim=EMBED_DIM)
    stats = reindex_poisoned_documents(store, embedder, DOC_SEARCH_DIRS)
    return store, embedder, stats


store, embedder, reindex_stats = bootstrap()


# ═══════════════════════════════════════════════════════════════
# UI
# ═══════════════════════════════════════════════════════════════

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📄 PDF-Upload")
    uploaded_file = st.file_uploader("PDF-Datei auswählen", type=["pdf"])

    if uploaded_file is not None:
        file_bytes = uploaded_file.read()

        ocr_engine = st.select_slider(
            "🧠 OCR-Engine",
            options=list(OCR_ENGINES),
            value="tesseract",
            help=(
                "Tesseract: CPU-OCR für Text-Layer und Scans (Standard). "
                "DeepSeek-OCR: Vision-Modell mit besserer Handschrift-/Layout-"
                "Erkennung — braucht GPU + Modellgewichte und fällt sonst auf "
                "Tesseract zurück."
            ),
        )
        chunk_size = st.slider("Chunk-Größe (Wörter)", 100, 1000, 500, 50)
        overlap = st.slider("Überlappung (Wörter)", 0, 300, 100, 25)

        if st.button("💾 PDF verarbeiten & dauerhaft speichern", type="primary"):
            with st.spinner(f"📄 Extrahiere Text aus PDF (OCR: {ocr_engine})..."):
                text = extract_text_from_pdf(file_bytes, engine=ocr_engine)

            if not text.strip():
                st.error(
                    "⚠️ Kein Text aus dieser PDF extrahierbar. "
                    "Weder Text-Layer noch OCR (Tesseract) lieferten Text. "
                    "Das Dokument ist möglicherweise beschädigt oder enthält "
                    "nur nicht-erkennbare Grafiken."
                )
            else:
                with st.spinner("✂️ Erstelle Chunks..."):
                    chunks = chunk_text(text, chunk_size, overlap)

                with st.spinner("🧮 Berechne Embeddings & speichere in Vector-DB..."):
                    embeddings = [embedder.embed(c) for c in chunks]
                    metadatas = [{"source": uploaded_file.name} for _ in chunks]
                    store.add(chunks, embeddings, metadatas=metadatas)

                safe_name = Path(uploaded_file.name).name
                for docs_dir in DOC_SEARCH_DIRS:
                    docs_dir.mkdir(parents=True, exist_ok=True)
                    (docs_dir / safe_name).write_bytes(file_bytes)

                st.success(f"✅ {len(chunks)} Chunks dauerhaft in der Vector-DB gespeichert!")
                st.metric("Neue Chunks", len(chunks))
                st.metric("Chunks insgesamt (Vector-DB)", store.count())
                st.metric("Textlänge", f"{len(text):,} Zeichen")

                # Zeige Text-Vorschau
                with st.expander("📝 Text-Vorschau (erste 1000 Zeichen)"):
                    st.text(text[:1000])

with col2:
    st.subheader("❓ Frage stellen")
    selected_model_label = st.selectbox(
        "🧠 LLM (NVIDIA Build)",
        options=list(NVIDIA_MODELS),
        index=0,
        help="Wählt das Modell für die Antwortgenerierung. Das Retrieval bleibt davon unabhängig.",
    )
    selected_model = NVIDIA_MODELS[selected_model_label]
    st.caption(f"Modell-ID: `{selected_model}`")
    st.caption("Durchsucht alle jemals hochgeladenen PDFs — auch nach einem Neustart der App.")

    if store.count() > 0:
        query = st.text_input("Deine Frage", placeholder="Worum geht es in den Dokumenten?")

        top_k = st.slider("Anzahl Ergebnisse (Top-K)", 1, 10, 5)

        if st.button("🔍 Suchen", type="primary") and query:
            with st.spinner("🔍 Retrieval läuft..."):
                query_emb = embedder.embed(query)
                results = store.search_with_scores(query_emb, k=top_k)

            st.divider()

            # ── Generierte Antwort ────────────────────────────
            st.subheader("🧠 Antwort")
            with st.spinner("🧠 Formuliere Antwort..."):
                nvidia_api_key = os.environ.get("NVIDIA_API_KEY")
                try:
                    nvidia_api_key = nvidia_api_key or st.secrets.get("NVIDIA_API_KEY")
                except (FileNotFoundError, KeyError):
                    pass
                answer = generate_answer(
                    query,
                    [r[0] for r in results],
                    model=selected_model,
                    api_key=nvidia_api_key,
                )

            if answer:
                st.markdown(answer)
            else:
                st.warning(
                    "⚠️ Es konnte keine Antwort generiert werden — es wurden "
                    "nur die ähnlichsten Text-Ausschnitte gefunden (unten), "
                    "aber kein Sprachmodell hat sie zu einer Antwort "
                    "zusammengefasst. Setze `NVIDIA_API_KEY` als Umgebungs-"
                    "variable oder Streamlit-Secret im Deployment, damit die App eine echte "
                    "Antwort formulieren kann, statt nur Rohdaten anzuzeigen."
                )

            st.divider()
            st.subheader(f"📊 Top-{len(results)} Ergebnisse (Rohdaten)")
            st.caption(
                "Die Ähnlichkeits-Scores kommen aus einem einfachen Hash-"
                "Embedder (Demo-Zweck) und sind nicht direkt mit Werten "
                "aus echten Embedding-Modellen vergleichbar — Werte um "
                "0.3 sind hier normal und heißen nicht automatisch, dass "
                "kein passender Chunk dabei ist."
            )

            # ── Visualisierung: Ähnlichkeits-Balken ──────────
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 3))
            chunk_labels = [f"Chunk {i}" for i in range(len(results))]
            sim_values = [r[1] for r in results]
            colors = plt.cm.Blues(np.array(sim_values) / max(sim_values) if max(sim_values) > 0 else 1)
            bars = ax.barh(chunk_labels[::-1], sim_values[::-1], color=colors[::-1])
            ax.set_xlabel("Kosinus-Ähnlichkeit")
            ax.set_title(f"Retrieval-Ergebnisse für: '{query[:50]}...'")
            for bar, val in zip(bars, sim_values[::-1]):
                ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, f"{val:.3f}", va="center")
            st.pyplot(fig)

            # ── Ergebnisse im Detail ─────────────────────────
            for i, (text, sim, meta) in enumerate(results):
                source = meta.get("source", "unbekannt")
                with st.expander(f"📌 Chunk {i} · {source} — Ähnlichkeit: {sim:.4f}", expanded=(i == 0)):
                    # Highlight relevante Wörter
                    query_words = set(re.findall(r'\b\w+\b', query.lower()))
                    highlighted = text
                    for word in query_words:
                        if len(word) > 2:
                            highlighted = re.sub(
                                f'\\b({re.escape(word)})\\b',
                                r'**\1**',
                                highlighted,
                                flags=re.IGNORECASE,
                            )
                    st.markdown(highlighted[:1000])

            # ── Retrieval-Statistiken ────────────────────────
            st.divider()
            st.subheader("📈 Retrieval-Statistiken")
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Durchschn. Ähnlichkeit", f"{np.mean(sim_values):.4f}")
            with col_b:
                st.metric("Max. Ähnlichkeit", f"{max(sim_values):.4f}")
            with col_c:
                st.metric("Chunks > 0.1", f"{sum(1 for s in sim_values if s > 0.1)}/{len(results)}")

    else:
        st.info("👈 Lade zuerst eine PDF-Datei hoch und klicke auf 'PDF verarbeiten & dauerhaft speichern'.")

# ═══════════════════════════════════════════════════════════════
# Gespeicherte Dokumente: anzeigen & herunterladen
# ═══════════════════════════════════════════════════════════════

st.divider()
st.subheader("📁 Gespeicherte Dokumente")

doc_by_name = {}
for docs_dir in DOC_SEARCH_DIRS:
    if docs_dir.exists():
        for path in docs_dir.glob("*.pdf"):
            doc_by_name[path.name] = path
doc_paths = sorted(doc_by_name.values(), key=lambda p: p.name.lower())

if doc_paths:
    for doc_path in doc_paths:
        col_name, col_download = st.columns([4, 1])

        with col_name:
            st.write(f"📄 {doc_path.name}")
        with col_download:
            st.download_button(
                "📥 Download",
                data=doc_path.read_bytes(),
                file_name=doc_path.name,
                mime="application/pdf",
                key=f"download_btn::{doc_path.name}",
            )
else:
    st.caption("Noch keine Dokumente gespeichert.")

# ═══════════════════════════════════════════════════════════════
# Gespeicherte Chunks: anzeigen
# ═══════════════════════════════════════════════════════════════

st.divider()
st.subheader("🧩 Gespeicherte Chunks")

chunks = store.list_chunks()
if chunks:
    st.caption(f"{len(chunks)} Chunks in der Vector-DB.")
    for i, (chunk_text, meta) in enumerate(chunks):
        source = (meta or {}).get("source", "unbekannt")
        with st.expander(f"Chunk {i} · {source} · {len(chunk_text)} Zeichen"):
            st.text(chunk_text)
else:
    st.caption("Noch keine Chunks gespeichert.")

# ═══════════════════════════════════════════════════════════════
# Sidebar: Info
# ═══════════════════════════════════════════════════════════════

st.sidebar.subheader("ℹ️ Über diese App")
st.sidebar.markdown("""
**RAG Agent — LangGraph** demonstriert:
1. **PDF-Upload** & Text-Extraktion
2. **Chunking** mit überlappenden Fenstern
3. **Embedding** via Hash-basiertem Vektor
4. **Dauerhafte Speicherung** in einer Vector-DB (ChromaDB)
5. **Retrieval** mit Kosinus-Ähnlichkeit
6. **Visualisierung** der Ergebnisse

**Erweiterungen (in Produktion):**
- Echte Embedding-Modelle (sentence-transformers)
- LangGraph für Multi-Step Reasoning
- Agentic RAG mit Verify-Retrieve-Refine
- Knowledge Graph Integration
""")

st.sidebar.markdown("---")
st.sidebar.subheader("💾 Vector-DB")
st.sidebar.metric("Dauerhaft gespeicherte Chunks", store.count())
if reindex_stats.get("reindexed") or reindex_stats.get("deleted_only"):
    st.sidebar.caption(
        f"Reindex: {reindex_stats['reindexed']} PDFs neu eingebettet, "
        f"{reindex_stats['deleted_only']} Fehler-Chunks entfernt."
    )

if store.count() > 0 and st.sidebar.button("🗑️ Alle gespeicherten Dokumente löschen"):
    store.clear()
    for docs_dir in DOC_SEARCH_DIRS:
        if docs_dir.exists():
            for doc_path in docs_dir.glob("*.pdf"):
                doc_path.unlink()
    st.sidebar.success("Vector-DB geleert.")
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.caption("RAG Agent · Streamlit App")
