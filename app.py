from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import chromadb
import fitz
import requests
import streamlit as st
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction


ROOT = Path(__file__).resolve().parent
CATALOG_DIR = ROOT / "data" / "catalogs"
DB_DIR = ROOT / "data" / "chroma"
COLLECTION_NAME = "telecom_catalogs"
OPERATORS = ["Inwi", "Maroc Telecom", "Orange Maroc"]
CHUNK_SIZE = 1100
CHUNK_OVERLAP = 180

st.set_page_config(page_title="Telecom AI Advisor", page_icon="📶", layout="wide")


@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    )
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"},
    )
    return client, collection


def split_text(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    pieces = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + CHUNK_SIZE // 2:
                end = boundary
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return pieces


def extract_pdf(pdf_bytes: bytes) -> list[tuple[int, str]]:
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text")
        if text.strip():
            pages.append((page_number, text))
    document.close()
    return pages


def ingest_pdf(operator: str, filename: str, payload: bytes) -> int:
    _, collection = get_collection()
    safe_name = Path(filename).name
    pages = extract_pdf(payload)
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    ids: list[str] = []
    for page_number, text in pages:
        for part_number, chunk in enumerate(split_text(text), start=1):
            documents.append(chunk)
            metadatas.append({
                "operator": operator,
                "service_type": infer_service_type(chunk),
                "source": safe_name,
                "page": page_number,
            })
            ids.append(f"{operator}:{safe_name}:{page_number}:{part_number}")
    if not documents:
        return 0
    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return len(documents)


def infer_service_type(text: str) -> str:
    value = text.lower()
    if any(word in value for word in ("entreprise", "business", "professionnel", "pro")):
        return "entreprise"
    if any(word in value for word in ("fibre", "adsl", "internet fixe", "box")):
        return "internet fixe"
    if any(word in value for word in ("mobile", "forfait", "data", "4g", "5g")):
        return "mobile"
    return "autre"


def retrieve(question: str, n_results: int = 8) -> list[dict[str, Any]]:
    _, collection = get_collection()
    if collection.count() == 0:
        return []
    result = collection.query(query_texts=[question], n_results=min(n_results, collection.count()))
    matches = []
    for text, metadata, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        matches.append({"text": text, "metadata": metadata, "distance": float(distance)})
    return matches


def ask_ollama(question: str, evidence: list[dict[str, Any]]) -> str:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    context = "\n\n".join(
        f"[Source: {item['metadata']['operator']} | {item['metadata']['source']} | page {item['metadata']['page']}]\n{item['text']}"
        for item in evidence
    )
    prompt = f"""Tu es Telecom AI Advisor, un assistant qui conseille sur les offres télécoms au Maroc.
Réponds en français à partir du CONTEXTE uniquement. Compare les opérateurs quand les sources le permettent.
N'invente aucun prix, débit, condition ou caractéristique. Si une donnée manque, dis clairement qu'elle n'est pas indiquée dans les extraits.
Pour chaque information concrète, cite l'opérateur, le fichier et la page correspondants.

QUESTION:
{question}

CONTEXTE DES CATALOGUES:
{context}
"""
    response = requests.post(
        f"{base_url}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["response"].strip()


st.title("📶 Telecom AI Advisor")
st.caption("Compare les offres d'Inwi, Maroc Telecom et Orange Maroc à partir de leurs catalogues.")

with st.sidebar:
    st.header("Catalogues PDF")
    st.write("Les catalogues déjà présents dans `data/catalogs/` sont indexés avec ceux ajoutés ci-dessous.")
    local_catalogs = []
    for path in sorted(CATALOG_DIR.glob("*.pdf")):
        prefix = path.name.split("_", 1)[0].lower()
        operator = {"inwi": "Inwi", "maroc-telecom": "Maroc Telecom", "orange-maroc": "Orange Maroc"}.get(prefix)
        if operator:
            local_catalogs.append((operator, path.name, path.read_bytes()))
        else:
            st.warning(f"Nom de fichier non reconnu : {path.name}. Préfixe attendu : inwi_, maroc-telecom_ ou orange-maroc_.")
    uploads = []
    for operator in OPERATORS:
        uploaded = st.file_uploader(f"Catalogue {operator}", type=["pdf"], key=f"upload_{operator}")
        if uploaded is not None:
            uploads.append((operator, uploaded))
    if st.button("Indexer les catalogues", type="primary", disabled=not uploads and not local_catalogs):
        CATALOG_DIR.mkdir(parents=True, exist_ok=True)
        progress = st.progress(0)
        total = 0
        try:
            sources = list(local_catalogs)
            sources.extend((operator, uploaded.name, uploaded.getvalue()) for operator, uploaded in uploads)
            for index, (operator, filename, payload) in enumerate(sources, start=1):
                prefix = {"Inwi": "inwi", "Maroc Telecom": "maroc-telecom", "Orange Maroc": "orange-maroc"}[operator]
                destination = CATALOG_DIR / f"{prefix}_{Path(filename).name}"
                destination.write_bytes(payload)
                chunks = ingest_pdf(operator, filename, payload)
                total += chunks
                progress.progress(index / len(sources))
            st.success(f"Indexation terminée : {total} segments ajoutés ou mis à jour.")
        except Exception as exc:
            st.error(f"Erreur pendant l'indexation : {exc}")

    try:
        _, collection = get_collection()
        st.metric("Segments indexés", collection.count())
    except Exception as exc:
        st.error(f"La base vectorielle n'a pas pu démarrer : {exc}")

st.subheader("Décris ton besoin")
question = st.text_area(
    "Question",
    placeholder="Ex. Quelle offre Internet professionnelle convient à une entreprise avec un budget de 500 DH par mois ?",
    height=100,
)
budget = st.number_input("Budget mensuel maximum (DH, facultatif)", min_value=0, step=50, value=0)

if st.button("Comparer et recommander", type="primary"):
    if not question.strip():
        st.warning("Écris une question ou décris le besoin à comparer.")
    else:
        query = question.strip()
        if budget > 0:
            query += f" Budget maximum : {budget} DH par mois."
        try:
            with st.spinner("Recherche dans les catalogues et préparation de la réponse…"):
                evidence = retrieve(query)
                if not evidence:
                    st.warning("Aucun catalogue n'est indexé. Ajoute les PDF dans la barre latérale.")
                else:
                    answer = ask_ollama(query, evidence)
                    st.markdown("### Recommandation")
                    st.write(answer)
                    st.markdown("### Extraits consultés")
                    for item in evidence:
                        meta = item["metadata"]
                        with st.expander(f"{meta['operator']} · {meta['source']} · page {meta['page']}"):
                            st.caption(f"Type détecté : {meta['service_type']}")
                            st.write(item["text"])
        except requests.RequestException as exc:
            st.error("Impossible de joindre Ollama. Vérifie qu'il est lancé et que le modèle configuré est installé.")
            st.code(str(exc))
        except Exception as exc:
            st.error(f"Une erreur est survenue : {exc}")

st.divider()
st.caption("Les réponses dépendent du contenu des catalogues indexés. Vérifie les offres auprès de l'opérateur avant toute souscription.")
