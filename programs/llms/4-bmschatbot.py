import hashlib
from io import BytesIO
import os
from pathlib import Path

import chromadb
import cohere
import streamlit as st
from pypdf import PdfReader
from pypdf.errors import PdfReadError


CHAT_MODEL = "command-a-plus-05-2026"
EMBED_MODEL = "embed-english-v3.0"
CHUNK_WORDS = 180
CHUNK_OVERLAP = 30
EMBED_BATCH_SIZE = 96
RETRIEVAL_COUNT = 5


def split_into_chunks(text: str) -> list[str]:
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + CHUNK_WORDS, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - CHUNK_OVERLAP

    return chunks


def embed_texts(client: cohere.ClientV2, texts: list[str], input_type: str) -> list[list[float]]:
    embeddings = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        response = client.embed(
            texts=texts[start : start + EMBED_BATCH_SIZE],
            model=EMBED_MODEL,
            input_type=input_type,
            embedding_types=["float"],
        )
        embeddings.extend(response.embeddings.float_)
    return embeddings


def index_pdf(client: cohere.ClientV2, collection, uploaded_file) -> int:
    pdf_bytes = uploaded_file.getvalue()
    reader = PdfReader(BytesIO(pdf_bytes))
    chunks = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        chunks.extend(
            (chunk, page_number)
            for chunk in split_into_chunks(page_text)
        )

    if not chunks:
        return 0

    texts = [text for text, _ in chunks]
    vectors = embed_texts(client, texts, input_type="search_document")
    document_id = hashlib.sha256(
        uploaded_file.name.encode("utf-8") + b"\0" + pdf_bytes
    ).hexdigest()
    ids = [
        f"{document_id}:{index}"
        for index in range(len(chunks))
    ]
    metadatas = [
        {"filename": uploaded_file.name, "page": page_number}
        for _, page_number in chunks
    ]

    previous_ids = collection.get(where={"filename": uploaded_file.name})["ids"]
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=vectors,
        metadatas=metadatas,
    )
    stale_ids = [item_id for item_id in previous_ids if item_id not in set(ids)]
    if stale_ids:
        collection.delete(ids=stale_ids)

    return len(chunks)


def retrieve_context(client: cohere.ClientV2, collection, question: str):
    question_embedding = embed_texts(
        client,
        [question],
        input_type="search_query",
    )[0]
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=min(RETRIEVAL_COUNT, collection.count()),
        include=["documents", "metadatas"],
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    context_parts = []
    sources = []

    for source_number, (document, metadata) in enumerate(
        zip(documents, metadatas),
        start=1,
    ):
        source = f"[Source {source_number}: {metadata['filename']}, page {metadata['page']}]"
        context_parts.append(f"{source}\n{document}")
        sources.append(source)

    return "\n\n".join(context_parts), sources


def main() -> None:
    st.set_page_config(page_title="BMS Organization Chatbot")
    st.title("BMS Organization Chatbot")
    st.write("Upload organization PDFs, index them, then ask questions about their contents.")

    #api_key = os.getenv("COHERE_API_KEY")
    api_key = "your api key"
    if not api_key:
        st.error("Set the COHERE_API_KEY environment variable to use the chatbot.")
        st.stop()

    client = cohere.ClientV2(api_key=api_key)
    chroma_client = chromadb.PersistentClient(
        path=str(Path(__file__).with_name("chroma_db"))
    )
    collection = chroma_client.get_or_create_collection(
        name="bms_organization_documents",
        metadata={"hnsw:space": "cosine"},
    )

    st.caption(f"{collection.count()} document chunks indexed locally.")
    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("Index PDFs", disabled=not uploaded_files):
        for uploaded_file in uploaded_files:
            try:
                chunk_count = index_pdf(client, collection, uploaded_file)
            except (PdfReadError, ValueError) as error:
                st.error(f"Could not read {uploaded_file.name}: {error}")
                continue

            if chunk_count:
                st.success(f"Indexed {uploaded_file.name} ({chunk_count} chunks).")
            else:
                st.warning(f"No extractable text found in {uploaded_file.name}.")

    st.divider()
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question about your organization documents")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        if collection.count() == 0:
            answer = "Upload and index at least one PDF before asking a question."
            sources = []
        else:
            with st.spinner("Searching the documents and preparing an answer..."):
                context, sources = retrieve_context(client, collection, question)
                response = client.chat(
                    model=CHAT_MODEL,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Answer the user's question using only the supplied document "
                                "context. If the context does not contain the answer, say that "
                                "the uploaded documents do not provide enough information. "
                                "Cite supporting passages using their [Source N] labels.\n\n"
                                f"Document context:\n{context}"
                            ),
                        },
                        *st.session_state.messages,
                    ],
                    temperature=0.2,
                )
                answer = "\n".join(
                    part.text
                    for part in response.message.content
                    if getattr(part, "type", None) == "text"
                )

        with st.chat_message("assistant"):
            st.markdown(answer)
            if sources:
                st.caption("Retrieved sources: " + "; ".join(sources))
        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
