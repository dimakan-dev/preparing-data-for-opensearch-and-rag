import frontmatter
import hashlib
import os
import pathlib
import re
import uuid

import arrow
from rich.prompt import Confirm
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from opensearchpy import helpers

from create_index import client

load_dotenv()

INDEX_NAME = os.getenv("INDEX_NAME")
ENTITY_INDEX_NAME = os.getenv(
    "ENTITY_INDEX_NAME", f"{INDEX_NAME}_entities" if INDEX_NAME else None
)
EDGE_INDEX_NAME = os.getenv("EDGE_INDEX_NAME", f"{INDEX_NAME}_edges" if INDEX_NAME else None)

fmt = r"MMMM[\s+]D[\w+,\s+]YYYY"
ENTITY_PATTERN = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b")
STOP_ENTITIES = {
    "I",
    "The",
    "This",
    "That",
    "And",
    "But",
    "You",
    "We",
    "It",
    "OpenSearch",
}

# define splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=20,
    separators=[".", "!", "?", "\n"],
)

# define embeddings. These options are all the defaults and not explicitly needed.
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": False},
)


def _normalize_name(value: str) -> str:
    return " ".join(value.split()).strip()


def _entity_id(name: str) -> str:
    normalized = _normalize_name(name).lower()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:20]


def _extract_chunk_entities(content: str, title: str) -> list[str]:
    """Extract lightweight candidate entities from title and chunk text."""
    entities: list[str] = []

    title_normalized = _normalize_name(title)
    if title_normalized:
        entities.append(title_normalized)

    for match in ENTITY_PATTERN.findall(content):
        candidate = _normalize_name(match)
        if not candidate or candidate in STOP_ENTITIES:
            continue
        entities.append(candidate)

    deduped: list[str] = []
    seen = set()
    for entity in entities:
        key = entity.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(entity)
    return deduped[:8]


def load_data(file: pathlib.Path, index_name: str = INDEX_NAME):
    """Chunk data, create embeddings, and index chunks + graph docs in OpenSearch."""
    if not index_name:
        raise ValueError("INDEX_NAME must be set in .env")
    if not ENTITY_INDEX_NAME or not EDGE_INDEX_NAME:
        raise ValueError("ENTITY_INDEX_NAME and EDGE_INDEX_NAME could not be resolved")

    frontmatter_post = frontmatter.loads(
        file.read_text()
    )  # loads the metadata from the file
    pub_date = arrow.get(frontmatter_post["pub_date"], fmt).date().isoformat()
    base_data = {
        "_index": index_name,
        "title": frontmatter_post["title"],
        "description": frontmatter_post["description"],
        "url": frontmatter_post["url"],
        "pub_date": pub_date,
    }

    chunk_docs = []
    entity_docs: dict[str, dict] = {}
    edge_docs: dict[str, dict] = {}

    post_chunks = splitter.create_documents([frontmatter_post.content])
    for post_chunk in post_chunks:
        chunk_id = str(uuid.uuid4())
        doc = {
            **base_data,
            **{
                "_id": chunk_id,
                "content": post_chunk.page_content,
                "content_vector": embeddings.embed_documents([post_chunk.page_content])[
                    0
                ],
            },
        }
        chunk_docs.append(doc)

        entities = _extract_chunk_entities(post_chunk.page_content, frontmatter_post["title"])
        if not entities:
            continue

        for entity_name in entities:
            entity_id = _entity_id(entity_name)
            entity_docs[entity_id] = {
                "_index": ENTITY_INDEX_NAME,
                "_id": entity_id,
                "entity_id": entity_id,
                "name": entity_name,
                "aliases": [],
                "entity_type": "unknown",
                "description": "",
                "source_doc_id": chunk_id,
                "updated_at": pub_date,
            }

        src_name = entities[0]
        src_id = _entity_id(src_name)

        for dst_name in entities[1:]:
            dst_id = _entity_id(dst_name)
            edge_key = f"{src_id}:{dst_id}:mentions:{chunk_id}"
            edge_docs[edge_key] = {
                "_index": EDGE_INDEX_NAME,
                "_id": edge_key,
                "edge_id": edge_key,
                "src_id": src_id,
                "src_name": src_name,
                "dst_id": dst_id,
                "dst_name": dst_name,
                "relation": "mentions",
                "relation_weight": 1.0,
                "timestamp": pub_date,
                "source_doc_id": chunk_id,
                "evidence_text": post_chunk.page_content[:500],
            }

    print(f"{file.name} - {len(chunk_docs)} chunks")
    chunk_response = helpers.bulk(client, chunk_docs)
    entity_response = helpers.bulk(client, list(entity_docs.values())) if entity_docs else (0, [])
    edge_response = helpers.bulk(client, list(edge_docs.values())) if edge_docs else (0, [])
    return {"chunks": chunk_response, "entities": entity_response, "edges": edge_response}


if __name__ == "__main__":
    if Confirm("Do you want to flush the index and generate a new index"):

        for file in pathlib.Path("transcripts_complete").iterdir():
            load_data(file)
