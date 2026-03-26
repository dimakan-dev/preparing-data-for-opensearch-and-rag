import os

from dotenv import load_dotenv
from opensearchpy import OpenSearch

load_dotenv()

connection_string = os.getenv("OPENSEARCH_SERVICE_URI")
if not connection_string:
    raise ValueError("OPENSEARCH_SERVICE_URI must be set in .env")

client = OpenSearch(connection_string, use_ssl=True, timeout=100)
client.info()

CHUNK_INDEX_SETTINGS = {
    "settings": {
        "index": {"knn": True},
    },
    "mappings": {
        "properties": {
            "title": {
                "type": "text",
                "fields": {
                    "keyword": {"type": "keyword", "ignore_above": 256},
                },
            },
            "description": {"type": "text"},
            "url": {"type": "keyword"},
            "content": {"type": "text"},
            "content_vector": {
                "type": "knn_vector",
                "dimension": 768,
                "method": {
                    "name": "hnsw",
                    "space_type": "l2",
                    "engine": "faiss",
                },
            },
            "pub_date": {"type": "date"},
        }
    },
}

ENTITY_INDEX_SETTINGS = {
    "mappings": {
        "properties": {
            "entity_id": {"type": "keyword"},
            "name": {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
            "aliases": {"type": "keyword"},
            "entity_type": {"type": "keyword"},
            "description": {"type": "text"},
            "source_doc_id": {"type": "keyword"},
            "updated_at": {"type": "date"},
        }
    },
}

EDGE_INDEX_SETTINGS = {
    "mappings": {
        "properties": {
            "edge_id": {"type": "keyword"},
            "src_id": {"type": "keyword"},
            "src_name": {"type": "keyword"},
            "dst_id": {"type": "keyword"},
            "dst_name": {"type": "keyword"},
            "relation": {"type": "keyword"},
            "relation_weight": {"type": "float"},
            "timestamp": {"type": "date"},
            "source_doc_id": {"type": "keyword"},
            "evidence_text": {"type": "text"},
        }
    },
}

BASE_INDEX_NAME = os.getenv("INDEX_NAME")
TIMESTAMP_INDEX_NAME = os.getenv(
    "INDEX_NAME_WITH_TIMESTAMPS",
    f"{BASE_INDEX_NAME}_timestamps" if BASE_INDEX_NAME else None,
)
ENTITY_INDEX_NAME = os.getenv(
    "ENTITY_INDEX_NAME",
    f"{BASE_INDEX_NAME}_entities" if BASE_INDEX_NAME else None,
)
EDGE_INDEX_NAME = os.getenv(
    "EDGE_INDEX_NAME",
    f"{BASE_INDEX_NAME}_edges" if BASE_INDEX_NAME else None,
)


def create_index_if_missing(index_name: str, settings: dict) -> None:
    """Create an index only when it does not already exist."""
    if client.indices.exists(index=index_name):
        print(f"Index already exists: {index_name}")
        return
    client.indices.create(index=index_name, body=settings)
    print(f"Created index: {index_name}")


if __name__ == "__main__":
    if not BASE_INDEX_NAME:
        raise ValueError("INDEX_NAME must be set in .env")

    if TIMESTAMP_INDEX_NAME:
        create_index_if_missing(TIMESTAMP_INDEX_NAME, CHUNK_INDEX_SETTINGS)
    if ENTITY_INDEX_NAME:
        create_index_if_missing(ENTITY_INDEX_NAME, ENTITY_INDEX_SETTINGS)
    if EDGE_INDEX_NAME:
        create_index_if_missing(EDGE_INDEX_NAME, EDGE_INDEX_SETTINGS)
