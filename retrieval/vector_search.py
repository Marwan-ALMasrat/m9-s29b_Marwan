"""Vector candidate retrieval over the Neo4j 5.x native vector index.

The vector index `recipe_descriptions` was created and populated by
`load_fixture.py`. Your job here is to query it for the top-k recipes
whose description embedding is most similar to the embedded query.
"""

from __future__ import annotations

from sentence_transformers import SentenceTransformer

from .embed import embed_text


# The native vector index created by load_fixture.py. The procedure's first
# argument must match this exact name, or Neo4j raises IndexNotFound.
INDEX_NAME = "recipe_descriptions"

_VECTOR_QUERY = """
CALL db.index.vector.queryNodes($index_name, $k, $vector)
YIELD node, score
RETURN node.id AS recipe_id, node.name AS name, score
"""


def vector_candidates(
    driver,
    embedder: SentenceTransformer,
    query: str,
    k: int = 10,
) -> list[dict]:
    """Return the top-k vector-similar recipes for a natural-language query.

    Returns a list of dicts, each with keys:
      - "recipe_id" (str): the :Recipe.id property
      - "name" (str): the :Recipe.name property
      - "score" (float): similarity score in [0.0, 1.0] (cosine, normalized
        by Neo4j); higher = more similar
    Length of the returned list is at most k. Results are ordered by score DESC.
    """
    # Embed the query with the SAME helper the fixture used, so the query
    # vector lives in the same space as the indexed embeddings. Returns a
    # plain Python list[float] of length 384 — the shape the procedure wants.
    qvec = embed_text(embedder, query)

    # Bind index name, k, and the vector as parameters — never f-string them
    # into the Cypher (injection surface + Python-list serialization break).
    with driver.session() as session:
        result = session.run(_VECTOR_QUERY, index_name=INDEX_NAME, k=k, vector=qvec)
        candidates = [
            {
                "recipe_id": record["recipe_id"],
                "name": record["name"],
                "score": float(record["score"]),
            }
            for record in result
        ]

    # db.index.vector.queryNodes already yields rows in score-DESC order, but
    # sort defensively so the contract holds regardless of driver/version.
    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates