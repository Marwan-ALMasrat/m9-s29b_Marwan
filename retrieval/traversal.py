"""Structural context expansion via 1-hop Cypher traversal.

Given a vector-candidate recipe_id, walk one hop in the knowledge graph to
gather the structural context that the vector embedding alone does not
encode (cuisine taxonomy position, author provenance, ingredient list).
This is the "G" in GraphRAG.
"""

from __future__ import annotations


_CONTEXT_QUERY = """
MATCH (r:Recipe {id: $id})
OPTIONAL MATCH (r)-[:OF_CUISINE]->(c:Cuisine)
OPTIONAL MATCH (r)-[:BY_AUTHOR]->(a:Author)
OPTIONAL MATCH (r)-[:USES_INGREDIENT]->(i:Ingredient)
RETURN c.name AS cuisine,
       a.name AS author,
       collect(DISTINCT i.name) AS ingredients
"""


def expand_context(driver, recipe_id: str) -> dict:
    """Return the 1-hop structural context for a :Recipe node.

    Returns a dict with these keys (always present; lists/strings may be empty
    or None when the underlying relationship is absent):
      - "cuisine" (str | None): the name of the directly-linked :Cuisine
      - "author"  (str | None): the name of the directly-linked :Author
      - "ingredients" (list[str]): the names of all linked :Ingredient nodes
        (sorted alphabetically for deterministic ordering)
    """
    with driver.session() as session:
        record = session.run(_CONTEXT_QUERY, id=recipe_id).single()

    # A known recipe id always returns one row. If the id is unknown, MATCH
    # yields nothing and .single() returns None — surface empty context.
    if record is None:
        return {"cuisine": None, "author": None, "ingredients": []}

    # collect(DISTINCT i.name) drops nulls, so a context-bare recipe yields []
    # rather than [None]. Sort for deterministic output regardless of storage
    # order.
    ingredients = sorted(record["ingredients"])

    return {
        "cuisine": record["cuisine"],
        "author": record["author"],
        "ingredients": ingredients,
    }