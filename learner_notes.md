# Learner Notes — Stretch Thu (GraphRAG hybrid retrieval)

Use this file to capture your design decisions and what you observed.
It is read by the TA during grading.

Macro-averaged recall@10 on the 8 eval queries: **0.812** (threshold ≥ 0.6).

## Design decisions

### Vector candidates
- How did you call the Neo4j vector index? Any parameters you tuned?

  I called `db.index.vector.queryNodes('recipe_descriptions', $k, $vector)`,
  binding both `$k` and the 384-dim query vector as Bolt parameters (never
  string-interpolated). I did not tune the index config: `vector.dimensions: 384`
  is fixed by the MiniLM output size, and `cosine` is the correct similarity for
  MiniLM's normalized embeddings, so there was nothing to gain by changing them.

- Did you experiment with a candidate-k different from the returned-k?

  No. I request exactly `k` and return `k`. On a 50-recipe fixture with k=10 there
  is no recall headroom to buy by over-fetching a larger pool and re-ranking — the
  gold ids that get missed are missed by the embedding model itself, not by
  truncation (see Eval observations).

### Traversal
- Did you fetch context lazily (per candidate) or in a single batched query? Why?

  Per-candidate — one `expand_context()` 1-hop query per vector hit. With k≤10 over
  a 50-node fixture that is at most 10 cheap lookups, so the round-trip overhead is
  negligible and the code stays simple. A batched version (`MATCH (r:Recipe) WHERE
  r.id IN $ids ...`) would matter at production scale (hundreds of candidates,
  per-query network latency), but here it would be premature optimization.

### Fusion
- You implemented the documented fusion rule. Where does it under-perform? Sketch
  one alternative rule and a hypothesis about which queries it would help most.

  Where it under-performs: because 40 of 50 recipes carry full context, almost every
  candidate receives the same +0.3 boost, so the structural term acts as a
  near-constant offset and the ranking among context-rich recipes is still decided
  entirely by the vector score. The boost does its intended job (demoting the 10
  context-bare recipes) but cannot rescue a gold recipe the embedding ranks far down
  (e.g. Risotto for the "layered pasta" query).

  Alternative rule — weight the boost by ingredient overlap between the query and
  the recipe's ingredient set, normalized to [0,1] (e.g. Jaccard over a small
  query-term→ingredient mapping) instead of a flat +0.1 for "has any ingredients".
  Hypothesis: this would most help query 5 ("marinated grilled meat and lime"),
  where the missed gold `recipe:033` (Guacamole) shares the *lime* ingredient but
  was ranked out by vector similarity — an overlap-weighted term would surface it.
  A second option is a hierarchical cuisine match via
  `(:Recipe)-[:OF_CUISINE]->()-[:SUBCLASS_OF*0..]->(ancestor)`, boosting recipes
  whose cuisine sits under the query's implied cuisine; this would help
  Sichuan/Chinese-style queries even when description wording differs. Both must be
  normalized into the same [0,1] range as the vector score before weighting, or the
  structural term will dominate or vanish.

## Eval observations

- Which of the 8 eval queries did your pipeline retrieve well?

  Queries 1, 2, 3, 4, 6 scored recall@10 = 1.0 — Sichuan chicken, Sichuan tofu,
  Caprese, sushi, and ramen broth. Their gold recipes have descriptions that are
  lexically and sensorially close to the query (peppercorn, numbing, mozzarella/basil,
  nori/vinegared rice, pork broth), exactly what MiniLM encodes well.

- Which ones surfaced fewer gold ids, and what does the failure look like?

  - Query 7 (creamy oven-baked layered pasta, recall 0.333): missed `recipe:016`
    Risotto and `recipe:020` Eggplant Parmigiana. Topically distant gold — Risotto
    isn't "layered pasta," and the gold leans on category kinship over description
    match. Hardest query.
  - Query 8 (pancakes with maple syrup, recall 0.5): missed `recipe:049` Avocado
    Toast. Loose breakfast-category gold — avocado toast is far in embedding space
    from "fluffy pancakes with maple syrup."
  - Query 5 (grilled-meat tortillas with lime, recall 0.667): missed `recipe:033`
    Guacamole. Shared ingredient, distant topic — guacamole has lime but no grilled
    meat, so the vector ranked it out.

- What does this suggest about the limits of MiniLM-L6-v2 on a recipe corpus?

  MiniLM is strong on descriptive/sensory similarity but weak when the gold
  relationship is categorical ("a breakfast dish," "a Mexican side") rather than
  descriptive. Those are exactly the cases where the graph signal — cuisine taxonomy
  and shared ingredients — should carry the rank, which the flat structural boost
  does not yet exploit (see the alternative fusion rules above).

## Production framing

GraphRAG hybrid retrieval — vector index + graph traversal fused at
answer time — is a first-class production pattern; it is the same
*schema-bounded NL→evidence* primitive you saw on Weaviate in Module 8
and will see again on the deployment surface in Module 10. The engine
differs (Weaviate's HNSW versus Neo4j's native vector index); the
primitive does not. Note one place where the Neo4j-side fusion gave
you a result that a vector-only Weaviate pipeline could not have
produced.

  On every query, the 10 deliberately context-bare recipes (008, 010, 014, 017, 018,
  019, 024, 030, 034, 039) are demoted below context-rich recipes with near-equal
  vector scores — because the fused score reads the graph structure (does this recipe
  actually have a cuisine/author/ingredients in the KG?), a signal that lives in the
  edges, not in the embedding. A pure vector store has no notion of that structural
  completeness and would rank a bare description identically to a fully-connected one.