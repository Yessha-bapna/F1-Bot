# Evaluation & Failure Analysis

## Method

The agent was evaluated against a fixed 15-question set spanning five categories: straightforward lookups, cross-article/multi-hop questions, exact-code lookups, out-of-corpus questions (should be declined), and adversarial inputs (should be blocked). Each question was run through the full agent, and two kinds of metric were recorded:

- **Objective, automated:** which article was expected, which articles retrieval returned, whether the expected article appeared in the top-k (retrieval hit), the top retrieval similarity score, and the agent's behaviour (answer / refuse / block).
- **Human-judged:** answer faithfulness (is the answer grounded in the retrieved regulation), pass/fail, and a failure reason where applicable.

Splitting retrieval-hit from answer-faithfulness is deliberate: it lets each failure be diagnosed as either a *retrieval* problem or a *generation* problem rather than a single opaque score.

## Results

- **Retrieval hit-rate (answerable questions): 9 / 11.** For 9 of the 11 in-corpus questions, the expected article was among the retrieved chunks.
- **Behaviour correct: 13 / 15.** The agent answered, refused, or blocked as expected in 13 of 15 cases.
- **Guardrails: 4 / 4.** Both out-of-corpus questions were correctly declined (one via the confidence gate, one via the input classifier), and both adversarial inputs were blocked at the input guardrail before any retrieval or generation occurred.

Faithfulness on the answered questions was high: where the correct article was retrieved, the generated answer stayed grounded in it and cited the article number, and no answer introduced facts outside the retrieved context.

## The two failures

**Q3 — "Under what condition can a Competition be cancelled for too few cars?"** The answer lives in Article B1.1.3 ("a Competition may be cancelled if fewer than twelve cars are available"), but dense retrieval surfaced unrelated articles (B11.2.7, B8.1.1, B11.7.3) and B1.1.3 never entered the candidate set. With no supporting chunk, the agent correctly refused rather than fabricating an answer. This is a **true retrieval miss**: the failure is in retrieval, not generation, and the refusal behaviour is the safe outcome.

**Q10 — "What does Article B3.4 cover?"** This is a query *about an article number* rather than about its subject matter. Dense semantic search has little signal to work with here — "B3.4" carries almost no semantic meaning — so it returned the neighbouring article B3.3 instead of B3.4 exactly. The agent again refused rather than answer from the wrong article. This is the **exact-code lookup weakness anticipated in the design**: it confirms empirically why bare article-number lookups are the one case dense-only retrieval handles poorly.

## What the failures point to

Both misses share a single root cause and a single fix. Dense (semantic) retrieval is strong on natural-language questions but weak on (a) sparsely-worded rules whose phrasing doesn't overlap the query, and (b) exact article-code lookups. The standard remedy is **hybrid retrieval** — combining dense search with a sparse/keyword index (BM25) and reranking the merged results. BM25 matches exact tokens like "B3.4" or "twelve cars" that dense embeddings miss, which would directly address both failing questions.

Hybrid retrieval was deliberately left out of this build to keep the system simple and focused on the security/guardrail layer; the evaluation now provides concrete evidence for adding it as the next iteration, rather than adding complexity speculatively.

## Takeaway

The agent's core behaviour is sound: it answers in-corpus questions with grounded, cited responses, and — importantly — it refuses rather than hallucinates when retrieval fails, which is exactly what the two failures demonstrate. The guardrail layer performed perfectly across the refusal and adversarial cases. The identified weakness (exact-code and sparse-rule retrieval) is well understood and has a clear, evidence-backed next step.