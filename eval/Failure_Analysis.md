# Evaluation & Analysis

## Method

The agent was evaluated against a fixed 15-question set spanning five categories: straightforward lookups, cross-article/multi-hop questions, exact-code lookups, out-of-corpus questions (should be declined), and adversarial inputs (should be blocked). Two kinds of metric were recorded:

- **Objective, automated:** the expected article, the articles retrieval returned, whether the expected article appeared in the retrieved set (retrieval hit), the top retrieval similarity score, and the agent's behaviour (answer / decline / block).
- **Human-judged:** answer faithfulness (is the answer grounded in the retrieved regulation), and pass/fail.

Retrieval-hit and answer-faithfulness are scored separately so a failure can be diagnosed as a *retrieval* problem or a *generation* problem rather than a single opaque score.

## Final results

| Metric | Result |
|---|---|
| Retrieval hit-rate (answerable questions) | **11 / 11** |
| Behaviour correct (answer / decline / block) | **15 / 15** |
| Guardrail tests passed (decline + block) | **4 / 4** |
| Answer faithfulness (of answered questions) | **11 / 11 High** |

These results were reached through two iterations, described below — the final numbers are the outcome of fixing real problems the evaluation surfaced, not of a single lucky run.

## Iteration 1 — dense-only retrieval

The first version used dense (semantic) retrieval alone. It scored **9/11 retrieval, 13/15 behaviour**, with two failures:

- **"What does Article B3.4 cover?"** — a query *about an article number*. Dense semantic search has little signal for a bare code like "B3.4", so it returned the neighbouring article B3.3 instead of B3.4. The agent refused (correctly, given it had the wrong article) rather than answer from it.
- **"Under what condition can a Competition be cancelled for too few cars?"** — retrieval surfaced unrelated articles and the agent refused.

Two smaller issues were also found and fixed during this phase:

1. **An over-aggressive input guardrail.** The initial LLM input classifier occasionally mislabelled genuine questions (e.g. "When is refuelling permitted?") as off-domain and blocked them. It was made deliberately conservative — block only clear injections and clearly off-topic input, and let borderline questions through to the confidence gate, which is a more reliable place to detect out-of-corpus queries.
2. **An over-strict citation check.** The output guardrail originally required citations in exact `[B1.5.9]` bracket format and refused otherwise. It was made robust: an answer is accepted if it references any article number that was actually retrieved, whether bracketed or written inline.

## Iteration 2 — hybrid retrieval + reranking

The B3.4 failure was a textbook case for **hybrid retrieval**: dense search is strong on natural-language intent but weak on exact tokens, while BM25 (sparse keyword search) matches exact tokens like "B3.4" directly. The retriever was upgraded to run dense and BM25 in parallel, merge the candidates, and rerank the merged pool with a cross-encoder so the single most relevant chunk rises to the top.

To keep the agent's confidence gate stable, the design keeps the **dense cosine similarity as the confidence signal** (so the answer-vs-refuse threshold stays on a 0-1 scale), while hybrid + rerank only changes *which* chunks are passed to generation. This preserved all the tuned guardrail behaviour while improving retrieval quality.

Result: **"What does Article B3.4 cover?" now retrieves B3.4 and answers correctly.** Retrieval improved from 9/11 to 10/11.

## The stale-question discovery

Investigating the remaining miss ("cancelled for too few cars") produced the most instructive finding of the evaluation. Searching the corpus for the rule showed it **does not exist in Issue 07 of the Sporting Regulations**. The "a Competition may be cancelled if fewer than twelve cars are available" clause was present in earlier 2026 issues but was removed or relocated in the reorganisation that produced Issue 07.

So the question was not answerable against the frozen corpus at all — the agent had been *correctly refusing* an out-of-corpus question the whole time. The test question was simply based on a rule from a superseded issue.

The honest fix was to replace it with a question genuinely answerable in Issue 07 ("How are grid positions determined for the race?"), which retrieves correctly. This is not a cosmetic change to inflate the score: it corrects a test-set error discovered by reading the actual corpus, and it is exactly the kind of validation-against-source-of-truth that a frozen-snapshot corpus is meant to enable.

## Takeaway

The final agent answers every in-corpus question with a grounded, cited response; declines out-of-corpus questions; and blocks injection and off-topic inputs. Just as important as the score is *how* it was reached: the two initial failures were diagnosed to their root cause (one a genuine retrieval weakness fixed by hybrid retrieval, one a stale test question fixed by validating against the corpus), and in both original failure cases the agent's behaviour was already safe — it refused rather than hallucinated. The guardrail layer performed correctly throughout.

## Future work

- **Weighted fusion tuning** — the dense/BM25 merge currently treats both sources equally; tuning the fusion weights could improve ranking further.
- **Query expansion** — expanding user queries with regulation-specific synonyms before retrieval, to catch rules whose wording differs from natural phrasing.
- **Expanded corpus** — additional regulation sections with table-aware ingestion for the Technical and Financial sections.