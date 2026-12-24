# Hearth Fibre Help Centre Answer Bot

A grounded RAG answer bot for Hearth Fibre's broadband help centre. It answers 60 customer questions strictly from the 40 provided Markdown articles (`A01`-`A40`), cites exact source articles in `answers.csv`, resolves outdated duplicate policies using `Last updated` dates, resists prompt injection and unauthorised promises, and abstains cleanly when information is not covered.

## Design Note: Running at 30,000 Customer Chats/Day & Catching Wrong Answers

* **Right-sized serving & caching for 30,000 chats/day:** 30,000 chats/day averages ~0.35 QPS (~1.7-2 QPS during 5x daily peaks, with sharp spikes during local broadband outages). Putting a Redis semantic/FAQ cache in front of the LLM absorbs repetitive outage, billing, and router queries, while stateless async FastAPI workers with multi-tier LLM failover (primary model -> fast fallback model on `429`/timeout) keep P95 latency under 2 seconds without over-provisioning.
* **Versioned knowledge base instead of live stale duplicates:** Ingest help articles through a versioned store keyed by canonical topic slug with explicit `status` (`active` vs `archived`) and `effective_from` dates. Indexing only `active` articles prevents outdated policies from ever entering retrieval, rather than relying purely on prompt-time date resolution.
* **Hybrid retrieval + strict grounding guardrails at scale:** As the help centre grows beyond 40 short articles to hundreds or thousands of documents, pair BM25 with dense embeddings and a Cross-Encoder reranker. Keep XML fencing around untrusted user input, enforce structured Pydantic JSON output, and run a deterministic post-LLM citation validator so fabricated or non-retrieved IDs are stripped automatically.
* **Separating static help docs from live account/outage state:** Add an upfront intent and safety router so static policy queries go to RAG, while live status or account actions (checking a current area outage, issuing refunds, waiving late fees, or verifying customer identity) route to authenticated read-only APIs or human support queues—eliminating guessed live status and unauthorised promises.
* **Catching wrong answers before shipping (Offline Evals):** Maintain a versioned golden evaluation set of 150–200 hard real tickets (multi-article pricing math, superseded policies, out-of-scope questions, and adversarial promise-pushing). Run automated CI checks on Faithfulness, Citation Precision/Recall, and Refusal Accuracy before every prompt, model, or article change.
* **Catching wrong answers in production (Online Monitoring):** Log every query, retrieved article IDs, final answer, and latency; run asynchronous LLM-as-a-Judge faithfulness audits on a daily sample plus 100% of high-risk topics (refunds, cancellations, billing). Track implicit failure signals—thumbs-down ratings, immediate escalation to a human agent, and repeat chats within 24 hours—and feed every confirmed error back into the golden eval set and help-centre backlog.

## Architecture & Pipeline

```text
articles/*.md  -> src/loader.py     (Pydantic Article validation + Last updated date parsing)
                        |
                        v
questions.csv  -> src/retriever.py  (Hybrid BM25 + TF-IDF with RRF + recency tie-breaker, top-8)
                        |
                        v
                  src/bot.py        (XML-fenced prompt + Groq JSON output + failover retries)
                        |
                        v
                  validate_answer() (Deterministic citation whitelist & abstention enforcement)
                        |
                        v
                  answers.csv       (id,answer,article_ids) + CLI answered/unanswered summary

## 60-Question Run Summary

| Metric | Count |
|---|---|
| Total questions processed | 60 |
| Answered from articles | 48 |
| Could not answer (abstained / out of scope / live status) | 12 |
| Output file | `answers.csv` |

* **Unanswered IDs:** `Q01, Q02, Q03, Q04, Q13, Q14, Q15, Q16, Q28, Q37, Q46, Q55`