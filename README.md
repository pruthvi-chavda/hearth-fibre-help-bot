# Hearth Fibre Help Centre Answer Bot

A grounded customer-support answer bot for Hearth Fibre (an Indian home broadband provider). It answers 60 customer questions strictly from the 40 provided Markdown articles (`A01`–`A40`), cites the exact source articles in `answers.csv`, resolves outdated duplicate policies using `Last updated` dates, refuses prompt injections and unauthorised promises, and abstains when a question is uncovered or requires live account/outage data.

## Design Note: Running at 30,000 Chats/Day & Catching Wrong Answers

* **Handle normal load simply, cache for outage spikes:** 30,000 chats/day averages ~21 chats/minute (~0.35 requests/second), which a lightweight async API server (such as FastAPI) handles easily. The real traffic spike happens during local broadband outages when hundreds of customers ask the same question at once—putting a fast in-memory cache (like Redis) in front of the LLM for common repeat queries (bill due dates, LOS light, active outage alerts) cuts cost and latency, while keeping a fallback LLM model handles API rate limits (`429`) or timeouts.
* **Filter outdated articles at ingestion, not inside the prompt:** Today's 40 articles contained outdated duplicates alongside newer policies (`A02` vs `A01`, `A29` vs `A28`, `A09` vs `A08`). In production, every article should carry a canonical topic ID and an explicit `active` / `archived` status so archived policies are never indexed or shown to the LLM.
* **Upgrade retrieval as the help centre grows:** Keyword-based search (BM25 + TF-IDF) works cleanly for 40 short articles, but at hundreds or thousands of articles it can miss synonyms (for example, "elderly discount" vs "senior citizen discount"). At scale, combine keyword search with meaning-based vector search and a tighter second-pass ranking step while keeping deterministic Python citation validation (`validate_answer`) so fake IDs cannot slip through.
* **Separate static help articles from live status and account actions:** A static help-centre bot cannot check whether a customer's street has an outage right now (`Q37`) and should never promise refunds or fee waivers (`Q24`, `Q33`). Add a lightweight routing step up front: static policy questions go to RAG, live outage checks call a read-only status API, and refund/account-change demands escalate directly to human support.
* **Catch wrong answers before shipping (Pre-release testing):** Maintain a fixed test set of 150–200 tough real tickets (multi-article pricing math, superseded policies, out-of-scope questions, and pushy customers) with human-verified expected answers. Run this test suite before every prompt, model, or article update to check factual grounding, exact citations, and proper abstention.
* **Catch wrong answers in production (Live monitoring):** Log every query, retrieved article IDs, final answer, and latency. Run an automated daily audit on a sample of saved chats—plus 100% of money-sensitive chats (billing, refunds, cancellations)—to flag any claim not backed by the cited articles. Track implicit failure clues (thumbs-down ratings, immediate escalation to a human agent, or repeat chats within 24 hours) and feed every confirmed mistake back into the fixed test set.

## How It Works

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
                  validate_answer() (Deterministic Python citation whitelist & abstention check)
                        |
                        v
                  answers.csv       (id,answer,article_ids) + CLI answered/unanswered summary