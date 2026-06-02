# Digital Twin — Personal Decision Support System

A prototype exploring how an AI can learn from personal notes to propose decisions for human approval, with a feedback loop that adapts future suggestions based on Approve / Reject / Modify actions.

Built as a self-directed engineering project to explore one question: *can a small system reason about the patterns behind a person's decisions in a way that's useful, grounded, and inspectable?*

---

## What it does

The system ingests personal markdown notes — a mix of biography, books that influenced me, and decision logs about choices I've actually made — and uses them as the substrate for an AI that proposes how I would decide in new situations.

Each proposal in the Approval Queue carries:

- A **suggested action**
- A **confidence score** computed from real retrieval signals, not hardcoded
- A **hypothesis** explaining why the system thinks I'd decide this way
- **Evidence** — each hypothesis bullet is anchored to a verbatim quoted phrase from a specific chunk of my notes, with click-through to the source
- **Action buttons** to Approve, Reject, or Modify the suggestion

Feedback closes the loop: rejected hypotheses cause their cited evidence to be down-weighted in future retrievals, and modified suggestions get stored as few-shot examples that shape future outputs. The system measurably adapts.

---

## Demo

[4-minute walkthrough on YouTube](https://youtu.be/nDVUm3auXtk) — shows the full loop end-to-end, including a Reject that visibly shifts the next retrieval and a Modify that shifts the next suggestion's phrasing.

---

## Stack

- **UI:** Streamlit
- **Database:** Supabase Postgres with `pgvector`
- **Embedding:** OpenAI `text-embedding-3-small` (1536 dimensions) via OpenRouter
- **Reasoning:** `gpt-4o-mini` via OpenRouter
- **Language:** Python 3.10+

Infrastructure is intentionally boring. All the interesting decisions live above it — in the reasoning layer, the validation pipeline, and the design choices documented below.

---

## How to run

**Prerequisites:** Python 3.10+, a Supabase project with `pgvector` enabled, an OpenRouter API key.

**Setup:**

```bash
git clone https://github.com/Rajendra-Pd-Joshi/digital-twin-sandbox.git
cd digital-twin-sandbox

python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows
# source .venv/bin/activate  # macOS/Linux

pip install supabase python-dotenv openai streamlit
```

**Environment** — copy `infra/env.example` to `.env.local` at the project root and fill in:

```
SUPABASE_URL=...
SUPABASE_ANON_KEY=...
SUPABASE_SERVICE_ROLE_KEY=...
APP_USER_ID=joshi
OPENROUTER_API_KEY=...
```

**Database schema** — run the SQL in `infra/schema.sql` against your Supabase project. This creates the `notes`, `chunks`, `decisions`, `actions`, and `corrections` tables, the `match_chunks` retrieval function, and all required indexes.

**Ingest notes** — put your markdown files in a `notes/` folder at the project root, then:

```bash
python scripts/ingest.py   # walks notes/, upserts into Postgres (idempotent via content hash)
python scripts/embed.py    # chunks by ## sections, embeds via text-embedding-3-small, writes to pgvector
```

**Run the app:**

```bash
streamlit run app.py
```

The UI is at `http://localhost:8501`. Use the "Ask the Twin" input to generate a decision against your notes, then Approve / Reject / Modify each one.

---

## Architecture

```
Notes (.md files)
  → ingest.py: parse frontmatter, upsert into `notes` (idempotent via SHA-256 content hash)
  → embed.py: split by ## headings, embed each section, write to `chunks` (vector(1536))

Approval loop:
  Context (typed in UI)
    → reason.py: retrieve top-8 chunks via `match_chunks` SQL function
                 inject any recent corrections as few-shot
                 call gpt-4o-mini with constrained system prompt
                 parse JSON output, validate citations + quotes, compute confidence
    → persist to `decisions` table (status='pending')

  Approve / Reject / Modify (in UI)
    → write to `actions` table, update decision status
    → Reject: increment `negative_weight` on cited chunks (down-ranks in future retrievals)
    → Modify: half-strength penalty + write (proposed, corrected) to `corrections` table
              (3 most recent corrections become few-shot examples in the next reasoning prompt)
```

Key infrastructure choices: `pgvector` lives in the same Postgres as the relational tables so permissions and embeddings share one engine. Every owned row carries an explicit `owner_id` to honor a memory-separation principle architecturally rather than procedurally, even in single-user mode.

---

## Design decisions

The interesting work in a project like this isn't building each component — it's the design positions you commit to. Seven of those positions, with the failure modes I named alongside each.

### 1. How do I classify behavior and decision patterns?

I classify notes by a primary `type` axis with three values — `biography`, `book`, and `decision_log` — chosen because they map cleanly to identity (slow-changing), influence (external causes), and behavior (observable choices), which are the three signals a Twin needs to reason about a person. A secondary `domain` field on decisions (career, learning, habits, etc.) provides finer granularity but is deliberately not promoted to the primary axis, since the three-type split is what the UI's confidence buckets and the hypothesis layer's evidence-source weighting depend on.

### 2. How do I weight patterns against each other?

Patterns aren't precomputed or stored with explicit weights; they're derived at decision time from whichever chunks rank highest by cosine similarity to the context, with the section-based chunking ensuring that meta-reflective chunks like "What this reveals about how I decide" can surface directly as their own retrieval candidates. This implicit weighting is context-sensitive (different decisions surface different patterns) but blind to recency — a five-year-old note competes equally with a recent one if semantic similarity is the same, which is the weighting axis I'd add first if extending the system.

### 3. How do I generate hypotheses about *why*?

Hypotheses are generated by a constrained retrieval-grounded LLM call: the top-8 semantically retrieved chunks are passed as evidence to `gpt-4o-mini`, with a system prompt that forbids inventing patterns, requires each bullet to be anchored to exactly one chunk, and requires each bullet to include a verbatim quoted phrase from that chunk (5–20 words). Cited chunk numbers and quotes are then post-validated: chunk numbers must fall within the actual retrieval range, and the quoted phrase must appear verbatim (whitespace-normalized, case-insensitive) inside the cited chunk's content. Quotes that fail validation are flagged in the UI with a warning marker rather than silently dropped, so the user can see when the LLM has paraphrased instead of quoting — and the groundedness signal in the confidence formula counts only verified bullets, so paraphrased citations naturally lower confidence.

### 4. How do I compute Confidence?

Confidence is a weighted combination of three independent signals — `0.5 × avg_top3_similarity + 0.3 × groundedness + 0.2 × diversity` — where groundedness is `min(verified_evidence_bullets / 2, 1.0)` (counting only bullets whose quoted phrase was verified against the cited chunk) and diversity is `min(distinct_source_notes / 4, 1.0)`. The three signals together prevent the three failure modes any one alone has: retrieval-overfit (similarity alone), citation-gaming (groundedness alone), and unfocused-spread (diversity alone). The shift from "citations" to "verified citations" in the groundedness term means that LLM paraphrases — quotes that look plausible but don't appear verbatim in the source chunk — automatically lower the confidence score, even though they still appear in the UI with a warning marker.

### 5. How do I structure storage?

Five tables: `notes` (one row per source file, with frontmatter, content, and SHA-256 hash for idempotency), `chunks` (one row per `##` section, with a 1536-dim `pgvector` embedding, a foreign key to its parent note, and a `negative_weight` column for the learning loop), `decisions` (one row per Pending Decision, with `suggestion`, `confidence`, `hypothesis` as jsonb, `evidence_chunk_ids` as a uuid array, and `evidence_quotes` as jsonb holding `{bullet_index, chunk_id, quote, verified}` objects that anchor each bullet to a quoted phrase from its cited chunk), `actions` (one row per Approve/Reject/Modify event, decoupled from `decisions` for a clean audit trail), and `corrections` (Modify-only, captures `proposed → corrected` diffs for few-shot injection). Every owned row carries an explicit `owner_id` to make memory separation architectural rather than procedural, and hypotheses are generated on-demand at decision time rather than precomputed — keeping the system simple while leaving room to add a `patterns` table later.

### 6. At what level of abstraction do I extract patterns?

Patterns are extracted at the intermediate level — specific behavioral tendencies like "tends to protect long-term routines over one-off opportunities" — rather than at the raw-event level (which loses generality) or the high-level values level (which loses traceability to evidence). This level is enforced both structurally, by section-based chunking that makes each `##` block a coherent reasoning unit, and prompt-side, by explicit examples that distinguish patterns from recited facts.

### 7. How does the learning loop work?

The learning loop handles each action type according to its signal type. **Reject** triggers negative-evidence injection: cited chunks get their `negative_weight` incremented by 0.10, and the modified `match_chunks` SQL function down-ranks them in future retrievals. **Modify** is treated as a partial correction — cited chunks get a half-strength evidence penalty (0.05, because the evidence was directionally fine but the output was wrong), and the user's `(proposed → corrected)` diff is stored in a `corrections` table that injects the three most recent corrections as few-shot examples into the next reasoning prompt. **Approve** leaves evidence weights unchanged; positive signal is the absence of penalty. The demo shows all three: rejecting a hypothesis visibly shifts the next retrieval pool, and modifying a suggestion visibly shifts the LLM's suggestion vocabulary on the next similar context.

---

## What I would build next

In rough order of value:

1. **Recency-weighted retrieval.** The current weighting is blind to time. Adding a small recency boost (`adjusted_score × (1 + α × is_recent)`) would let the Twin track preference drift — important for a person whose values evolve.

2. **Confidence calibration from outcomes.** Track which confidence levels correlate with Approve vs. Reject rates. Over time, this calibrates the formula's weights from a ranking signal into something closer to a probability. Requires a real eval set, which the build window didn't have room for.

3. **A proper eval harness.** Hold out 20% of past decisions as a test set. For each, run the system on the context and check whether the suggestion matches what I actually did. This is the only way to know if the Twin is improving or just adapting to confirm biases.

4. **Inferential-link grading.** Provenance quoting (implemented) verifies that each bullet's quote appears in its cited chunk, but not that the bullet's *claim* follows from the quote. A second LLM pass could score each bullet–quote pair on inferential tightness, surfacing cases where the quote is verbatim but the inference is a stretch.

---

## Reflections from building this

**Hardest part: the dataset cold-start.** I didn't maintain a personal note system before this project. The first two days had to include building the data itself — biography, books, and decision logs assembled through a structured voice interview process. That work was off-budget but unavoidable: the quality of the data at the end determined the quality of the demo. Thin data would have produced thin hypotheses regardless of how good the reasoning layer was. The meaning layer is only as good as what you feed it; the system architecture cannot rescue weak input data.

**What I'd do differently: standardize note structure from line one.** Inconsistent markdown formatting — bold labels in some files, `##` headings in others — cost a few hours of conversion work midway through the project, after embeddings were already populated. With hindsight, the first thing to build is a strict template enforced at file creation, not at chunking time. The chunker should never have to interpret ambiguous structure. Schema decisions made at the ingestion edge of the system are far cheaper than the same decisions made downstream.

---

## Privacy note

Personal notes are not committed to this repository — they live in a local `notes/` folder that's gitignored. The schema is forward-compatible with multi-tenancy via explicit `owner_id` columns on every owned table. If you clone this repo to try it yourself, you bring your own notes; the system holds only what you choose to ingest.

---

## License

MIT — see [LICENSE](LICENSE).
