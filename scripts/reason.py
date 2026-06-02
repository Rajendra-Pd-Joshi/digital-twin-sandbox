import os
import json
from dotenv import load_dotenv
from supabase import create_client
from openai import OpenAI

load_dotenv(".env.local")

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_SERVICE_ROLE_KEY"),
)
openai_client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)
user_id = os.getenv("APP_USER_ID")

EMBEDDING_MODEL = "openai/text-embedding-3-small"
REASONING_MODEL = "openai/gpt-4o-mini"
TOP_K = 8  # Number of chunks to retrieve as evidence pool
MAX_CORRECTIONS_IN_PROMPT = 3

# ---------- Retrieval ----------

def embed(text: str):
    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text,
    )
    return response.data[0].embedding


def retrieve_chunks(context: str, k: int = TOP_K):
    """Retrieve top-k chunks semantically similar to the context."""
    query_embedding = embed(context)
    result = supabase.rpc(
        "match_chunks", 
        {
            "query_embedding": query_embedding,
            "match_owner_id": user_id,
            "match_count": k,
        },
    ).execute()
    return result.data


# ---------- Confidence ----------

def compute_confidence(chunks, num_evidence_cited: int) -> float:
    """
    Confidence is derived from three signals:
      1. Average similarity of top-3 chunks (semantic match strength)
      2. Number of distinct source notes among top chunks (evidence diversity)
      3. Whether the hypothesis cited at least 2 evidence chunks (groundedness)

    Returns a float in [0.0, 1.0]. Not hardcoded.
    """
    if not chunks:
        return 0.0

    # Signal 1: average similarity of top 3 chunks
    top3 = chunks[:3]
    avg_sim = sum(c["similarity"] for c in top3) / len(top3)

    # Signal 2: evidence diversity — distinct notes / total chunks
    distinct_notes = len(set(c["note_id"] for c in chunks))
    diversity = min(distinct_notes / 4.0, 1.0)  # cap at 1.0 when 4+ distinct notes

    # Signal 3: groundedness — did the LLM cite enough evidence
    groundedness = min(num_evidence_cited / 2.0, 1.0)  # full credit at 2+ citations

    # Weighted combination — semantics matter most, then groundedness, then diversity
    confidence = 0.5 * avg_sim + 0.3 * groundedness + 0.2 * diversity

    return round(confidence, 2)


# ---------- Reasoning ----------

REASONING_SYSTEM_PROMPT = """You are reasoning on behalf of a user named Joshi. You will be given:
1. A CONTEXT describing a decision Joshi is facing right now.
2. A set of EVIDENCE CHUNKS retrieved from Joshi's personal notes (his past decisions, reflections, books that influenced him, biographical facts).

Your job is to propose a decision Joshi would likely make, and explain WHY based on patterns in his notes.

CRITICAL RULES:

1. Your hypothesis must describe a PATTERN about how Joshi decides — not a recited fact.
   ✗ BAD: "Joshi has noted that he plans his routines carefully."
   ✓ GOOD: "Joshi tends to protect committed long-term routines over one-off social opportunities."

2. Each hypothesis bullet must be anchored to ONE specific evidence chunk and ONE quoted phrase from that chunk.
   - The quote must be a short phrase (5 to 20 words) that appears VERBATIM in the chunk content.
   - Do NOT paraphrase or rewrite the quote. Copy it exactly.
   - Do NOT invent quotes. If you cannot find a supporting phrase in the chunks, write a more cautious bullet that you CAN support.

3. Your suggestion must be ONE of: "Approve", "Reject", "Defer", or a short specific phrase (max 10 words) describing the recommended action.

4. If the evidence is weak or contradictory, say so honestly in the hypothesis. Do not fabricate confidence.

You must respond in this exact JSON format and nothing else:

{
  "suggestion": "<one of Approve | Reject | Defer | a short action phrase>",
  "hypothesis": [
    {
      "bullet": "<pattern statement describing how Joshi decides>",
      "evidence_chunk_number": <integer, the chunk number that anchors this bullet>,
      "quote": "<verbatim phrase from that chunk, 5-20 words>"
    },
    ...
  ]
}

Output 1-3 hypothesis bullets. Each bullet must have exactly one chunk anchor and exactly one verbatim quote from that chunk.
"""

def fetch_recent_corrections(limit: int = MAX_CORRECTIONS_IN_PROMPT):
    """Fetch the user's most recent Modify corrections to inject as few-shot."""
    resp = (
        supabase.table("corrections")
        .select("context, proposed_suggestion, corrected_suggestion")
        .eq("owner_id", user_id)
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )
    return resp.data or []


def format_corrections_block(corrections):
    if not corrections:
        return ""
    lines = ["\nPAST CORRECTIONS BY THIS USER (most recent first):"]
    for i, c in enumerate(corrections, 1):
        lines.append(
            f"  [{i}] Context: \"{c['context'][:120]}...\"\n"
            f"      You proposed: \"{c['proposed_suggestion']}\"\n"
            f"      User corrected to: \"{c['corrected_suggestion']}\""
        )
    lines.append(
        "\nWhen generating your suggestion, lean toward outputs consistent with how the user has corrected past suggestions. "
        "Do not copy the past corrections verbatim — apply the underlying preference to the current context."
    )
    return "\n".join(lines)

def validate_quote(quote: str, chunk_content: str) -> bool:
    """
    Check whether the LLM's quoted phrase actually appears in the cited chunk.
    Case-insensitive, whitespace-normalized substring match.
    Returns True if the quote can be found, False if it was fabricated or paraphrased.
    """
    if not quote or not chunk_content:
        return False
    # Normalize whitespace (collapse newlines/tabs/multiple spaces into single spaces)
    import re
    norm_quote = re.sub(r"\s+", " ", quote).strip().lower()
    norm_chunk = re.sub(r"\s+", " ", chunk_content).strip().lower()
    return norm_quote in norm_chunk

def reason(context: str):
    """Run the full reasoning pipeline for one context."""
    # Step 1: Retrieve evidence
    chunks = retrieve_chunks(context, k=TOP_K)
    if not chunks:
        return None

    # Step 2: Format evidence for the LLM
    evidence_text = ""
    for i, c in enumerate(chunks, 1):
        evidence_text += f"\n--- Evidence {i} ---\n"
        evidence_text += f"Source: {c['source_path']}\n"
        evidence_text += f"Section: {c['section_heading']}\n"
        evidence_text += f"Similarity: {c['similarity']:.3f}\n"
        evidence_text += f"Content:\n{c['content']}\n"

    # Fetch past corrections for few-shot injection
    corrections = fetch_recent_corrections()
    corrections_block = format_corrections_block(corrections)

    user_message = f"""CONTEXT (decision Joshi is facing):
{context}

EVIDENCE CHUNKS (from Joshi's notes):
{evidence_text}
{corrections_block}

Propose a decision following the rules. Output only JSON."""

    # Step 3: Call the LLM
    response = openai_client.chat.completions.create(
        model=REASONING_MODEL,
        messages=[
            {"role": "system", "content": REASONING_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        response_format={"type": "json_object"},
        temperature=0.3,
    )

    raw_output = response.choices[0].message.content
    parsed = json.loads(raw_output)

   # Step 4: Process each structured bullet — validate the quote, map to chunk ID
    hypothesis_objects = parsed.get("hypothesis", [])
    validated_bullets = []
    evidence_quotes = []
    cited_chunk_ids_set = []

    for bullet_obj in hypothesis_objects:
        bullet_text = bullet_obj.get("bullet", "").strip()
        chunk_num = bullet_obj.get("evidence_chunk_number")
        quote = bullet_obj.get("quote", "").strip()

        # Validate chunk number is in range
        if not isinstance(chunk_num, int) or not (1 <= chunk_num <= len(chunks)):
            print(f"  [WARN] Bullet skipped — invalid chunk number: {chunk_num}")
            continue

        cited_chunk = chunks[chunk_num - 1]

        # Validate the quote actually appears in the chunk
        quote_is_real = validate_quote(quote, cited_chunk["content"])

        if not quote_is_real:
            print(f"  [WARN] Bullet kept but quote unverified — LLM paraphrased or invented:")
            print(f"         bullet: {bullet_text[:80]}...")
            print(f"         quote:  {quote[:80]}...")
            # Keep the bullet but mark the quote as unverified
            display_quote = quote
            verified = False
        else:
            display_quote = quote
            verified = True

        validated_bullets.append({
            "text": bullet_text,
            "chunk_number": chunk_num,
            "quote": display_quote,
            "verified": verified,
        })
        evidence_quotes.append({
            "bullet_index": len(validated_bullets) - 1,
            "chunk_id": cited_chunk["chunk_id"],
            "quote": display_quote,
            "verified": verified,
        })
        if cited_chunk["chunk_id"] not in cited_chunk_ids_set:
            cited_chunk_ids_set.append(cited_chunk["chunk_id"])

    # Step 5: Compute confidence from real signals
    # Groundedness now counts only verified bullets (stricter)
    verified_count = sum(1 for b in validated_bullets if b["verified"])
    confidence = compute_confidence(chunks, num_evidence_cited=verified_count)

    return {
        "context": context,
        "suggestion": parsed.get("suggestion", "Defer"),
        "confidence": confidence,
        "hypothesis": validated_bullets,
        "evidence_chunk_ids": cited_chunk_ids_set,
        "evidence_quotes": evidence_quotes,
        "retrieved_chunks": chunks,
    }

def persist_decision(result):
    """Save the reasoning result as a row in the decisions table."""
    record = {
        "owner_id": user_id,
        "context": result["context"],
        "suggestion": result["suggestion"],
        "confidence": result["confidence"],
        "hypothesis": {"bullets": result["hypothesis"]},
        "evidence_chunk_ids": result["evidence_chunk_ids"],
        "evidence_quotes": result.get("evidence_quotes", []),
        "status": "pending",
    }
    inserted = supabase.table("decisions").insert(record).execute()
    return inserted.data[0]["id"]

# ---------- Test runner ----------

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        test_context = " ".join(sys.argv[1:])
    else:
        test_context = (
            "It's Saturday morning. A friend invited me to a party tonight in "
            "Vellore but I had planned to study DSA. What should I do?"
        )

    print(f"CONTEXT:\n{test_context}\n")
    print("=" * 70)

    result = reason(test_context)

    if not result:
        print("No evidence chunks found.")
    else:
        print(f"\nSUGGESTION: {result['suggestion']}")
        print(f"CONFIDENCE: {result['confidence']}")
        print(f"\nHYPOTHESIS (Why):")
        for bullet in result["hypothesis"]:
            verified_mark = "✓" if bullet["verified"] else "⚠"
            print(f"  - {bullet['text']}")
            print(f"      {verified_mark} quote from chunk {bullet['chunk_number']}: \"{bullet['quote']}\"")
        print(f"\nEVIDENCE (cited chunks):")
        for chunk_id in result["evidence_chunk_ids"]:
            for c in result["retrieved_chunks"]:
                if c["chunk_id"] == chunk_id:
                    print(f"  → {c['source_path']} / {c['section_heading']}")
                    break

        decision_id = persist_decision(result)
        print(f"\nSaved as decision: {decision_id}")