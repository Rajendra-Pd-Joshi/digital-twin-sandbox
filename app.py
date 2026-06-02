import os
from dotenv import load_dotenv
import streamlit as st
from supabase import create_client

load_dotenv(".env.local")

# --- Setup ---
st.set_page_config(
    page_title="Digital Twin — Approval Queue",
    page_icon="🧠",
    layout="wide",
)

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_SERVICE_ROLE_KEY"),
)
user_id = os.getenv("APP_USER_ID")


# --- Data loaders ---

@st.cache_data(ttl=10)
def load_pending_decisions():
    """Load all pending decisions for the current user."""
    resp = (
        supabase.table("decisions")
        .select("*")
        .eq("owner_id", user_id)
        .eq("status", "pending")
        .order("created_at", desc=True)
        .execute()
    )
    return resp.data


@st.cache_data(ttl=10)
def load_recent_actions():
    """Load action counts from the last 24h-ish (we just use all for the sandbox)."""
    resp = (
        supabase.table("actions")
        .select("action_type")
        .eq("owner_id", user_id)
        .execute()
    )
    counts = {"approve": 0, "reject": 0, "modify": 0}
    for row in resp.data:
        counts[row["action_type"]] = counts.get(row["action_type"], 0) + 1
    return counts


def load_chunks_by_ids(chunk_ids):
    """Load chunk content for evidence display."""
    if not chunk_ids:
        return []
    resp = (
        supabase.table("chunks")
        .select("id, content, section_heading, note_id")
        .in_("id", chunk_ids)
        .execute()
    )
    return resp.data


def load_note_by_id(note_id):
    resp = (
        supabase.table("notes")
        .select("source_path, title, content")
        .eq("id", note_id)
        .single()
        .execute()
    )
    return resp.data


# --- Action handlers ---

# Tunable constants for the learning loop
REJECT_PENALTY = 0.10
MODIFY_PENALTY = 0.05  # half-strength of reject


def increment_negative_weight(chunk_ids, penalty):
    """Bump negative_weight on each cited chunk by `penalty`."""
    if not chunk_ids:
        return
    # Fetch current weights
    rows = (
        supabase.table("chunks")
        .select("id, negative_weight")
        .in_("id", chunk_ids)
        .execute()
    )
    for row in rows.data:
        current = row.get("negative_weight") or 0
        new_weight = float(current) + penalty
        supabase.table("chunks").update(
            {"negative_weight": new_weight}
        ).eq("id", row["id"]).execute()


def record_action(decision_id, action_type, modified_suggestion=None):
    """Persist Approve / Reject / Modify, apply learning signals, update status."""
    # Fetch the full decision row so we can access context, suggestion, evidence
    decision_row = (
        supabase.table("decisions")
        .select("*")
        .eq("id", decision_id)
        .single()
        .execute()
    ).data

    cited_chunk_ids = decision_row.get("evidence_chunk_ids") or []

    # 1. Insert the action row
    supabase.table("actions").insert({
        "decision_id": decision_id,
        "owner_id": user_id,
        "action_type": action_type,
        "modified_suggestion": modified_suggestion,
    }).execute()

    # 2. Apply the learning signal
    if action_type == "reject":
        increment_negative_weight(cited_chunk_ids, REJECT_PENALTY)
    elif action_type == "modify":
        increment_negative_weight(cited_chunk_ids, MODIFY_PENALTY)
        # Also store the correction as a training pair
        supabase.table("corrections").insert({
            "owner_id": user_id,
            "decision_id": decision_id,
            "context": decision_row["context"],
            "proposed_suggestion": decision_row["suggestion"],
            "corrected_suggestion": modified_suggestion or "",
        }).execute()
    # Approve: no penalty, no correction stored. Positive signal is implicit.

    # 3. Update the decision's status
    status_map = {"approve": "approved", "reject": "rejected", "modify": "modified"}
    supabase.table("decisions").update({"status": status_map[action_type]}).eq(
        "id", decision_id
    ).execute()

    st.cache_data.clear()


# --- Twin Confidence (computed from real data) ---

def compute_twin_confidence():
    """
    Overall confidence = average confidence of pending decisions.
    By-context buckets = grouped by inferred domain from frontmatter tags of evidence notes.
    For the sandbox, we bucket by source note type (decision_log / book / biography).
    """
    pending = load_pending_decisions()
    if not pending:
        return {"overall": 0.0, "by_context": {}}

    overall = sum(d["confidence"] for d in pending) / len(pending)

    # Bucket by evidence source type
    buckets = {}
    for d in pending:
        chunk_ids = d.get("evidence_chunk_ids") or []
        if not chunk_ids:
            continue
        chunks = load_chunks_by_ids(chunk_ids)
        for c in chunks:
            note = load_note_by_id(c["note_id"])
            source_path = note["source_path"]
            if "/decision_" in source_path:
                bucket = "decisions"
            elif "/book_" in source_path:
                bucket = "books"
            elif "/bio_" in source_path:
                bucket = "biography"
            else:
                bucket = "other"
            buckets.setdefault(bucket, []).append(d["confidence"])

    by_context = {k: round(sum(v) / len(v), 2) for k, v in buckets.items()}
    return {"overall": round(overall, 2), "by_context": by_context}


# --- UI ---

st.title("🧠 Digital Twin — Approval Queue")
st.caption(f"User: **{user_id}**")

# --- New decision input ---
import sys
sys.path.append("scripts")
from reason import reason as run_reasoning, persist_decision

# Initialize counter for input key (lets us reset the input)
if "input_counter" not in st.session_state:
    st.session_state["input_counter"] = 0

with st.container(border=True):
    st.markdown("### Ask the Twin")
    new_context = st.text_area(
        "Describe a decision you're facing:",
        placeholder="e.g., I have 3 hours free this Sunday. Should I meditate, study, or read?",
        height=80,
        key=f"new_context_input_{st.session_state['input_counter']}",
    )
    if st.button("Generate Decision", type="primary"):
        if new_context.strip():
            with st.spinner("Twin is thinking..."):
                try:
                    result = run_reasoning(new_context.strip())
                    if result:
                        persist_decision(result)
                        st.cache_data.clear()
                        st.session_state["input_counter"] += 1
                        st.success("Decision generated. See queue below.")
                        st.rerun()
                    else:
                        st.error("No evidence chunks found for that context.")
                except Exception as e:
                    st.error(f"Reasoning failed: {e}")
        else:
            st.warning("Please describe a decision first.")

# Main layout: pending decisions on left, side panels on right
col_main, col_side = st.columns([3, 1])

with col_main:
    pending = load_pending_decisions()
    st.subheader(f"Pending Decisions ({len(pending)})")

    if not pending:
        st.info("No pending decisions. Run `python scripts/reason.py` with a new context to generate one.")
    else:
        for decision in pending:
            with st.container(border=True):
                # Header: the context
                st.markdown(f"### {decision['context']}")

                # Suggestion + Confidence row
                col_sug, col_conf = st.columns([2, 1])
                with col_sug:
                    st.markdown(f"**AI's Suggestion:** `{decision['suggestion']}`")
                with col_conf:
                    confidence = decision["confidence"]
                    st.markdown(f"**Confidence:** {confidence:.0%}")
                    st.progress(confidence)

                # Hypothesis
                st.markdown("**Why (hypothesis):**")
                bullets = (decision.get("hypothesis") or {}).get("bullets", [])
                for bullet in bullets:
                    # Backward compatibility: old decisions stored bullets as strings, new ones as dicts
                    if isinstance(bullet, dict):
                        text = bullet.get("text", "")
                        quote = bullet.get("quote", "")
                        verified = bullet.get("verified", False)
                        chunk_num = bullet.get("chunk_number")
                        st.markdown(f"- {text}")
                        if quote:
                            mark = "✓" if verified else "⚠"
                            color = "#0f5132" if verified else "#9c4221"
                            tooltip = "Verified verbatim in source" if verified else "Quote paraphrased — not verbatim in source"
                            st.markdown(
                                f"<div style='margin-left: 1.5em; margin-top: 0.2em; margin-bottom: 0.6em; "
                                f"padding: 0.4em 0.7em; border-left: 3px solid {color}; "
                                f"background: #f8f9fa; font-style: italic; color: #475569; font-size: 0.92em;'>"
                                f"<span style='color: {color}; font-weight: 600;' title='{tooltip}'>{mark}</span> "
                                f"\"{quote}\" "
                                f"<span style='color: #94a3b8; font-size: 0.85em;'>— chunk {chunk_num}</span>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )
                    else:
                        # Legacy: plain string bullet
                        st.markdown(f"- {bullet}")

                # Evidence (expandable, with source navigation)
                with st.expander("📎 Evidence (from your notes)"):
                    chunk_ids = decision.get("evidence_chunk_ids") or []
                    quotes_by_chunk = {}
                    for q in (decision.get("evidence_quotes") or []):
                        quotes_by_chunk.setdefault(q["chunk_id"], []).append(q)

                    if not chunk_ids:
                        st.write("_No evidence cited._")
                    else:
                        chunks = load_chunks_by_ids(chunk_ids)
                        for chunk in chunks:
                            note = load_note_by_id(chunk["note_id"])
                            st.markdown(f"**{note['source_path']}** · _{chunk['section_heading'] or 'intro'}_")

                            # Show any quoted phrases anchored to this chunk
                            chunk_quotes = quotes_by_chunk.get(chunk["id"], [])
                            if chunk_quotes:
                                for q in chunk_quotes:
                                    mark = "✓" if q.get("verified") else "⚠"
                                    color = "#0f5132" if q.get("verified") else "#9c4221"
                                    st.markdown(
                                        f"<div style='margin: 0.3em 0; padding: 0.4em 0.7em; "
                                        f"background: #fffbea; border-left: 3px solid {color}; "
                                        f"font-style: italic; color: #1e293b;'>"
                                        f"<span style='color: {color}; font-weight: 600;'>{mark}</span> "
                                        f"\"{q['quote']}\""
                                        f"</div>",
                                        unsafe_allow_html=True,
                                    )

                            # Show chunk preview
                            st.markdown(f"> {chunk['content'][:400]}...")

                            with st.expander(f"Show full note: {note['title']}"):
                                st.markdown(note["content"])
                            st.markdown("---")

                # Action buttons
                st.markdown("---")
                btn_col1, btn_col2, btn_col3, btn_col4 = st.columns(4)

                with btn_col1:
                    if st.button("✓ Approve", key=f"approve_{decision['id']}"):
                        record_action(decision["id"], "approve")
                        st.rerun()

                with btn_col2:
                    if st.button("✗ Reject", key=f"reject_{decision['id']}"):
                        record_action(decision["id"], "reject")
                        st.rerun()

                with btn_col3:
                    if st.button("✎ Modify", key=f"modify_btn_{decision['id']}"):
                        st.session_state[f"modifying_{decision['id']}"] = True

                # Modify input (shows when Modify is clicked)
                if st.session_state.get(f"modifying_{decision['id']}", False):
                    new_suggestion = st.text_input(
                        "Your revised suggestion:",
                        value=decision["suggestion"],
                        key=f"modify_input_{decision['id']}",
                    )
                    if st.button("Save modification", key=f"save_modify_{decision['id']}"):
                        record_action(decision["id"], "modify", modified_suggestion=new_suggestion)
                        st.session_state[f"modifying_{decision['id']}"] = False
                        st.rerun()


with col_side:
    # Recent Decisions panel
    st.subheader("Recent Decisions")
    actions = load_recent_actions()
    st.markdown(f"✓ Approved: **{actions['approve']}**")
    st.markdown(f"✗ Rejected: **{actions['reject']}**")
    st.markdown(f"✎ Modified: **{actions['modify']}**")

    st.markdown("---")

    # Twin Confidence panel
    st.subheader("Twin Confidence")
    twin_conf = compute_twin_confidence()
    if twin_conf["overall"]:
        st.markdown(f"**Overall:** {twin_conf['overall']:.0%}")
        st.progress(twin_conf["overall"])
        if twin_conf["by_context"]:
            st.markdown("**By context:**")
            for context, conf in twin_conf["by_context"].items():
                st.markdown(f"- {context}: {conf:.0%}")
    else:
        st.markdown("_No decisions to analyze yet._")
    
    st.markdown("---")
    st.subheader("Twin Learning")

    # Count penalized chunks
    penalized = (
        supabase.table("chunks")
        .select("id", count="exact")
        .eq("owner_id", user_id)
        .gt("negative_weight", 0)
        .execute()
    )
    penalized_count = penalized.count or 0

    # Count corrections
    corrections_count = (
        supabase.table("corrections")
        .select("id", count="exact")
        .eq("owner_id", user_id)
        .execute()
    ).count or 0

    st.markdown(f"📉 Down-weighted evidence chunks: **{penalized_count}**")
    st.markdown(f"✎ Corrections learned: **{corrections_count}**")

    if corrections_count > 0:
        with st.expander("Recent corrections"):
            recent = (
                supabase.table("corrections")
                .select("context, proposed_suggestion, corrected_suggestion")
                .eq("owner_id", user_id)
                .order("created_at", desc=True)
                .limit(5)
                .execute()
            ).data
            for c in recent:
                st.markdown(f"**Context:** {c['context'][:80]}...")
                st.markdown(f"- Twin said: `{c['proposed_suggestion']}`")
                st.markdown(f"- You said: `{c['corrected_suggestion']}`")
                st.markdown("---")