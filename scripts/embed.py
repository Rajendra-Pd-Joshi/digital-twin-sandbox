import os
import re
import time
from dotenv import load_dotenv
from supabase import create_client
from openai import OpenAI

load_dotenv(".env.local")

url = os.getenv("SUPABASE_URL")
service_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
user_id = os.getenv("APP_USER_ID")
openrouter_key = os.getenv("OPENROUTER_API_KEY")

if not all([url, service_key, user_id, openrouter_key]):
    raise RuntimeError("Missing env vars. Check .env.local")

supabase = create_client(url, service_key)

# OpenAI SDK pointed at OpenRouter
openai_client = OpenAI(
    api_key=openrouter_key,
    base_url="https://openrouter.ai/api/v1",
)

EMBEDDING_MODEL = "openai/text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536


def strip_frontmatter(text: str) -> str:
    """Remove YAML frontmatter from the start of a markdown string."""
    pattern = r"^---\s*\n.*?\n---\s*\n"
    return re.sub(pattern, "", text, count=1, flags=re.DOTALL)


def chunk_by_sections(content: str):
    """
    Split markdown content into chunks by ## headings.
    Each chunk = one section. The intro (before first ##) becomes its own chunk if substantive.
    Returns a list of (section_heading, chunk_text) tuples.
    """
    body = strip_frontmatter(content)

    # Strip the # title heading from the top — it's metadata, not content
    body = re.sub(r"^#\s+.*\n", "", body, count=1)

    # Split on ## headings (level-2 only). Capture the heading text.
    parts = re.split(r"\n(?=##\s)", body)

    chunks = []
    for i, part in enumerate(parts):
        part = part.strip()
        if not part:
            continue

        # Check if this part starts with ## (a section) or is the intro
        heading_match = re.match(r"^##\s+(.+?)\n", part)
        if heading_match:
            heading = heading_match.group(1).strip()
            chunk_text = part.strip()
        else:
            # Intro section (before any ##)
            heading = None
            chunk_text = part.strip()

        # Skip very short chunks (less than 30 chars of meaningful content)
        if len(chunk_text) < 30:
            continue

        chunks.append((heading, chunk_text))

    # If the whole note had no ## sections at all, treat the whole body as one chunk
    if not chunks and body.strip():
        chunks.append((None, body.strip()))

    return chunks


def embed_text(text: str, retries: int = 2):
    """Call OpenRouter and return the embedding vector. Retries once on failure."""
    for attempt in range(retries + 1):
        try:
            response = openai_client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=text,
            )
            embedding = response.data[0].embedding
            if len(embedding) != EMBEDDING_DIMENSIONS:
                raise RuntimeError(
                    f"Unexpected embedding length: {len(embedding)} (expected {EMBEDDING_DIMENSIONS})"
                )
            return embedding
        except Exception as e:
            if attempt < retries:
                print(f"  retry {attempt + 1} after error: {e}")
                time.sleep(2)
            else:
                raise


def main():
    # Fetch all notes for this user
    notes_resp = (
        supabase.table("notes")
        .select("id, source_path, content, content_hash")
        .eq("owner_id", user_id)
        .execute()
    )
    notes = notes_resp.data
    print(f"Found {len(notes)} notes\n")

    total_embedded = 0
    total_skipped = 0

    for note in notes:
        note_id = note["id"]
        source_path = note["source_path"]
        content = note["content"]
        content_hash = note["content_hash"]

        # Check if chunks already exist for this note with the same content_hash
        existing = (
            supabase.table("chunks")
            .select("id, note_content_hash")
            .eq("note_id", note_id)
            .execute()
        )
        if existing.data and all(c["note_content_hash"] == content_hash for c in existing.data):
            print(f"[SKIP] {source_path} (already embedded, unchanged)")
            total_skipped += len(existing.data)
            continue

        # If chunks exist but content changed, delete the old ones
        if existing.data:
            supabase.table("chunks").delete().eq("note_id", note_id).execute()
            print(f"[REFRESH] {source_path} (content changed, re-embedding)")

        # Chunk the note
        chunks = chunk_by_sections(content)
        print(f"[EMBED] {source_path} → {len(chunks)} chunks")

        # Embed and insert each chunk
        rows_to_insert = []
        for idx, (heading, chunk_text) in enumerate(chunks):
            embedding = embed_text(chunk_text)
            rows_to_insert.append({
                "note_id": note_id,
                "owner_id": user_id,
                "chunk_index": idx,
                "section_heading": heading,
                "content": chunk_text,
                "embedding": embedding,
                "note_content_hash": content_hash,
            })

        if rows_to_insert:
            supabase.table("chunks").insert(rows_to_insert).execute()
            total_embedded += len(rows_to_insert)

    print()
    print(f"Done. Embedded: {total_embedded} chunks. Skipped (already current): {total_skipped} chunks.")


if __name__ == "__main__":
    main()