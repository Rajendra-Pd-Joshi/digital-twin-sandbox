import os
import hashlib
import re
from pathlib import Path
from dotenv import load_dotenv
from supabase import create_client

# Load environment
load_dotenv(".env.local")

url = os.getenv("SUPABASE_URL")
service_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
user_id = os.getenv("APP_USER_ID")

if not all([url, service_key, user_id]):
    raise RuntimeError("Missing env vars. Check .env.local")

supabase = create_client(url, service_key)

NOTES_DIR = Path("notes")


def parse_frontmatter(text: str):
    pattern = r"^---\s*\n(.*?)\n---\s*\n(.*)$"
    match = re.match(pattern, text, re.DOTALL)
    if not match:
        return {}, text

    fm_raw, body = match.group(1), match.group(2)
    fm = {}
    for line in fm_raw.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            value = [v.strip() for v in value[1:-1].split(",") if v.strip()]
        fm[key] = value
    return fm, body


def compute_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def extract_title(body: str, fallback: str) -> str:
    for line in body.splitlines():
        line = line.strip()
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def ingest():
    if not NOTES_DIR.exists():
        raise RuntimeError(f"Notes folder not found: {NOTES_DIR.resolve()}")

    markdown_files = list(NOTES_DIR.rglob("*.md"))
    print(f"Found {len(markdown_files)} markdown files in {NOTES_DIR.resolve()}")
    print()

    inserted = 0
    updated = 0
    skipped = 0

    for md_path in markdown_files:
        raw = md_path.read_text(encoding="utf-8-sig")
        frontmatter, body = parse_frontmatter(raw)
        content_hash = compute_hash(raw)
        title = extract_title(body, md_path.stem)
        source_path = str(md_path.as_posix())

        existing = (
            supabase.table("notes")
            .select("id, content_hash")
            .eq("owner_id", user_id)
            .eq("source_path", source_path)
            .execute()
        )

        record = {
            "owner_id": user_id,
            "source_path": source_path,
            "title": title,
            "content": raw,
            "frontmatter": frontmatter,
            "content_hash": content_hash,
        }

        if not existing.data:
            supabase.table("notes").insert(record).execute()
            inserted += 1
            print(f"  [INSERT] {source_path}")
        else:
            existing_row = existing.data[0]
            if existing_row["content_hash"] == content_hash:
                skipped += 1
                print(f"  [SKIP]   {source_path} (unchanged)")
            else:
                supabase.table("notes").update(record).eq(
                    "id", existing_row["id"]
                ).execute()
                updated += 1
                print(f"  [UPDATE] {source_path}")

    print()
    print(f"Done. Inserted: {inserted}, Updated: {updated}, Skipped: {skipped}")


if __name__ == "__main__":
    ingest()