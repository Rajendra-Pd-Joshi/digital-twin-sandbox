import os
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


def embed(text: str):
    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text,
    )
    return response.data[0].embedding


def retrieve(query: str, k: int = 5):
    query_embedding = embed(query)
    result = supabase.rpc(
        "match_chunks",
        {
            "query_embedding": query_embedding,
            "match_owner_id": user_id,
            "match_count": k,
        },
    ).execute()
    return result.data


if __name__ == "__main__":
    # Test queries tailored to your dataset
    test_queries = [
        "Why did Joshi decide to move to Tokyo?",
        "How does Joshi approach discipline and daily routines?",
        "What does Joshi think about spirituality and meditation?",
        "Decisions about career and learning new skills",
        "What books changed how Joshi sees life or death?",
    ]

    for query in test_queries:
        print(f"\n{'=' * 70}")
        print(f"QUERY: {query}")
        print('=' * 70)
        results = retrieve(query, k=3)
        for i, r in enumerate(results, 1):
            print(f"\n  [{i}] similarity: {r['similarity']:.3f}")
            print(f"      source:  {r['source_path']}")
            print(f"      section: {r['section_heading']}")
            preview = r['content'][:250].replace('\n', ' ')
            print(f"      preview: {preview}...")