-- Digital Twin Sandbox — full schema
-- Run this against a fresh Supabase project after enabling pgvector.

-- 1. Enable pgvector extension
create extension if not exists vector;

-- 2. Notes: one row per source markdown file
create table notes (
  id uuid primary key default gen_random_uuid(),
  owner_id text not null,
  source_path text not null,
  title text,
  content text not null,
  frontmatter jsonb,
  created_at timestamptz default now(),
  updated_at timestamptz default now(),
  content_hash text not null,
  unique (owner_id, source_path)
);

-- 3. Chunks: one row per embedded section
create table chunks (
  id uuid primary key default gen_random_uuid(),
  note_id uuid not null references notes(id) on delete cascade,
  owner_id text not null,
  chunk_index int not null,
  section_heading text,
  content text not null,
  embedding vector(1536),
  note_content_hash text not null,
  negative_weight numeric default 0,
  created_at timestamptz default now()
);

-- 4. Decisions: one row per Pending Decision
create table decisions (
  id uuid primary key default gen_random_uuid(),
  owner_id text not null,
  context text not null,
  suggestion text not null,
  confidence numeric(3,2) not null,
  hypothesis jsonb not null,
  evidence_chunk_ids uuid[] not null,
  status text not null default 'pending',
  evidence_quotes jsonb default '[]'::jsonb,
  created_at timestamptz default now()
);

-- 5. Actions: approve/reject/modify events
create table actions (
  id uuid primary key default gen_random_uuid(),
  decision_id uuid not null references decisions(id) on delete cascade,
  owner_id text not null,
  action_type text not null,
  modified_suggestion text,
  created_at timestamptz default now()
);

-- 6. Corrections: training pairs from Modify events
create table corrections (
  id uuid primary key default gen_random_uuid(),
  owner_id text not null,
  decision_id uuid references decisions(id) on delete set null,
  context text not null,
  proposed_suggestion text not null,
  corrected_suggestion text not null,
  created_at timestamptz default now()
);

-- 7. Indexes
create index on chunks using ivfflat (embedding vector_cosine_ops) with (lists = 100);
create index on notes (owner_id);
create index on chunks (owner_id);
create index on chunks (note_id);
create index on decisions (owner_id, status);
create index on actions (decision_id);
create index corrections_owner_idx on corrections (owner_id, created_at desc);

-- 8. Retrieval function: cosine similarity adjusted by negative_weight
create or replace function match_chunks(
  query_embedding vector(1536),
  match_owner_id text,
  match_count int default 5
)
returns table (
  chunk_id uuid,
  note_id uuid,
  content text,
  section_heading text,
  source_path text,
  title text,
  similarity float,
  adjusted_score float,
  negative_weight numeric
)
language sql stable
as $$
  select
    c.id as chunk_id,
    c.note_id,
    c.content,
    c.section_heading,
    n.source_path,
    n.title,
    1 - (c.embedding <=> query_embedding) as similarity,
    (1 - (c.embedding <=> query_embedding)) - coalesce(c.negative_weight, 0) as adjusted_score,
    coalesce(c.negative_weight, 0) as negative_weight
  from chunks c
  join notes n on n.id = c.note_id
  where c.owner_id = match_owner_id
  order by (1 - (c.embedding <=> query_embedding)) - coalesce(c.negative_weight, 0) desc
  limit match_count;
$$;