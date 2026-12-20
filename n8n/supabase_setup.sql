-- JobGuard scam knowledge base: run once in the Supabase SQL editor.
-- Embeddings: Google Gemini models/gemini-embedding-001 (3072 dimensions).
-- If you use another embeddings model, change 3072 in both places below.
-- Workflow 1 (n8n/wf1_load_knowledge_base.json) fills the table;
-- the scam_knowledge tool in Workflow 2 searches it.

create extension if not exists vector;

create table scam_knowledge (
  id bigserial primary key,
  content text,
  metadata jsonb,
  embedding vector(3072)
);

create function match_scam_knowledge (
  query_embedding vector(3072),
  match_count int default null,
  filter jsonb default '{}'
) returns table (id bigint, content text, metadata jsonb, similarity float)
language plpgsql as $$
#variable_conflict use_column
begin
  return query
  select id, content, metadata,
    1 - (scam_knowledge.embedding <=> query_embedding) as similarity
  from scam_knowledge
  where metadata @> filter
  order by scam_knowledge.embedding <=> query_embedding
  limit match_count;
end;
$$;

-- New Supabase projects do not give the API access to tables created in SQL,
-- so let the secret key (service_role) use the table, its id counter and the search function.
grant usage on schema public to service_role;
grant all on table public.scam_knowledge to service_role;
grant usage, select on sequence public.scam_knowledge_id_seq to service_role;
grant execute on function public.match_scam_knowledge(vector, int, jsonb) to service_role;

-- Lock the table for everyone else; the secret key bypasses row level security.
alter table public.scam_knowledge enable row level security;

-- Re-running Workflow 1 adds duplicates. Empty the table first with:
-- truncate scam_knowledge;
