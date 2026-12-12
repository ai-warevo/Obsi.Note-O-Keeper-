-- Note index schema for `notekeeper_mcp` (docs/DATABASE.md §1).
-- Every statement is IF NOT EXISTS so `apply_migrations()` is safe on every startup.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS indexed_files (
    file_path       TEXT PRIMARY KEY,
    file_sha256     CHAR(64) NOT NULL,
    mtime_ns        BIGINT NOT NULL,
    chunk_count     INT NOT NULL,
    indexed_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS note_chunks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    file_path       TEXT NOT NULL REFERENCES indexed_files(file_path) ON DELETE CASCADE,
    heading_path    TEXT NOT NULL,
    chunk_index     INT NOT NULL,
    content         TEXT NOT NULL,
    content_hash    CHAR(64) NOT NULL,
    tags            TEXT[] NOT NULL DEFAULT '{}',
    outgoing_links  TEXT[] NOT NULL DEFAULT '{}',
    embedding       VECTOR(1024) NOT NULL,
    fts_vector      TSVECTOR GENERATED ALWAYS AS (
                        setweight(to_tsvector('russian', coalesce(heading_path, '')), 'A') ||
                        setweight(to_tsvector('russian', coalesce(content, '')), 'B') ||
                        setweight(to_tsvector('english', coalesce(content, '')), 'C')
                    ) STORED,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (file_path, chunk_index)
);

-- The model the vectors in `note_chunks` were built with (task 025 decision 3): a
-- startup that finds a different `AI_EMBED_MODEL` purges and re-embeds the whole index
-- instead of serving cosine distances between two models' vectors. One row, `id = TRUE`.
CREATE TABLE IF NOT EXISTS index_metadata (
    id              BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (id),
    embedding_model TEXT NOT NULL,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- An index built at another dimension is derived data: the vault rebuilds it. The
-- `atttypmod` of a `VECTOR(n)` column is `n`, so this runs once per shape change.
DO $$
BEGIN
    IF (SELECT atttypmod FROM pg_attribute
        WHERE attrelid = 'note_chunks'::regclass AND attname = 'embedding') <> 1024 THEN
        DELETE FROM indexed_files;  -- cascades into note_chunks: NOT NULL needs no rows
        ALTER TABLE note_chunks DROP COLUMN embedding;
        ALTER TABLE note_chunks ADD COLUMN embedding VECTOR(1024) NOT NULL;
        CREATE INDEX IF NOT EXISTS idx_chunks_embedding
            ON note_chunks USING hnsw (embedding vector_cosine_ops);
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_chunks_embedding ON note_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_chunks_fts       ON note_chunks USING gin (fts_vector);
CREATE INDEX IF NOT EXISTS idx_chunks_tags      ON note_chunks USING gin (tags);
CREATE INDEX IF NOT EXISTS idx_chunks_links     ON note_chunks USING gin (outgoing_links);
