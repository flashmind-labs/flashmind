//! Postgres backend for [`MemoryStore`](crate::MemoryStore): pgvector for
//! embeddings and a generated `tsvector` column for keyword search.
//!
//! ## Tables
//!
//! ### `memories`
//! Content, timestamps and the `fts` keyword index.
//!
//! ### `memory_meta`
//! Arbitrary key-value metadata, as in the SQLite schema.
//!
//! ### `memory_vectors`
//! Each memory's vector per embedding model, so a memory can hold an old
//! model's vector and a new one's while it moves between them.

use std::cmp::Ordering;
use std::collections::HashMap;

use pgvector::Vector;
use sqlx::postgres::{PgConnection, PgPool, PgRow};
use sqlx::{Postgres, QueryBuilder, Row};

use crate::error::{FlashmemError, Result};
use crate::store::{ListQuery, MemoryRecord, MemorySearchResult, MemoryUpdate, NewMemory};

/// Create the extension, tables and indexes if missing. A table from before
/// `memory_vectors` keeps its `embedding` column, no longer required, until
/// [`adopt_legacy_vectors`] moves it.
pub(crate) async fn init_schema(pool: &PgPool) -> Result<()> {
    let mut tx = pool.begin().await?;
    // Two processes creating the schema at once would race on CREATE ... IF NOT EXISTS.
    sqlx::query("SELECT pg_advisory_xact_lock(hashtext('flashmind_memory_schema'))")
        .execute(&mut *tx)
        .await?;

    let has_vector: bool =
        sqlx::query_scalar("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
            .fetch_one(&mut *tx)
            .await?;
    if !has_vector {
        sqlx::query("CREATE EXTENSION IF NOT EXISTS vector")
            .execute(&mut *tx)
            .await?;
    }

    // Vectors live in `memory_vectors`, one row per memory and model, in an
    // untyped `vector` column so models of different widths sit side by
    // side. Every scan names one model, so it never compares two widths.
    // No HNSW or IVFFlat index: those post-filter an approximate top k, so
    // metadata-filtered lookups would lose rows. Every vector scan is exact.
    sqlx::raw_sql(
        "CREATE TABLE IF NOT EXISTS memories (
            id          TEXT    PRIMARY KEY,
            content     TEXT    NOT NULL,
            created_at  BIGINT  NOT NULL,
            expires_at  BIGINT,
            fts         tsvector GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED
        );
        CREATE INDEX IF NOT EXISTS memories_created_at_idx ON memories (created_at);
        CREATE INDEX IF NOT EXISTS memories_expires_at_idx ON memories (expires_at)
            WHERE expires_at IS NOT NULL;
        CREATE INDEX IF NOT EXISTS memories_fts_idx ON memories USING GIN (fts);

        CREATE TABLE IF NOT EXISTS memory_meta (
            memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
            key       TEXT NOT NULL,
            value     TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS memory_meta_memory_id_idx ON memory_meta (memory_id);
        CREATE INDEX IF NOT EXISTS memory_meta_kv_idx ON memory_meta (key, value);

        CREATE TABLE IF NOT EXISTS memory_vectors (
            memory_id TEXT   NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
            model     TEXT   NOT NULL,
            embedding vector NOT NULL,
            PRIMARY KEY (memory_id, model)
        );
        CREATE INDEX IF NOT EXISTS memory_vectors_model_idx ON memory_vectors (model);",
    )
    .execute(&mut *tx)
    .await?;

    if legacy_dimensions(&mut tx).await?.is_some() {
        sqlx::query("ALTER TABLE memories ALTER COLUMN embedding DROP NOT NULL")
            .execute(&mut *tx)
            .await?;
    }

    tx.commit().await?;
    Ok(())
}

/// The width of the `embedding` column a table from before `memory_vectors`
/// still has, `None` when it has none.
async fn legacy_dimensions(conn: &mut PgConnection) -> Result<Option<i32>> {
    Ok(sqlx::query_scalar(
        "SELECT atttypmod FROM pg_attribute
         WHERE attrelid = to_regclass('memories') AND attname = 'embedding'
           AND NOT attisdropped",
    )
    .fetch_optional(conn)
    .await?)
}

/// Moves the vectors of the old `embedding` column into `memory_vectors` as
/// `model`'s, then drops the column. Fails when the column's width is not
/// `dimensions`. Returns how many moved; 0 once done.
pub(crate) async fn adopt_legacy_vectors(
    pool: &PgPool,
    model: &str,
    dimensions: usize,
) -> Result<u64> {
    let mut tx = pool.begin().await?;
    sqlx::query("SELECT pg_advisory_xact_lock(hashtext('flashmind_memory_schema'))")
        .execute(&mut *tx)
        .await?;

    let Some(width) = legacy_dimensions(&mut tx).await? else {
        return Ok(0);
    };

    if usize::try_from(width).ok() != Some(dimensions) {
        return Err(FlashmemError::Config(format!(
            "memories holds {width}-dimension embeddings but {model} makes {dimensions}"
        )));
    }

    let moved = sqlx::query(
        "INSERT INTO memory_vectors (memory_id, model, embedding)
         SELECT id, $1, embedding FROM memories WHERE embedding IS NOT NULL
         ON CONFLICT (memory_id, model) DO NOTHING",
    )
    .bind(model)
    .execute(&mut *tx)
    .await?
    .rows_affected();
    sqlx::query("ALTER TABLE memories DROP COLUMN embedding")
        .execute(&mut *tx)
        .await?;
    tx.commit().await?;
    Ok(moved)
}

/// Sets `model`'s vector of memory `id`.
async fn put_vector(
    conn: &mut PgConnection,
    id: &str,
    model: &str,
    embedding: Vec<f32>,
) -> Result<()> {
    sqlx::query(
        "INSERT INTO memory_vectors (memory_id, model, embedding) VALUES ($1, $2, $3)
         ON CONFLICT (memory_id, model) DO UPDATE SET embedding = EXCLUDED.embedding",
    )
    .bind(id)
    .bind(model)
    .bind(Vector::from(embedding))
    .execute(conn)
    .await?;
    Ok(())
}

pub(crate) async fn insert(pool: &PgPool, model: &str, memory: NewMemory) -> Result<String> {
    let mut tx = pool.begin().await?;
    sqlx::query(
        "INSERT INTO memories (id, content, created_at, expires_at)
         VALUES ($1, $2, $3, $4)",
    )
    .bind(&memory.id)
    .bind(&memory.content)
    .bind(memory.created_at)
    .bind(memory.expires_at)
    .execute(&mut *tx)
    .await?;
    put_vector(&mut tx, &memory.id, model, memory.embedding).await?;
    insert_meta(&mut tx, &memory.id, &memory.meta).await?;
    tx.commit().await?;
    Ok(memory.id)
}

async fn insert_meta(conn: &mut PgConnection, id: &str, meta: &[(String, String)]) -> Result<()> {
    if meta.is_empty() {
        return Ok(());
    }
    let (keys, values): (Vec<String>, Vec<String>) = meta.iter().cloned().unzip();
    sqlx::query(
        "INSERT INTO memory_meta (memory_id, key, value)
         SELECT $1, k, v FROM UNNEST($2::text[], $3::text[]) WITH ORDINALITY AS t(k, v, n)
         ORDER BY n",
    )
    .bind(id)
    .bind(keys)
    .bind(values)
    .execute(conn)
    .await?;
    Ok(())
}

/// Metadata for each of `ids`, in one query.
async fn fetch_meta(
    pool: &PgPool,
    ids: &[String],
) -> Result<HashMap<String, Vec<(String, String)>>> {
    let mut meta: HashMap<String, Vec<(String, String)>> = HashMap::new();
    if ids.is_empty() {
        return Ok(meta);
    }
    let rows =
        sqlx::query("SELECT memory_id, key, value FROM memory_meta WHERE memory_id = ANY($1)")
            .bind(ids)
            .fetch_all(pool)
            .await?;
    for row in rows {
        meta.entry(row.try_get("memory_id")?)
            .or_default()
            .push((row.try_get("key")?, row.try_get("value")?));
    }
    Ok(meta)
}

/// `AND` conditions requiring memory `m` to carry every metadata pair.
fn push_meta_conditions(qb: &mut QueryBuilder<'_, Postgres>, filters: &[(String, String)]) {
    for (key, value) in filters {
        qb.push(" AND m.id IN (SELECT memory_id FROM memory_meta WHERE key = ")
            .push_bind(key.clone())
            .push(" AND value = ")
            .push_bind(value.clone())
            .push(")");
    }
}

/// The full ID for `prefix`, with the same errors as the SQLite backend.
async fn resolve_memory_id(conn: &mut PgConnection, prefix: &str) -> Result<String> {
    if prefix.len() < 8 {
        return Err(FlashmemError::Memory(format!(
            "memory ID prefix must be at least 8 characters: '{prefix}'"
        )));
    }
    // lower() on both sides mirrors SQLite's case-insensitive LIKE.
    let ids: Vec<String> = sqlx::query_scalar(
        "SELECT id FROM memories WHERE starts_with(lower(id), lower($1)) LIMIT 2",
    )
    .bind(prefix)
    .fetch_all(conn)
    .await?;
    let mut ids = ids.into_iter();
    match (ids.next(), ids.next()) {
        (Some(id), None) => Ok(id),
        (None, _) => Err(FlashmemError::Memory(format!(
            "No memory found with ID prefix '{prefix}'"
        ))),
        (Some(_), Some(_)) => Err(FlashmemError::Memory(format!(
            "memory ID prefix is ambiguous: '{prefix}'"
        ))),
    }
}

pub(crate) async fn delete(pool: &PgPool, prefix: &str) -> Result<()> {
    let mut tx = pool.begin().await?;
    let full_id = resolve_memory_id(&mut tx, prefix).await?;
    sqlx::query("DELETE FROM memories WHERE id = $1")
        .bind(&full_id)
        .execute(&mut *tx)
        .await?;
    tx.commit().await?;
    Ok(())
}

pub(crate) async fn delete_expired(pool: &PgPool, now: i64) -> Result<usize> {
    let done =
        sqlx::query("DELETE FROM memories WHERE expires_at IS NOT NULL AND expires_at <= $1")
            .bind(now)
            .execute(pool)
            .await?;
    Ok(done.rows_affected() as usize)
}

pub(crate) async fn delete_matching(pool: &PgPool, filters: &[(String, String)]) -> Result<usize> {
    let mut qb = QueryBuilder::new("DELETE FROM memories m WHERE TRUE");
    push_meta_conditions(&mut qb, filters);
    let done = qb.build().execute(pool).await?;
    Ok(done.rows_affected() as usize)
}

fn row_to_record(
    row: &PgRow,
    meta: &mut HashMap<String, Vec<(String, String)>>,
) -> Result<MemoryRecord> {
    let id: String = row.try_get("id")?;
    Ok(MemoryRecord {
        meta: meta.remove(&id).unwrap_or_default(),
        id,
        content: row.try_get("content")?,
        created_at: row.try_get("created_at")?,
        expires_at: row.try_get("expires_at")?,
    })
}

/// Fetch metadata for `rows` in one query and turn them into records.
async fn rows_to_records(pool: &PgPool, rows: Vec<PgRow>) -> Result<Vec<MemoryRecord>> {
    let ids = rows
        .iter()
        .map(|row| row.try_get("id"))
        .collect::<sqlx::Result<Vec<String>>>()?;
    let mut meta = fetch_meta(pool, &ids).await?;
    rows.iter()
        .map(|row| row_to_record(row, &mut meta))
        .collect()
}

pub(crate) async fn get(pool: &PgPool, id: &str) -> Result<Option<MemoryRecord>> {
    let rows =
        sqlx::query("SELECT id, content, created_at, expires_at FROM memories WHERE id = $1")
            .bind(id)
            .fetch_all(pool)
            .await?;
    Ok(rows_to_records(pool, rows).await?.into_iter().next())
}

/// Applies `changes`; new content keeps only `model`'s vector, the others
/// being of the old text.
pub(crate) async fn update(
    pool: &PgPool,
    model: &str,
    prefix: &str,
    changes: MemoryUpdate,
) -> Result<String> {
    let mut tx = pool.begin().await?;
    let full_id = resolve_memory_id(&mut tx, prefix).await?;

    if let Some(content) = changes.content {
        sqlx::query("UPDATE memories SET content = $1 WHERE id = $2")
            .bind(content)
            .bind(&full_id)
            .execute(&mut *tx)
            .await?;
    }
    if let Some(expires_at) = changes.expires_at {
        sqlx::query("UPDATE memories SET expires_at = $1 WHERE id = $2")
            .bind(expires_at)
            .bind(&full_id)
            .execute(&mut *tx)
            .await?;
    }
    if let Some(embedding) = changes.embedding {
        sqlx::query("DELETE FROM memory_vectors WHERE memory_id = $1 AND model <> $2")
            .bind(&full_id)
            .bind(model)
            .execute(&mut *tx)
            .await?;
        put_vector(&mut tx, &full_id, model, embedding).await?;
    }
    if let Some(meta) = changes.meta {
        sqlx::query("DELETE FROM memory_meta WHERE memory_id = $1")
            .bind(&full_id)
            .execute(&mut *tx)
            .await?;
        insert_meta(&mut tx, &full_id, &meta).await?;
    }

    tx.commit().await?;
    Ok(full_id)
}

pub(crate) async fn reindex(
    pool: &PgPool,
    model: &str,
    id: &str,
    embedding: Vec<f32>,
) -> Result<()> {
    put_vector(&mut *pool.acquire().await?, id, model, embedding).await
}

/// Sets `model`'s vectors of the memories in `vectors` that still exist.
pub(crate) async fn put_vectors(
    pool: &PgPool,
    model: &str,
    vectors: Vec<(String, Vec<f32>)>,
) -> Result<()> {
    let mut tx = pool.begin().await?;

    for (id, embedding) in vectors {
        sqlx::query(
            "INSERT INTO memory_vectors (memory_id, model, embedding)
             SELECT id, $2, $3 FROM memories WHERE id = $1
             ON CONFLICT (memory_id, model) DO UPDATE SET embedding = EXCLUDED.embedding",
        )
        .bind(id)
        .bind(model)
        .bind(Vector::from(embedding))
        .execute(&mut *tx)
        .await?;
    }

    tx.commit().await?;
    Ok(())
}

/// Up to `limit` memories carrying every pair in `filters` that have no
/// vector of `model`, as ID and content, by ID.
pub(crate) async fn missing_vectors(
    pool: &PgPool,
    model: &str,
    filters: &[(String, String)],
    limit: usize,
) -> Result<Vec<(String, String)>> {
    let mut qb = QueryBuilder::new("SELECT m.id, m.content FROM memories m WHERE NOT EXISTS (");
    qb.push("SELECT 1 FROM memory_vectors v WHERE v.memory_id = m.id AND v.model = ")
        .push_bind(model.to_owned())
        .push(")");
    push_meta_conditions(&mut qb, filters);
    qb.push(" ORDER BY m.id LIMIT ").push_bind(limit as i64);
    Ok(qb.build_query_as().fetch_all(pool).await?)
}

/// How many memories carrying every pair in `filters` have no vector of `model`.
pub(crate) async fn count_missing_vectors(
    pool: &PgPool,
    model: &str,
    filters: &[(String, String)],
) -> Result<usize> {
    let mut qb = QueryBuilder::new("SELECT count(*) FROM memories m WHERE NOT EXISTS (");
    qb.push("SELECT 1 FROM memory_vectors v WHERE v.memory_id = m.id AND v.model = ")
        .push_bind(model.to_owned())
        .push(")");
    push_meta_conditions(&mut qb, filters);
    let count: i64 = qb.build_query_scalar().fetch_one(pool).await?;
    Ok(usize::try_from(count).unwrap_or_default())
}

/// Deletes the vectors of models other than `keep` of the memories carrying
/// every pair in `filters`. Returns how many went.
pub(crate) async fn drop_other_vectors(
    pool: &PgPool,
    keep: &str,
    filters: &[(String, String)],
) -> Result<usize> {
    let mut qb = QueryBuilder::new(
        "DELETE FROM memory_vectors v USING memories m WHERE v.memory_id = m.id AND v.model <> ",
    );
    qb.push_bind(keep.to_owned());
    push_meta_conditions(&mut qb, filters);
    let done = qb.build().execute(pool).await?;
    Ok(done.rows_affected() as usize)
}

pub(crate) async fn list_content_for_reindex(pool: &PgPool) -> Result<Vec<(String, String)>> {
    Ok(
        sqlx::query_as("SELECT id, content FROM memories ORDER BY created_at")
            .fetch_all(pool)
            .await?,
    )
}

pub(crate) async fn list(pool: &PgPool, query: ListQuery) -> Result<Vec<MemoryRecord>> {
    let mut qb = QueryBuilder::new(
        "SELECT m.id, m.content, m.created_at, m.expires_at FROM memories m WHERE TRUE",
    );
    for upper in [query.cursor, query.before].into_iter().flatten() {
        qb.push(" AND m.created_at < ").push_bind(upper);
    }
    if let Some(text) = query.contains {
        // ILIKE stands in for SQLite's case-insensitive LIKE.
        qb.push(" AND m.content ILIKE ")
            .push_bind(format!("%{text}%"));
    }
    if let Some(after) = query.after {
        qb.push(" AND m.created_at >= ").push_bind(after);
    }
    push_meta_conditions(&mut qb, &query.filters);
    qb.push(" ORDER BY m.created_at DESC LIMIT ")
        .push_bind(query.limit as i64);

    let rows = qb.build().fetch_all(pool).await?;
    rows_to_records(pool, rows).await
}

/// A matching row before metadata is attached.
struct Candidate {
    id: String,
    content: String,
    created_at: i64,
    expires_at: Option<i64>,
    vec_score: f32,
    fts_score: f32,
}

/// The `k` unexpired memories closest to `embedding`, with the vector score
/// set. The scan is exact, so a filter cannot be
/// crowded out by other memories.
async fn nearest(
    pool: &PgPool,
    model: &str,
    embedding: Vec<f32>,
    k: usize,
    now: i64,
    filters: &[(String, String)],
) -> Result<Vec<Candidate>> {
    let mut qb = QueryBuilder::new("SELECT m.id, (v.embedding <-> ");
    qb.push_bind(Vector::from(embedding))
        .push(")::float8 AS distance, m.content, m.created_at, m.expires_at FROM memories m")
        .push(" JOIN memory_vectors v ON v.memory_id = m.id AND v.model = ")
        .push_bind(model.to_owned())
        .push(" WHERE (m.expires_at IS NULL OR m.expires_at > ")
        .push_bind(now)
        .push(")");
    push_meta_conditions(&mut qb, filters);
    qb.push(" ORDER BY distance LIMIT ").push_bind(k as i64);

    qb.build()
        .fetch_all(pool)
        .await?
        .iter()
        .map(|row| {
            let distance: f64 = row.try_get("distance")?;
            Ok(Candidate {
                id: row.try_get("id")?,
                content: row.try_get("content")?,
                created_at: row.try_get("created_at")?,
                expires_at: row.try_get("expires_at")?,
                vec_score: 1.0 - (distance as f32 / 2.0),
                fts_score: 0.0,
            })
        })
        .collect()
}

/// Turns free text into a tsquery that matches any of its words. Words hold
/// only alphanumerics, so quoting them is enough to keep operators out.
fn ts_query(text: &str) -> String {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(|word| format!("'{word}'"))
        .collect::<Vec<_>>()
        .join(" | ")
}

/// Attach metadata to the best `limit` candidates, scoring each with `score`.
async fn finish(
    pool: &PgPool,
    candidates: Vec<Candidate>,
    limit: usize,
    score: impl Fn(&Candidate) -> f32,
) -> Result<Vec<MemorySearchResult>> {
    let mut scored: Vec<(Candidate, f32)> = candidates
        .into_iter()
        .map(|c| {
            let s = score(&c);
            (c, s)
        })
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    scored.truncate(limit);

    let ids: Vec<String> = scored.iter().map(|(c, _)| c.id.clone()).collect();
    let mut meta = fetch_meta(pool, &ids).await?;
    Ok(scored
        .into_iter()
        .map(|(c, score)| MemorySearchResult {
            meta: meta.remove(&c.id).unwrap_or_default(),
            id: Some(c.id),
            content: c.content,
            created_at: c.created_at,
            expires_at: c.expires_at,
            score,
        })
        .collect())
}

/// Nearest memories by vector distance alone.
pub(crate) async fn search_vec(
    pool: &PgPool,
    model: &str,
    embedding: Vec<f32>,
    limit: usize,
    now: i64,
    filters: &[(String, String)],
) -> Result<Vec<MemorySearchResult>> {
    let candidates = nearest(pool, model, embedding, limit, now, filters).await?;
    finish(pool, candidates, limit, |c| c.vec_score).await
}

/// Vector and keyword search combined as in the SQLite backend: keyword
/// rank is normalised so the best match scores 1, then adds 0.3 of it to the
/// vector score, capped at 1.
pub(crate) async fn search_hybrid(
    pool: &PgPool,
    model: &str,
    embedding: Vec<f32>,
    text: &str,
    limit: usize,
    now: i64,
    filters: &[(String, String)],
) -> Result<Vec<MemorySearchResult>> {
    let over_limit = limit * 3;
    let mut candidates: HashMap<String, Candidate> =
        nearest(pool, model, embedding, over_limit, now, filters)
            .await?
            .into_iter()
            .map(|c| (c.id.clone(), c))
            .collect();

    let query = ts_query(text);
    if !query.is_empty() {
        let mut qb = QueryBuilder::new(
            "SELECT m.id, ts_rank(m.fts, q)::float8 AS rank, m.content, m.created_at, m.expires_at
             FROM memories m, to_tsquery('simple', ",
        );
        qb.push_bind(query)
            .push(") q WHERE m.fts @@ q AND (m.expires_at IS NULL OR m.expires_at > ")
            .push_bind(now)
            .push(")");
        push_meta_conditions(&mut qb, filters);
        qb.push(" ORDER BY rank DESC LIMIT ")
            .push_bind(over_limit as i64);
        let rows = qb.build().fetch_all(pool).await?;

        let mut ranked = Vec::with_capacity(rows.len());
        for row in &rows {
            let rank: f64 = row.try_get("rank")?;
            ranked.push((row, rank));
        }
        let max_rank = ranked.iter().map(|(_, r)| *r).fold(0.0f64, f64::max);
        for (row, rank) in ranked {
            let fts_score = if max_rank > 0.0 {
                (rank / max_rank) as f32
            } else {
                1.0
            };
            let id: String = row.try_get("id")?;
            if let Some(existing) = candidates.get_mut(&id) {
                existing.fts_score = fts_score;
            } else {
                candidates.insert(
                    id.clone(),
                    Candidate {
                        id,
                        content: row.try_get("content")?,
                        created_at: row.try_get("created_at")?,
                        expires_at: row.try_get("expires_at")?,
                        vec_score: 0.0,
                        fts_score,
                    },
                );
            }
        }
    }

    finish(pool, candidates.into_values().collect(), limit, |c| {
        (c.vec_score + c.fts_score * 0.3).min(1.0)
    })
    .await
}
