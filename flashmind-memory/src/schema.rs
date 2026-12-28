//! SQLite schema definitions for the memory store.
//!
//! Schema is initialized on startup via [`init_schema`] — all statements use
//! `IF NOT EXISTS` for idempotency.
//!
//! ## Tables
//!
//! ### `memories`
//! Core storage for long-term memories. Minimal: content + timestamps.
//!
//! ### `memories_vec`
//! sqlite-vec virtual table storing embedding vectors alongside memory IDs.
//!
//! ### `memories_fts`
//! FTS5 virtual table for BM25 keyword search over memory content.
//!
//! ### `memory_meta`
//! Arbitrary key-value metadata. Consumers define their own keys.

use rusqlite::{Connection, Result};

/// Initialize the database schema. Idempotent — safe to call on every startup.
pub fn init_schema(conn: &Connection, embedding_dim: usize) -> Result<()> {
    conn.execute_batch("PRAGMA journal_mode=WAL;")?;
    conn.execute_batch("PRAGMA synchronous=NORMAL;")?;
    conn.execute_batch("PRAGMA busy_timeout=5000;")?;
    conn.execute_batch("PRAGMA foreign_keys=ON;")?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS memories (
            id          TEXT    PRIMARY KEY,
            content     TEXT    NOT NULL,
            created_at  INTEGER NOT NULL,
            expires_at  INTEGER
        );",
    )?;

    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories (created_at);
         CREATE INDEX IF NOT EXISTS idx_memories_expires_at ON memories (expires_at)
             WHERE expires_at IS NOT NULL;",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS memory_meta (
            memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
            key       TEXT NOT NULL,
            value     TEXT NOT NULL
        );",
    )?;

    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_meta_memory_id ON memory_meta (memory_id);
         CREATE INDEX IF NOT EXISTS idx_meta_kv ON memory_meta (key, value);",
    )?;

    // -- memories_vec: sqlite-vec virtual table for vector similarity search --
    conn.execute_batch(&format!(
        "CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec
             USING vec0(id TEXT PRIMARY KEY, embedding float[{embedding_dim}]);",
    ))?;

    // -- memories_fts: FTS5 for BM25 keyword search --
    conn.execute_batch(
        "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
             USING fts5(content, content=memories, content_rowid=rowid);",
    )?;

    // FTS sync triggers
    conn.execute_batch(
        "CREATE TRIGGER IF NOT EXISTS memories_ai
             AFTER INSERT ON memories BEGIN
                 INSERT INTO memories_fts(rowid, content)
                 VALUES (new.rowid, new.content);
             END;

         CREATE TRIGGER IF NOT EXISTS memories_ad
             AFTER DELETE ON memories BEGIN
                 INSERT INTO memories_fts(memories_fts, rowid, content)
                 VALUES ('delete', old.rowid, old.content);
             END;

         CREATE TRIGGER IF NOT EXISTS memories_au
             AFTER UPDATE ON memories BEGIN
                 INSERT INTO memories_fts(memories_fts, rowid, content)
                 VALUES ('delete', old.rowid, old.content);
                 INSERT INTO memories_fts(rowid, content)
                 VALUES (new.rowid, new.content);
             END;",
    )?;

    // Migrate legacy schema: move old columns into memory_meta
    migrate_legacy(conn)?;

    Ok(())
}

/// Migrate data from the legacy schema (source, chat_key, identity, tool_name columns
/// and tags/memory_tags tables) into the new memory_meta table.
fn migrate_legacy(conn: &Connection) -> Result<()> {
    let has_column = |name: &str| -> Result<bool> {
        conn.query_row(
            "SELECT COUNT(*) > 0 FROM pragma_table_info('memories') WHERE name = ?1",
            [name],
            |row| row.get(0),
        )
    };
    if !has_column("source")? {
        return Ok(());
    }

    let already_migrated: bool = conn
        .query_row("SELECT COUNT(*) > 0 FROM memory_meta", [], |row| row.get(0))
        .unwrap_or(false);
    if already_migrated {
        return Ok(());
    }

    for column in ["source", "chat_key", "identity", "tool_name"] {
        if has_column(column)? {
            conn.execute_batch(&format!(
                "INSERT OR IGNORE INTO memory_meta (memory_id, key, value)
                 SELECT id, '{column}', {column} FROM memories WHERE {column} IS NOT NULL;"
            ))?;
        }
    }

    // Migrate tags from memory_tags join table
    let has_tags_table: bool = conn.query_row(
        "SELECT COUNT(*) > 0 FROM sqlite_master WHERE type = 'table' AND name = 'memory_tags'",
        [],
        |row| row.get(0),
    )?;
    if has_tags_table {
        conn.execute_batch(
            "INSERT OR IGNORE INTO memory_meta (memory_id, key, value)
             SELECT mt.memory_id, 'tag', t.name
             FROM memory_tags mt
             JOIN tags t ON t.id = mt.tag_id;",
        )?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_columns_and_tags_move_into_meta_once() {
        crate::register_sqlite_vec();
        let conn = Connection::open_in_memory().unwrap();
        // `identity` is missing, as in a table from before that column.
        conn.execute_batch(
            "CREATE TABLE memories (
                 id TEXT PRIMARY KEY, content TEXT NOT NULL, created_at INTEGER NOT NULL,
                 expires_at INTEGER, source TEXT, chat_key TEXT, tool_name TEXT
             );
             CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT);
             CREATE TABLE memory_tags (memory_id TEXT, tag_id INTEGER);
             INSERT INTO memories VALUES ('a', 'one', 1, NULL, 'manual', 'chat', NULL);
             INSERT INTO memories VALUES ('b', 'two', 2, NULL, NULL, NULL, 'search');
             INSERT INTO tags VALUES (1, 'work');
             INSERT INTO memory_tags VALUES ('b', 1);",
        )
        .unwrap();
        for _ in 0..2 {
            init_schema(&conn, 4).unwrap();
            let rows: Vec<String> = conn
                .prepare("SELECT memory_id || ' ' || key || ' ' || value FROM memory_meta")
                .unwrap()
                .query_map([], |row| row.get(0))
                .unwrap()
                .collect::<Result<_>>()
                .unwrap();
            assert_eq!(
                rows,
                [
                    "a source manual",
                    "a chat_key chat",
                    "b tool_name search",
                    "b tag work"
                ]
            );
        }
    }
}
