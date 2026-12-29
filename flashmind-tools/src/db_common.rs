//! Shared helpers for database query tools (SQLite, Postgres, MySQL, ClickHouse).

use std::borrow::Cow;

use crate::utils::truncate_utf8;

pub const DEFAULT_LIMIT: usize = 50;
pub const MAX_LIMIT: usize = 200;

#[cfg(any(feature = "postgres", feature = "mysql", feature = "clickhouse"))]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct QueryArgs {
    pub(crate) query: String,
    pub(crate) limit: Option<usize>,
}

#[cfg(any(feature = "postgres", feature = "mysql", feature = "clickhouse"))]
pub(crate) fn query_parameters() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "query": {
                "type": "string",
                "description": "SQL query to execute."
            },
            "limit": {
                "type": "integer",
                "description": "Max rows to return (default: 50, max: 200)."
            }
        },
        "required": ["query"]
    })
}

const WRITE_KEYWORDS: &[&str] = &[
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "ATTACH", "DETACH", "VACUUM",
    "REINDEX", "REPLACE", "TRUNCATE", "GRANT", "REVOKE",
];

/// Returns `true` if `sql` begins with a write/DDL keyword.
pub fn is_write_query(sql: &str) -> bool {
    let upper = sql.trim_start().to_uppercase();
    WRITE_KEYWORDS.iter().any(|kw| upper.starts_with(kw))
}

/// Statements that only read, by their first word.
#[cfg(any(feature = "postgres", feature = "mysql"))]
const READ_KEYWORDS: &[&str] = &[
    "SELECT", "WITH", "SHOW", "EXPLAIN", "DESCRIBE", "DESC", "TABLE", "VALUES",
];

#[cfg(any(feature = "postgres", feature = "mysql"))]
pub(crate) const NOT_A_READ_QUERY: &str = "Write operations not allowed. Start the query with \
     SELECT, WITH, SHOW, EXPLAIN, DESCRIBE, TABLE or VALUES, without a comment before it.";

/// Returns `true` if `sql` begins with a word of [`READ_KEYWORDS`]. The server
/// must still refuse writes: `WITH` and `EXPLAIN ANALYZE` can start one. This
/// stops what a read-only transaction lets through, such as `CALL`, `DO`,
/// `SET GLOBAL` and `COPY ... TO PROGRAM`.
#[cfg(any(feature = "postgres", feature = "mysql"))]
pub(crate) fn is_read_query(sql: &str) -> bool {
    let sql = sql.trim_start_matches(|c: char| c == '(' || c.is_ascii_whitespace());
    let end = sql
        .find(|c: char| !c.is_alphanumeric() && c != '_')
        .unwrap_or(sql.len());
    READ_KEYWORDS
        .iter()
        .any(|keyword| sql[..end].eq_ignore_ascii_case(keyword))
}

/// Most bytes of a text cell shown before it is cut with `...`.
const MAX_CELL_BYTES: usize = 200;

/// Cut a text cell to `MAX_CELL_BYTES` on a UTF-8 boundary, appending `...`.
pub fn cap_cell(s: Cow<'_, str>) -> String {
    if s.len() > MAX_CELL_BYTES {
        format!("{}...", truncate_utf8(&s, MAX_CELL_BYTES))
    } else {
        s.into_owned()
    }
}

/// Clamp a user-supplied row limit to the allowed range.
pub fn clamp_limit(limit: Option<usize>) -> usize {
    limit.unwrap_or(DEFAULT_LIMIT).min(MAX_LIMIT)
}

/// Format columns + rows as an ASCII table.
///
/// Each cell is capped at `max_cell_width` characters.
pub fn format_table(columns: &[String], rows: &[Vec<String>], max_cell_width: usize) -> String {
    if rows.is_empty() {
        return "(no results)".to_string();
    }

    let mut widths: Vec<usize> = columns.iter().map(|n| n.len()).collect();
    for row in rows {
        for (i, val) in row.iter().enumerate() {
            if i < widths.len() {
                widths[i] = widths[i].max(val.len()).min(max_cell_width);
            }
        }
    }

    let mut out = String::new();

    // Header
    let header: Vec<String> = columns
        .iter()
        .zip(&widths)
        .map(|(n, w)| format!("{:<width$}", n, width = w))
        .collect();
    out.push_str(&header.join(" | "));
    out.push('\n');
    out.push_str(
        &widths
            .iter()
            .map(|w| "-".repeat(*w))
            .collect::<Vec<_>>()
            .join("-+-"),
    );
    out.push('\n');

    // Rows
    for row in rows {
        let formatted: Vec<String> = row
            .iter()
            .zip(&widths)
            .map(|(v, w)| {
                if v.chars().count() > *w {
                    format!("{}...", truncate_utf8(v, w.saturating_sub(3)))
                } else {
                    format!("{:<width$}", v, width = w)
                }
            })
            .collect();
        out.push_str(&formatted.join(" | "));
        out.push('\n');
    }

    out.push_str(&format!("\n({} rows)", rows.len()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(feature = "postgres", feature = "mysql", feature = "clickhouse"))]
    #[test]
    fn query_args_reject_unknown_fields() {
        let args = serde_json::json!({"unexpected_parameter": true});
        let error = serde_json::from_value::<QueryArgs>(args).err().unwrap();
        assert!(
            error
                .to_string()
                .contains("unknown field `unexpected_parameter`")
        );
    }

    #[test]
    fn test_is_write_query() {
        assert!(is_write_query("INSERT INTO t VALUES (1)"));
        assert!(is_write_query("  DELETE FROM t"));
        assert!(is_write_query("drop table t"));
        assert!(!is_write_query("SELECT * FROM t"));
        assert!(!is_write_query("EXPLAIN SELECT 1"));
    }

    #[cfg(any(feature = "postgres", feature = "mysql"))]
    #[test]
    fn read_queries_start_with_a_read_keyword() {
        for sql in [
            "SELECT 1",
            "select*from t",
            " ( (SELECT 1) UNION (SELECT 2))",
            "SELECT/* x */1",
            "desc t",
        ] {
            assert!(is_read_query(sql), "{sql}");
        }
        for sql in [
            "",
            "selection",
            "CALL p()",
            "-- x\nSELECT 1",
            "/*!SELECT*/ 1",
        ] {
            assert!(!is_read_query(sql), "{sql}");
        }
    }

    #[test]
    fn test_clamp_limit() {
        assert_eq!(clamp_limit(None), 50);
        assert_eq!(clamp_limit(Some(10)), 10);
        assert_eq!(clamp_limit(Some(500)), 200);
    }

    #[test]
    fn test_format_table_empty() {
        let cols = vec!["id".into()];
        assert_eq!(format_table(&cols, &[], 60), "(no results)");
    }

    #[test]
    fn test_format_table_basic() {
        let cols = vec!["id".into(), "name".into()];
        let rows = vec![vec!["1".into(), "alice".into()]];
        let out = format_table(&cols, &rows, 60);
        assert!(out.contains("id"));
        assert!(out.contains("alice"));
        assert!(out.contains("(1 rows)"));
    }
}
