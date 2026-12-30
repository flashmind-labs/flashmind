//! POSIX 5-field cron expression parser.
//!
//! Supports wildcards (`*`), steps (`*/N`, `range/N`), ranges (`N-M`),
//! comma-separated lists, named months (JAN-DEC), and named days (MON-SUN).

use crate::error::CronError;

// ---------------------------------------------------------------------------
// FieldSet — bitmap for one cron field
// ---------------------------------------------------------------------------

/// Bitmap representing which values are active for a single cron field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldSet {
    bits: Vec<bool>,
    offset: u32,
}

impl FieldSet {
    fn new(min: u32, max: u32) -> Self {
        Self {
            bits: vec![false; (max - min + 1) as usize],
            offset: min,
        }
    }

    fn set(&mut self, val: u32) {
        if let Some(idx) = val.checked_sub(self.offset).map(|v| v as usize)
            && idx < self.bits.len()
        {
            self.bits[idx] = true;
        }
    }

    /// Set every `step`-th value from `start` through `end` (inclusive).
    fn set_range(&mut self, start: u32, end: u32, step: u32) {
        for v in (start..=end).step_by(step as usize) {
            self.set(v);
        }
    }

    /// Returns true if the given value is active in this field.
    pub fn contains(&self, val: u32) -> bool {
        let idx = val.wrapping_sub(self.offset) as usize;
        idx < self.bits.len() && self.bits[idx]
    }

    /// Returns true if every value in the valid range is set.
    pub fn is_all(&self) -> bool {
        self.bits.iter().all(|&b| b)
    }

    /// Minimum value in the valid range (inclusive).
    pub fn min_val(&self) -> u32 {
        self.offset
    }

    /// Maximum value in the valid range (inclusive).
    pub fn max_val(&self) -> u32 {
        self.offset + self.bits.len() as u32 - 1
    }

    /// Iterator over all active values.
    pub fn iter_set(&self) -> impl Iterator<Item = u32> + '_ {
        self.bits
            .iter()
            .enumerate()
            .filter(|(_, b)| **b)
            .map(move |(i, _)| i as u32 + self.offset)
    }
}

// ---------------------------------------------------------------------------
// CronExpr — parsed 5-field cron expression
// ---------------------------------------------------------------------------

/// Parsed representation of a POSIX 5-field cron expression.
#[derive(Debug, Clone)]
pub struct CronExpr {
    pub minute: FieldSet,
    pub hour: FieldSet,
    pub day_of_month: FieldSet,
    pub month: FieldSet,
    pub day_of_week: FieldSet,
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

/// What one field of an expression accepts.
struct Field {
    name: &'static str,
    min: u32,
    max: u32,
    /// Names for the values, starting at `min`.
    value_names: &'static [&'static str],
}

const MINUTE: Field = Field {
    name: "minute",
    min: 0,
    max: 59,
    value_names: &[],
};
const HOUR: Field = Field {
    name: "hour",
    min: 0,
    max: 23,
    value_names: &[],
};
const DAY_OF_MONTH: Field = Field {
    name: "day of month",
    min: 1,
    max: 31,
    value_names: &[],
};
const MONTH: Field = Field {
    name: "month",
    min: 1,
    max: 12,
    value_names: &[
        "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
    ],
};
/// 7 is a second way to write Sunday.
const DAY_OF_WEEK: Field = Field {
    name: "day of week",
    min: 0,
    max: 7,
    value_names: &["SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"],
};

impl Field {
    fn parse(&self, text: &str) -> Result<FieldSet, CronError> {
        self.values(text).ok_or_else(|| {
            CronError::InvalidExpression(format!(
                "bad {} field '{text}' (values are {} to {})",
                self.name, self.min, self.max
            ))
        })
    }

    /// The values of a comma-separated list of `*`, `*/step`, `value`,
    /// `start-end` and `start-end/step`.
    fn values(&self, text: &str) -> Option<FieldSet> {
        let mut set = FieldSet::new(self.min, self.max);
        for part in text.split(',') {
            let (range, step) = match part.split_once('/') {
                Some((range, step)) => (range, Some(number(step).filter(|&step| step > 0)?)),
                None => (part, None),
            };
            if range == "*" {
                set.set_range(self.min, self.max, step.unwrap_or(1));
            } else if let Some((start, end)) = range.split_once('-') {
                let (start, end) = (self.value(start)?, self.value(end)?);
                if start > end {
                    return None;
                }
                set.set_range(start, end, step.unwrap_or(1));
            } else if step.is_none() {
                set.set(self.value(range)?);
            } else {
                return None;
            }
        }
        Some(set)
    }

    /// A number or a name in any case.
    fn value(&self, text: &str) -> Option<u32> {
        let named = (self.min..)
            .zip(self.value_names)
            .find(|(_, name)| name.eq_ignore_ascii_case(text))
            .map(|(value, _)| value);
        named
            .or_else(|| number(text))
            .filter(|value| (self.min..=self.max).contains(value))
    }
}

/// Digits only: `str::parse` alone would also take a plus sign.
fn number(text: &str) -> Option<u32> {
    if text.bytes().all(|byte| byte.is_ascii_digit()) {
        text.parse().ok()
    } else {
        None
    }
}

/// Parse a POSIX 5-field cron expression string.
pub fn parse_cron(input: &str) -> Result<CronExpr, CronError> {
    let fields: Vec<&str> = input
        .split([' ', '\t', '\r', '\n'])
        .filter(|field| !field.is_empty())
        .collect();
    let [minute, hour, day_of_month, month, day_of_week] = fields[..] else {
        return Err(CronError::InvalidExpression(format!(
            "expected 5 fields (minute, hour, day of month, month, day of week), got {}",
            fields.len()
        )));
    };
    Ok(CronExpr {
        minute: MINUTE.parse(minute)?,
        hour: HOUR.parse(hour)?,
        day_of_month: DAY_OF_MONTH.parse(day_of_month)?,
        month: MONTH.parse(month)?,
        day_of_week: sunday_as_zero(&DAY_OF_WEEK.parse(day_of_week)?),
    })
}

/// Map Sunday=7 to 0 and shrink to 0-6 so is_all() works correctly.
fn sunday_as_zero(days: &FieldSet) -> FieldSet {
    let mut set = FieldSet::new(0, 6);
    for day in days.iter_set() {
        set.set(day % 7);
    }
    set
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// An expression with `text` in the field at `position` and `*` elsewhere.
    fn with_field(position: usize, text: &str) -> String {
        let mut fields = ["*"; 5];
        fields[position] = text;
        fields.join(" ")
    }

    fn field_sets(expr: &CronExpr) -> [&FieldSet; 5] {
        [
            &expr.minute,
            &expr.hour,
            &expr.day_of_month,
            &expr.month,
            &expr.day_of_week,
        ]
    }

    fn values(expr: &CronExpr) -> [Vec<u32>; 5] {
        field_sets(expr).map(|field| field.iter_set().collect())
    }

    #[test]
    fn accepted_fields_have_these_values() {
        let every: [Vec<u32>; 5] = [
            (0..=59).collect(),
            (0..=23).collect(),
            (1..=31).collect(),
            (1..=12).collect(),
            (0..=6).collect(),
        ];
        let cases: &[(usize, &str, &[u32])] = &[
            (0, "*", &every[0]),
            (0, "5", &[5]),
            (0, "0", &[0]),
            (0, "59", &[59]),
            (0, "007", &[7]),
            (0, "00000000000000000009", &[9]),
            (0, "0-59", &every[0]),
            (0, "1-5", &[1, 2, 3, 4, 5]),
            (0, "01-03", &[1, 2, 3]),
            (0, "5-5", &[5]),
            (0, "*/1", &every[0]),
            (0, "*/15", &[0, 15, 30, 45]),
            (0, "*/020", &[0, 20, 40]),
            (0, "*/60", &[0]),
            (0, "*/4294967295", &[0]),
            (0, "1-10/3", &[1, 4, 7, 10]),
            (0, "1-10/100", &[1]),
            (0, "30,1,15,1", &[1, 15, 30]),
            (0, "5,1-3,*/30", &[0, 1, 2, 3, 5, 30]),
            (0, "*,5", &every[0]),
            (1, "23", &[23]),
            (1, "9-17", &[9, 10, 11, 12, 13, 14, 15, 16, 17]),
            (1, "*/5", &[0, 5, 10, 15, 20]),
            (2, "*", &every[2]),
            (2, "31", &[31]),
            (2, "*/10", &[1, 11, 21, 31]),
            (2, "*/4294967295", &[1]),
            (3, "*/5", &[1, 6, 11]),
            (3, "JAN,mar,Dec", &[1, 3, 12]),
            (3, "JAN-3", &[1, 2, 3]),
            (3, "3-DEC/4", &[3, 7, 11]),
            (4, "SUN", &[0]),
            (4, "7", &[0]),
            (4, "0,7", &[0]),
            (4, "5-7", &[0, 5, 6]),
            (4, "SAT-7", &[0, 6]),
            (4, "0-7", &every[4]),
            (4, "1-7", &every[4]),
            (4, "*/7", &[0]),
            (4, "mon-Fri/2,SAT", &[1, 3, 5, 6]),
        ];
        for &(position, text, wanted) in cases {
            let expr = with_field(position, text);
            let parsed = parse_cron(&expr).unwrap_or_else(|error| panic!("{expr}: {error}"));
            let mut expected = every.clone();
            expected[position] = wanted.to_vec();
            assert_eq!(values(&parsed), expected, "{expr}");
            for (field, (expected, every)) in field_sets(&parsed)
                .into_iter()
                .zip(expected.iter().zip(&every))
            {
                assert_eq!(field.is_all(), expected == every, "{expr}");
            }
        }
        for expr in ["  1 2 3 4 5  ", "1\t2 \t 3\r\n4\n5\n"] {
            let parsed = parse_cron(expr).unwrap();
            assert_eq!(values(&parsed), [1, 2, 3, 4, 5].map(|value| vec![value]));
        }
    }

    #[test]
    fn rejected_expressions() {
        for expr in [
            "",
            "   ",
            "*",
            "* * * *",
            "* * * * * *",
            "* * * * * x",
            "not a cron",
            "@daily",
            // Only ASCII spaces, tabs and line ends separate fields.
            "*\u{a0}* * * *",
            "*\u{c}* * * *",
            "* * * * *\u{b}",
            "1, 2 * * * *",
            "1 -5 * * *",
        ] {
            assert!(parse_cron(expr).is_err(), "{expr:?}");
        }
    }

    #[test]
    fn rejected_fields() {
        let cases = [
            (0, "60"),
            (0, "70-80"),
            (0, "50-60"),
            (0, "10-5"),
            (0, "*/0"),
            (0, "1-10/0"),
            (0, "*/4294967296"),
            (0, "4294967296"),
            (0, "99999999999999999999"),
            (0, "1-5/4294967296"),
            (0, "+5"),
            (0, "1-+5"),
            (0, "*/+5"),
            (0, "-5"),
            (0, "5-"),
            (0, "1-2-3"),
            (0, "-"),
            (0, "5/2"),
            (0, "*/"),
            (0, "/5"),
            (0, "1-5/"),
            (0, "*/5/2"),
            (0, "1-5/2/2"),
            (0, "*/2-5"),
            (0, "*-5"),
            (0, "5-*"),
            (0, "**"),
            (0, "*5"),
            (0, "5*"),
            (0, ","),
            (0, ",1"),
            (0, "1,"),
            (0, "1,,2"),
            (0, "1,60"),
            (0, "1.5"),
            (0, "0x5"),
            (0, "MON"),
            (0, "\u{ff15}"),
            (0, "?"),
            (1, "24"),
            (1, "JAN"),
            (2, "0"),
            (2, "32"),
            (2, "L"),
            (3, "0"),
            (3, "13"),
            (3, "FOO"),
            (3, "JANUARY"),
            (3, "JA"),
            (3, "MON"),
            (3, "JAN5"),
            (3, "*/FEB"),
            (3, "MAR-JAN"),
            (4, "8"),
            (4, "JAN"),
            (4, "SAT-SUN"),
            (4, "MON#2"),
        ];
        for (position, text) in cases {
            let expr = with_field(position, text);
            assert!(parse_cron(&expr).is_err(), "{expr:?}");
        }
    }

    #[test]
    fn errors_name_the_bad_field() {
        for (position, field) in ["minute", "hour", "day of month", "month", "day of week"]
            .into_iter()
            .enumerate()
        {
            let error = parse_cron(&with_field(position, "99"))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(&format!("bad {field} field '99'")),
                "{error}"
            );
        }
        let error = parse_cron("* * *").unwrap_err().to_string();
        assert!(error.contains("expected 5 fields"), "{error}");
        assert!(error.ends_with("got 3"), "{error}");
    }
}
