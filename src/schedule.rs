//! Night Shift: requests that run by themselves at set times, from the tray if need be. The model
//! is loaded for the job and given back afterwards. Nothing runs while Nightperch is not running;
//! a run that was missed happens once, at the next start.
use chrono::{DateTime, Datelike, Duration, Local, NaiveTime, TimeZone, Weekday};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum When {
    Once,
    Daily(u32, u32),
    Weekdays(u32, u32),
    Every(u32),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    pub prompt: String,
    pub when: When,
    /// unix seconds
    pub next: i64,
    pub enabled: bool,
    pub ws_id: Option<String>,
    pub last: Option<i64>,
}

fn clock(s: &str) -> Option<(u32, u32)> {
    let s = s.trim().to_lowercase();
    let (t, pm) = if let Some(t) = s.strip_suffix("pm") {
        (t.to_string(), Some(true))
    } else if let Some(t) = s.strip_suffix("am") {
        (t.to_string(), Some(false))
    } else {
        (s.clone(), None)
    };
    let (h, m) = match t.trim().split_once(':') {
        Some((h, m)) => (h.parse::<u32>().ok()?, m.parse::<u32>().ok()?),
        None => {
            pm?;
            (t.trim().parse().ok()?, 0)
        }
    };
    let h = match pm {
        Some(true) if h < 12 => h + 12,
        Some(false) if h == 12 => 0,
        _ => h,
    };
    (h < 24 && m < 60).then_some((h, m))
}

/// Minutes in "30m", "2h", "1d".
fn span(s: &str) -> Option<u32> {
    let s = s.trim().to_lowercase();
    let at = s.find(|c: char| !c.is_ascii_digit())?;
    let n: u32 = s[..at].parse().ok()?;
    let each = match s[at..].trim() {
        "m" | "min" | "mins" | "minutes" => 1,
        "h" | "hr" | "hrs" | "hour" | "hours" => 60,
        "d" | "day" | "days" => 1440,
        _ => return None,
    };
    n.checked_mul(each).filter(|m| *m >= 5 && *m <= 60 * 24 * 60)
}

fn at_time(day: chrono::NaiveDate, h: u32, m: u32) -> Option<DateTime<Local>> {
    Local.from_local_datetime(&day.and_time(NaiveTime::from_hms_opt(h, m, 0)?)).earliest()
}

/// The first time after `now` that a repeating job is due.
pub fn following(when: &When, now: DateTime<Local>) -> Option<i64> {
    match when {
        When::Once => None,
        When::Every(min) => Some((now + Duration::minutes(*min as i64)).timestamp()),
        When::Daily(h, m) | When::Weekdays(h, m) => (0..9)
            .filter_map(|d| at_time(now.date_naive() + Duration::days(d), *h, *m))
            .find(|t| {
                *t > now && (!matches!(when, When::Weekdays(..)) || !matches!(t.weekday(), Weekday::Sat | Weekday::Sun))
            })
            .map(|t| t.timestamp()),
    }
}

/// "daily 08:00", "weekdays 9am", "every 2h", "in 45m", "at 17:30": the time part, and what is left.
pub fn parse(text: &str, now: DateTime<Local>) -> Option<(When, i64, String)> {
    let mut words = text.split_whitespace();
    let head = words.next()?.to_lowercase();
    let value = words.next()?;
    let mut rest: Vec<&str> = words.collect();
    let repeating = |when: When| following(&when, now).map(|n| (when, n));
    let (when, next) = match head.as_str() {
        "daily" | "weekdays" => {
            let (h, m) = clock(value)?;
            repeating(if head == "daily" { When::Daily(h, m) } else { When::Weekdays(h, m) })?
        }
        "every" => repeating(When::Every(span(value)?))?,
        "in" => (When::Once, (now + Duration::minutes(span(value)? as i64)).timestamp()),
        "at" => {
            let (h, m) = clock(value)?;
            (When::Once, following(&When::Daily(h, m), now)?)
        }
        _ => return None,
    };
    if rest.first().is_some_and(|w| *w == ":" || *w == "-") {
        rest.remove(0);
    }
    Some((when, next, rest.join(" ")))
}

pub fn describe(j: &Job) -> String {
    let at = |t: i64| Local.timestamp_opt(t, 0).single().map(|d| d.format("%a %H:%M").to_string()).unwrap_or_default();
    let how = match &j.when {
        When::Once => "Once".to_string(),
        When::Daily(h, m) => format!("Daily at {h:02}:{m:02}"),
        When::Weekdays(h, m) => format!("Weekdays at {h:02}:{m:02}"),
        When::Every(n) if n % 1440 == 0 => {
            if *n == 1440 {
                "Every day".into()
            } else {
                format!("Every {} days", n / 1440)
            }
        }
        When::Every(n) if n % 60 == 0 => {
            if *n == 60 {
                "Every hour".into()
            } else {
                format!("Every {} hours", n / 60)
            }
        }
        When::Every(n) => format!("Every {n} minutes"),
    };
    if j.enabled {
        format!("{how} · next {}", at(j.next))
    } else {
        format!("{how} · paused")
    }
}

/// The job that is due, moved on to its next time (or removed if it was a single run).
pub fn take_due(jobs: &mut Vec<Job>, now: DateTime<Local>) -> Option<Job> {
    let i = jobs.iter().position(|j| j.enabled && j.next <= now.timestamp())?;
    let mut job = jobs[i].clone();
    job.last = Some(now.timestamp());
    match following(&job.when, now) {
        Some(n) => {
            jobs[i].next = n;
            jobs[i].last = job.last;
        }
        None => {
            jobs.remove(i);
        }
    }
    Some(job)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_are_read_and_kept() {
        // a Friday
        let now = Local.with_ymd_and_hms(2026, 12, 25, 10, 0, 0).unwrap();
        let (w, next, what) = parse("weekdays 9am check the build", now).unwrap();
        assert_eq!((w, what.as_str()), (When::Weekdays(9, 0), "check the build"));
        assert_eq!(next, Local.with_ymd_and_hms(2026, 12, 28, 9, 0, 0).unwrap().timestamp());
        assert_eq!(parse("every 2h - tidy", now).unwrap().1, now.timestamp() + 7200);
        assert_eq!(
            parse("at 17:30 go", now).unwrap().1,
            Local.with_ymd_and_hms(2026, 12, 25, 17, 30, 0).unwrap().timestamp()
        );
        assert!(parse("every 1m spam", now).is_none() && parse("sometime soon", now).is_none());
        let mut jobs = vec![Job {
            id: "a".into(),
            prompt: "p".into(),
            when: When::Once,
            next: now.timestamp() - 5,
            enabled: true,
            ws_id: None,
            last: None,
        }];
        assert!(take_due(&mut jobs, now).is_some() && jobs.is_empty());
    }
}
