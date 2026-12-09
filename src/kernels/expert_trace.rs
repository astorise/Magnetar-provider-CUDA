//! An opt-in record of what the expert arena was asked for, to replay cache policies offline.
//!
//! `MAGNETAR_CUDA_EXPERT_TRACE=<file>` appends, for each arena built and each group of lookups
//! (`ExpertArena::ensure_all`), the lines below. Nothing is written, and nothing is paid but a
//! flag read, when the variable is not set.
//!
//! ```text
//! K <class> <format>,<a>,<b>     a class the first time it is named
//! S <class> <slots>              an arena: the slots of a class
//! T <table> <name>               a table the first time it is named
//! G <decode> <load> <now> <n>    a group of n lookups: decode 1 (one token) or 0 (a prompt),
//!                                load c (to compute) or b (ahead of the router), the tick
//! <table> <expert> <class> <h|m> n lines: the lookup and whether the arena had it (h) or not (m)
//! ```
//!
//! The lookups are those of the arena's callers in order, so a replay of a policy sees the same
//! sequence the real one did; the `h`/`m` of the real arena checks that a replay of the same
//! policy gets the same hits.

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::sync::{Mutex, OnceLock};

use magnetar_core::TensorResourceId;

use super::expert_arena::Class;

struct Trace {
    out: BufWriter<std::fs::File>,
    tables: HashMap<String, usize>,
    classes: HashMap<Class, usize>,
}

fn trace() -> Option<&'static Mutex<Trace>> {
    static TRACE: OnceLock<Option<Mutex<Trace>>> = OnceLock::new();
    TRACE
        .get_or_init(|| {
            let path = std::env::var("MAGNETAR_CUDA_EXPERT_TRACE").ok()?;
            if path.is_empty() {
                return None;
            }
            let file = match OpenOptions::new().create(true).append(true).open(&path) {
                Ok(file) => file,
                Err(error) => {
                    eprintln!("expert trace: cannot open {path}: {error}");
                    return None;
                }
            };
            Some(Mutex::new(Trace {
                out: BufWriter::with_capacity(1 << 20, file),
                tables: HashMap::new(),
                classes: HashMap::new(),
            }))
        })
        .as_ref()
}

/// Whether a trace is being written.
pub(super) fn enabled() -> bool {
    trace().is_some()
}

impl Trace {
    fn class(&mut self, class: Class) -> usize {
        let next = self.classes.len();
        *self.classes.entry(class).or_insert_with(|| {
            let _ = writeln!(self.out, "K {next} {:?},{},{}", class.0, class.1, class.2);
            next
        })
    }

    fn table(&mut self, name: &str) -> usize {
        if let Some(&index) = self.tables.get(name) {
            return index;
        }
        let index = self.tables.len();
        let _ = writeln!(self.out, "T {index} {name}");
        self.tables.insert(name.to_string(), index);
        index
    }
}

impl Trace {
    fn write_arena(&mut self, slots: impl Iterator<Item = (Class, usize)>) {
        for (class, slots) in slots {
            let index = self.class(class);
            let _ = writeln!(self.out, "S {index} {slots}");
        }
        let _ = self.out.flush();
    }

    fn write_group<'a>(
        &mut self,
        (decode, ahead, now): (bool, bool, u64),
        lookups: impl ExactSizeIterator<Item = (&'a TensorResourceId, u64, Class)>,
        found: &[bool],
    ) {
        let _ = writeln!(
            self.out,
            "G {} {} {now} {}",
            u8::from(decode),
            if ahead { 'b' } else { 'c' },
            lookups.len()
        );
        for ((id, expert, class), &hit) in lookups.zip(found) {
            let table = self.table(id.as_str());
            let class = self.class(class);
            let _ = writeln!(
                self.out,
                "{table} {expert} {class} {}",
                if hit { 'h' } else { 'm' }
            );
        }
        // The static is never dropped: a group is written out whole before the next.
        let _ = self.out.flush();
    }
}

/// An arena was built: the slots it has for each class.
pub(super) fn arena(slots: impl Iterator<Item = (Class, usize)>) {
    if let Some(trace) = trace()
        && let Ok(mut trace) = trace.lock()
    {
        trace.write_arena(slots);
    }
}

/// A group of lookups and what the arena found: `lookups` are (table, expert, class) and `found`
/// whether each was resident.
pub(super) fn group<'a>(
    decode: bool,
    ahead: bool,
    now: u64,
    lookups: impl ExactSizeIterator<Item = (&'a TensorResourceId, u64, Class)>,
    found: &[bool],
) {
    if let Some(trace) = trace()
        && let Ok(mut trace) = trace.lock()
    {
        trace.write_group((decode, ahead, now), lookups, found);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnetar_provider_api::packed_weight::PackedWeightFormat;

    #[test]
    fn a_group_is_written_with_its_tables_and_classes_named_once() {
        let path = std::env::temp_dir().join(format!("expert-trace-{}.txt", std::process::id()));
        let mut trace = Trace {
            out: BufWriter::new(std::fs::File::create(&path).unwrap()),
            tables: HashMap::new(),
            classes: HashMap::new(),
        };
        let gate = TensorResourceId::new("blk.3.ffn_gate_exps.weight");
        let down = TensorResourceId::new("blk.3.ffn_down_exps.weight");
        let iq2s: Class = (PackedWeightFormat::Iq2S, 256, 1024);
        let q2: Class = (PackedWeightFormat::Q2_0, 1024, 256);
        trace.write_arena([(iq2s, 4), (q2, 2)].into_iter());
        let jobs = [(&gate, 7, iq2s), (&down, 7, q2), (&gate, 9, iq2s)];
        trace.write_group((true, false, 12), jobs.into_iter(), &[false, true, false]);
        trace.write_group((false, true, 13), jobs.into_iter().take(1), &[true]);
        let text = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "K 0 Iq2S,256,1024");
        assert_eq!(lines[1], "S 0 4");
        assert_eq!(lines[2], "K 1 Q2_0,1024,256");
        assert_eq!(lines[3], "S 1 2");
        assert_eq!(lines[4], "G 1 c 12 3");
        assert_eq!(lines[5], "T 0 blk.3.ffn_gate_exps.weight");
        assert_eq!(lines[6], "0 7 0 m");
        assert_eq!(lines[7], "T 1 blk.3.ffn_down_exps.weight");
        assert_eq!(lines[8], "1 7 1 h");
        assert_eq!(lines[9], "0 9 0 m");
        assert_eq!(lines[10], "G 0 b 13 1");
        assert_eq!(lines[11], "0 7 0 h");
        assert_eq!(lines.len(), 12);
    }
}
