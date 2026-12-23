//! A ranking of a model's experts, and the first admissions of the expert arena it chooses
//! (`serve-expert-popularity-from-components`, task 4.1).
//!
//! The arena starts empty, so the first prompt of a model reads every expert it routes to from the
//! files. A Component can publish which (layer, expert) pairs a typical request routes to most
//! (its `expert-priors` export); admitting the most popular ones before the first request, while
//! the model is idle, moves those reads out of the first prompt. It is a hint: the arena admits and
//! evicts as it always did, and the tokens do not depend on what it holds.
//!
//! Switched off unless a ranking is given, by [`set_expert_seed`] or by
//! `MAGNETAR_CUDA_EXPERT_SEED=<file>` in this crate's own text format:
//!
//! ```text
//! # comments and blank lines are ignored
//! <layers> <experts per layer>
//! <layer> <expert>        one pair a line, the hottest first
//! ```
//!
//! The Runtime's own copy of the ranking (the Component's pairs, validated) reaches the Provider
//! through [`magnetar_provider_api::Provider::expert_popularity_api`], when the switch
//! `expert_priors` (`MAGNETAR_CUDA_EXPERT_PRIORS`, off by default) is on. A ranking in force from
//! the setter or the file wins over an offer, and the offer touches no process-wide state. The
//! setter and the file remain for measurement harnesses.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use magnetar_core::TensorResourceId;
use magnetar_provider_api::{ExpertRanking, ExpertTable};

use super::expert_arena::Class;

/// A layer's three expert tables (gate, up and down) with their ids, as the Provider holds them.
pub type LayerTables = [(TensorResourceId, Arc<ExpertTable>); 3];

/// The pairs a ranking may hold: a layer is below 2^16 and so is an expert, as in the contract.
/// This is the Provider's own bound. The tighter one (24,576 pairs) is the Runtime's, applied
/// before a ranking is offered; this crate does not repeat it, so a harness's file may be longer.
const MAX_PAIRS: usize = 1 << 20;

/// What is wrong with a ranking, or why a file of one could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExpertSeedError {
    /// The header line is missing or is not `<layers> <experts per layer>`.
    Header,
    /// A line is not `<layer> <expert>`.
    Line(usize),
    /// A pair names a layer or an expert the shape does not have.
    OutOfRange { layer: u32, expert: u32 },
    /// A pair is listed twice.
    Repeated { layer: u32, expert: u32 },
    /// More pairs than a ranking may hold.
    TooLong,
    /// The file could not be read.
    Unreadable(String),
}

impl std::fmt::Display for ExpertSeedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Header => write!(f, "the header is not `<layers> <experts per layer>`"),
            Self::Line(line) => write!(f, "line {line} is not `<layer> <expert>`"),
            Self::OutOfRange { layer, expert } => {
                write!(f, "the pair ({layer}, {expert}) is outside the shape")
            }
            Self::Repeated { layer, expert } => {
                write!(f, "the pair ({layer}, {expert}) is listed twice")
            }
            Self::TooLong => write!(f, "more than {MAX_PAIRS} pairs"),
            Self::Unreadable(reason) => write!(f, "{reason}"),
        }
    }
}

impl std::error::Error for ExpertSeedError {}

/// A ranking: the (layer, expert) pairs of a mixture-of-experts model, the hottest first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertSeed {
    layers: u32,
    experts_per_layer: u32,
    /// `layer << 16 | expert`, as the Component's contract packs a pair.
    pairs: Vec<u32>,
}

impl ExpertSeed {
    /// A ranking of `pairs` (`layer << 16 | expert`, the hottest first) over a model of `layers`
    /// layers of `experts_per_layer` experts. Refuses a pair outside the shape, a repeated pair and
    /// a list longer than the shape has pairs.
    pub fn new(
        layers: u32,
        experts_per_layer: u32,
        pairs: Vec<u32>,
    ) -> Result<Self, ExpertSeedError> {
        if layers == 0 || experts_per_layer == 0 || layers > 1 << 16 || experts_per_layer > 1 << 16
        {
            return Err(ExpertSeedError::Header);
        }
        if pairs.len() > MAX_PAIRS
            || pairs.len() as u64 > u64::from(layers) * u64::from(experts_per_layer)
        {
            return Err(ExpertSeedError::TooLong);
        }
        let mut seen = HashSet::with_capacity(pairs.len());
        for pair in &pairs {
            let (layer, expert) = (pair >> 16, pair & 0xffff);
            if layer >= layers || expert >= experts_per_layer {
                return Err(ExpertSeedError::OutOfRange { layer, expert });
            }
            if !seen.insert(*pair) {
                return Err(ExpertSeedError::Repeated { layer, expert });
            }
        }
        Ok(Self {
            layers,
            experts_per_layer,
            pairs,
        })
    }

    /// The ranking the Runtime offered, in the same order. The pairs are checked again by
    /// [`Self::new`], which also refuses a shape with no layer or no expert.
    pub fn from_ranking(ranking: &ExpertRanking) -> Result<Self, ExpertSeedError> {
        let pairs = ranking
            .pairs()
            .map(|(layer, expert)| layer << 16 | expert)
            .collect();
        Self::new(ranking.layers(), ranking.experts_per_layer(), pairs)
    }

    /// Reads the crate's text format (see the module's documentation).
    pub fn parse(text: &str) -> Result<Self, ExpertSeedError> {
        let mut lines = text
            .lines()
            .enumerate()
            .map(|(index, line)| (index + 1, line.trim()))
            .filter(|(_, line)| !line.is_empty() && !line.starts_with('#'));
        let (_, header) = lines.next().ok_or(ExpertSeedError::Header)?;
        let mut fields = header.split_whitespace().map(str::parse::<u32>);
        let (Some(Ok(layers)), Some(Ok(experts)), None) =
            (fields.next(), fields.next(), fields.next())
        else {
            return Err(ExpertSeedError::Header);
        };
        let mut pairs = Vec::new();
        for (number, line) in lines {
            let mut fields = line.split_whitespace().map(str::parse::<u32>);
            let (Some(Ok(layer)), Some(Ok(expert)), None) =
                (fields.next(), fields.next(), fields.next())
            else {
                return Err(ExpertSeedError::Line(number));
            };
            if layer >= 1 << 16 || expert >= 1 << 16 {
                return Err(ExpertSeedError::OutOfRange { layer, expert });
            }
            pairs.push(layer << 16 | expert);
            if pairs.len() > MAX_PAIRS {
                return Err(ExpertSeedError::TooLong);
            }
        }
        Self::new(layers, experts, pairs)
    }

    /// Layers of the model the ranking is for.
    pub fn layers(&self) -> u32 {
        self.layers
    }

    /// Experts a layer has.
    pub fn experts_per_layer(&self) -> u32 {
        self.experts_per_layer
    }

    /// The pairs the ranking lists, hottest first, as `(layer, expert)`.
    pub fn pairs(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.pairs.iter().map(|pair| (pair >> 16, pair & 0xffff))
    }

    /// How many pairs the ranking lists.
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    /// Whether the ranking lists nothing.
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }
}

/// The ranking the process-wide setter holds.
static SEED: Mutex<Option<Arc<ExpertSeed>>> = Mutex::new(None);

/// Gives the runs that follow the ranking to seed the expert arena with
/// ([`CudaExecutor::seed_expert_cache`](crate::CudaExecutor::seed_expert_cache)), over
/// `MAGNETAR_CUDA_EXPERT_SEED`'s; `None` takes it back (the environment's applies again).
pub fn set_expert_seed(seed: Option<ExpertSeed>) {
    *SEED.lock().unwrap() = seed.map(Arc::new);
}

/// The ranking in force: the setter's, else the file `MAGNETAR_CUDA_EXPERT_SEED` names (read
/// once), else none. A file that cannot be read is reported once and counts as none.
pub(crate) fn current_seed() -> Option<Arc<ExpertSeed>> {
    if let Some(seed) = SEED.lock().unwrap().clone() {
        return Some(seed);
    }
    static FROM_ENVIRONMENT: OnceLock<Option<Arc<ExpertSeed>>> = OnceLock::new();
    FROM_ENVIRONMENT
        .get_or_init(|| {
            let path = std::env::var("MAGNETAR_CUDA_EXPERT_SEED").ok()?;
            if path.is_empty() {
                return None;
            }
            let read = std::fs::read_to_string(&path)
                .map_err(|error| ExpertSeedError::Unreadable(format!("{path}: {error}")))
                .and_then(|text| ExpertSeed::parse(&text));
            match read {
                Ok(seed) => Some(Arc::new(seed)),
                Err(error) => {
                    eprintln!("expert seed: not used ({error})");
                    None
                }
            }
        })
        .clone()
}

/// What an offered ranking leads to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OfferDecision {
    /// The switch `expert_priors` is off: do nothing.
    SwitchOff,
    /// A ranking is in force already (setter or file): a harness asked for it, so it wins.
    ExplicitSeedWins,
    /// The ranking lists nothing: nothing to admit.
    Empty,
    /// Seed the arena from the offer.
    Take,
}

/// What to do with an offered ranking of `pairs` pairs.
pub(crate) fn decide_offer(switch_on: bool, explicit_seed: bool, pairs: usize) -> OfferDecision {
    if !switch_on {
        OfferDecision::SwitchOff
    } else if explicit_seed {
        OfferDecision::ExplicitSeedWins
    } else if pairs == 0 {
        OfferDecision::Empty
    } else {
        OfferDecision::Take
    }
}

/// The seed to admit for an offered ranking, or `None` when the offer is to be ignored. Reads the
/// switch and the explicit ranking only; keeps nothing.
pub(crate) fn seed_for_offer(
    switch_on: bool,
    ranking: &ExpertRanking,
) -> Result<Option<ExpertSeed>, ExpertSeedError> {
    // The switch is checked first so that an off switch costs nothing, not even the file read.
    if !switch_on {
        return Ok(None);
    }
    match decide_offer(switch_on, current_seed().is_some(), ranking.len()) {
        OfferDecision::Take => ExpertSeed::from_ranking(ranking).map(Some),
        _ => Ok(None),
    }
}

/// What a seeding admitted.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SeedReport {
    /// Pairs of the ranking whose missing matrices were admitted (all three of a pair, unless
    /// the arena held some of them already).
    pub pairs: u64,
    /// Matrices admitted, and the bytes read for them.
    pub matrices: u64,
    pub bytes_read: u64,
    /// Pairs left out because a layer's tables are not on this Device (another Device holds
    /// them), because a matrix had no arena class, or because a class had no slot left.
    pub other_device: u64,
    pub unplanned: u64,
    pub no_slot: u64,
    /// Pairs the arena already held.
    pub held: u64,
    /// The host's seconds in the seeding.
    pub seconds: f64,
}

/// The classes of one layer's three matrices (gate, up, down), if the arena has them all.
pub(super) type LayerClasses = [Option<Class>; 3];

/// A pair chosen to be seeded: its layer and expert, and which of its three matrices (gate, up,
/// down) the arena is missing and must therefore be admitted.
pub(super) type Chosen = (u32, u32, [bool; 3]);

/// Whether `seed` was made for tables of these expert counts (a layer's gate, up and down
/// tables). The Runtime checks a ranking against its own model; this checks it against the
/// tables this Provider holds, so a ranking of another model, or a stale one, is left out
/// instead of naming an expert a table does not have. The counts must be equal: a ranking
/// with fewer experts belongs to a smaller model, and seeding it would admit the wrong ones.
pub(super) fn ranking_fits(seed: &ExpertSeed, tables: [u64; 3]) -> bool {
    tables
        .iter()
        .all(|experts| *experts == u64::from(seed.experts_per_layer()))
}

/// The pairs of `seed` to admit, in rank order, within the free slots of each class: a pair is
/// taken when its layer is among `layers` and the free slots of its classes hold the matrices it
/// is missing (`held` says which of its three the arena already has, which need no slot), and a
/// pair that does not fit is skipped, so a smaller class does not stop a larger one from filling.
/// `free` is taken from as pairs are chosen. Returns the pairs chosen and the report's counts of
/// those left out.
pub(super) fn select_by_rank(
    seed: &ExpertSeed,
    layers: &BTreeMap<u32, LayerClasses>,
    free: &mut HashMap<Class, usize>,
    held: impl Fn(u32, u32) -> [bool; 3],
) -> (Vec<Chosen>, SeedReport) {
    let mut report = SeedReport::default();
    let mut chosen = Vec::new();
    for (layer, expert) in seed.pairs() {
        let Some(classes) = layers.get(&layer) else {
            report.other_device += 1;
            continue;
        };
        let Some(classes) = classes.iter().copied().collect::<Option<Vec<_>>>() else {
            report.unplanned += 1;
            continue;
        };
        let held = held(layer, expert);
        if held.iter().all(|held| *held) {
            report.held += 1;
            continue;
        }
        // Only the matrices the arena is missing take a slot.
        let mut needed: HashMap<Class, usize> = HashMap::new();
        for (class, held) in classes.iter().zip(held) {
            if !held {
                *needed.entry(*class).or_default() += 1;
            }
        }
        if needed
            .iter()
            .any(|(class, count)| free.get(class).copied().unwrap_or(0) < *count)
        {
            report.no_slot += 1;
            continue;
        }
        for (class, count) in needed {
            *free.get_mut(&class).expect("checked above") -= count;
        }
        chosen.push((layer, expert, held.map(|held| !held)));
    }
    (chosen, report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnetar_provider_api::packed_weight::PackedWeightFormat;

    fn class(format: PackedWeightFormat, a: u64, b: u64) -> Class {
        (format, a, b)
    }

    fn pair(layer: u32, expert: u32) -> u32 {
        layer << 16 | expert
    }

    #[test]
    fn a_ranking_is_offered_only_to_tables_with_its_expert_count() {
        let seed = ExpertSeed::new(2, 4, vec![pair(0, 1), pair(1, 3)]).unwrap();
        assert!(ranking_fits(&seed, [4, 4, 4]));
        // Tables of a larger or a smaller model, or one table that differs, are not seeded:
        // the pair (1, 3) would name an expert of another model, or one that does not exist.
        assert!(!ranking_fits(&seed, [8, 8, 8]));
        assert!(!ranking_fits(&seed, [2, 2, 2]));
        assert!(!ranking_fits(&seed, [4, 4, 2]));
    }

    #[test]
    fn a_ranking_is_checked_like_the_runtime_checks_one() {
        assert!(ExpertSeed::new(2, 4, vec![pair(0, 1), pair(1, 3)]).is_ok());
        assert_eq!(
            ExpertSeed::new(2, 4, vec![pair(2, 0)]),
            Err(ExpertSeedError::OutOfRange {
                layer: 2,
                expert: 0
            })
        );
        assert_eq!(
            ExpertSeed::new(2, 4, vec![pair(0, 4)]),
            Err(ExpertSeedError::OutOfRange {
                layer: 0,
                expert: 4
            })
        );
        assert_eq!(
            ExpertSeed::new(2, 4, vec![pair(0, 1), pair(0, 1)]),
            Err(ExpertSeedError::Repeated {
                layer: 0,
                expert: 1
            })
        );
        assert_eq!(ExpertSeed::new(0, 4, vec![]), Err(ExpertSeedError::Header));
        let too_many = (0..9).map(|expert| pair(0, expert)).collect();
        assert_eq!(
            ExpertSeed::new(1, 8, too_many),
            Err(ExpertSeedError::TooLong)
        );
    }

    #[test]
    fn the_text_format_round_trips_and_refuses_what_is_not_a_ranking() {
        let text = "# a ranking\n\n2 4\n1 3\n0 0\n  0 2  \n";
        let seed = ExpertSeed::parse(text).unwrap();
        assert_eq!(
            (seed.layers(), seed.experts_per_layer(), seed.len()),
            (2, 4, 3)
        );
        assert_eq!(
            seed.pairs().collect::<Vec<_>>(),
            vec![(1, 3), (0, 0), (0, 2)]
        );
        assert_eq!(ExpertSeed::parse(""), Err(ExpertSeedError::Header));
        assert_eq!(ExpertSeed::parse("2\n0 0\n"), Err(ExpertSeedError::Header));
        assert_eq!(ExpertSeed::parse("2 4\n0\n"), Err(ExpertSeedError::Line(2)));
        assert_eq!(
            ExpertSeed::parse("2 4\n0 0 0\n"),
            Err(ExpertSeedError::Line(2))
        );
        assert_eq!(
            ExpertSeed::parse("2 4\n0 9\n"),
            Err(ExpertSeedError::OutOfRange {
                layer: 0,
                expert: 9
            })
        );
        assert_eq!(
            ExpertSeed::parse("2 4\n0 1\n0 1\n"),
            Err(ExpertSeedError::Repeated {
                layer: 0,
                expert: 1
            })
        );
    }

    #[test]
    fn pairs_are_taken_in_rank_order_within_each_classes_free_slots() {
        let (small, large) = (
            class(PackedWeightFormat::Iq2S, 640, 2560),
            class(PackedWeightFormat::Q2_0, 2560, 640),
        );
        // Every layer: gate and up of the small class, down of the large one.
        let layers: BTreeMap<u32, LayerClasses> = (0..3)
            .map(|layer| (layer, [Some(small), Some(small), Some(large)]))
            .collect();
        let seed = ExpertSeed::new(
            3,
            8,
            vec![pair(2, 5), pair(0, 1), pair(1, 7), pair(0, 2), pair(2, 0)],
        )
        .unwrap();
        // Room for two pairs of the small class (four matrices) and three of the large one.
        let mut free = HashMap::from([(small, 4), (large, 3)]);
        let (chosen, report) = select_by_rank(&seed, &layers, &mut free, |_, _| [false; 3]);
        assert_eq!(chosen, vec![(2, 5, [true; 3]), (0, 1, [true; 3])]);
        assert_eq!(report.no_slot, 3);
        assert_eq!(free[&small], 0);
        assert_eq!(free[&large], 1);
    }

    #[test]
    fn a_pair_that_does_not_fit_does_not_stop_the_ones_behind_it() {
        let (small, large) = (
            class(PackedWeightFormat::Iq2S, 640, 2560),
            class(PackedWeightFormat::Q2_0, 2560, 640),
        );
        // Layer 0's matrices are all of the large class (three slots a pair), layer 1's two of
        // the small one and one of the large one.
        let layers = BTreeMap::from([
            (0, [Some(large), Some(large), Some(large)]),
            (1, [Some(small), Some(small), Some(large)]),
        ]);
        let seed = ExpertSeed::new(2, 4, vec![pair(0, 0), pair(1, 0), pair(0, 1)]).unwrap();
        let mut free = HashMap::from([(small, 2), (large, 2)]);
        let (chosen, report) = select_by_rank(&seed, &layers, &mut free, |_, _| [false; 3]);
        // The first pair needs three large slots and finds two; the next one fits.
        assert_eq!(chosen, vec![(1, 0, [true; 3])]);
        assert_eq!(report.no_slot, 2);
    }

    #[test]
    fn pairs_of_other_devices_unplanned_classes_and_held_pairs_are_counted_apart() {
        let small = class(PackedWeightFormat::Iq2S, 640, 2560);
        let layers = BTreeMap::from([
            (0, [Some(small), Some(small), Some(small)]),
            (1, [Some(small), None, Some(small)]),
        ]);
        // Layer 2 is another Device's.
        let seed =
            ExpertSeed::new(3, 4, vec![pair(2, 0), pair(1, 0), pair(0, 3), pair(0, 1)]).unwrap();
        let mut free = HashMap::from([(small, 100)]);
        let (chosen, report) = select_by_rank(&seed, &layers, &mut free, |layer, expert| {
            [(layer, expert) == (0, 3); 3]
        });
        assert_eq!(chosen, vec![(0, 1, [true; 3])]);
        assert_eq!(
            (
                report.other_device,
                report.unplanned,
                report.held,
                report.no_slot
            ),
            (1, 1, 1, 0)
        );
    }

    #[test]
    fn seeding_with_no_free_slot_chooses_nothing() {
        let small = class(PackedWeightFormat::Iq2S, 640, 2560);
        let layers = BTreeMap::from([(0, [Some(small), Some(small), Some(small)])]);
        let seed = ExpertSeed::new(1, 4, vec![pair(0, 0), pair(0, 1)]).unwrap();
        let mut free = HashMap::from([(small, 0)]);
        let (chosen, report) = select_by_rank(&seed, &layers, &mut free, |_, _| [false; 3]);
        assert!(chosen.is_empty());
        assert_eq!(report.no_slot, 2);
    }

    #[test]
    fn a_pair_the_arena_holds_in_part_takes_slots_only_for_what_it_is_missing() {
        let (small, large) = (
            class(PackedWeightFormat::Iq2S, 640, 2560),
            class(PackedWeightFormat::Q2_0, 2560, 640),
        );
        let layers = BTreeMap::from([(0, [Some(small), Some(small), Some(large)])]);
        let seed = ExpertSeed::new(1, 4, vec![pair(0, 0), pair(0, 1)]).unwrap();
        // No slot of the small class is free and one of the large class is: the first pair holds
        // its gate and up, so its down matrix is all it needs; the second needs all three.
        let mut free = HashMap::from([(small, 0), (large, 1)]);
        let (chosen, report) = select_by_rank(&seed, &layers, &mut free, |_, expert| {
            if expert == 0 {
                [true, true, false]
            } else {
                [false; 3]
            }
        });
        assert_eq!(chosen, vec![(0, 0, [false, false, true])]);
        assert_eq!((report.no_slot, report.held), (1, 0));
        assert_eq!((free[&small], free[&large]), (0, 0));
    }

    #[test]
    fn an_offered_ranking_becomes_a_seed_in_the_same_order() {
        let pairs = vec![pair(1, 3), pair(0, 2), pair(1, 0)];
        let ranking = ExpertRanking::new(2, 4, pairs.clone(), "component".to_owned()).unwrap();
        let seed = ExpertSeed::from_ranking(&ranking).unwrap();
        assert_eq!((seed.layers(), seed.experts_per_layer()), (2, 4));
        assert_eq!(
            seed.pairs().collect::<Vec<_>>(),
            vec![(1, 3), (0, 2), (1, 0)]
        );
        assert_eq!(seed, ExpertSeed::new(2, 4, pairs).unwrap());
        // A shape the seed refuses is an error, not a panic.
        let empty_shape = ExpertRanking::new(0, 0, Vec::new(), String::new()).unwrap();
        assert_eq!(
            ExpertSeed::from_ranking(&empty_shape),
            Err(ExpertSeedError::Header)
        );
    }

    #[test]
    fn an_offer_is_taken_only_with_the_switch_on_no_explicit_seed_and_some_pairs() {
        use OfferDecision::*;
        assert_eq!(decide_offer(false, false, 3), SwitchOff);
        assert_eq!(decide_offer(false, true, 3), SwitchOff);
        assert_eq!(decide_offer(true, true, 3), ExplicitSeedWins);
        assert_eq!(decide_offer(true, false, 0), Empty);
        assert_eq!(decide_offer(true, false, 3), Take);
    }

    #[test]
    fn with_the_switch_off_an_offer_yields_no_seed() {
        let ranking = ExpertRanking::new(2, 4, vec![pair(0, 1)], String::new()).unwrap();
        assert_eq!(seed_for_offer(false, &ranking), Ok(None));
    }
}
