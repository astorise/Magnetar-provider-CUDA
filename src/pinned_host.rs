//! The page-locked host memory this Provider holds, drawn from the Runtime's quota
//! (`govern-provider-tuning-and-host-memory`, decisions P2, P3 and P5).
//!
//! Three things are page-locked: the expert arena's staging ring, the host tier's tables and the
//! routed decode mode's shared words. Each is reserved in one [`HostMemoryLedger`], shared by the
//! Provider's Devices, before it is allocated, and given back when it is freed, so the Runtime
//! reads the total ([`magnetar_provider_api::ProviderExecutionApi::reported_pinned_host_bytes`]).
//!
//! The order of P2: the shared words are reserved first, a page for each Device, when the quota
//! arrives and the routed mode is on; a tier table is what gives way (it is refused and its
//! matrices are read through the ring as before); a ring that does not fit leaves the arena
//! unallocated, as a failed page-lock does today, with an error that names the class.
//!
//! With no bound from the Runtime nothing is refused. The tiers keep today's limit, with the one
//! change of P5: the share of the container's memory one tier could take is shared by the
//! Devices' tiers (see [`crate::kernels::host_tier`]), the same for one Device.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use magnetar_core::device::DeviceId;
use magnetar_provider_api::{HostMemoryExhausted, HostMemoryLedger, HostMemoryQuota};

/// What the driver rounds a small page-locked allocation up to: what the shared words take.
pub(crate) const PAGE_BYTES: u64 = 4096;

/// The page-locked memory one allocation of `bytes` takes: whole pages. Each staging buffer of the
/// ring and each tier table is an allocation of its own, so each is reserved at this size.
pub(crate) fn page_rounded(bytes: u64) -> u64 {
    bytes.next_multiple_of(PAGE_BYTES)
}

/// The class names a refusal reports.
pub(crate) const RING_CLASS: &str = "expert arena ring";
pub(crate) const TIER_CLASS: &str = "host tier";
pub(crate) const SIGNAL_CLASS: &str = "host signal";

/// The ledger of one Provider's page-locked memory, shared by its Devices.
pub(crate) struct PinnedBudget {
    devices: Vec<DeviceId>,
    state: Mutex<State>,
}

struct State {
    ledger: HostMemoryLedger,
    /// The Devices whose shared words' page was reserved when the quota arrived and not yet taken.
    pending: BTreeSet<DeviceId>,
    /// The shared words alive on each Device (a quota applied again reserves no page for them).
    live: BTreeMap<DeviceId, usize>,
}

impl PinnedBudget {
    /// An unbounded budget for `devices`.
    pub(crate) fn new(devices: Vec<DeviceId>) -> Arc<Self> {
        Arc::new(Self {
            devices,
            state: Mutex::new(State {
                ledger: HostMemoryLedger::new(HostMemoryQuota::unbounded()),
                pending: BTreeSet::new(),
                live: BTreeMap::new(),
            }),
        })
    }

    /// How many Devices share the budget (at least one).
    pub(crate) fn devices(&self) -> usize {
        self.devices.len().max(1)
    }

    /// Takes the Runtime's quota. What is already pinned must fit it, or the quota is refused and
    /// the old one stays. With `reserve_signal`, a page is reserved first for each Device's shared
    /// words (the routed decode mode is on), and the quota is refused if one does not fit.
    pub(crate) fn apply(
        &self,
        quota: &HostMemoryQuota,
        reserve_signal: bool,
    ) -> Result<(), String> {
        for (device, _) in quota.shares() {
            if !self.devices.contains(device) {
                return Err(format!(
                    "the pinned host memory quota names Device '{device}', not one of this Provider's"
                ));
            }
        }
        let mut state = self.state.lock().unwrap();
        let mut ledger = HostMemoryLedger::new(quota.clone());
        let mut pending = state.pending.clone();
        for device in &self.devices {
            let held = state.ledger.pinned_on(device);
            if held > 0 {
                ledger
                    .reserve(device, "pinned before the quota", held)
                    .map_err(|refused| format!("the quota came after pinned memory: {refused}"))?;
            }
            let has_words =
                pending.contains(device) || state.live.get(device).is_some_and(|n| *n > 0);
            if reserve_signal && !has_words {
                ledger
                    .reserve(device, SIGNAL_CLASS, PAGE_BYTES)
                    .map_err(|refused| refused.to_string())?;
                pending.insert(device.clone());
            }
        }
        state.ledger = ledger;
        state.pending = pending;
        Ok(())
    }

    /// Bytes pinned through the budget, all Devices together, the reserved pages included.
    pub(crate) fn pinned_total(&self) -> u64 {
        self.state.lock().unwrap().ledger.pinned_total()
    }

    /// The quota in force, for the load line.
    pub(crate) fn quota(&self) -> HostMemoryQuota {
        self.state.lock().unwrap().ledger.quota().clone()
    }

    fn reserve(
        self: &Arc<Self>,
        device: &DeviceId,
        class: &str,
        bytes: u64,
    ) -> Result<Pinned, HostMemoryExhausted> {
        self.state
            .lock()
            .unwrap()
            .ledger
            .reserve(device, class, bytes)?;
        Ok(Pinned {
            budget: Arc::clone(self),
            device: device.clone(),
            bytes,
            signal: false,
        })
    }

    /// A Device's shared words: the page reserved when the quota arrived, else a new reservation.
    fn reserve_signal(self: &Arc<Self>, device: &DeviceId) -> Result<Pinned, HostMemoryExhausted> {
        let mut state = self.state.lock().unwrap();
        if !state.pending.remove(device) {
            state.ledger.reserve(device, SIGNAL_CLASS, PAGE_BYTES)?;
        }
        *state.live.entry(device.clone()).or_insert(0) += 1;
        Ok(Pinned {
            budget: Arc::clone(self),
            device: device.clone(),
            bytes: PAGE_BYTES,
            signal: true,
        })
    }

    fn release(&self, device: &DeviceId, bytes: u64, signal: bool) {
        let mut state = self.state.lock().unwrap();
        state.ledger.release(device, bytes);
        if signal && let Some(live) = state.live.get_mut(device) {
            *live = live.saturating_sub(1);
        }
    }
}

/// Bytes reserved in a budget, given back when dropped (the memory is freed with it).
pub(crate) struct Pinned {
    budget: Arc<PinnedBudget>,
    device: DeviceId,
    bytes: u64,
    /// The reservation is a Device's shared words.
    signal: bool,
}

impl Drop for Pinned {
    fn drop(&mut self) {
        self.budget.release(&self.device, self.bytes, self.signal);
    }
}

/// One Device's account in its Provider's budget.
#[derive(Clone)]
pub(crate) struct PinnedAccount {
    budget: Arc<PinnedBudget>,
    device: DeviceId,
}

impl PinnedAccount {
    /// An account in a budget of its own, unbounded: a Device no Provider has joined to others.
    pub(crate) fn own(device: DeviceId) -> Self {
        Self {
            budget: PinnedBudget::new(vec![device.clone()]),
            device,
        }
    }

    /// `device`'s account in `budget`.
    pub(crate) fn new(budget: Arc<PinnedBudget>, device: DeviceId) -> Self {
        Self { budget, device }
    }

    pub(crate) fn budget(&self) -> &Arc<PinnedBudget> {
        &self.budget
    }

    /// How many Devices share this account's budget.
    pub(crate) fn devices(&self) -> usize {
        self.budget.devices()
    }

    /// Reserves `bytes` of `class` before they are page-locked, or says why not.
    pub(crate) fn reserve(&self, class: &str, bytes: u64) -> Result<Pinned, HostMemoryExhausted> {
        self.budget.reserve(&self.device, class, bytes)
    }

    /// Reserves the page of this Device's shared words.
    pub(crate) fn reserve_signal(&self) -> Result<Pinned, HostMemoryExhausted> {
        self.budget.reserve_signal(&self.device)
    }
}

/// Whether the routed decode mode will start, so that its shared words are reserved first: it is
/// asked for and the module loading it needs is on (without it the server does not start and
/// pins nothing).
pub(crate) fn routed_decode_requested(tuned: &crate::tuning::TunedValues) -> bool {
    routed_decode_starts(
        tuned.routed_decode(),
        crate::routed_server::eager_module_loading(),
    )
}

/// The routed decode mode starts when it is asked for (the Device's `routed_decode` value,
/// `MAGNETAR_CUDA_ROUTED_DECODE` overriding it) and the module loading is eager.
fn routed_decode_starts(asked: bool, eager: bool) -> bool {
    asked && eager
}

/// The load line of P6: the quota received and the values that size page-locked memory, each with
/// the source that set it.
pub(crate) fn load_line(
    budget: &PinnedBudget,
    routed: bool,
    tuned: &crate::tuning::TunedValues,
) -> String {
    let quota = budget.quota();
    let bound = quota.bound().map_or_else(
        || "unbounded".to_owned(),
        |bytes| format!("{} MiB", bytes >> 20),
    );
    let shares: Vec<String> = quota
        .shares()
        .map(|(device, bytes)| format!("{device} {} MiB", bytes >> 20))
        .collect();
    let shares = if shares.is_empty() {
        "none".to_owned()
    } else {
        shares.join(", ")
    };
    let ring = crate::kernels::expert_ring_setting(tuned);
    let tier = crate::kernels::host_tier_setting(tuned);
    format!(
        "cuda pinned host memory: quota {bound}, shares {shares} for {} Device(s); expert ring {} \
         slots ({}); host tier {} MiB asked ({}), each Device's tier within {}; routed shared words \
         {}",
        budget.devices(),
        ring.0,
        ring.1,
        tier.0,
        tier.1,
        crate::kernels::tier_limit_text(budget.devices()),
        if routed {
            "reserved first, a page a Device"
        } else {
            "not reserved (routed decode mode off)"
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(name: &str) -> DeviceId {
        DeviceId::new(name)
    }

    #[test]
    fn the_routed_decode_mode_starts_only_when_it_is_asked_for_and_the_loading_is_eager() {
        assert!(routed_decode_starts(true, true));
        assert!(!routed_decode_starts(true, false));
        assert!(!routed_decode_starts(false, true));
        assert!(!routed_decode_starts(false, false));
    }

    #[test]
    fn an_allocation_takes_whole_pages_of_the_budget() {
        assert_eq!(page_rounded(0), 0);
        assert_eq!(page_rounded(1), PAGE_BYTES);
        assert_eq!(page_rounded(PAGE_BYTES), PAGE_BYTES);
        assert_eq!(page_rounded(PAGE_BYTES + 256), 2 * PAGE_BYTES);
        // The ring's buffers are rounded one by one: 64 buffers of a page and a quarter take 128
        // pages, not the 80 their sum would.
        assert_eq!(64 * page_rounded(PAGE_BYTES + 1024), 128 * PAGE_BYTES);
    }

    fn quota(bound: u64, shares: &[(&str, u64)]) -> HostMemoryQuota {
        HostMemoryQuota::new(
            Some(bound),
            shares
                .iter()
                .map(|(name, bytes)| (device(name), *bytes))
                .collect(),
        )
        .expect("a valid quota")
    }

    #[test]
    fn with_no_quota_nothing_is_refused_and_every_reservation_is_counted_then_given_back() {
        let account = PinnedAccount::own(device("cuda:0"));
        let ring = account.reserve(RING_CLASS, 96 << 20).expect("unbounded");
        let tier = account.reserve(TIER_CLASS, 12 << 30).expect("unbounded");
        assert_eq!(account.budget().pinned_total(), (96 << 20) + (12 << 30));
        drop(tier);
        assert_eq!(account.budget().pinned_total(), 96 << 20);
        drop(ring);
        assert_eq!(account.budget().pinned_total(), 0);
    }

    #[test]
    fn a_request_beyond_a_devices_share_is_refused_naming_its_class_and_counts_nothing() {
        let budget = PinnedBudget::new(vec![device("cuda:0"), device("cuda:1")]);
        budget
            .apply(
                &quota(1 << 30, &[("cuda:0", 512 << 20), ("cuda:1", 512 << 20)]),
                false,
            )
            .expect("the quota fits");
        let gpu0 = PinnedAccount::new(Arc::clone(&budget), device("cuda:0"));
        let _ring = gpu0
            .reserve(RING_CLASS, 96 << 20)
            .expect("within the share");
        let refused = gpu0
            .reserve(TIER_CLASS, 512 << 20)
            .err()
            .expect("beyond the share");
        assert_eq!(refused.class, TIER_CLASS);
        assert_eq!(refused.limit, "device share");
        assert_eq!(refused.remaining_bytes, (512 - 96) << 20);
        assert!(refused.to_string().contains(TIER_CLASS), "{refused}");
        assert_eq!(budget.pinned_total(), 96 << 20);
        // The other Device's share is untouched.
        let gpu1 = PinnedAccount::new(Arc::clone(&budget), device("cuda:1"));
        let _tier = gpu1.reserve(TIER_CLASS, 512 << 20).expect("its own share");
    }

    #[test]
    fn the_shared_words_are_reserved_first_and_taken_without_a_second_count() {
        let budget = PinnedBudget::new(vec![device("cuda:0"), device("cuda:1")]);
        budget
            .apply(&quota(2 * PAGE_BYTES + (64 << 20), &[]), true)
            .expect("two pages fit");
        assert_eq!(budget.pinned_total(), 2 * PAGE_BYTES);
        let gpu0 = PinnedAccount::new(Arc::clone(&budget), device("cuda:0"));
        // A tier that would take the whole bound gets what the pages leave.
        let _tier = gpu0
            .reserve(TIER_CLASS, 64 << 20)
            .expect("what the pages leave");
        assert!(gpu0.reserve(TIER_CLASS, 1).is_err());
        let words = gpu0.reserve_signal().expect("the page reserved first");
        assert_eq!(budget.pinned_total(), 2 * PAGE_BYTES + (64 << 20));
        // The quota applied again (a second load) reserves no page for words already alive or
        // already reserved.
        budget
            .apply(&quota(2 * PAGE_BYTES + (64 << 20), &[]), true)
            .expect("nothing more to reserve");
        assert_eq!(budget.pinned_total(), 2 * PAGE_BYTES + (64 << 20));
        drop(words);
        assert_eq!(budget.pinned_total(), PAGE_BYTES + (64 << 20));
        // With the words gone, a new quota reserves their page again.
        drop(_tier);
        budget
            .apply(&quota(1 << 20, &[]), true)
            .expect("two pages fit");
        assert_eq!(budget.pinned_total(), 2 * PAGE_BYTES);
    }

    #[test]
    fn a_quota_that_names_another_device_or_comes_after_more_pinned_memory_is_refused() {
        let budget = PinnedBudget::new(vec![device("cuda:0")]);
        let stranger = budget
            .apply(&quota(1 << 30, &[("cuda:7", 1 << 20)]), false)
            .expect_err("an unknown Device");
        assert!(stranger.contains("cuda:7"), "{stranger}");
        let account = PinnedAccount::new(Arc::clone(&budget), device("cuda:0"));
        let _ring = account
            .reserve(RING_CLASS, 96 << 20)
            .expect("unbounded so far");
        let late = budget
            .apply(&quota(64 << 20, &[]), false)
            .expect_err("more is pinned than the quota allows");
        assert!(late.contains("came after pinned memory"), "{late}");
        // The old, unbounded quota stays.
        assert!(account.reserve(TIER_CLASS, 1 << 30).is_ok());
        assert_eq!(budget.quota(), HostMemoryQuota::unbounded());
    }

    #[test]
    fn the_load_line_says_the_quota_and_the_values_with_their_sources() {
        let budget = PinnedBudget::new(vec![device("cuda:0"), device("cuda:1")]);
        let tuned = crate::tuning::TunedValues::from_environment();
        let line = load_line(&budget, false, &tuned);
        assert!(
            line.contains("quota unbounded, shares none for 2 Device(s)"),
            "{line}"
        );
        assert!(line.contains("expert ring "), "{line}");
        assert!(line.contains("host tier "), "{line}");
        assert!(
            line.contains("not reserved (routed decode mode off)"),
            "{line}"
        );
        budget
            .apply(
                &quota(1 << 30, &[("cuda:0", 512 << 20), ("cuda:1", 512 << 20)]),
                true,
            )
            .expect("the quota fits");
        let line = load_line(&budget, true, &tuned);
        assert!(
            line.contains("quota 1024 MiB, shares cuda:0 512 MiB, cuda:1 512 MiB"),
            "{line}"
        );
        assert!(line.contains("reserved first, a page a Device"), "{line}");
    }

    #[test]
    fn a_quota_that_fits_what_is_pinned_keeps_it_counted() {
        let budget = PinnedBudget::new(vec![device("cuda:0")]);
        let account = PinnedAccount::new(Arc::clone(&budget), device("cuda:0"));
        let ring = account.reserve(RING_CLASS, 96 << 20).expect("unbounded");
        budget
            .apply(&quota(128 << 20, &[]), false)
            .expect("the ring fits");
        assert_eq!(budget.pinned_total(), 96 << 20);
        assert!(account.reserve(TIER_CLASS, 64 << 20).is_err());
        drop(ring);
        assert_eq!(budget.pinned_total(), 0);
        assert!(account.reserve(TIER_CLASS, 64 << 20).is_ok());
    }
}
