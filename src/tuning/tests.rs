use super::*;

fn variables(set: &[(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> + use<> {
    let set: Vec<(&'static str, &'static str)> = set.to_vec();
    move |variable: &str| {
        set.iter()
            .find(|(name, _)| *name == variable)
            .map(|(_, text)| (*text).to_owned())
    }
}

#[test]
fn with_nothing_set_the_sizes_are_todays_defaults() {
    let values = TunedValues::from_variables(&variables(&[]));
    assert_eq!(values.expert_cache_bytes(), None);
    assert_eq!(values.expert_host_tier_mib(), 0);
    assert_eq!(values.source(EXPERT_CACHE_BYTES), "default");
    assert_eq!(values.source(EXPERT_HOST_TIER_MIB), "default");
    assert_eq!(
        values.line(),
        "cuda tuning: expert_cache_bytes computed from the Device (default), \
         expert_host_tier_mib 0 MiB (default), expert_ring_slots 64 (default), \
         expert_readers adaptive (default), prompt_readers 16 (default), \
         packed_matmul_max_rows 64 (default), routed_stuck_seconds 120 (default), \
         routed_lookahead 6 (default)"
    );
}

#[test]
fn with_nothing_set_the_counts_are_todays_defaults() {
    let values = TunedValues::from_variables(&variables(&[]));
    assert_eq!(values.expert_ring_slots(), 64);
    assert_eq!(values.expert_readers(), None);
    assert_eq!(values.prompt_readers(), 16);
    assert_eq!(values.packed_matmul_max_rows(), 64);
    assert_eq!(values.routed_stuck_seconds(), 120);
    assert_eq!(values.routed_lookahead(), 6);
    for name in COUNTS {
        assert_eq!(values.source(name), "default", "{name}");
    }
}

const COUNTS: [&str; 6] = [
    EXPERT_RING_SLOTS,
    EXPERT_READERS,
    PROMPT_READERS,
    PACKED_MATMUL_MAX_ROWS,
    ROUTED_STUCK_SECONDS,
    ROUTED_LOOKAHEAD,
];

#[test]
fn the_variables_set_the_counts_with_their_present_names_and_meaning() {
    let values = TunedValues::from_variables(&variables(&[
        ("MAGNETAR_CUDA_EXPERT_RING", " 8 "),
        ("MAGNETAR_CUDA_EXPERT_READERS", "0"),
        ("MAGNETAR_CUDA_PROMPT_READERS", "4"),
        ("MAGNETAR_CUDA_PACKED_MATMUL_MAX_ROWS", "128"),
        ("MAGNETAR_CUDA_ROUTED_STUCK_SECONDS", "30"),
        ("MAGNETAR_CUDA_ROUTED_LOOKAHEAD", "0"),
    ]));
    assert_eq!(values.expert_ring_slots(), 8);
    assert_eq!(values.expert_readers(), Some(0));
    assert_eq!(values.prompt_readers(), 4);
    assert_eq!(values.packed_matmul_max_rows(), 128);
    assert_eq!(values.routed_stuck_seconds(), 30);
    assert_eq!(values.routed_lookahead(), 0);
    assert_eq!(
        values.source(EXPERT_RING_SLOTS),
        "MAGNETAR_CUDA_EXPERT_RING"
    );
    assert_eq!(
        values.source(ROUTED_LOOKAHEAD),
        "MAGNETAR_CUDA_ROUTED_LOOKAHEAD"
    );
    // A blank variable is unset, as the readers took it before.
    let blank = TunedValues::from_variables(&variables(&[("MAGNETAR_CUDA_PROMPT_READERS", " ")]));
    assert_eq!(blank.prompt_readers(), 16);
    assert_eq!(blank.source(PROMPT_READERS), "default");
}

#[test]
fn an_unreadable_count_variable_is_the_default_and_says_so_without_touching_the_others() {
    let values = TunedValues::from_variables(&variables(&[
        ("MAGNETAR_CUDA_EXPERT_RING", "many"),
        ("MAGNETAR_CUDA_EXPERT_READERS", "-1"),
        ("MAGNETAR_CUDA_PROMPT_READERS", "4.5"),
        ("MAGNETAR_CUDA_PACKED_MATMUL_MAX_ROWS", "rows"),
        ("MAGNETAR_CUDA_ROUTED_STUCK_SECONDS", "soon"),
        ("MAGNETAR_CUDA_ROUTED_LOOKAHEAD", "6 layers"),
    ]));
    assert_eq!(values.expert_ring_slots(), 64);
    assert_eq!(values.expert_readers(), None);
    assert_eq!(values.prompt_readers(), 16);
    assert_eq!(values.packed_matmul_max_rows(), 64);
    assert_eq!(values.routed_stuck_seconds(), 120);
    assert_eq!(values.routed_lookahead(), 6);
    for (name, variable) in [
        (EXPERT_RING_SLOTS, "MAGNETAR_CUDA_EXPERT_RING"),
        (EXPERT_READERS, "MAGNETAR_CUDA_EXPERT_READERS"),
        (PROMPT_READERS, "MAGNETAR_CUDA_PROMPT_READERS"),
        (
            PACKED_MATMUL_MAX_ROWS,
            "MAGNETAR_CUDA_PACKED_MATMUL_MAX_ROWS",
        ),
        (ROUTED_STUCK_SECONDS, "MAGNETAR_CUDA_ROUTED_STUCK_SECONDS"),
        (ROUTED_LOOKAHEAD, "MAGNETAR_CUDA_ROUTED_LOOKAHEAD"),
    ] {
        assert_eq!(
            values.source(name),
            format!("default, {variable} unreadable")
        );
    }
    // One unreadable variable leaves the others as they are set.
    let one = TunedValues::from_variables(&variables(&[
        ("MAGNETAR_CUDA_EXPERT_RING", "many"),
        ("MAGNETAR_CUDA_ROUTED_LOOKAHEAD", "3"),
    ]));
    assert_eq!(one.routed_lookahead(), 3);
    assert_eq!(
        one.source(ROUTED_LOOKAHEAD),
        "MAGNETAR_CUDA_ROUTED_LOOKAHEAD"
    );
}

#[test]
fn the_runtime_refuses_at_load_an_unreadable_count_text() {
    let unreadable = variables(&[("MAGNETAR_CUDA_PROMPT_READERS", "lots")]);
    let refused = ProviderTuning::resolve("cuda", &declarations(), &BTreeMap::new(), &unreadable)
        .expect_err("P4 refuses a text that is not a count");
    assert_eq!(refused.name, PROMPT_READERS);
    assert_eq!(refused.source, "MAGNETAR_CUDA_PROMPT_READERS");
    assert_eq!(refused.text, "lots");
    assert!(refused.reason.contains("a count of threads"), "{refused}");
}

#[test]
fn the_consumers_map_zero_as_they_always_did() {
    use crate::kernels::{packed_rows_for, prompt_readers_for};
    assert_eq!(prompt_readers_for(0), 16);
    assert_eq!(prompt_readers_for(5), 5);
    assert_eq!(packed_rows_for(0), 64);
    assert_eq!(packed_rows_for(200), 200);
}

#[test]
fn the_variables_set_the_sizes_with_their_present_names_and_meaning() {
    let values = TunedValues::from_variables(&variables(&[
        ("MAGNETAR_CUDA_EXPERT_CACHE_BYTES", "6442450944"),
        ("MAGNETAR_CUDA_EXPERT_HOST_TIER_MIB", " 512 "),
    ]));
    assert_eq!(values.expert_cache_bytes(), Some(6 << 30));
    assert_eq!(values.expert_host_tier_mib(), 512);
    assert_eq!(
        values.source(EXPERT_CACHE_BYTES),
        "MAGNETAR_CUDA_EXPERT_CACHE_BYTES"
    );
    assert_eq!(
        values.source(EXPERT_HOST_TIER_MIB),
        "MAGNETAR_CUDA_EXPERT_HOST_TIER_MIB"
    );
    // A blank variable is unset, as the readers took it before.
    let blank =
        TunedValues::from_variables(&variables(&[("MAGNETAR_CUDA_EXPERT_HOST_TIER_MIB", "  ")]));
    assert_eq!(blank.expert_host_tier_mib(), 0);
    assert_eq!(blank.source(EXPERT_HOST_TIER_MIB), "default");
}

#[test]
fn without_the_runtime_an_unreadable_variable_is_the_default_and_says_so() {
    let values = TunedValues::from_variables(&variables(&[
        ("MAGNETAR_CUDA_EXPERT_CACHE_BYTES", "six gigabytes"),
        // Beyond what shifts to bytes: the tier was never asked for that much.
        ("MAGNETAR_CUDA_EXPERT_HOST_TIER_MIB", "18446744073709551615"),
    ]));
    assert_eq!(values.expert_cache_bytes(), None);
    assert_eq!(values.expert_host_tier_mib(), 0);
    assert_eq!(
        values.source(EXPERT_CACHE_BYTES),
        "default, MAGNETAR_CUDA_EXPERT_CACHE_BYTES unreadable"
    );
    assert_eq!(
        values.source(EXPERT_HOST_TIER_MIB),
        "default, MAGNETAR_CUDA_EXPERT_HOST_TIER_MIB unreadable"
    );
    // One unreadable variable leaves the others as they are set.
    let one = TunedValues::from_variables(&variables(&[
        ("MAGNETAR_CUDA_EXPERT_CACHE_BYTES", "six gigabytes"),
        ("MAGNETAR_CUDA_EXPERT_HOST_TIER_MIB", "256"),
    ]));
    assert_eq!(one.expert_host_tier_mib(), 256);
}

#[test]
fn the_runtime_refuses_at_load_what_the_environment_alone_left_to_the_default() {
    let unreadable = variables(&[("MAGNETAR_CUDA_EXPERT_CACHE_BYTES", "six gigabytes")]);
    let refused = ProviderTuning::resolve("cuda", &declarations(), &BTreeMap::new(), &unreadable)
        .expect_err("P4 refuses a text that is not a size");
    assert_eq!(refused.name, EXPERT_CACHE_BYTES);
    assert_eq!(refused.source, "MAGNETAR_CUDA_EXPERT_CACHE_BYTES");
    assert_eq!(refused.text, "six gigabytes");
    assert!(refused.reason.contains("a size in bytes"), "{refused}");
}

#[test]
fn the_runtimes_values_come_with_their_sources_and_the_configuration_comes_first() {
    let configured = BTreeMap::from([(
        EXPERT_HOST_TIER_MIB.to_owned(),
        ProviderTuningValue::Integer(1024),
    )]);
    let tuning = ProviderTuning::resolve(
        "cuda",
        &declarations(),
        &configured,
        &variables(&[
            ("MAGNETAR_CUDA_EXPERT_HOST_TIER_MIB", "256"),
            ("MAGNETAR_CUDA_EXPERT_CACHE_BYTES", "1073741824"),
        ]),
    )
    .expect("both values are in bounds");
    let values = TunedValues::from_runtime(&tuning);
    assert_eq!(values.expert_host_tier_mib(), 1024);
    assert_eq!(values.source(EXPERT_HOST_TIER_MIB), "configuration");
    assert_eq!(values.expert_cache_bytes(), Some(1 << 30));
    assert_eq!(
        values.line(),
        "cuda tuning: expert_cache_bytes 1073741824 bytes (MAGNETAR_CUDA_EXPERT_CACHE_BYTES), \
         expert_host_tier_mib 1024 MiB (configuration), expert_ring_slots 64 (default), \
         expert_readers adaptive (default), prompt_readers 16 (default), \
         packed_matmul_max_rows 64 (default), routed_stuck_seconds 120 (default), \
         routed_lookahead 6 (default)"
    );
}
