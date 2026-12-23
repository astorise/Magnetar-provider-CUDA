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
         routed_lookahead 6 (default), expert_lookahead adaptive (default), \
         expert_tensor_cores by launch size (default), expert_preload off (default), \
         int8_projections off (default), hits_first off (default), routed_decode off (default), expert_priors off (default)"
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
         routed_lookahead 6 (default), expert_lookahead adaptive (default), \
         expert_tensor_cores by launch size (default), expert_preload off (default), \
         int8_projections off (default), hits_first off (default), routed_decode off (default), expert_priors off (default)"
    );
}

const SWITCHES: [(&str, &str); 5] = [
    (EXPERT_PRELOAD, "MAGNETAR_CUDA_EXPERT_PRELOAD"),
    (INT8_PROJECTIONS, "MAGNETAR_CUDA_INT8_PROJECTIONS"),
    (HITS_FIRST, "MAGNETAR_CUDA_HITS_FIRST"),
    (ROUTED_DECODE, "MAGNETAR_CUDA_ROUTED_DECODE"),
    (EXPERT_PRIORS, "MAGNETAR_CUDA_EXPERT_PRIORS"),
];

#[test]
fn with_nothing_set_the_modes_and_switches_are_todays_defaults() {
    let values = TunedValues::from_variables(&variables(&[]));
    assert_eq!(values.expert_lookahead(), "adaptive");
    assert_eq!(values.expert_tensor_cores(), None);
    assert!(!values.expert_preload());
    assert!(!values.int8_projections());
    assert!(!values.hits_first());
    assert!(!values.routed_decode());
    assert!(!values.expert_priors());
    for name in [EXPERT_LOOKAHEAD, EXPERT_TENSOR_CORES] {
        assert_eq!(values.source(name), "default", "{name}");
    }
    for (name, _) in SWITCHES {
        assert_eq!(values.source(name), "default", "{name}");
    }
}

#[test]
fn the_variables_set_the_modes_and_switches_with_their_present_names_and_meaning() {
    let values = TunedValues::from_variables(&variables(&[
        ("MAGNETAR_CUDA_EXPERT_LOOKAHEAD", "ALWAYS"),
        ("MAGNETAR_CUDA_EXPERT_TENSOR_CORES", "1x2"),
        ("MAGNETAR_CUDA_EXPERT_PRELOAD", " 1 "),
        ("MAGNETAR_CUDA_INT8_PROJECTIONS", "1"),
        ("MAGNETAR_CUDA_HITS_FIRST", "1"),
        ("MAGNETAR_CUDA_ROUTED_DECODE", "1"),
        ("MAGNETAR_CUDA_EXPERT_PRIORS", "1"),
    ]));
    // A mode comes back in its declared spelling, whatever the case of the text.
    assert_eq!(values.expert_lookahead(), "always");
    assert_eq!(values.expert_tensor_cores(), Some("1x2"));
    assert!(values.expert_preload());
    assert!(values.int8_projections());
    assert!(values.hits_first());
    assert!(values.routed_decode());
    assert!(values.expert_priors());
    assert_eq!(
        values.source(EXPERT_LOOKAHEAD),
        "MAGNETAR_CUDA_EXPERT_LOOKAHEAD"
    );
    assert_eq!(
        values.source(EXPERT_TENSOR_CORES),
        "MAGNETAR_CUDA_EXPERT_TENSOR_CORES"
    );
    for (name, variable) in SWITCHES {
        assert_eq!(values.source(name), variable);
    }
    assert!(
        values.line().ends_with(
            "expert_lookahead always (MAGNETAR_CUDA_EXPERT_LOOKAHEAD), \
             expert_tensor_cores 1x2 (MAGNETAR_CUDA_EXPERT_TENSOR_CORES), \
             expert_preload on (MAGNETAR_CUDA_EXPERT_PRELOAD), \
             int8_projections on (MAGNETAR_CUDA_INT8_PROJECTIONS), \
             hits_first on (MAGNETAR_CUDA_HITS_FIRST), \
             routed_decode on (MAGNETAR_CUDA_ROUTED_DECODE), \
             expert_priors on (MAGNETAR_CUDA_EXPERT_PRIORS)"
        ),
        "{}",
        values.line()
    );
    // Zero is a tile's own text, and a switch set to 0 is off.
    let off = TunedValues::from_variables(&variables(&[
        ("MAGNETAR_CUDA_EXPERT_TENSOR_CORES", "0"),
        ("MAGNETAR_CUDA_HITS_FIRST", "0"),
    ]));
    assert_eq!(off.expert_tensor_cores(), Some("0"));
    assert!(!off.hits_first());
    // The accepted difference: a padded or differently-cased text that names a value reads as it.
    let padded = TunedValues::from_variables(&variables(&[
        ("MAGNETAR_CUDA_EXPERT_TENSOR_CORES", "1X2"),
        ("MAGNETAR_CUDA_ROUTED_DECODE", " 1"),
    ]));
    assert_eq!(padded.expert_tensor_cores(), Some("1x2"));
    assert!(padded.routed_decode());
    // A blank variable is unset, as the readers took it before.
    let blank = TunedValues::from_variables(&variables(&[
        ("MAGNETAR_CUDA_EXPERT_LOOKAHEAD", " "),
        ("MAGNETAR_CUDA_EXPERT_TENSOR_CORES", ""),
        ("MAGNETAR_CUDA_INT8_PROJECTIONS", "  "),
    ]));
    assert_eq!(blank.expert_lookahead(), "adaptive");
    assert_eq!(blank.expert_tensor_cores(), None);
    assert!(!blank.int8_projections());
    assert_eq!(blank.source(EXPERT_LOOKAHEAD), "default");
    assert_eq!(blank.source(INT8_PROJECTIONS), "default");
}

#[test]
fn an_unreadable_mode_or_switch_variable_is_the_default_and_says_so_without_touching_the_others() {
    let values = TunedValues::from_variables(&variables(&[
        ("MAGNETAR_CUDA_EXPERT_LOOKAHEAD", "sometimes"),
        ("MAGNETAR_CUDA_EXPERT_TENSOR_CORES", "4x4"),
        ("MAGNETAR_CUDA_EXPERT_PRELOAD", "yes"),
        ("MAGNETAR_CUDA_INT8_PROJECTIONS", "true"),
        ("MAGNETAR_CUDA_HITS_FIRST", "on"),
        ("MAGNETAR_CUDA_ROUTED_DECODE", "2"),
        ("MAGNETAR_CUDA_EXPERT_PRIORS", "true"),
    ]));
    assert_eq!(values.expert_lookahead(), "adaptive");
    assert_eq!(values.expert_tensor_cores(), None);
    assert!(!values.expert_preload());
    assert!(!values.int8_projections());
    assert!(!values.hits_first());
    assert!(!values.routed_decode());
    assert!(!values.expert_priors());
    for (name, variable) in [
        (EXPERT_LOOKAHEAD, "MAGNETAR_CUDA_EXPERT_LOOKAHEAD"),
        (EXPERT_TENSOR_CORES, "MAGNETAR_CUDA_EXPERT_TENSOR_CORES"),
        (EXPERT_PRELOAD, "MAGNETAR_CUDA_EXPERT_PRELOAD"),
        (INT8_PROJECTIONS, "MAGNETAR_CUDA_INT8_PROJECTIONS"),
        (HITS_FIRST, "MAGNETAR_CUDA_HITS_FIRST"),
        (ROUTED_DECODE, "MAGNETAR_CUDA_ROUTED_DECODE"),
        (EXPERT_PRIORS, "MAGNETAR_CUDA_EXPERT_PRIORS"),
    ] {
        assert_eq!(
            values.source(name),
            format!("default, {variable} unreadable"),
            "{name}"
        );
    }
    // One unreadable variable leaves the others as they are set.
    let one = TunedValues::from_variables(&variables(&[
        ("MAGNETAR_CUDA_EXPERT_PRELOAD", "yes"),
        ("MAGNETAR_CUDA_HITS_FIRST", "1"),
        ("MAGNETAR_CUDA_EXPERT_LOOKAHEAD", "off"),
    ]));
    assert!(one.hits_first());
    assert_eq!(one.source(HITS_FIRST), "MAGNETAR_CUDA_HITS_FIRST");
    assert_eq!(one.expert_lookahead(), "off");
    assert!(!one.expert_preload());
}

#[test]
fn the_runtime_refuses_at_load_an_unreadable_switch_text() {
    let unreadable = variables(&[("MAGNETAR_CUDA_EXPERT_PRELOAD", "yes")]);
    let refused = ProviderTuning::resolve("cuda", &declarations(), &BTreeMap::new(), &unreadable)
        .expect_err("P4 refuses a text that is not a switch");
    assert_eq!(refused.name, EXPERT_PRELOAD);
    assert_eq!(refused.source, "MAGNETAR_CUDA_EXPERT_PRELOAD");
    assert_eq!(refused.text, "yes");
    assert!(refused.reason.contains("a switch"), "{refused}");
    assert!(
        refused.to_string().contains("expert_preload")
            && refused.to_string().contains("MAGNETAR_CUDA_EXPERT_PRELOAD"),
        "{refused}"
    );
}

#[test]
fn the_runtime_refuses_at_load_an_unreadable_mode_text() {
    let unreadable = variables(&[("MAGNETAR_CUDA_EXPERT_TENSOR_CORES", "4x4")]);
    let refused = ProviderTuning::resolve("cuda", &declarations(), &BTreeMap::new(), &unreadable)
        .expect_err("P4 refuses a text that is not one of the modes");
    assert_eq!(refused.name, EXPERT_TENSOR_CORES);
    assert_eq!(refused.source, "MAGNETAR_CUDA_EXPERT_TENSOR_CORES");
    assert!(refused.reason.contains("0, 1x1, 1x2, 2x2"), "{refused}");
}
