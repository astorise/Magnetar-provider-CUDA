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
         expert_host_tier_mib 0 MiB (default)"
    );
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
         expert_host_tier_mib 1024 MiB (configuration)"
    );
}
