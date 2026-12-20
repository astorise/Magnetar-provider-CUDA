//! Preflight for staged CUDA images. This module has no driver calls and
//! cannot authorize a load. Trust, qualification and launch checks are separate.

use magnetar_kernel::kernel_artifact_manifest::{
    KernelArtifactFormat, KernelBlobDigest, KernelBlobRole, KernelManifestArtifact,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CubinError {
    UnsupportedFormat,
    IncompatibleTarget,
    BlobMismatch,
}

/// Check the declared target against the selected context's compute
/// capability and the staged bytes against the manifest. No PTX fallback.
pub fn check_staged_cubin(
    artifact: &KernelManifestArtifact,
    bytes: &[u8],
    (major, minor): (i32, i32),
) -> Result<(), CubinError> {
    let blob = &artifact.blob;
    if blob.role.as_str() != KernelBlobRole::COMPILED_KERNEL
        || blob.format != KernelArtifactFormat::new("nvidia", "cubin")
    {
        return Err(CubinError::UnsupportedFormat);
    }
    if major <= 0
        || !(0..=9).contains(&minor)
        || artifact.target.architecture.as_deref() != Some(format!("sm_{major}{minor}").as_str())
    {
        return Err(CubinError::IncompatibleTarget);
    }
    if bytes.is_empty()
        || blob.size != bytes.len() as u64
        || blob.digest != KernelBlobDigest::of_bytes(bytes)
    {
        return Err(CubinError::BlobMismatch);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnetar_kernel::kernel_artifact_manifest::KernelBlobDescriptor;

    #[test]
    fn preflight_checks_exact_target_format_and_content_without_loading() {
        // This is a digest fixture, never an executable image.
        let bytes = b"fixture";
        let mut artifact = KernelManifestArtifact::new(KernelBlobDescriptor::new(
            KernelBlobRole::new(KernelBlobRole::COMPILED_KERNEL),
            KernelArtifactFormat::new("nvidia", "cubin"),
            KernelBlobDigest::of_bytes(bytes),
            bytes.len() as u64,
        ));
        let check = |a: &KernelManifestArtifact| check_staged_cubin(a, bytes, (8, 6));
        assert_eq!(check(&artifact), Err(CubinError::IncompatibleTarget));
        artifact.target.architecture = Some("sm_90".into());
        assert_eq!(check(&artifact), Err(CubinError::IncompatibleTarget));
        artifact.target.architecture = Some("sm_86".into());
        assert_eq!(check(&artifact), Ok(()));
        assert_eq!(
            check_staged_cubin(&artifact, b"changed", (8, 6)),
            Err(CubinError::BlobMismatch)
        );
        artifact.blob.size += 1;
        assert_eq!(check(&artifact), Err(CubinError::BlobMismatch));
        artifact.blob.format = KernelArtifactFormat::new("nvidia", "ptx");
        assert_eq!(check(&artifact), Err(CubinError::UnsupportedFormat));
    }
}
