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

/// `e_machine` of a CUDA ELF image.
const EM_CUDA: u16 = 190;

/// Refuses anything but a complete 64-bit little-endian CUDA ELF image.
///
/// `cuModuleLoadData` also accepts PTX text and fat binaries and would
/// compile them, and it takes no length: it follows the image's own headers.
/// So the format is checked, and every table and section the headers name
/// must lie inside `bytes`, before the driver sees them.
pub fn check_cubin_image(bytes: &[u8]) -> Result<(), &'static str> {
    const HEADER: usize = 64;
    const SECTION: u64 = 64;
    const SEGMENT: u64 = 56;
    const NOBITS: u64 = 8;
    if bytes.len() < HEADER || !bytes.starts_with(b"\x7fELF") {
        return Err("not an ELF image");
    }
    if bytes[4] != 2 || bytes[5] != 1 {
        return Err("not a 64-bit little-endian ELF image");
    }
    // Little-endian field of `width` bytes, `None` past the end.
    let field = |offset: u64, width: usize| -> Option<u64> {
        let start = usize::try_from(offset).ok()?;
        let field = bytes.get(start..start.checked_add(width)?)?;
        Some(field.iter().rev().fold(0, |v, &b| (v << 8) | u64::from(b)))
    };
    let inside = |offset: u64, size: u64| {
        offset
            .checked_add(size)
            .is_some_and(|end| end <= bytes.len() as u64)
    };
    let header = |offset, width| field(offset, width).ok_or("truncated ELF header");
    if header(18, 2)? != u64::from(EM_CUDA) {
        return Err("not an ELF image for the CUDA machine");
    }
    let (segments, sections) = (header(32, 8)?, header(40, 8)?);
    let (segment_size, segment_count) = (header(54, 2)?, header(56, 2)?);
    let (section_size, section_count) = (header(58, 2)?, header(60, 2)?);
    if section_count == 0 || section_size != SECTION || !inside(sections, section_count * SECTION) {
        return Err("truncated or malformed ELF section table");
    }
    if segment_count != 0 && (segment_size != SEGMENT || !inside(segments, segment_count * SEGMENT))
    {
        return Err("truncated or malformed ELF program table");
    }
    // The tables are inside `bytes`, so the fields read below exist.
    for index in 0..section_count {
        let at = sections + index * SECTION;
        let (kind, offset, size) = (field(at + 4, 4), field(at + 24, 8), field(at + 32, 8));
        let (Some(kind), Some(offset), Some(size)) = (kind, offset, size) else {
            return Err("truncated ELF section table");
        };
        if kind != NOBITS && !inside(offset, size) {
            return Err("an ELF section lies outside the image");
        }
    }
    for index in 0..segment_count {
        let at = segments + index * SEGMENT;
        let (Some(offset), Some(size)) = (field(at + 8, 8), field(at + 32, 8)) else {
            return Err("truncated ELF program table");
        };
        if !inside(offset, size) {
            return Err("an ELF segment lies outside the image");
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use magnetar_kernel::kernel_artifact_manifest::KernelBlobDescriptor;

    /// A header-only CUDA ELF with one empty section: enough for the
    /// preflight, never an executable image.
    pub(crate) fn elf_fixture() -> Vec<u8> {
        let mut image = vec![0u8; 128];
        image[..6].copy_from_slice(b"\x7fELF\x02\x01");
        image[18..20].copy_from_slice(&EM_CUDA.to_le_bytes());
        image[40..48].copy_from_slice(&64u64.to_le_bytes());
        image[58..60].copy_from_slice(&64u16.to_le_bytes());
        image[60..62].copy_from_slice(&1u16.to_le_bytes());
        image
    }

    #[test]
    fn only_a_complete_cuda_elf_passes_the_image_check() {
        let image = elf_fixture();
        assert_eq!(check_cubin_image(&image), Ok(()));
        for text in [
            &b""[..],
            b"//\n.version 8.0\n.target sm_86\n.address_size 64\n",
            // The fat binary wrapper's and container's magic numbers.
            &[0x62, 0x43, 0x46, 0xb1, 1, 0, 0, 0],
            &[0x50, 0xed, 0x55, 0xba, 1, 0, 16, 0],
        ] {
            assert!(check_cubin_image(text).is_err(), "{text:?}");
            // Long enough to reach past the length check.
            let mut padded = text.to_vec();
            padded.resize(256, b' ');
            assert!(check_cubin_image(&padded).is_err(), "{text:?}");
        }
        for length in [4, 63, 64, 127] {
            assert!(check_cubin_image(&image[..length]).is_err(), "{length}");
        }
        let broken = |at: usize, value: u8| {
            let mut image = elf_fixture();
            image[at] = value;
            check_cubin_image(&image)
        };
        // 32-bit, big-endian, x86-64.
        assert!(broken(4, 1).is_err());
        assert!(broken(5, 2).is_err());
        assert!(broken(18, 62).is_err());
        // A section whose bytes end past the image, and one that wraps.
        assert_eq!(
            broken(64 + 32, 129),
            Err("an ELF section lies outside the image")
        );
        let mut wraps = elf_fixture();
        wraps[64 + 24..64 + 32].copy_from_slice(&u64::MAX.to_le_bytes());
        wraps[64 + 32] = 2;
        assert!(check_cubin_image(&wraps).is_err());
        // No section table, a program table past the end.
        assert!(broken(60, 0).is_err());
        assert!(broken(56, 1).is_err());
    }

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
