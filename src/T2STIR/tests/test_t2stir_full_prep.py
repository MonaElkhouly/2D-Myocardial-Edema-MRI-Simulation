"""Standalone multi-tissue validation of the complete T2STIR preparation."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.T2STIR import (  # noqa: E402
    DEFAULT_PHANTOM_PARTICLES_PATH,
    LABEL_EDEMA,
    LABEL_FAT,
    LABEL_LV_BLOOD,
    LABEL_NORMAL_MYO,
    analytical_mz_after_ti,
    load_phantom_particles,
    run_t2stir_preparation,
    sample_phantom_particles,
)


particles = load_phantom_particles(DEFAULT_PHANTOM_PARTICLES_PATH)
subset = sample_phantom_particles(
    particles,
    labels=(LABEL_LV_BLOOD, LABEL_NORMAL_MYO, LABEL_EDEMA, LABEL_FAT),
    max_per_tissue=512,
    seed=2026,
)

t2stir = run_t2stir_preparation(
    particles=subset,
    te_prep_ms=60.0,
    wait_ms=None,
    mode="T2STIR",
    include_spoiler=True,
    compact_delays=True,
    batch_size=512,
)
t2p = run_t2stir_preparation(
    particles=subset,
    te_prep_ms=60.0,
    wait_ms=0.0,
    mode="T2p",
    include_spoiler=True,
    compact_delays=True,
    batch_size=512,
)

records = {}
print("Full preparation comparison:")
print(
    f"{'Mode':<9} {'Tissue':<14} {'sim Mz mean':>13} "
    f"{'|mean Mz|':>12} {'|mean M_plus|':>15} {'Eq. ref Mz':>12}"
)
for mode, result, ti_ms in (
    ("T2STIR", t2stir, t2stir.waveforms.wait_duration_ms),
    ("T2p", t2p, 0.0),
):
    records[mode] = {}
    for label, name in (
        (LABEL_LV_BLOOD, "lv_blood"),
        (LABEL_NORMAL_MYO, "normal_myo"),
        (LABEL_EDEMA, "edema"),
        (LABEL_FAT, "fat"),
    ):
        stats = result.tissue_stats[name]
        tissue_mask = subset["tissue_labels"] == label
        t1_ms = float(np.mean(subset["T1"][tissue_mask]))
        t2_ms = float(np.mean(subset["T2"][tissue_mask]))
        expected = analytical_mz_after_ti(
            te_prep_ms=60.0,
            ti_ms=ti_ms,
            t1_ms=t1_ms,
            t2_ms=t2_ms,
            mode=mode,
        )
        records[mode][name] = stats
        print(
            f"{mode:<9} {name:<14} {stats.mz_mean:13.6f} "
            f"{abs(stats.mz_mean):12.6f} {stats.mean_mxy_vec_mag:15.6f} "
            f"{expected:12.6f}"
        )

checks: list[tuple[str, bool]] = []
for mode, result in (("T2STIR", t2stir), ("T2p", t2p)):
    coherent_pass = all(
        result.tissue_stats[name].mean_mxy_vec_mag < 0.02
        for name in ("lv_blood", "normal_myo", "edema", "fat")
    )
    checks.append((f"{mode} transverse spoiling for each tissue", coherent_pass))

fat_pass = abs(records["T2STIR"]["fat"].mz_mean) < 0.06
checks.append(("T2STIR fat suppression", fat_pass))
edema_pass = abs(records["T2STIR"]["edema"].mz_mean) > abs(
    records["T2STIR"]["normal_myo"].mz_mean
)
checks.append(("T2STIR edema magnitude exceeds normal myocardium", edema_pass))

t2stir_ratio = abs(records["T2STIR"]["edema"].mz_mean) / max(
    abs(records["T2STIR"]["normal_myo"].mz_mean), 1e-12
)
t2p_ratio = abs(records["T2p"]["edema"].mz_mean) / max(
    abs(records["T2p"]["normal_myo"].mz_mean), 1e-12
)
contrast_pass = t2stir_ratio > t2p_ratio
checks.append(("T2STIR edema/normal contrast exceeds T2p", contrast_pass))

print(f"\nContrast ratios: T2STIR={t2stir_ratio:.4f}, T2p={t2p_ratio:.4f}")
print("\n========== FULL PREPARATION CHECKS ==========")
for name, passed in checks:
    print(f"{name}: {'PASS' if passed else 'FAIL'}")
assert all(passed for _, passed in checks), "Full T2STIR validation failed."
print("PASS: all full T2STIR preparation checks")
