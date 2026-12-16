"""Plot the optimized T2STIR preparation, bSSFP readout, and k-space."""

import json
from pathlib import Path
import sys

import matplotlib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.T2STIR.sequence import build_t2stir_waveforms  # noqa: E402


CONFIG_PATH = PROJECT_ROOT / "results" / "data" / "optimized_configuration.json"
OUTPUT_PATH = PROJECT_ROOT / "results" / "figures" / "optimized_sequence.png"


def save_optimized_sequence_figure(
    config_path: str | Path = CONFIG_PATH,
    output_path: str | Path = OUTPUT_PATH,
) -> Path:
    """Save preparation waveforms, acquired k-space, and full sequence timing."""
    config_file = Path(config_path)
    if not config_file.is_file():
        raise FileNotFoundError(f"Could not find optimized configuration: {config_file}")
    with config_file.open(encoding="utf-8") as source:
        optimized = json.load(source)

    te_prep_ms = float(optimized["te_prep_ms"])
    ti_fill_ms = float(optimized["ti_fill_ms"])
    readout_config = optimized["readout"]
    n_lfa_pulses = int(readout_config["n_lfa_pulses"])
    n_lines_before_center = int(readout_config["n_lines_before_center"])
    n_phase_encode_lines = int(readout_config["n_phase_encode_lines"])
    tr_ms = float(readout_config["tr_ms"])
    te_ms = float(readout_config["te_ms"])
    result_path = PROJECT_ROOT / optimized["grid_results"][0]["result_file"]
    for row in optimized["grid_results"]:
        if float(row["te_prep_ms"]) == te_prep_ms:
            result_path = PROJECT_ROOT / row["result_file"]
            break
    if not result_path.is_file():
        raise FileNotFoundError(f"Could not find optimized readout result: {result_path}")

    with np.load(result_path) as data:
        kspace = np.asarray(data["kspace"])
        kx = np.asarray(data["kx_cycles_per_m"])
        ky = np.asarray(data["ky_cycles_per_m"])
        result_te_prep_ms = float(data["te_prep_ms"])
        result_wait_ms = float(data["wait_duration_ms"])
        result_center_time_ms = float(data["center_sample_time_ms"])
    if not np.isclose(result_te_prep_ms, te_prep_ms):
        raise ValueError("Optimized configuration and readout TEprep do not match.")
    if not np.isclose(result_wait_ms, ti_fill_ms):
        raise ValueError("Optimized configuration and readout TI_fill do not match.")
    if kspace.shape != (n_phase_encode_lines, kx.size) or ky.size != n_phase_encode_lines:
        raise ValueError("Saved k-space dimensions do not match optimized readout settings.")

    preparation = build_t2stir_waveforms(
        te_prep_ms=te_prep_ms,
        wait_ms=0.0,
        mode="T2STIR",
        include_spoiler=True,
        r_lfa=n_lfa_pulses,
        n_lines_before_center=n_lines_before_center,
        tr_bssfp_ms=tr_ms,
    )
    spoiler_end_ms = preparation.stage_boundaries_ms["spoiler"][1]
    prep_end_ms = spoiler_end_ms
    wait_end_ms = prep_end_ms + ti_fill_ms
    lfa_end_ms = wait_end_ms + n_lfa_pulses * tr_ms
    sequence_end_ms = lfa_end_ms + n_phase_encode_lines * tr_ms
    center_time_ms = prep_end_ms + result_center_time_ms

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(15, 9), constrained_layout=True)
    axes = figure.subplot_mosaic("AAB;CCC")

    preparation_axis = axes["A"]
    prep_sample_times = preparation.time_grid_ms[:-1]
    prep_limit_ms = spoiler_end_ms
    prep_mask = prep_sample_times <= prep_limit_ms
    preparation_axis.step(
        prep_sample_times[prep_mask],
        preparation.b1_amp_envelope_mt[prep_mask],
        where="post",
        color="navy",
        linewidth=0.8,
        label="RF B1 envelope",
    )
    preparation_axis.set_title(f"Optimized T2STIR preparation (TEprep={te_prep_ms:g} ms)")
    preparation_axis.set_xlabel("Time from preparation start (ms)")
    preparation_axis.set_ylabel("RF amplitude (mT)", color="navy")
    preparation_axis.tick_params(axis="y", labelcolor="navy")
    preparation_axis.set_xlim(0.0, prep_limit_ms)
    preparation_axis.grid(axis="x", alpha=0.25)
    gradient_axis = preparation_axis.twinx()
    gradient_axis.plot(
        preparation.time_grid_ms,
        preparation.gradient_waveforms_mt_m[0, :, 0],
        color="darkorange",
        linewidth=1.0,
        label="Gx",
    )
    gradient_axis.set_ylabel("Gx (mT/m)", color="darkorange")
    gradient_axis.tick_params(axis="y", labelcolor="darkorange")
    rf_handle, rf_label = preparation_axis.get_legend_handles_labels()
    gradient_handle, gradient_label = gradient_axis.get_legend_handles_labels()
    preparation_axis.legend(
        rf_handle + gradient_handle,
        rf_label + gradient_label,
        loc="upper right",
        fontsize=8,
    )

    kspace_axis = axes["B"]
    kspace_axis.imshow(
        np.log10(np.abs(kspace) + 1e-8),
        origin="lower",
        aspect="auto",
        extent=(kx[0], kx[-1], ky[0], ky[-1]),
        cmap="magma",
    )
    kspace_axis.axhline(ky[n_lines_before_center], color="cyan", linewidth=0.8)
    kspace_axis.axvline(kx[kx.size // 2], color="cyan", linewidth=0.8)
    kspace_axis.set_title("Acquired log10 |k-space|")
    kspace_axis.set_xlabel("kx (cycles/m)")
    kspace_axis.set_ylabel("ky (cycles/m)")

    sequence_axis = axes["C"]
    stage_intervals = (
        (0.0, te_prep_ms, "mBIR-4", "royalblue"),
        (te_prep_ms, spoiler_end_ms, "Spoiler", "darkorange"),
        (spoiler_end_ms, wait_end_ms, "TI_fill", "lightgray"),
        (wait_end_ms, lfa_end_ms, "LFA", "seagreen"),
        (lfa_end_ms, sequence_end_ms, "bSSFP readout", "slateblue"),
    )
    for start_ms, end_ms, label, color in stage_intervals:
        sequence_axis.broken_barh(
            [(start_ms, end_ms - start_ms)],
            (2.5, 2.0),
            facecolors=color,
            label=label,
        )
    line_centers = lfa_end_ms + np.arange(n_phase_encode_lines) * tr_ms + te_ms
    sequence_axis.scatter(
        line_centers,
        np.full(n_phase_encode_lines, 0.8),
        marker="|",
        color="black",
        s=38,
        label="Readout ADC lines",
        zorder=3,
    )
    sequence_axis.scatter(
        [center_time_ms],
        [0.8],
        marker="*",
        color="crimson",
        s=150,
        label="K-space center ADC",
        zorder=4,
    )
    sequence_axis.set_yticks((0.8, 3.5), ("ADC samples", "Sequence stages"))
    sequence_axis.set_ylim(0.0, 5.2)
    sequence_axis.set_xlim(0.0, sequence_end_ms)
    sequence_axis.set_xlabel("Time from T2STIR preparation start (ms)")
    sequence_axis.set_title(
        f"Full sequence timing: TI_fill={ti_fill_ms:.2f} ms, "
        f"center ADC at {center_time_ms:.2f} ms"
    )
    sequence_axis.grid(axis="x", alpha=0.25)
    sequence_axis.legend(
        handles=[
            Patch(facecolor=color, label=label)
            for _, _, label, color in stage_intervals
        ]
        + [
            Line2D(
                [0], [0], marker="|", color="black", linestyle="None",
                label="Readout ADC lines",
            ),
            Line2D(
                [0], [0], marker="*", color="crimson", linestyle="None",
                markersize=11, label="K-space center ADC",
            ),
        ],
        loc="upper center",
        ncol=4,
        fontsize=8,
    )
    figure.suptitle("Optimized T2STIR-bSSFP sequence")
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output


def main() -> None:
    path = save_optimized_sequence_figure()
    print(f"Saved {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
