import argparse
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Ellipse
from scipy.spatial import ConvexHull
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.preprocessing import StandardScaler


DOMAIN_META = [
    ("Replay-0", "China -> China, Ethernet"),
    ("Replay-1", "China -> LA, Ethernet"),
    ("Replay-2", "China -> Singapore, Wi-Fi"),
    ("Replay-3", "China -> London, 5G"),
]

DOMAIN_COLORS = ["#2B6CB0", "#DD6B20", "#2F855A", "#805AD5"]
CLASS_COLORS = {"benign": "#2563EB", "malicious": "#DC2626"}
PCAP_SUFFIXES = {".pcap", ".pcapng", ".cap"}
DEFAULT_KDE_FEATURES = [
    ("pkt_len_mean", "Mean packet length (bytes)"),
    ("flow_iat_mean", "Mean inter-arrival time"),
    ("flow_duration", "Flow duration"),
    ("init_fwd_win_byts", "Initial forward TCP window (bytes)"),
]
DEFAULT_TSNE_FEATURES = [
    "pkt_len_mean",
    "pkt_len_std",
    "flow_iat_mean",
    "flow_iat_std",
    "flow_duration",
    "flow_byts_s",
    "fwd_pkt_len_mean",
    "bwd_pkt_len_mean",
    "init_fwd_win_byts",
    "init_bwd_win_byts",
    "totlen_fwd_pkts",
    "totlen_bwd_pkts",
]
EXCLUDED_TSNE_FEATURES = {
    "fwd_psh_flags",
    "bwd_psh_flags",
    "fwd_urg_flags",
    "bwd_urg_flags",
    "fin_flag_cnt",
    "syn_flag_cnt",
    "rst_flag_cnt",
    "psh_flag_cnt",
    "ack_flag_cnt",
    "urg_flag_cnt",
    "ece_flag_cnt",
    "cwr_flag_count",
    "fwd_blk_rate_avg",
    "bwd_blk_rate_avg",
    "pkt_len_var",
    "fwd_seg_size_avg",
}
PROTECTED_TSNE_FEATURES = [
    "pkt_len_mean",
    "flow_iat_mean",
    "flow_duration",
    "init_fwd_win_byts",
]


def log(message, verbose=True):
    if verbose:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def set_academic_style():
    sns.set_theme(style="whitegrid", context="paper")
    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 7,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.3,
            "legend.fontsize": 5.8,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.28,
            "grid.alpha": 0.26,
            "lines.solid_capstyle": "round",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
        }
    )


def style_box_axes(ax, x_major_ticks=4, y_major_ticks=4):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.75)
    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=2.4,
        width=0.65,
        colors="black",
        labelcolor="black",
        pad=1.5,
        top=False,
        right=False,
        bottom=True,
        left=True,
        labeltop=False,
        labelright=False,
        labelbottom=True,
        labelleft=True,
    )
    ax.tick_params(
        axis="both",
        which="minor",
        direction="out",
        length=1.4,
        width=0.5,
        colors="black",
        top=False,
        right=False,
        bottom=True,
        left=True,
    )
    ax.xaxis.set_major_locator(mticker.MaxNLocator(x_major_ticks))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(y_major_ticks))
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter(useOffset=False))
    ax.yaxis.set_major_formatter(mticker.ScalarFormatter(useOffset=False))
    ax.minorticks_on()


def style_box_no_ticks(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.75)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(
        axis="both",
        which="both",
        bottom=False,
        top=False,
        left=False,
        right=False,
        labelbottom=False,
        labelleft=False,
    )


def load_domain_npz(path):
    data = np.load(path)
    required = {"packet_length", "features", "label"}
    missing = required - set(data.files)
    if missing:
        raise ValueError(f"{path} is missing keys: {sorted(missing)}")

    packet_length = np.asarray(data["packet_length"]).reshape(-1)
    features = np.asarray(data["features"])
    labels = np.asarray(data["label"])

    if features.ndim > 2:
        features = features.reshape(features.shape[0], -1)
    labels = labels.reshape(-1)
    packet_labels = labels if len(labels) == len(packet_length) else None
    return packet_length, features, labels, packet_labels


def infer_columns(frame, length_column=None, feature_prefix=None, label_column=None):
    columns = list(frame.columns)
    if length_column is None:
        candidates = [
            "packet_length",
            "pkt_len_mean",
            "pkt_size_avg",
            "fwd_pkt_len_mean",
            "bwd_pkt_len_mean",
            "pkt_len_max",
            "pkt_len",
            "length",
            "len",
            "mean_packet_length",
            "flow_bytes",
            "bytes",
        ]
        length_column = next((col for col in candidates if col in frame.columns), None)
    if length_column is None:
        numeric_cols = frame.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            raise ValueError("No numeric columns found. Please specify --length-column.")
        length_column = numeric_cols[0]

    if label_column is not None and label_column not in frame.columns:
        raise ValueError(f"Label column '{label_column}' not found in CSV.")

    excluded = {length_column}
    if label_column:
        excluded.add(label_column)
    if feature_prefix:
        feature_columns = [col for col in columns if col.startswith(feature_prefix)]
    else:
        feature_columns = [
            col for col in frame.select_dtypes(include=[np.number]).columns.tolist() if col not in excluded
        ]
    if not feature_columns:
        raise ValueError(
            "No feature columns found. Use --feature-prefix or check that the CSV has numeric feature columns."
        )
    return length_column, feature_columns


def load_domain_csv_files(
    benign_csv,
    malicious_csv,
    length_column=None,
    feature_prefix=None,
    max_rows_per_class=None,
    verbose=True,
    domain_name="Replay",
):
    frames = []
    for class_value, class_name, csv_path in [(0, "benign", benign_csv), (1, "malicious", malicious_csv)]:
        csv_path = Path(str(csv_path).rstrip("|"))
        log(f"{domain_name}: reading {class_name} CSV: {csv_path}", verbose)
        frame = pd.read_csv(csv_path)
        if max_rows_per_class:
            frame = frame.head(max_rows_per_class)
        frame = frame.copy()
        frame["_plot_label"] = class_value
        log(
            f"{domain_name}: {class_name} rows={len(frame)}, columns={len(frame.columns)}; "
            f"first columns={list(frame.columns[:8])}",
            verbose,
        )
        frames.append(frame)

    frame = pd.concat(frames, ignore_index=True)
    resolved_length_column, feature_columns = infer_columns(
        frame, length_column=length_column, feature_prefix=feature_prefix, label_column="_plot_label"
    )
    log(
        f"{domain_name}: using length column '{resolved_length_column}' and "
        f"{len(feature_columns)} feature columns.",
        verbose,
    )

    packet_length = frame[resolved_length_column].to_numpy(dtype=float)
    features = frame[feature_columns].to_numpy(dtype=float)
    labels = frame["_plot_label"].to_numpy(dtype=int)
    finite_mask = np.isfinite(packet_length) & np.isfinite(features).all(axis=1)
    dropped = len(frame) - int(finite_mask.sum())
    if dropped:
        log(f"{domain_name}: dropped {dropped} rows with NaN/Inf values.", verbose)
    return packet_length[finite_mask], features[finite_mask], labels[finite_mask], labels[finite_mask]


def load_domain_csv_frame(
    benign_csv,
    malicious_csv,
    max_rows_per_class=None,
    verbose=True,
    domain_name="Replay",
):
    frames = []
    for class_value, class_name, csv_path in [(0, "benign", benign_csv), (1, "malicious", malicious_csv)]:
        csv_path = Path(str(csv_path).rstrip("|"))
        log(f"{domain_name}: reading {class_name} CSV: {csv_path}", verbose)
        frame = pd.read_csv(csv_path)
        if max_rows_per_class:
            frame = frame.head(max_rows_per_class)
        frame = frame.copy()
        frame["_plot_label"] = class_value
        log(
            f"{domain_name}: {class_name} rows={len(frame)}, columns={len(frame.columns)}; "
            f"first columns={list(frame.columns[:8])}",
            verbose,
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def iter_pcap_files(folder):
    folder = Path(folder)
    files = [path for path in folder.rglob("*") if path.suffix.lower() in PCAP_SUFFIXES]
    if not files:
        raise ValueError(f"No pcap/pcapng files found in {folder}")
    return sorted(files)


def read_pcap_lengths(path, max_packets=160):
    try:
        from scapy.all import PcapReader
    except ImportError as exc:
        raise ImportError("Reading pcap folders requires scapy. Install it with: pip install scapy") from exc

    lengths = []
    times = []
    with PcapReader(str(path)) as reader:
        for pkt in reader:
            lengths.append(float(len(pkt)))
            times.append(float(pkt.time))
            if len(lengths) >= max_packets:
                break
    return np.asarray(lengths, dtype=float), np.asarray(times, dtype=float)


def flow_feature_from_packets(lengths, times, max_packets=160):
    length_pad = np.zeros(max_packets, dtype=float)
    iat_pad = np.zeros(max_packets, dtype=float)
    keep = min(len(lengths), max_packets)
    if keep:
        length_pad[:keep] = np.clip(lengths[:keep], 0, 1500) / 1500.0
    if keep > 1:
        iat = np.diff(times[:keep], prepend=times[0])
        iat_pad[:keep] = np.log1p(np.maximum(iat, 0.0))

    if keep == 0:
        stats = np.zeros(8, dtype=float)
    else:
        used = lengths[:keep]
        duration = max(times[keep - 1] - times[0], 0.0) if keep > 1 else 0.0
        stats = np.array(
            [
                keep / max_packets,
                used.mean() / 1500.0,
                used.std() / 1500.0,
                np.percentile(used, 10) / 1500.0,
                np.percentile(used, 50) / 1500.0,
                np.percentile(used, 90) / 1500.0,
                np.log1p(duration),
                keep / (duration + 1e-6) / 1000.0,
            ],
            dtype=float,
        )
    return np.concatenate([length_pad, iat_pad, stats])


def load_domain_pcap_dirs(
    benign_dir,
    malicious_dir,
    max_files_per_class=None,
    max_packets=160,
    verbose=True,
    domain_name="Replay",
):
    started = time.time()
    packet_lengths = []
    packet_labels = []
    features = []
    labels = []

    for class_value, class_name, folder in [(0, "benign", benign_dir), (1, "malicious", malicious_dir)]:
        log(f"{domain_name}: scanning {class_name} folder: {folder}", verbose)
        files = iter_pcap_files(folder)
        total_found = len(files)
        if max_files_per_class:
            files = files[:max_files_per_class]
        log(
            f"{domain_name}: reading {len(files)} {class_name} pcap files"
            f" (found {total_found}, max_files_per_class={max_files_per_class})",
            verbose,
        )
        class_started = time.time()
        used_files = 0
        skipped_files = 0
        for file_index, path in enumerate(files, 1):
            lengths, times = read_pcap_lengths(path, max_packets=max_packets)
            if len(lengths) == 0:
                skipped_files += 1
                continue
            packet_lengths.append(lengths)
            packet_labels.append(np.full(len(lengths), class_value))
            features.append(flow_feature_from_packets(lengths, times, max_packets=max_packets))
            labels.append(class_value)
            used_files += 1
            if file_index == 1 or file_index % 100 == 0 or file_index == len(files):
                elapsed = time.time() - class_started
                log(
                    f"{domain_name}: {class_name} {file_index}/{len(files)} files processed; "
                    f"usable={used_files}, skipped={skipped_files}, elapsed={elapsed:.1f}s",
                    verbose,
                )

    if not features:
        raise ValueError(f"No usable flows found in {benign_dir} and {malicious_dir}")
    log(
        f"{domain_name}: loaded {len(features)} flows and {sum(map(len, packet_lengths))} packets "
        f"in {time.time() - started:.1f}s",
        verbose,
    )
    return (
        np.concatenate(packet_lengths),
        np.vstack(features),
        np.asarray(labels),
        np.concatenate(packet_labels),
    )


def make_demo_data(seed=7, n=700):
    rng = np.random.default_rng(seed)
    domains = []
    for i in range(4):
        benign = rng.gamma(2.3 + 0.25 * i, 95 + 18 * i, n)
        malicious = rng.gamma(2.8 + 0.16 * i, 115 + 22 * i, n)
        if i == 2:
            malicious = np.concatenate([malicious[: n - 80], rng.normal(1250, 110, 80)])
        if i == 3:
            benign = np.concatenate([benign[: n - 100], rng.normal(980, 130, 100)])
        packet_length = np.clip(np.concatenate([benign, malicious]), 40, 1500)
        labels = np.array([0] * len(benign) + [1] * len(malicious))

        center = np.array([i * 1.25, (-1) ** i * 0.55, i * 0.35, -i * 0.2])
        base = rng.normal(center, 0.85 + 0.08 * i, (len(packet_length), 4))
        length_features = np.column_stack(
            [
                packet_length / 1500,
                np.log1p(packet_length) / np.log1p(1500),
                labels + rng.normal(0, 0.15, len(labels)),
                rng.normal(i * 0.5, 1.0, len(labels)),
            ]
        )
        features = np.hstack([base, length_features, rng.normal(0, 1, (len(labels), 32))])
        domains.append((packet_length, features, labels, labels))
    return domains


def mmd_rbf(x, y, max_samples=2000, seed=0):
    x = np.asarray(x).reshape(-1, 1)
    y = np.asarray(y).reshape(-1, 1)
    rng = np.random.default_rng(seed)
    if max_samples and len(x) > max_samples:
        x = x[rng.choice(len(x), size=max_samples, replace=False)]
    if max_samples and len(y) > max_samples:
        y = y[rng.choice(len(y), size=max_samples, replace=False)]
    z = np.vstack([x, y])
    sigma = np.median(np.abs(z - np.median(z))) + 1e-9
    gamma = 1.0 / (2 * sigma**2)
    kxx = pairwise_kernels(x, x, metric="rbf", gamma=gamma).mean()
    kyy = pairwise_kernels(y, y, metric="rbf", gamma=gamma).mean()
    kxy = pairwise_kernels(x, y, metric="rbf", gamma=gamma).mean()
    return float(kxx + kyy - 2 * kxy)


def draw_confidence_ellipse(ax, points, color, n_std=2.0):
    cov = np.cov(points, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(vals)
    ellipse = Ellipse(
        xy=points.mean(axis=0),
        width=width,
        height=height,
        angle=angle,
        facecolor=color,
        edgecolor=color,
        alpha=0.08,
        lw=0.65,
        zorder=1,
    )
    ax.add_patch(ellipse)


def draw_hull(ax, points, color):
    if len(points) < 3:
        return
    hull = ConvexHull(points)
    polygon = points[hull.vertices]
    ax.fill(
        polygon[:, 0],
        polygon[:, 1],
        facecolor=color,
        edgecolor=color,
        alpha=0.08,
        lw=0.9,
        zorder=1,
    )


def parse_feature_specs(feature_specs):
    parsed = []
    for spec in feature_specs:
        if ":" in spec:
            column, label = spec.split(":", 1)
        else:
            column = spec
            label = spec
        parsed.append((column.strip(), label.strip()))
    return parsed


def finite_feature_values(frame, column):
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]


def plot_feature_kde_2x2(
    domain_frames,
    output,
    feature_specs=None,
    class_mode="pooled",
    verbose=True,
):
    set_academic_style()
    feature_specs = feature_specs or DEFAULT_KDE_FEATURES
    if len(feature_specs) != 4:
        raise ValueError("The 2x2 KDE layout requires exactly four features.")

    for column, _ in feature_specs:
        missing = [DOMAIN_META[i][0] for i, frame in enumerate(domain_frames) if column not in frame.columns]
        if missing:
            raise ValueError(f"Column '{column}' is missing from domains: {missing}")

    log("Preparing 2x2 feature KDE figure.", verbose)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.35))
    axes = axes.ravel()
    subplot_labels = ["a", "b", "c", "d"]

    for feature_index, ((column, axis_label), ax) in enumerate(zip(feature_specs, axes)):
        log(f"Computing KDE curves for '{column}'.", verbose)
        all_values = np.concatenate([finite_feature_values(frame, column) for frame in domain_frames])
        if len(all_values) < 4:
            raise ValueError(f"Not enough finite values for column '{column}'.")
        lower, upper = np.percentile(all_values, [0.5, 99.5])
        if np.isclose(lower, upper):
            lower, upper = all_values.min(), all_values.max()
        x_grid = np.linspace(lower, upper, 420)

        ymax = 0.0
        densities = []
        feature_values_by_domain = []
        for frame in domain_frames:
            if class_mode == "split":
                values = finite_feature_values(frame, column)
            else:
                values = finite_feature_values(frame, column)
            feature_values_by_domain.append(values)
            if len(np.unique(values)) < 2:
                density = np.zeros_like(x_grid)
                density[np.argmin(np.abs(x_grid - values[0]))] = 1.0 if len(values) else 0.0
            else:
                density = gaussian_kde(values)(x_grid)
            densities.append(density)
            ymax = max(ymax, float(density.max()))

        for i, ((name, config), color, density) in enumerate(zip(DOMAIN_META, DOMAIN_COLORS, densities)):
            ax.plot(x_grid, density, color=color, lw=1.7, label=f"{name}: {config}")
            ax.fill_between(x_grid, density, color=color, alpha=0.075, linewidth=0)

        ax.set_title(f"({subplot_labels[feature_index]}) {column}", pad=4, weight="bold")
        ax.set_xlabel(axis_label)
        ax.set_ylabel("Density" if feature_index in [0, 2] else "")
        ax.set_xlim(lower, upper)
        ax.set_ylim(0, ymax * 1.18 if ymax else 1.0)
        if feature_index in [1, 3]:
            ax.set_yticklabels([])

        for i in range(3):
            score = mmd_rbf(feature_values_by_domain[i], feature_values_by_domain[i + 1])
            xpos = 0.2 + i * 0.28
            ax.text(
                xpos,
                0.94,
                f"MMD$_{{{i}{i + 1}}}$={score:.2f}",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=6.6,
                color="#374151",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=1.2),
            )
        sns.despine(ax=ax)

    handles = [
        mpl.lines.Line2D([], [], color=color, lw=1.9, label=f"{name}: {config}")
        for (name, config), color in zip(DOMAIN_META, DOMAIN_COLORS)
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        ncols=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        columnspacing=1.5,
        handletextpad=0.5,
    )
    fig.suptitle(
        "Environment-induced marginal distribution shift across replay domains",
        y=0.985,
        fontsize=10,
        weight="bold",
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.91, bottom=0.17, hspace=0.38, wspace=0.18)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    log(f"Saving figure to {output.with_suffix('.pdf')} and {output.with_suffix('.png')}.", verbose)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    log("Done.", verbose)


def balanced_sample_frame(frame, max_rows, seed=0):
    if not max_rows or len(frame) <= max_rows:
        return frame
    if "_plot_label" not in frame.columns:
        return frame.sample(n=max_rows, random_state=seed)
    per_class = max(1, max_rows // frame["_plot_label"].nunique())
    sampled = (
        frame.groupby("_plot_label", group_keys=False)
        .apply(lambda group: group.sample(n=min(len(group), per_class), random_state=seed))
        .reset_index(drop=True)
    )
    if len(sampled) < max_rows and len(sampled) < len(frame):
        remaining = frame.drop(sampled.index, errors="ignore")
        extra_n = min(max_rows - len(sampled), len(remaining))
        if extra_n > 0:
            sampled = pd.concat([sampled, remaining.sample(n=extra_n, random_state=seed)], ignore_index=True)
    return sampled


def select_tsne_features(
    domain_frames,
    requested_features=None,
    use_all_numeric=False,
    variance_threshold=1e-10,
    zero_ratio_threshold=0.98,
    corr_threshold=0.98,
    verbose=True,
):
    if requested_features:
        log(f"Using user-specified t-SNE features: {requested_features}", verbose)
        return requested_features

    combined = pd.concat(domain_frames, ignore_index=True)
    numeric_columns = combined.select_dtypes(include=[np.number]).columns.tolist()
    if use_all_numeric:
        features = [col for col in numeric_columns if not col.startswith("_plot_")]
        log(f"Using all numeric t-SNE features: kept={len(features)}", verbose)
        log(f"t-SNE features: {features}", verbose)
        return features

    candidates = [
        col
        for col in numeric_columns
        if col not in EXCLUDED_TSNE_FEATURES and not col.startswith("_plot_")
    ]

    kept = []
    dropped_constant = []
    dropped_zero = []
    for col in candidates:
        values = pd.to_numeric(combined[col], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < 4:
            dropped_constant.append(col)
            continue
        if np.nanvar(values) <= variance_threshold:
            dropped_constant.append(col)
            continue
        zero_ratio = np.mean(np.isclose(values, 0.0))
        if zero_ratio >= zero_ratio_threshold and col not in PROTECTED_TSNE_FEATURES:
            dropped_zero.append(col)
            continue
        kept.append(col)

    dropped_corr = []
    final_features = []
    if kept:
        corr_frame = combined[kept].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        corr_frame = corr_frame.fillna(corr_frame.median(numeric_only=True))
        corr = corr_frame.corr().abs()
        protected = set(PROTECTED_TSNE_FEATURES)
        for col in kept:
            if col in protected:
                final_features.append(col)
                continue
            is_redundant = False
            for chosen in final_features:
                if corr.loc[col, chosen] >= corr_threshold and chosen not in protected:
                    is_redundant = True
                    break
            if is_redundant:
                dropped_corr.append(col)
            else:
                final_features.append(col)

    log(
        "t-SNE feature selection: "
        f"numeric={len(numeric_columns)}, excluded_by_name={len(set(numeric_columns) & EXCLUDED_TSNE_FEATURES)}, "
        f"dropped_constant={len(dropped_constant)}, dropped_zero={len(dropped_zero)}, "
        f"dropped_corr={len(dropped_corr)}, kept={len(final_features)}",
        verbose,
    )
    log(f"t-SNE features: {final_features}", verbose)
    if not final_features:
        raise ValueError("No usable t-SNE features remain after filtering.")
    return final_features


def plot_kde_tsne_side_by_side(
    domain_frames,
    output,
    kde_feature="pkt_len_mean",
    kde_label="Mean packet length (bytes)",
    tsne_features=None,
    max_projection_flows_per_domain=1500,
    bottom_title="Environment-induced distribution shift",
    use_all_tsne_features=False,
    verbose=True,
):
    set_academic_style()
    tsne_features = select_tsne_features(
        domain_frames,
        requested_features=tsne_features,
        use_all_numeric=use_all_tsne_features,
        verbose=verbose,
    )
    needed = [kde_feature] + tsne_features
    for column in needed:
        missing = [DOMAIN_META[i][0] for i, frame in enumerate(domain_frames) if column not in frame.columns]
        if missing:
            raise ValueError(f"Column '{column}' is missing from domains: {missing}")

    log("Preparing side-by-side KDE and t-SNE figure.", verbose)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(3.5, 2.18),
        gridspec_kw={"width_ratios": [1.0, 1.04]},
    )
    ax_kde, ax_tsne = axes

    log(f"Computing KDE curves for '{kde_feature}'.", verbose)
    all_values = np.concatenate([finite_feature_values(frame, kde_feature) for frame in domain_frames])
    lower, upper = np.percentile(all_values, [0.5, 99.5])
    if np.isclose(lower, upper):
        lower, upper = all_values.min(), all_values.max()
    x_grid = np.linspace(lower, upper, 420)
    ymax = 0.0
    values_by_domain = []
    densities = []
    for frame in domain_frames:
        values = finite_feature_values(frame, kde_feature)
        values_by_domain.append(values)
        density = gaussian_kde(values)(x_grid) if len(np.unique(values)) > 1 else np.zeros_like(x_grid)
        densities.append(density)
        ymax = max(ymax, float(density.max()))

    for (name, _), color, density in zip(DOMAIN_META, DOMAIN_COLORS, densities):
        ax_kde.plot(x_grid, density, color=color, lw=1.05, label=name)
        ax_kde.fill_between(x_grid, density, color=color, alpha=0.055, linewidth=0)
    for i in range(3):
        score = mmd_rbf(values_by_domain[i], values_by_domain[i + 1])
        ax_kde.text(
            0.24 + i * 0.26,
            0.95,
            f"$D_{{{i}{i + 1}}}$={score:.2f}",
            transform=ax_kde.transAxes,
            ha="center",
            va="top",
            fontsize=5.1,
            color="#374151",
            bbox=dict(facecolor="white", edgecolor="#D1D5DB", linewidth=0.35, alpha=0.78, pad=0.7),
        )
    ax_kde.set_xlabel(kde_label)
    ax_kde.set_ylabel("Density")
    ax_kde.set_xlim(lower, upper)
    ax_kde.set_ylim(0, ymax * 1.18 if ymax else 1.0)
    style_box_axes(ax_kde, x_major_ticks=5, y_major_ticks=5)

    log(f"Building t-SNE matrix from {len(tsne_features)} raw flow features.", verbose)
    feature_blocks = []
    domain_ids = []
    for i, frame in enumerate(domain_frames):
        sampled = balanced_sample_frame(frame, max_projection_flows_per_domain, seed=i)
        matrix = sampled[tsne_features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        finite_mask = np.isfinite(matrix).all(axis=1)
        matrix = matrix[finite_mask]
        log(
            f"{DOMAIN_META[i][0]}: t-SNE uses {len(matrix)} flows "
            f"(requested max {max_projection_flows_per_domain}).",
            verbose,
        )
        feature_blocks.append(matrix)
        domain_ids.append(np.full(len(matrix), i))

    features = np.vstack(feature_blocks)
    domain_ids = np.concatenate(domain_ids)
    log(f"Standardizing t-SNE input matrix: {features.shape[0]} x {features.shape[1]}.", verbose)
    features = StandardScaler().fit_transform(features)
    pca_dims = min(10, features.shape[1], features.shape[0] - 1)
    log(f"Running PCA before t-SNE: {features.shape[1]} -> {pca_dims} dimensions.", verbose)
    features_reduced = PCA(n_components=pca_dims, random_state=0).fit_transform(features)
    perplexity = min(35, max(5, (len(features_reduced) - 1) // 3))
    log(f"Running t-SNE projection with perplexity={perplexity}.", verbose)
    embedding = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=0,
    ).fit_transform(features_reduced)

    for i, ((name, config), color) in enumerate(zip(DOMAIN_META, DOMAIN_COLORS)):
        points = embedding[domain_ids == i]
        draw_confidence_ellipse(ax_tsne, points, color)
        ax_tsne.scatter(
            points[:, 0],
            points[:, 1],
            s=3.8,
            color=color,
            alpha=0.58,
            edgecolors="none",
            label=name,
            zorder=2,
        )
    style_box_no_ticks(ax_tsne)

    handles = [
        mpl.lines.Line2D([], [], color=color, lw=1.2, label=name)
        for (name, _), color in zip(DOMAIN_META, DOMAIN_COLORS)
    ]
    legend = ax_tsne.legend(
        handles=handles,
        frameon=True,
        fancybox=False,
        ncols=1,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.02),
        borderpad=0.25,
        labelspacing=0.18,
        handlelength=1.05,
        handletextpad=0.35,
        borderaxespad=0.18,
    )
    legend.get_frame().set_edgecolor("#4B5563")
    legend.get_frame().set_linewidth(0.45)
    legend.get_frame().set_alpha(0.88)
    legend.get_frame().set_facecolor("white")

    if bottom_title:
        fig.text(0.5, 0.035, bottom_title, ha="center", va="bottom", fontsize=7.3, weight="bold")
    fig.subplots_adjust(left=0.105, right=0.985, top=0.965, bottom=0.26, wspace=0.28)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    log(f"Saving figure to {output.with_suffix('.pdf')} and {output.with_suffix('.png')}.", verbose)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    log("Done.", verbose)


def plot_kde_and_tsne_separate(
    domain_frames,
    output,
    kde_feature="pkt_len_mean",
    kde_label="Mean packet length (bytes)",
    tsne_features=None,
    max_projection_flows_per_domain=1500,
    use_all_tsne_features=False,
    verbose=True,
):
    set_academic_style()
    tsne_features = select_tsne_features(
        domain_frames,
        requested_features=tsne_features,
        use_all_numeric=use_all_tsne_features,
        verbose=verbose,
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    needed = [kde_feature] + tsne_features
    for column in needed:
        missing = [DOMAIN_META[i][0] for i, frame in enumerate(domain_frames) if column not in frame.columns]
        if missing:
            raise ValueError(f"Column '{column}' is missing from domains: {missing}")

    log(f"Drawing standalone KDE figure for '{kde_feature}'.", verbose)
    fig_kde, ax_kde = plt.subplots(1, 1, figsize=(3.5, 2.35))
    all_values = np.concatenate([finite_feature_values(frame, kde_feature) for frame in domain_frames])
    lower, upper = np.percentile(all_values, [0.5, 99.5])
    if np.isclose(lower, upper):
        lower, upper = all_values.min(), all_values.max()
    x_grid = np.linspace(lower, upper, 420)

    values_by_domain = []
    scaled_densities = []
    ymax = 0.0
    density_scale = 1e3
    for frame in domain_frames:
        values = finite_feature_values(frame, kde_feature)
        values_by_domain.append(values)
        density = gaussian_kde(values)(x_grid) if len(np.unique(values)) > 1 else np.zeros_like(x_grid)
        density = density * density_scale
        scaled_densities.append(density)
        ymax = max(ymax, float(density.max()))

    for (name, _), color, density in zip(DOMAIN_META, DOMAIN_COLORS, scaled_densities):
        ax_kde.plot(x_grid, density, color=color, lw=1.15, label=name)
        ax_kde.fill_between(x_grid, density, color=color, alpha=0.06, linewidth=0)

    for i in range(3):
        score = mmd_rbf(values_by_domain[i], values_by_domain[i + 1])
        ax_kde.text(
            0.23 + i * 0.26,
            0.84,
            f"$D_{{{i}{i + 1}}}$={score:.2f}",
            transform=ax_kde.transAxes,
            ha="center",
            va="top",
            fontsize=5.5,
            color="#374151",
            bbox=dict(facecolor="white", edgecolor="#4B5563", linewidth=0.35, alpha=0.86, pad=0.8),
        )

    handles = [
        mpl.lines.Line2D([], [], color=color, lw=1.25, label=name)
        for (name, _), color in zip(DOMAIN_META, DOMAIN_COLORS)
    ]
    legend = ax_kde.legend(
        handles=handles,
        frameon=True,
        fancybox=False,
        ncols=1,
        loc="upper right",
        borderpad=0.2,
        labelspacing=0.12,
        handlelength=0.95,
        handletextpad=0.3,
        borderaxespad=0.25,
    )
    legend.get_frame().set_edgecolor("#4B5563")
    legend.get_frame().set_linewidth(0.45)
    legend.get_frame().set_alpha(0.9)
    legend.get_frame().set_facecolor("white")

    ax_kde.set_xlabel(kde_label)
    ax_kde.set_ylabel(r"Density ($10^{-3}$)")
    ax_kde.set_xlim(lower, upper)
    ax_kde.set_ylim(0, ymax * 1.04 if ymax else 1.0)
    style_box_axes(ax_kde, x_major_ticks=5, y_major_ticks=5)
    fig_kde.subplots_adjust(left=0.15, right=0.985, top=0.965, bottom=0.22)
    kde_output = output.with_name(f"{output.name}_kde")
    log(f"Saving KDE figure to {kde_output.with_suffix('.pdf')} and {kde_output.with_suffix('.png')}.", verbose)
    fig_kde.savefig(kde_output.with_suffix(".pdf"), bbox_inches="tight")
    fig_kde.savefig(kde_output.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig_kde)

    log("Drawing standalone t-SNE figure.", verbose)
    fig_tsne, ax_tsne = plt.subplots(1, 1, figsize=(3.5, 2.35))
    feature_blocks = []
    domain_ids = []
    for i, frame in enumerate(domain_frames):
        sampled = balanced_sample_frame(frame, max_projection_flows_per_domain, seed=i)
        matrix = sampled[tsne_features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        finite_mask = np.isfinite(matrix).all(axis=1)
        matrix = matrix[finite_mask]
        log(
            f"{DOMAIN_META[i][0]}: t-SNE uses {len(matrix)} flows "
            f"(requested max {max_projection_flows_per_domain}).",
            verbose,
        )
        feature_blocks.append(matrix)
        domain_ids.append(np.full(len(matrix), i))

    features = np.vstack(feature_blocks)
    domain_ids = np.concatenate(domain_ids)
    features = StandardScaler().fit_transform(features)
    pca_dims = min(10, features.shape[1], features.shape[0] - 1)
    log(f"Running PCA before t-SNE: {features.shape[1]} -> {pca_dims} dimensions.", verbose)
    features_reduced = PCA(n_components=pca_dims, random_state=0).fit_transform(features)
    perplexity = min(35, max(5, (len(features_reduced) - 1) // 3))
    log(f"Running t-SNE projection with perplexity={perplexity}.", verbose)
    embedding = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=0,
    ).fit_transform(features_reduced)

    for i, ((name, _), color) in enumerate(zip(DOMAIN_META, DOMAIN_COLORS)):
        points = embedding[domain_ids == i]
        draw_confidence_ellipse(ax_tsne, points, color)
        ax_tsne.scatter(
            points[:, 0],
            points[:, 1],
            s=4.2,
            color=color,
            alpha=0.6,
            edgecolors="none",
            label=name,
            zorder=2,
        )

    legend = ax_tsne.legend(
        frameon=True,
        fancybox=False,
        ncols=1,
        loc="upper right",
        borderpad=0.2,
        labelspacing=0.12,
        handlelength=0.95,
        handletextpad=0.3,
        borderaxespad=0.25,
    )
    legend.get_frame().set_edgecolor("#4B5563")
    legend.get_frame().set_linewidth(0.45)
    legend.get_frame().set_alpha(0.9)
    legend.get_frame().set_facecolor("white")

    style_box_no_ticks(ax_tsne)
    fig_tsne.subplots_adjust(left=0.12, right=0.985, top=0.965, bottom=0.22)
    tsne_output = output.with_name(f"{output.name}_tsne")
    log(f"Saving t-SNE figure to {tsne_output.with_suffix('.pdf')} and {tsne_output.with_suffix('.png')}.", verbose)
    fig_tsne.savefig(tsne_output.with_suffix(".pdf"), bbox_inches="tight")
    fig_tsne.savefig(tsne_output.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig_tsne)
    log("Done.", verbose)


def subsample_projection_features(domains, max_flows_per_domain, seed=0, verbose=True):
    if not max_flows_per_domain:
        return domains

    rng = np.random.default_rng(seed)
    sampled = []
    for i, (packet_length, features, labels, packet_labels) in enumerate(domains):
        if len(features) <= max_flows_per_domain:
            sampled.append((packet_length, features, labels, packet_labels))
            continue
        indices = rng.choice(len(features), size=max_flows_per_domain, replace=False)
        log(
            f"{DOMAIN_META[i][0]}: projection subsampled from {len(features)} to "
            f"{max_flows_per_domain} flows",
            verbose,
        )
        sampled.append((packet_length, features[indices], labels[indices], packet_labels))
    return sampled


def plot_figure(
    domains,
    output,
    manifold="tsne",
    use_hull=False,
    class_mode="pooled",
    length_label="Mean packet length",
    max_projection_flows_per_domain=None,
    verbose=True,
):
    set_academic_style()
    log("Preparing figure canvas.", verbose)
    fig = plt.figure(figsize=(7.2, 5.2), constrained_layout=False)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.38], hspace=0.52, wspace=0.28)

    log(f"Computing KDE curves for {length_label}.", verbose)
    all_lengths = np.concatenate([d[0] for d in domains])
    x_grid = np.linspace(np.percentile(all_lengths, 0.5), np.percentile(all_lengths, 99.5), 420)
    ymax = 0
    density_cache = []
    for packet_length, _, _, packet_labels in domains:
        cached = {}
        if class_mode == "split" and packet_labels is not None:
            series = [("benign", packet_length[packet_labels == 0]), ("malicious", packet_length[packet_labels == 1])]
        else:
            series = [("pooled", packet_length)]
        for series_name, values in series:
            kde = gaussian_kde(values)
            density = kde(x_grid)
            cached[series_name] = density
            ymax = max(ymax, density.max())
        density_cache.append(cached)

    top_axes = []
    for i, ((name, config), (packet_length, _, _, _)) in enumerate(zip(DOMAIN_META, domains)):
        ax = fig.add_subplot(gs[0, i])
        top_axes.append(ax)
        if class_mode == "split":
            plot_series = [("benign", CLASS_COLORS["benign"]), ("malicious", CLASS_COLORS["malicious"])]
        else:
            plot_series = [("pooled", DOMAIN_COLORS[i])]
        for series_name, color in plot_series:
            ax.plot(x_grid, density_cache[i][series_name], color=color, lw=1.65)
            ax.fill_between(
                x_grid,
                density_cache[i][series_name],
                color=color,
                alpha=0.12,
                linewidth=0,
            )
        ax.set_title(f"({chr(97 + i)}) {name}", pad=4, weight="bold")
        ax.set_xlim(x_grid.min(), x_grid.max())
        ax.set_ylim(0, ymax * 1.12)
        ax.set_xlabel(f"{length_label} (bytes)")
        ax.set_ylabel("Density" if i == 0 else "")
        ax.text(
            0.5,
            -0.34,
            config,
            ha="center",
            va="top",
            transform=ax.transAxes,
            fontsize=7,
        )
        if i > 0:
            ax.set_yticklabels([])
        sns.despine(ax=ax)

    if class_mode == "split":
        top_axes[0].legend(
            handles=[
                mpl.lines.Line2D([], [], color=CLASS_COLORS["benign"], lw=1.8, label="Benign"),
                mpl.lines.Line2D([], [], color=CLASS_COLORS["malicious"], lw=1.8, label="Malicious"),
            ],
            frameon=False,
            loc="upper right",
        )

    for i in range(3):
        score = mmd_rbf(domains[i][0], domains[i + 1][0])
        top_axes[i].annotate(
            "",
            xy=(1.04, 1.02),
            xytext=(1.24, 1.02),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", lw=0.8, color="#4B5563"),
            annotation_clip=False,
        )
        top_axes[i].text(
            1.14,
            1.08,
            f"MMD={score:.2f}",
            transform=top_axes[i].transAxes,
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#374151",
        )

    ax_joint = fig.add_subplot(gs[1, :])
    projection_domains = subsample_projection_features(
        domains, max_projection_flows_per_domain, verbose=verbose
    )
    features = np.vstack([d[1] for d in projection_domains])
    domain_ids = np.concatenate([np.full(len(d[1]), i) for i, d in enumerate(projection_domains)])
    log(f"Standardizing {features.shape[0]} flows with {features.shape[1]} features.", verbose)
    features = StandardScaler().fit_transform(features)

    pca_dims = min(50, features.shape[1], features.shape[0] - 1)
    log(f"Running PCA: {features.shape[1]} -> {pca_dims} dimensions.", verbose)
    features_reduced = PCA(n_components=pca_dims, random_state=0).fit_transform(features)
    if manifold == "umap":
        try:
            import umap

            log("Running UMAP projection.", verbose)
            embedding = umap.UMAP(n_neighbors=30, min_dist=0.12, random_state=0).fit_transform(
                features_reduced
            )
        except ImportError as exc:
            raise ImportError("Install umap-learn or use --manifold tsne.") from exc
    else:
        log("Running t-SNE projection. This is usually the slowest step.", verbose)
        embedding = TSNE(
            n_components=2,
            perplexity=35,
            init="pca",
            learning_rate="auto",
            random_state=0,
        ).fit_transform(features_reduced)
    log("Projection finished; drawing joint feature-space panel.", verbose)

    for i, ((name, config), color) in enumerate(zip(DOMAIN_META, DOMAIN_COLORS)):
        points = embedding[domain_ids == i]
        if use_hull:
            draw_hull(ax_joint, points, color)
        else:
            draw_confidence_ellipse(ax_joint, points, color)
        ax_joint.scatter(
            points[:, 0],
            points[:, 1],
            s=8,
            color=color,
            alpha=0.62,
            edgecolors="none",
            label=f"{name}: {config}",
            zorder=2,
        )

    ax_joint.set_title("(e) Joint feature-space drift", pad=5, weight="bold")
    ax_joint.set_xlabel(f"{manifold.upper()} dimension 1")
    ax_joint.set_ylabel(f"{manifold.upper()} dimension 2")
    ax_joint.legend(
        frameon=False,
        ncols=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        columnspacing=1.4,
        handletextpad=0.4,
    )
    sns.despine(ax=ax_joint)

    fig.suptitle(
        "Environment-induced distribution shift under real-world traffic replay",
        y=0.985,
        fontsize=10,
        weight="bold",
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.915, bottom=0.175)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    log(f"Saving figure to {output.with_suffix('.pdf')} and {output.with_suffix('.png')}.", verbose)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    log("Done.", verbose)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot replay-domain distribution shift with KDE and shared feature projection."
    )
    parser.add_argument(
        "--domains",
        nargs=4,
        metavar=("REPLAY0", "REPLAY1", "REPLAY2", "REPLAY3"),
        help="Four .npz files. Each must contain packet_length, features, and label arrays.",
    )
    parser.add_argument(
        "--pcap-domain-dirs",
        nargs=8,
        metavar=(
            "R0_BENIGN",
            "R0_MALICIOUS",
            "R1_BENIGN",
            "R1_MALICIOUS",
            "R2_BENIGN",
            "R2_MALICIOUS",
            "R3_BENIGN",
            "R3_MALICIOUS",
        ),
        help="Eight folders ordered as benign/malicious pairs for Replay-0..Replay-3.",
    )
    parser.add_argument(
        "--csv-domain-files",
        nargs=8,
        metavar=(
            "R0_BENIGN",
            "R0_MALICIOUS",
            "R1_BENIGN",
            "R1_MALICIOUS",
            "R2_BENIGN",
            "R2_MALICIOUS",
            "R3_BENIGN",
            "R3_MALICIOUS",
        ),
        help="Eight CSV files ordered as benign/malicious pairs for Replay-0..Replay-3.",
    )
    parser.add_argument("--length-column", default=None)
    parser.add_argument(
        "--length-label",
        default=None,
        help="Axis label for the Row-1 KDE feature. Defaults to the selected length column.",
    )
    parser.add_argument(
        "--bottom-title",
        default="Environment-induced distribution shift",
        help="Short title printed below the panels inside the single-column figure. Use '' to disable.",
    )
    parser.add_argument("--feature-prefix", default=None)
    parser.add_argument("--max-rows-per-class", type=int, default=None)
    parser.add_argument("--output", default="figures/replay_distribution_shift")
    parser.add_argument(
        "--plot-type",
        choices=["kde-tsne-separate", "kde-tsne-side-by-side", "feature-kde-2x2", "kde-tsne"],
        default="kde-tsne-side-by-side",
        help="Use kde-tsne-separate to export separate single-column KDE and t-SNE figures.",
    )
    parser.add_argument(
        "--kde-features",
        nargs=4,
        default=None,
        metavar=("FEATURE_A", "FEATURE_B", "FEATURE_C", "FEATURE_D"),
        help="Four feature specs for 2x2 KDE. Use column or column:axis label.",
    )
    parser.add_argument("--manifold", choices=["tsne", "umap"], default="tsne")
    parser.add_argument(
        "--tsne-features",
        nargs="+",
        default=None,
        help="Optional explicit raw flow feature columns for t-SNE. By default, continuous numeric features are auto-filtered.",
    )
    parser.add_argument(
        "--use-all-tsne-features",
        action="store_true",
        help="Use all numeric CSV columns for t-SNE, except internal helper columns.",
    )
    parser.add_argument("--class-mode", choices=["pooled", "split"], default="pooled")
    parser.add_argument("--max-files-per-class", type=int, default=None)
    parser.add_argument("--max-packets", type=int, default=160)
    parser.add_argument(
        "--max-projection-flows-per-domain",
        type=int,
        default=1500,
        help="Subsample flows per domain for t-SNE/UMAP only. KDE still uses all loaded packets.",
    )
    parser.add_argument("--quiet", action="store_true", help="Disable progress messages.")
    parser.add_argument("--hull", action="store_true", help="Use convex hulls instead of ellipses.")
    parser.add_argument("--demo", action="store_true", help="Use synthetic demo data.")
    return parser.parse_args()


def main():
    args = parse_args()
    verbose = not args.quiet
    if args.plot_type in ["feature-kde-2x2", "kde-tsne-side-by-side", "kde-tsne-separate"]:
        if args.csv_domain_files:
            domain_frames = [
                load_domain_csv_frame(
                    args.csv_domain_files[i],
                    args.csv_domain_files[i + 1],
                    max_rows_per_class=args.max_rows_per_class,
                    verbose=verbose,
                    domain_name=DOMAIN_META[i // 2][0],
                )
                for i in range(0, 8, 2)
            ]
        else:
            raise SystemExit(f"--plot-type {args.plot_type} requires --csv-domain-files.")
        if args.plot_type == "feature-kde-2x2":
            feature_specs = parse_feature_specs(args.kde_features) if args.kde_features else DEFAULT_KDE_FEATURES
            plot_feature_kde_2x2(
                domain_frames,
                args.output,
                feature_specs=feature_specs,
                class_mode=args.class_mode,
                verbose=verbose,
            )
        elif args.plot_type == "kde-tsne-side-by-side":
            plot_kde_tsne_side_by_side(
                domain_frames,
                args.output,
                kde_feature=args.length_column or "pkt_len_mean",
                kde_label=args.length_label or "Mean packet length (bytes)",
                tsne_features=args.tsne_features,
                max_projection_flows_per_domain=args.max_projection_flows_per_domain,
                bottom_title=args.bottom_title,
                use_all_tsne_features=args.use_all_tsne_features,
                verbose=verbose,
            )
        else:
            plot_kde_and_tsne_separate(
                domain_frames,
                args.output,
                kde_feature=args.length_column or "pkt_len_mean",
                kde_label=args.length_label or "Mean packet length (bytes)",
                tsne_features=args.tsne_features,
                max_projection_flows_per_domain=args.max_projection_flows_per_domain,
                use_all_tsne_features=args.use_all_tsne_features,
                verbose=verbose,
            )
        return

    if args.demo:
        log("Using synthetic demo data.", verbose)
        domains = make_demo_data()
    elif args.domains:
        log("Loading npz domain files.", verbose)
        domains = [load_domain_npz(path) for path in args.domains]
    elif args.pcap_domain_dirs:
        domains = [
            load_domain_pcap_dirs(
                args.pcap_domain_dirs[i],
                args.pcap_domain_dirs[i + 1],
                max_files_per_class=args.max_files_per_class,
                max_packets=args.max_packets,
                verbose=verbose,
                domain_name=DOMAIN_META[i // 2][0],
            )
            for i in range(0, 8, 2)
        ]
    elif args.csv_domain_files:
        domains = [
            load_domain_csv_files(
                args.csv_domain_files[i],
                args.csv_domain_files[i + 1],
                length_column=args.length_column,
                feature_prefix=args.feature_prefix,
                max_rows_per_class=args.max_rows_per_class,
                verbose=verbose,
                domain_name=DOMAIN_META[i // 2][0],
            )
            for i in range(0, 8, 2)
        ]
    else:
        raise SystemExit(
            "Provide --domains replay0.npz ... replay3.npz, --pcap-domain-dirs eight folders, or use --demo."
        )
    plot_figure(
        domains,
        args.output,
        manifold=args.manifold,
        use_hull=args.hull,
        class_mode=args.class_mode,
        length_label=args.length_label or args.length_column or "Mean packet length",
        max_projection_flows_per_domain=args.max_projection_flows_per_domain,
        verbose=verbose,
    )


if __name__ == "__main__":
    main()
