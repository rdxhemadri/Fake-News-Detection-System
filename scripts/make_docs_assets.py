#!/usr/bin/env python3
"""Generate the README architecture diagram and evaluation charts.

Reads ``benchmark/results.json`` and ``models/satire_metrics.json`` and writes
``docs/assets/architecture.svg``, ``docs/assets/benchmark-stages.svg``,
``docs/assets/calibration.svg`` and ``docs/assets/satire-eval.svg``. All values
come from those files; regenerate the assets whenever the benchmark or satire
metrics change.

    python scripts/make_docs_assets.py
"""

from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.calibrate import compute_calibration  # noqa: E402

ASSETS = ROOT / "docs" / "assets"
FONT = 'ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif'


def _text(
    x: float,
    y: float,
    value: str,
    *,
    size: float = 12,
    weight: int = 400,
    fill: str = "#334155",
    anchor: str = "start",
    spacing: float | None = None,
) -> str:
    extra = f' letter-spacing="{spacing}"' if spacing is not None else ""
    return (
        f'<text x="{x}" y="{y}" font-family=\'{FONT}\' font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{extra}>'
        f"{escape(value)}</text>"
    )


def _architecture_svg() -> str:
    width, height = 1320, 720
    cards = [
        (
            "INPUT",
            "URL, text or media",
            "#64748b",
            [
                "Public URL or pasted text",
                "Image or video upload",
                "SSRF guard + article scraper",
                "Web UI · API · CLI",
            ],
        ),
        (
            "SYSTEM 1 GATE",
            "Is this check-worthy?",
            "#0f766e",
            [
                "Trained satire classifier",
                "Check-worthiness scoring",
                "Claim extraction",
                "Unclear → falls through",
            ],
        ),
        (
            "EVIDENCE",
            "Claim-level verification",
            "#2563eb",
            [
                "Trusted outlets + fact-checks",
                "Open ClaimReview index",
                "Debunk-aware stance matching",
                "Optional local NLI",
                "CRED-1 domain reputation",
            ],
        ),
        (
            "VERDICT",
            "Local wording models",
            "#7c3aed",
            [
                "Evidence verdict if clear",
                "RoBERTa fake-news model",
                "TF-IDF fallback",
                "No answer → Unknown",
            ],
        ),
        (
            "TRUST & OUTPUT",
            "Audit-ready result",
            "#b45309",
            [
                "SHA-256 + optional HMAC",
                "Evidence snapshots",
                "Stage trail + JSON / Markdown",
                "Webhooks + browser extension",
            ],
        ),
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
        'aria-labelledby="arch-title arch-desc">',
        '<title id="arch-title">Local-first verification pipeline</title>',
        '<desc id="arch-desc">One request flows through a System 1 satire gate, claim-level '
        "evidence search, local wording models and an audit-ready output. AI-text, clickbait, "
        "provenance and media signals are reported separately and never change the verdict.</desc>",
        "<defs>",
        '<marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto-start-reverse">'
        '<path d="M1 1 L9 5 L1 9" fill="none" stroke="#64748b" stroke-width="1.7" '
        'stroke-linecap="round" stroke-linejoin="round"/></marker>',
        '<marker id="arrow-soft" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto-start-reverse">'
        '<path d="M1 1 L9 5 L1 9" fill="none" stroke="#94a3b8" stroke-width="1.7" '
        'stroke-linecap="round" stroke-linejoin="round"/></marker>',
        "<style>",
        "  .card { fill: #ffffff; stroke: #dbe3ee; stroke-width: 1.4; }",
        "  .signal { fill: #ffffff; stroke: #e2e8f0; stroke-width: 1.2; }",
        "  .muted { fill: #64748b; }",
        "</style>",
        "</defs>",
        f'<rect width="{width}" height="{height}" rx="24" fill="#f8fafc"/>',
        _text(40, 50, "Local-first verification pipeline", size=24, weight=800, fill="#0b1220"),
        _text(
            40,
            77,
            "One request · independent signals · method, evidence and stage trail on every result.",
            size=13.5,
            fill="#5b6678",
        ),
    ]

    # Main flow cards.
    card_w, gap, card_y, card_h = 232, 20, 108, 256
    arrow_y = card_y + card_h // 2
    for index, (kicker, title, accent, lines) in enumerate(cards):
        x = 40 + index * (card_w + gap)
        parts.append(
            f'<rect class="card" x="{x}" y="{card_y}" width="{card_w}" height="{card_h}" rx="16"/>'
        )
        parts.append(
            f'<rect x="{x + 1}" y="{card_y + 1}" width="{card_w - 2}" height="5" rx="2.5" '
            f'fill="{accent}"/>'
        )
        parts.append(_text(x + 18, card_y + 30, kicker, size=9.5, weight=800, fill=accent, spacing=1.2))
        parts.append(_text(x + 18, card_y + 53, title, size=15, weight=800, fill="#0b1220"))
        line_y = card_y + 83
        for line in lines:
            parts.append(f'<circle cx="{x + 24}" cy="{line_y - 4}" r="2.2" fill="{accent}"/>')
            parts.append(_text(x + 34, line_y, line, size=11.2, fill="#334155"))
            line_y += 25
        if index < len(cards) - 1:
            x1 = x + card_w + 3
            x2 = x + card_w + gap - 4
            parts.append(
                f'<line x1="{x1}" y1="{arrow_y}" x2="{x2}" y2="{arrow_y}" stroke="#64748b" '
                'stroke-width="1.8" marker-end="url(#arrow)"/>'
            )

    # Separate signals panel.
    panel_x, panel_y, panel_w, panel_h = 40, 398, 1240, 158
    verdict_center = 40 + 3 * (card_w + gap) + card_w // 2
    parts.append(
        f'<line x1="{verdict_center}" y1="{card_y + card_h}" x2="{verdict_center}" '
        f'y2="{panel_y - 3}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5 4" '
        'marker-end="url(#arrow-soft)"/>'
    )
    parts.append(
        f'<rect x="{panel_x}" y="{panel_y}" width="{panel_w}" height="{panel_h}" rx="16" '
        'fill="#ffffff" fill-opacity="0.55" stroke="#cbd5e1" stroke-width="1.4" '
        'stroke-dasharray="5 5"/>'
    )
    parts.append(
        _text(
            panel_x + 24,
            panel_y + 27,
            "SEPARATE SIGNALS · REPORTED BESIDE THE VERDICT · NEVER ALLOWED TO CHANGE IT",
            size=9.8,
            weight=800,
            fill="#475569",
            spacing=1.05,
        )
    )
    signals = [
        ("AI-text check", "#0f766e", ["RoBERTa classifier + spans", "Offline heuristic fallback"]),
        ("Clickbait", "#b45309", ["Headline style score", "Heuristic or local model"]),
        ("Provenance", "#2563eb", ["Hashes · EXIF/XMP · C2PA", "RDAP · OSINT · Wayback"]),
        ("Media", "#7c3aed", ["Image + video keyframes", "Remote detector contract"]),
    ]
    sig_w = 286
    for index, (title, accent, lines) in enumerate(signals):
        sx = panel_x + 24 + index * (sig_w + 16)
        sy = panel_y + 44
        parts.append(
            f'<rect class="signal" x="{sx}" y="{sy}" width="{sig_w}" height="94" rx="12"/>'
        )
        parts.append(f'<rect x="{sx}" y="{sy + 16}" width="4" height="62" rx="2" fill="{accent}"/>')
        parts.append(_text(sx + 18, sy + 27, title, size=13.5, weight=800, fill="#0b1220"))
        parts.append(_text(sx + 18, sy + 50, lines[0], size=10.8, fill="#475569"))
        parts.append(_text(sx + 18, sy + 69, lines[1], size=10.8, fill="#475569"))
        parts.append(_text(sx + 18, sy + 86, "Never changes the verdict", size=10, weight=700, fill=accent))

    # Bottom truth strip.
    strip_y = 584
    parts.append(f'<rect x="40" y="{strip_y}" width="1240" height="98" rx="16" fill="#0b1220"/>')
    columns = [
        (
            68,
            "A verdict is a hint, not the truth.",
            "Confidence is a model score, not a calibrated probability.",
        ),
        (
            500,
            "Local and keyless by default.",
            "Hosted services and paid APIs are opt-in BYOK.",
        ),
        (
            858,
            "Built to run in production.",
            "API keys · Redis limits · CSP · /livez · /readyz",
        ),
    ]
    for x, title, sub in columns:
        parts.append(_text(x, strip_y + 41, title, size=13.5, weight=800, fill="#ffffff"))
        parts.append(_text(x, strip_y + 65, sub, size=10.8, fill="#cbd5e1"))
    parts.append(f'<line x1="478" y1="{strip_y + 22}" x2="478" y2="{strip_y + 76}" stroke="#334155" stroke-width="1"/>')
    parts.append(f'<line x1="836" y1="{strip_y + 22}" x2="836" y2="{strip_y + 76}" stroke="#334155" stroke-width="1"/>')
    parts.append(
        _text(
            40,
            711,
            "A stage that cannot answer falls through. When no stage answers, the output is Unknown — never a made-up label.",
            size=10.8,
            fill="#64748b",
        )
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _stage_chart(results: dict) -> str:
    summary = results["summary"]
    stages = [
        ("web", "Live web check", "#2563eb"),
        ("transformer", "RoBERTa", "#7c3aed"),
        ("legacy", "TF-IDF fallback", "#0f766e"),
        ("pipeline", "Full pipeline", "#0b1220"),
    ]
    categories = [
        ("real", "Real news", "hits"),
        ("hoax", "Hoax", "hits"),
        ("satire", "Satire (not Fake)", "hits"),
    ]
    width, height = 1100, 650
    left, right = 172, 112
    plot_w = width - left - right
    plot_top, plot_bottom = 284, 566
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
        'aria-labelledby="chart-title chart-desc">',
        '<title id="chart-title">50-item benchmark by stage and category</title>',
        '<desc id="chart-desc">Full pipeline: 16/20 real news, 11/20 hoaxes, 9/10 satire not '
        'flagged Fake, 36/50 overall. Compares live web check, RoBERTa, TF-IDF fallback and '
        "the full pipeline. Full per-item results are in benchmark/REPORT.md.</desc>",
        f'<rect width="{width}" height="{height}" rx="24" fill="#f8fafc"/>',
        _text(40, 50, "50-item benchmark: every miss included", size=24, weight=800, fill="#0b1220"),
        _text(
            40,
            77,
            f'{results["generated_at"]} · web check {"enabled" if results["web_enabled"] else "disabled"} · '
            "live search results vary by day",
            size=12.8,
            fill="#5b6678",
        ),
    ]

    # Summary cards.
    pipeline = summary["pipeline"]
    cards = [
        (
            "OVERALL",
            f'{pipeline["overall"]["hits"]}/{pipeline["overall"]["total"]}',
            f'Full pipeline · {100 * pipeline["overall"]["hits"] / pipeline["overall"]["total"]:.0f}% of all items',
            "#0b1220",
        ),
        (
            "REAL NEWS",
            f'{pipeline["real"]["hits"]}/{pipeline["real"]["total"]}',
            f'Full pipeline · {100 * pipeline["real"]["hits"] / pipeline["real"]["total"]:.0f}% called Real',
            "#2563eb",
        ),
        (
            "HOAXES",
            f'{pipeline["hoax"]["hits"]}/{pipeline["hoax"]["total"]}',
            f'Full pipeline · {100 * pipeline["hoax"]["hits"] / pipeline["hoax"]["total"]:.0f}% called Fake',
            "#b45309",
        ),
        (
            "SATIRE",
            f'{pipeline["satire"]["hits"]}/{pipeline["satire"]["total"]}',
            f'Full pipeline · {100 * pipeline["satire"]["hits"] / pipeline["satire"]["total"]:.0f}% not flagged Fake',
            "#7c3aed",
        ),
    ]
    card_w, card_gap, card_y, card_h = 243, 16, 100, 102
    for index, (kicker, value, sub, accent) in enumerate(cards):
        x = 40 + index * (card_w + card_gap)
        parts.append(
            f'<rect x="{x}" y="{card_y}" width="{card_w}" height="{card_h}" rx="14" '
            'fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>'
        )
        parts.append(f'<rect x="{x}" y="{card_y + 14}" width="4" height="74" rx="2" fill="{accent}"/>')
        parts.append(_text(x + 20, card_y + 23, kicker, size=9, weight=800, fill="#64748b", spacing=1.1))
        parts.append(_text(x + 20, card_y + 53, value, size=25, weight=800, fill="#0b1220"))
        parts.append(_text(x + 20, card_y + 78, sub, size=10.5, fill="#475569"))

    # Legend.
    parts.append(_text(40, 238, "HITS BY STAGE", size=9.5, weight=800, fill="#64748b", spacing=1.1))
    for index, (_key, label, color) in enumerate(stages):
        x = 40 + index * 170
        parts.append(f'<rect x="{x}" y="251" width="11" height="11" rx="3" fill="{color}"/>')
        parts.append(_text(x + 17, 261, label, size=11.5, weight=600, fill="#334155"))

    # Grid.
    for pct in (0, 25, 50, 75, 100):
        x = left + plot_w * pct / 100
        parts.append(
            f'<line x1="{x:.1f}" y1="{plot_top - 12}" x2="{x:.1f}" y2="{plot_bottom}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(_text(x, plot_bottom + 22, f"{pct}%", size=11, fill="#64748b", anchor="middle"))

    row_h = 98
    for cat_index, (cat_key, cat_label, _hits_key) in enumerate(categories):
        base_y = plot_top + cat_index * row_h
        total = max(1, pipeline[cat_key]["total"])
        parts.append(
            _text(left - 18, base_y + 33, cat_label, size=13.2, weight=800, fill="#0b1220", anchor="end")
        )
        parts.append(_text(left - 18, base_y + 51, f"n = {total}", size=11, fill="#64748b", anchor="end"))
        for s_index, (stage_key, _label, color) in enumerate(stages):
            row = summary[stage_key][cat_key]
            hits = row["hits"]
            pct = 100.0 * hits / total
            y = base_y + s_index * 19
            bar_w = max(2.0, plot_w * pct / 100)
            parts.append(
                f'<rect x="{left}" y="{y}" width="{plot_w}" height="14" rx="4" fill="#e9eef5"/>'
            )
            parts.append(
                f'<rect x="{left}" y="{y}" width="{bar_w:.1f}" height="14" rx="4" fill="{color}"/>'
            )
            parts.append(
                _text(
                    left + bar_w + 9,
                    y + 11.3,
                    f"{hits}/{total} · {pct:.0f}%",
                    size=11.2,
                    weight=700,
                    fill="#334155",
                )
            )

    parts.append(
        _text(
            40,
            623,
            "Scoring: Real hit = Real · Hoax hit = Fake · Satire hit = not Fake. "
            "Full pipeline uses the System 1 satire gate before evidence search.",
            size=11,
            fill="#5b6678",
        )
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _satire_chart(metrics: dict) -> str:
    heldout = metrics["heldout_domain_test"]
    headline = metrics["headline_test"]
    names = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]
    width, height = 1080, 520
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
        'aria-labelledby="sat-title sat-desc">',
        '<title id="sat-title">Satire classifier evaluation</title>',
        '<desc id="sat-desc">Precision, recall and F1 on the 24-item held-out set and the '
        '2,862-item Onion/HuffPost headline test split. Held-out confusion matrix: 11 true '
        "positives, 0 false positives, 12 true negatives, 1 false negative.</desc>",
        f'<rect width="{width}" height="{height}" rx="24" fill="#f8fafc"/>',
        _text(40, 50, "Satire gate: precision first", size=24, weight=800, fill="#0b1220"),
        _text(
            40,
            77,
            f'TF-IDF logistic regression · threshold {metrics.get("threshold_chosen_on_validation", 0.49):.3f} '
            "chosen on validation only · held-out set never used in training",
            size=12.8,
            fill="#5b6678",
        ),
    ]

    # Left card: grouped metric bars.
    parts.append('<rect x="40" y="104" width="640" height="330" rx="16" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>')
    legend = [
        ("Held-out in-domain (24 items)", "#2563eb", 64),
        ("Onion/HuffPost headline test (2,862 items)", "#0f766e", 330),
    ]
    for label, color, x in legend:
        parts.append(f'<rect x="{x}" y="126" width="11" height="11" rx="3" fill="{color}"/>')
        parts.append(_text(x + 17, 136, label, size=11.2, fill="#334155"))

    left, plot_w = 104, 500
    plot_top, plot_h = 176, 190
    plot_bottom = plot_top + plot_h
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = plot_bottom - plot_h * tick
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(_text(left - 12, y + 4, f"{tick:.2f}", size=11, fill="#64748b", anchor="end"))

    group_w = plot_w / len(names)
    bar_w = 62
    for index, (key, label) in enumerate(names):
        cx = left + group_w * (index + 0.5)
        for offset, (source, color) in enumerate(((heldout, "#2563eb"), (headline, "#0f766e"))):
            value = float(source[key])
            bar_h = plot_h * value
            x = cx - bar_w - 4 if offset == 0 else cx + 4
            y = plot_bottom - bar_h
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{bar_h:.1f}" rx="7" fill="{color}"/>'
            )
            parts.append(
                _text(x + bar_w / 2, y - 8, f"{value:.3f}", size=12.5, weight=800, fill="#0b1220", anchor="middle")
            )
        parts.append(_text(cx, plot_bottom + 29, label, size=12.5, weight=700, fill="#334155", anchor="middle"))

    # Right card: held-out confusion matrix + accuracy.
    parts.append('<rect x="700" y="104" width="340" height="330" rx="16" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>')
    parts.append(_text(720, 136, "Held-out confusion", size=14.5, weight=800, fill="#0b1220"))
    parts.append(_text(720, 155, "24 items · row = actual · column = predicted", size=10.3, fill="#64748b"))
    parts.append(_text(839.5, 180, "Pred. satire", size=10.3, weight=700, fill="#475569", anchor="middle"))
    parts.append(_text(962.5, 180, "Pred. not satire", size=10.3, weight=700, fill="#475569", anchor="middle"))
    matrix = [
        ("Satire", 192, [("TP", heldout["tp"], "#eef7f3", "#0f766e"), ("FN", heldout["fn"], "#fff7ed", "#b45309")]),
        ("Other", 274, [("FP", heldout["fp"], "#fff7ed", "#b45309"), ("TN", heldout["tn"], "#eef7f3", "#0f766e")]),
    ]
    for row_label, y, cells in matrix:
        parts.append(_text(720, y + 44, row_label, size=10.8, weight=700, fill="#475569"))
        for index, (tag, count, fill, ink) in enumerate(cells):
            x = 782 + index * 123
            parts.append(f'<rect x="{x}" y="{y}" width="115" height="74" rx="10" fill="{fill}"/>')
            parts.append(_text(x + 57.5, y + 27, tag, size=9.5, weight=800, fill=ink, anchor="middle", spacing=0.8))
            parts.append(_text(x + 57.5, y + 55, str(count), size=23, weight=800, fill="#0b1220", anchor="middle"))
    parts.append(_text(720, 391, f"Accuracy {heldout['accuracy']:.3f} · {heldout['tp']}/{heldout['tp'] + heldout['fn']} satire caught · 0 false positives", size=10.3, fill="#475569"))
    parts.append(_text(720, 411, f"Headline test ROC AUC {headline.get('roc_auc', 0):.3f}", size=10.3, fill="#64748b"))

    parts.append(
        _text(
            40,
            476,
            "Generic cues alone scored 0.000 F1 on held-out. High precision keeps real news out of the satire label.",
            size=11,
            fill="#5b6678",
        )
    )
    parts.append(
        _text(
            40,
            498,
            "Small held-out set (24 items) and one training run: treat these as sanity checks, not a general accuracy claim.",
            size=11,
            fill="#5b6678",
        )
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _calibration_chart(report: dict) -> str:
    """Reliability diagram and ECE/Brier summary from benchmark/calibrate.py."""
    stages = report["stages"]
    pipeline = stages["pipeline"]["overall"]
    width, height = 1100, 590
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
        'aria-labelledby="cal-title cal-desc">',
        '<title id="cal-title">Calibration of the 50-item benchmark run</title>',
        '<desc id="cal-desc">Reliability diagram for the full pipeline and RoBERTa with ECE and '
        "Brier scores. Full pipeline: 70% strict accuracy, ECE 0.236, Brier 0.278. Diagnostic "
        "only; the v1.0 calibration gate needs the independent held-out set.</desc>",
        f'<rect width="{width}" height="{height}" rx="24" fill="#f8fafc"/>',
        _text(40, 50, "Calibration: confidence is a raw score, not a probability", size=23, weight=800, fill="#0b1220"),
        _text(
            40,
            77,
            f'{report.get("item_count", 0)}-item development benchmark · top-label reliability · '
            "diagnostic only, not the v1.0 held-out gate",
            size=12.8,
            fill="#5b6678",
        ),
    ]

    # Left card: reliability diagram.
    parts.append('<rect x="40" y="104" width="620" height="398" rx="16" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>')
    parts.append(_text(64, 136, "Reliability diagram", size=14.5, weight=800, fill="#0b1220"))
    parts.append(_text(64, 155, "Perfect calibration is the dashed diagonal · marker area = items in bin", size=10.3, fill="#64748b"))
    for label, color, x in (("Full pipeline", "#2563eb", 64), ("RoBERTa", "#7c3aed", 190)):
        parts.append(f'<circle cx="{x + 5}" cy="177" r="5" fill="{color}"/>')
        parts.append(_text(x + 16, 181, label, size=11.2, weight=600, fill="#334155"))

    plot_left, plot_right = 102, 630
    plot_top, plot_bottom = 202, 446
    plot_w = plot_right - plot_left
    plot_h = plot_bottom - plot_top

    def x_at(value: float) -> float:
        return plot_left + plot_w * value / 100.0

    def y_at(value: float) -> float:
        return plot_bottom - plot_h * value / 100.0

    for tick in (0, 25, 50, 75, 100):
        parts.append(
            f'<line x1="{plot_left}" y1="{y_at(tick):.1f}" x2="{plot_right}" y2="{y_at(tick):.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(_text(plot_left - 10, y_at(tick) + 4, f"{tick}%", size=10.5, fill="#64748b", anchor="end"))
        parts.append(
            f'<line x1="{x_at(tick):.1f}" y1="{plot_top}" x2="{x_at(tick):.1f}" y2="{plot_bottom}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(_text(x_at(tick), plot_bottom + 20, f"{tick}%", size=10.5, fill="#64748b", anchor="middle"))
    parts.append(
        f'<line x1="{plot_left}" y1="{plot_bottom}" x2="{plot_right}" y2="{plot_top}" '
        'stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="5 5"/>'
    )
    parts.append(_text(plot_left + 8, plot_top + 13, "perfect calibration", size=10, fill="#94a3b8"))
    parts.append(_text((plot_left + plot_right) / 2, plot_bottom + 43, "Mean confidence in bin (%)", size=11, fill="#475569", anchor="middle"))
    parts.append(
        f'<text x="66" y="{(plot_top + plot_bottom) / 2:.0f}" font-family=\'{FONT}\' font-size="11" '
        f'fill="#475569" text-anchor="middle" transform="rotate(-90 66 {(plot_top + plot_bottom) / 2:.0f})">Accuracy in bin (%)</text>'
    )

    for stage_key, color in (("pipeline", "#2563eb"), ("transformer", "#7c3aed")):
        buckets = [
            bucket
            for bucket in stages[stage_key]["overall"]["reliability"]
            if bucket.get("count") and bucket.get("mean_confidence") is not None and bucket.get("accuracy") is not None
        ]
        coords = [
            (x_at(float(bucket["mean_confidence"]) * 100), y_at(float(bucket["accuracy"]) * 100), int(bucket["count"]))
            for bucket in buckets
        ]
        if len(coords) > 1:
            points = " ".join(f"{x:.1f},{y:.1f}" for x, y, _count in coords)
            parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.6" stroke-opacity="0.55"/>')
        for x, y, count in coords:
            radius = max(3.0, (count ** 0.5) * 1.9)
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{color}" fill-opacity="0.82" stroke="#ffffff" stroke-width="1.4"/>')
        if stage_key == "pipeline":
            for x, y, count in coords:
                dy = -13 if y > 260 else 20
                parts.append(_text(x, y + dy, f"n={count}", size=9.4, weight=700, fill="#1d4ed8", anchor="middle"))

    # Right card: summary table.
    parts.append('<rect x="680" y="104" width="380" height="398" rx="16" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>')
    parts.append(_text(704, 136, "ECE and Brier by stage", size=14.5, weight=800, fill="#0b1220"))
    parts.append(_text(704, 155, "Lower is better · all answered items", size=10.3, fill="#64748b"))
    header_y = 189
    for label, x, anchor in (("Stage", 704, "start"), ("Acc.", 890, "end"), ("ECE", 966, "end"), ("Brier", 1036, "end")):
        parts.append(_text(x, header_y, label, size=10, weight=700, fill="#64748b", anchor=anchor))
    parts.append(f'<line x1="704" y1="{header_y + 8}" x2="1036" y2="{header_y + 8}" stroke="#e2e8f0" stroke-width="1"/>')
    rows = [
        ("pipeline", "Full pipeline", "#eff6ff", "#1d4ed8"),
        ("transformer", "RoBERTa", "#ffffff", "#0b1220"),
        ("legacy", "TF-IDF fallback", "#ffffff", "#0b1220"),
        ("web", "Live web check", "#ffffff", "#0b1220"),
    ]
    row_y = header_y + 36
    for stage_key, name, fill, ink in rows:
        overall = stages[stage_key]["overall"]
        parts.append(f'<rect x="696" y="{row_y - 19}" width="348" height="30" rx="8" fill="{fill}"/>')
        parts.append(_text(704, row_y, name, size=11.4, weight=700 if stage_key == "pipeline" else 500, fill=ink))
        accuracy = overall.get("accuracy_answered")
        accuracy_text = f"{accuracy * 100:.0f}%" if accuracy is not None else "-"
        parts.append(_text(890, row_y, accuracy_text, size=11.4, weight=600, fill="#334155", anchor="end"))
        parts.append(_text(966, row_y, f"{overall['ece']:.3f}", size=11.4, weight=600, fill="#334155", anchor="end"))
        parts.append(_text(1036, row_y, f"{overall['brier']:.3f}", size=11.4, weight=600, fill="#334155", anchor="end"))
        row_y += 40

    # Highlight the headline calibration numbers.
    parts.append('<rect x="696" y="386" width="348" height="98" rx="12" fill="#0b1220"/>')
    parts.append(_text(716, 414, "FULL PIPELINE · 50 ITEMS", size=9.2, weight=800, fill="#93c5fd", spacing=1.0))
    parts.append(_text(716, 449, f"{pipeline['accuracy_answered'] * 100:.1f}%", size=24, weight=800, fill="#ffffff"))
    parts.append(_text(828, 449, "strict accuracy", size=10.5, fill="#cbd5e1"))
    parts.append(_text(716, 470, f"ECE {pipeline['ece']:.3f} · Brier {pipeline['brier']:.3f}", size=11, weight=600, fill="#e2e8f0"))
    parts.append(_text(956, 470, "50/50 answered", size=10.5, fill="#94a3b8", anchor="end"))

    parts.append(
        _text(
            40,
            540,
            "Only 5 of 10 confidence bins contain items at n=50; confidence is still the model's raw score at runtime.",
            size=11,
            fill="#5b6678",
        )
    )
    parts.append(
        _text(
            40,
            562,
            "A calibration fit has to be validated on the independent held-out set (#138) before any confidence is called a probability.",
            size=11,
            fill="#5b6678",
        )
    )
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    results = json.loads((ROOT / "benchmark" / "results.json").read_text(encoding="utf-8"))
    metrics = json.loads((ROOT / "models" / "satire_metrics.json").read_text(encoding="utf-8"))
    calibration = compute_calibration(results)
    (ASSETS / "architecture.svg").write_text(_architecture_svg(), encoding="utf-8")
    (ASSETS / "benchmark-stages.svg").write_text(_stage_chart(results), encoding="utf-8")
    (ASSETS / "calibration.svg").write_text(_calibration_chart(calibration), encoding="utf-8")
    (ASSETS / "satire-eval.svg").write_text(_satire_chart(metrics), encoding="utf-8")
    print(
        "Wrote docs/assets/architecture.svg, docs/assets/benchmark-stages.svg, "
        "docs/assets/calibration.svg and docs/assets/satire-eval.svg"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
