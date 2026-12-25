"""Generate a publication-quality Word (.docx) report for the v2 Federated Conformal RUL experiments."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor


NAVY = RGBColor(0x1B, 0x36, 0x5D)
SLATE = RGBColor(0x4A, 0x55, 0x68)
ACCENT = RGBColor(0x2B, 0x6C, 0xB0)
DARK_TEXT = RGBColor(0x1A, 0x20, 0x2C)
HEADER_HEX = "1B365D"
ALT_ROW_HEX = "F0F4F8"
CALLOUT_BG = "EBF4FF"
WARN_BG = "FFF5F5"
WARN_BORDER = "C53030"
INFO_BORDER = "2B6CB0"
GOOD_BG = "F0FFF4"
GOOD_BORDER = "2F855A"


def _set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=55, bottom=55, left=75, right=75) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _add_callout(
    doc: Document,
    title: str,
    body: str,
    bg_hex: str = CALLOUT_BG,
    border_hex: str = INFO_BORDER,
    title_rgb: RGBColor = NAVY,
) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.9)
    _set_cell_shading(cell, bg_hex)
    _set_cell_margins(cell, top=100, bottom=100, left=150, right=130)
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{border_hex}"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(borders)
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    r_title = p.add_run(title + "\n")
    r_title.bold = True
    r_title.font.size = Pt(9.5)
    r_title.font.color.rgb = title_rgb
    r_body = p.add_run(body)
    r_body.font.size = Pt(8.8)
    r_body.font.color.rgb = DARK_TEXT
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def _add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    font_size: float = 7.4,
) -> None:
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"
    tbl.autofit = True

    hdr_row = tbl.rows[0]
    for i, h in enumerate(headers):
        cell = hdr_row.cells[i]
        _set_cell_shading(cell, HEADER_HEX)
        _set_cell_margins(cell, top=60, bottom=60, left=45, right=45)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i > 0 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(str(h))
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row_data in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        bg = ALT_ROW_HEX if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_data):
            cell = row.cells[c_idx]
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=48, bottom=48, left=45, right=45)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(str(val))
            run.font.size = Pt(font_size)
            run.font.color.rgb = DARK_TEXT
            if c_idx == 0:
                run.bold = True

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(6)


def _add_h1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(4)
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="12" w:space="3" w:color="{HEADER_HEX}"/>'
        f'</w:pBdr>'
    )
    pPr.append(pBdr)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(13)
    r.font.color.rgb = NAVY


def _add_h2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(10.5)
    r.font.color.rgb = ACCENT


def _add_body(doc: Document, text: str, space_after: float = 5) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(text)
    r.font.size = Pt(9.2)
    r.font.color.rgb = DARK_TEXT


def _add_bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.12
    rl = p.add_run(lead)
    rl.bold = True
    rl.font.size = Pt(9.0)
    rl.font.color.rgb = NAVY
    rt = p.add_run(text)
    rt.font.size = Pt(9.0)
    rt.font.color.rgb = DARK_TEXT


def _add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.75) -> None:
    if not img_path.exists():
        _add_body(doc, f"[Missing figure: {img_path}]")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(img_path), width=Inches(width_in))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_before = Pt(0)
    cp.paragraph_format.space_after = Pt(8)
    cr = cp.add_run(caption)
    cr.italic = True
    cr.font.size = Pt(8.2)
    cr.font.color.rgb = SLATE


def _parse_md_table(md_path: Path) -> tuple[list[str], list[list[str]]]:
    lines = [ln.strip() for ln in md_path.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("|")]
    if len(lines) < 3:
        return [], []
    headers = [c.strip() for c in lines[0].strip("|").split("|")]
    rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[2:]]
    return headers, rows


def build_report_v2(results_dir: Path, out_docx: Path) -> None:
    doc = Document()

    # Page margins
    for section in doc.sections:
        section.top_margin = Inches(0.65)
        section.bottom_margin = Inches(0.65)
        section.left_margin = Inches(0.65)
        section.right_margin = Inches(0.65)

    # Normal style
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(9.2)
    normal.font.color.rgb = DARK_TEXT

    # ---------------- TITLE BANNER ----------------
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    bcell = banner.cell(0, 0)
    bcell.width = Inches(7.2)
    _set_cell_shading(bcell, HEADER_HEX)
    _set_cell_margins(bcell, top=220, bottom=220, left=240, right=240)
    bp = bcell.paragraphs[0]
    bp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    bp.paragraph_format.space_after = Pt(6)
    rt = bp.add_run("TRUSTWORTHY FEDERATED RUL PREDICTION (v2)\n")
    rt.bold = True
    rt.font.size = Pt(18)
    rt.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    rs = bp.add_run(
        "CNN-BiLSTM-Attention, Personalized FedAvg (pFedAvg), Huber Loss, and "
        "Horizon-Aware Conformal Calibration on NASA C-MAPSS"
    )
    rs.font.size = Pt(10.5)
    rs.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    mp = doc.add_paragraph()
    mp.paragraph_format.space_before = Pt(6)
    mp.paragraph_format.space_after = Pt(10)
    mr = mp.add_run(
        "Dataset: NASA C-MAPSS (FD001–FD004)   |   Seeds: 5 ([42, 101, 202, 303, 404])   |   "
        "Hardware: NVIDIA GeForce RTX 3050 Ti (4 GB VRAM, CUDA 12.8)   |   50 / 50 Runs Completed"
    )
    mr.font.size = Pt(8.2)
    mr.font.color.rgb = SLATE

    # ---------------- EXECUTIVE SUMMARY ----------------
    _add_h1(doc, "1. Executive Summary")
    _add_body(
        doc,
        "This report documents the v2 upgrade of the fed_conformal_rul pipeline while preserving all "
        "original v1 results (results/) for a direct before-vs-after comparison. Across 5 independent "
        "random seeds and all four private C-MAPSS turbofan operators (FD001–FD004), v2 simultaneously "
        "improves point prediction accuracy, reduces asymmetric NASA PHM08 penalty scores, lowers federated "
        "communication overhead, achieves near-exact 90% prediction interval coverage on every operator, "
        "and slashes critical end-of-life (<30 cycles) interval widths by more than 2×.",
    )

    _add_callout(
        doc,
        "KEY v2 IMPROVEMENTS AT A GLANCE",
        "• Point Accuracy (v1 FedProx → v2 pFedAvg): Mean RMSE improved 21.77 → 20.96 (-0.81 uncapped; 15.38 capped-125). "
        "Mean NASA score dropped 3801 → 3252 (-549 uncapped; 1415 capped-125).\n"
        "• Personalized FL (pFedAvg): Beat both FedAvg and FedProx on RMSE, NASA score, AND communication (216.0 MB vs. 226.5 MB). "
        "On FD003, pFedAvg (15.24 / 13.71 RMSE, 495 / 447 NASA) outperformed even Centralized training (15.49 / 14.30 RMSE, 700 / 664 NASA).\n"
        "• Horizon-Aware Conformal Calibration: Achieved 88.8%–91.7% capped-125 coverage across all four operators "
        "(every gap within ±1.7 pp of the 90.0% target) with ZERO coverage anomalies, while reducing <30-cycle interval width "
        "from 42–49 cycles to just 14–20 cycles.\n"
        "• GPU Efficiency: Compact CNN_BiLSTM_Attn (185,538 params, 0.708 MB) trained with only 1.212 GB peak VRAM on RTX 3050 Ti (4 GB).",
        bg_hex=GOOD_BG,
        border_hex=GOOD_BORDER,
        title_rgb=RGBColor(0x22, 0x54, 0x3D),
    )

    # ---------------- ARCHITECTURE & METHODOLOGY ----------------
    _add_h1(doc, "2. v2 Architecture & Algorithmic Upgrades")
    _add_bullet(
        doc,
        "CNN_BiLSTM_Attn Backbone (models.py): ",
        "14 aligned sensors × 50-cycle windows → Conv1d(14→64, k=3, pad=1) + ReLU + Dropout(0.15) → "
        "2-layer BiLSTM(64, bidirectional=True, dropout=0.2, output=128) → additive temporal attention pooling "
        "(128→64→Tanh→1 softmax) → personalized LayerNorm(128) (local_norm) → MLP(128→64→1 or →3 for QR) (local_head). "
        "Total: 185,538 params (point) / 185,668 params (QR), 0.708 MB float32.",
    )
    _add_bullet(
        doc,
        "Loss & Optimization (federated.py): ",
        "Replaced MSE with HuberLoss(delta=5.0) for point models (keeping pinball loss for QR) with --loss mse|huber CLI control. "
        "Added CosineAnnealingLR across the full budget (40 rounds × 2 local epochs = 80 equiv. epochs, eta_min=1e-5), "
        "AdamW(lr=1e-3, weight_decay=1e-4), and gradient clipping at norm 1.0.",
    )
    _add_bullet(
        doc,
        "Personalized FedAvg — pFedAvg (federated.py): ",
        "Shares and sample-weight-averages only the shared backbone (conv, bilstm, attention). "
        "Each operator (FD001–FD004) keeps local_norm and local_head strictly local. Verified in smoke testing with "
        "max_shared_diff = 0.00e+00 and max_local_diff = 0.3191–0.6224.",
    )
    _add_bullet(
        doc,
        "Z-Score Outlier Clipping (data_clients.py): ",
        "Clipped standardized sensor values to [-6.0, 6.0] after per-cluster training-only normalization to prevent "
        "noisy/small operating-regime clusters on FD002/FD004 from injecting gradient spikes.",
    )
    _add_bullet(
        doc,
        "Horizon-Aware Mondrian Conformal Calibration (calibration.py): ",
        "Partitions each operator's local calibration residuals |y − ŷ| into 3 predicted-RUL zones: "
        "Critical (ŷ < 30), Mid-life (30 ≤ ŷ < 80), and Early-life (ŷ ≥ 80), applying finite-sample quantile "
        "ceil((n+1)(1−α))/n per zone with fallback to the operator marginal quantile if n_engines < 10. "
        "Evaluated alongside both full-window calibration and last-cycle calibration (horizon_conformal_last_cycle).",
    )
    _add_bullet(
        doc,
        "Dual Evaluation (metrics.py): ",
        "Every run logs both standard uncapped NASA test RUL metrics and capped-125 metrics (min(y_true, 125)) "
        "aligned with the piecewise-linear training/calibration target (MAX_RUL = 125), plus per-zone PICP and MPIW.",
    )

    # ---------------- ZERO-RETRAIN CAP-125 DIAGNOSTIC ----------------
    _add_h1(doc, "3. Root-Cause Diagnostic: Uncapped vs. Capped-125 Test RUL")
    _add_body(
        doc,
        "Before retraining v2, a zero-retrain diagnostic evaluated existing v1 checkpoints (results/preds/*.npz) "
        "against capped-125 test RUL. On C-MAPSS, 11.0% of FD001, 22.0% of FD002, 15.0% of FD003, and 27.0% of FD004 "
        "test engines have true uncapped RUL > 125 cycles, while models are trained and calibrated against piecewise-linear "
        "targets capped at 125. That single target mismatch explained the apparent v1 undercoverage on FD002 and FD004.",
    )
    _add_styled_table(
        doc,
        ["Method (v1)", "Operator", "RMSE (Uncap)", "RMSE (Cap125)", "ΔRMSE", "NASA (Uncap)", "NASA (Cap125)", "Regime PICP (Uncap → Cap125)"],
        [
            ["FedProx", "FD001", "16.81 ± 0.94", "15.94 ± 0.88", "-0.86", "665.4", "628.0", "90.6% → 91.2%"],
            ["FedProx", "FD002", "26.26 ± 1.14", "16.48 ± 1.63", "-9.78", "7535.0", "2500.9", "81.7% → 92.8%"],
            ["FedProx", "FD003", "16.51 ± 1.28", "15.02 ± 1.46", "-1.50", "862.5", "791.9", "89.0% → 90.6%"],
            ["FedProx", "FD004", "27.51 ± 0.61", "15.84 ± 0.38", "-11.68", "6141.9", "1607.8", "72.0% → 89.6%"],
            ["Centralized", "FD002", "25.74 ± 1.28", "13.99 ± 1.25", "-11.75", "5714.7", "1054.3", "76.0% → 91.7%"],
            ["Centralized", "FD004", "27.14 ± 0.67", "15.03 ± 0.42", "-12.11", "5627.6", "1309.3", "69.0% → 87.5%"],
        ],
        font_size=7.4,
    )

    # ---------------- v1 vs v2 COMPARISON ----------------
    _add_h1(doc, "4. Direct Before-vs-After Comparison (v1 vs. v2)")
    _add_body(
        doc,
        "Mean performance across all four operators (FD001–FD004) and 5 random seeds. "
        "v1 uses CNN_LSTM + MSE + constant LR + proposed_regime_conformal_local. "
        "v2 uses CNN_BiLSTM_Attn + Huber(δ=5) + CosineAnnealingLR + z-clip [-6, 6] + horizon_conformal_local.",
    )
    h_v1v2, r_v1v2 = _parse_md_table(results_dir / "summary_v1_vs_v2.md")
    if h_v1v2:
        _add_styled_table(doc, h_v1v2, r_v1v2, font_size=7.0)

    # ---------------- v2 POINT PREDICTION RESULTS ----------------
    _add_h1(doc, "5. v2 Point Prediction Accuracy (Uncapped / Capped-125)")
    pt_df = pd.read_csv(results_dir / "summary_point_table.csv")
    _add_styled_table(doc, list(pt_df.columns), pt_df.astype(str).values.tolist(), font_size=6.8)
    _add_figure(
        doc,
        results_dir / "figures" / "fig1_rmse_by_operator.png",
        "Figure 1: v2 per-operator test RMSE across 5 seeds comparing Local-Only, FedAvg, FedProx, pFedAvg, and Centralized "
        "on both uncapped (left) and capped-125 (right) NASA test RUL.",
    )

    # ---------------- v2 UNCERTAINTY QUANTIFICATION ----------------
    _add_h1(doc, "6. v2 Uncertainty Quantification & Horizon-Aware Conformal Results")
    _add_body(
        doc,
        "All UQ methods evaluated on the target federated method (pFedAvg, 5 seeds). Zone columns show "
        "empirical capped-125 coverage and mean width as PICP(MPIW).",
    )
    iv_df = pd.read_csv(results_dir / "summary_interval_table.csv")
    _add_styled_table(doc, list(iv_df.columns), iv_df.astype(str).values.tolist(), font_size=6.6)

    _add_figure(
        doc,
        results_dir / "figures" / "fig2_coverage_vs_target.png",
        "Figure 2: Empirical coverage (PICP@90%) vs. the 90% nominal target line for pFedAvg across 5 seeds, "
        "showing uncapped (left) vs. capped-125 (right) evaluation.",
    )
    _add_figure(
        doc,
        results_dir / "figures" / "fig3_coverage_vs_mpiw.png",
        "Figure 3: Coverage vs. interval width (MPIW) trade-off on capped-125 test RUL. "
        "Horizon Conformal (star) achieves sharper intervals while maintaining ~90% coverage across all operators.",
    )
    _add_figure(
        doc,
        results_dir / "figures" / "fig4_horizon_zone_analysis.png",
        "Figure 4: Per-zone (<30, 30–80, ≥80 predicted RUL) interval width (top) and coverage (bottom) "
        "comparing Local Conformal vs. Horizon Conformal under pFedAvg. In the critical <30-cycle zone, "
        "Horizon Conformal cuts interval width by more than 2.5× while preserving ~85%–98% coverage.",
    )

    # ---------------- ANOMALIES & DISCUSSION ----------------
    _add_h1(doc, "7. Observations, Remaining Anomalies & Next Steps")
    _add_callout(
        doc,
        "REMAINING ANOMALY: NON-IID SAMPLE-SIZE WEIGHTING BIAS",
        "While pFedAvg beat both FedAvg and FedProx across the board and beat Centralized on FD003 (15.24 / 13.71 vs. 15.49 / 14.30 RMSE), "
        "its capped-125 RMSE remained higher than Local-Only on FD001 (15.64 vs. 13.83), FD002 (16.66 vs. 13.32), and FD004 (15.54 vs. 14.37). "
        "Because FD002/FD004 contain ~2.5×–3× more training windows and 6 operating regimes, standard sample-weighted averaging dominates "
        "the shared backbone, pulling single-regime FD001 slightly away from its local optimum.",
        bg_hex=WARN_BG,
        border_hex=WARN_BORDER,
        title_rgb=RGBColor(0x9B, 0x2C, 0x2C),
    )
    _add_bullet(
        doc,
        "Why last-cycle calibration fails: ",
        "horizon_conformal_last_cycle undercovers severely (20.4%–61.9% capped-125) because C-MAPSS train/cal engines run to failure (RUL=0), "
        "producing degenerate near-zero residuals that do not match truncated test engines. Full-window calibration is essential.",
    )
    _add_bullet(
        doc,
        "Why Deep Ensemble & QR undercover: ",
        "Direct multi-seed Deep Ensembles (46.0%–69.8% capped) and uncalibrated Quantile Regression (71.0%–77.0% capped) "
        "both fail to reach nominal 90% coverage without conformal post-calibration.",
    )
    _add_bullet(
        doc,
        "Recommended next steps for v3: ",
        "(1) Add 1–2 local fine-tuning epochs per operator after pFedAvg convergence to close the remaining gap to Local-Only on FD001/FD002/FD004; "
        "(2) Test equal-client weighting vs. sample-count weighting; "
        "(3) Combine regime-aware and horizon-aware conditioning for multi-regime fleets (FD002/FD004).",
    )

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    print(f"[REPORT SAVED] {out_docx} ({out_docx.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_report_v2(
        results_dir=Path("results_v2"),
        out_docx=Path("Trustworthy_Federated_RUL_Report_v2.docx"),
    )
