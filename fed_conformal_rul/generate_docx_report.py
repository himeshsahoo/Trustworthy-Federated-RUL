"""Generate a shareable, publication-quality Word (.docx) report from experiment outputs."""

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


def _set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=60, bottom=60, left=90, right=90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _add_callout(doc: Document, title: str, body: str, bg_hex: str = CALLOUT_BG, border_hex: str = INFO_BORDER) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.5)
    _set_cell_shading(cell, bg_hex)
    _set_cell_margins(cell, top=110, bottom=110, left=160, right=140)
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
    r_title.font.color.rgb = NAVY if border_hex == INFO_BORDER else RGBColor(0x9B, 0x2C, 0x2C)
    r_body = p.add_run(body)
    r_body.font.size = Pt(9.0)
    r_body.font.color.rgb = DARK_TEXT
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def _add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], font_size: float = 8.0, col_widths: list[float] | None = None) -> None:
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"
    tbl.autofit = True

    # Header row
    hdr_row = tbl.rows[0]
    for i, h in enumerate(headers):
        cell = hdr_row.cells[i]
        _set_cell_shading(cell, HEADER_HEX)
        _set_cell_margins(cell, top=70, bottom=70, left=60, right=60)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i > 0 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(str(h))
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        if col_widths:
            cell.width = Inches(col_widths[i])

    # Data rows
    for r_idx, row_data in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        bg = ALT_ROW_HEX if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_data):
            cell = row.cells[c_idx]
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=55, bottom=55, left=60, right=60)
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
            if col_widths:
                cell.width = Inches(col_widths[c_idx])

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(6)


def _add_h1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(13.5)
    r.font.color.rgb = NAVY
    # Bottom accent border
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="3" w:color="2B6CB0"/></w:pBdr>')
    pPr.append(pBdr)


def _add_h2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(10.5)
    r.font.color.rgb = ACCENT


def _add_body(doc: Document, text: str, space_after: float = 5.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(text)
    r.font.size = Pt(9.5)
    r.font.color.rgb = DARK_TEXT


def _add_bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.12
    r1 = p.add_run(lead)
    r1.bold = True
    r1.font.size = Pt(9.5)
    r1.font.color.rgb = DARK_TEXT
    r2 = p.add_run(text)
    r2.font.size = Pt(9.5)
    r2.font.color.rgb = DARK_TEXT


def _add_code_block(doc: Document, code: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.5)
    _set_cell_shading(cell, "F7FAFC")
    _set_cell_margins(cell, top=80, bottom=80, left=120, right=120)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="4" w:color="CBD5E0"/>'
            f'<w:left w:val="single" w:sz="4" w:color="CBD5E0"/>'
            f'<w:bottom w:val="single" w:sz="4" w:color="CBD5E0"/>'
            f'<w:right w:val="single" w:sz="4" w:color="CBD5E0"/>'
            f'</w:tcBorders>'
        )
    )
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.08
    r = p.add_run(code)
    r.font.name = "Consolas"
    r.font.size = Pt(8.0)
    r.font.color.rgb = RGBColor(0x1A, 0x20, 0x2C)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def _add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.3) -> None:
    if not img_path.exists():
        _add_body(doc, f"[Missing figure: {img_path}]")
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(8.5)
    r.font.color.rgb = SLATE


def build_report(root: Path) -> Path:
    doc = Document()

    # Global page margins
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.7)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)
        # Running footer
        footer = section.footer
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = fp.add_run("Trustworthy Federated RUL Prediction Across Different Operators  |  NASA C-MAPSS Benchmark Report")
        fr.font.size = Pt(7.5)
        fr.font.color.rgb = SLATE

    # Default font
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(9.5)
    normal.font.color.rgb = DARK_TEXT

    # ==================== COVER PAGE ====================
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(60)
    p_tag = doc.add_paragraph()
    p_tag.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt = p_tag.add_run("MAJOR PROJECT  •  EXPERIMENTAL DOCUMENTATION & BENCHMARK REPORT")
    rt.bold = True
    rt.font.size = Pt(9.5)
    rt.font.color.rgb = ACCENT

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(18)
    p_title.paragraph_format.space_after = Pt(10)
    r_main = p_title.add_run("Trustworthy Federated\nRemaining Useful Life Prediction\nAcross Different Operators")
    r_main.bold = True
    r_main.font.size = Pt(24)
    r_main.font.color.rgb = NAVY

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(30)
    r_sub = p_sub.add_run(
        "Reproducible, Leak-Free PyTorch & Split Conformal Prediction Study\n"
        "on NASA C-MAPSS (FD001, FD002, FD003, FD004)"
    )
    r_sub.font.size = Pt(12)
    r_sub.font.color.rgb = SLATE

    # Metadata box on cover page
    meta_rows = [
        ["Dataset", "NASA C-MAPSS Turbofan Engine Degradation (FD001, FD002, FD003, FD004)"],
        ["Private Operators", "4 isolated clients (1 subset per operator; raw data never leaves client)"],
        ["Hardware / GPU", "NVIDIA GeForce RTX 3050 Ti Laptop GPU (4.00 GB VRAM, CUDA 12.8, cuDNN 91900)"],
        ["Software Stack", "Python 3.10 (.venv), PyTorch 2.11.0+cu128, NumPy, Pandas, scikit-learn, Matplotlib"],
        ["Experiment Scale", "50 training runs (5 seeds: 42, 101, 202, 303, 404) + 6 Deep Ensembles"],
        ["Target Coverage", "90% nominal coverage (alpha = 0.10) via finite-sample split conformal calibration"],
        ["Total Wall Time", "186.26 minutes (~3.1 hours) on CUDA; fully resumable checkpointing"],
        ["Generated Artifacts", "results/raw_results.csv, summary tables (.md/.csv), 4 × 300 DPI figures, .npz predictions"],
    ]
    _add_styled_table(doc, ["Attribute", "Specification"], meta_rows, font_size=8.8, col_widths=[1.75, 4.75])

    doc.add_paragraph().paragraph_format.space_before = Pt(30)
    p_note = doc.add_paragraph()
    p_note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rn = p_note.add_run("All results in this document were executed directly from the reproducible codebase in fed_conformal_rul/.")
    rn.italic = True
    rn.font.size = Pt(8.5)
    rn.font.color.rgb = SLATE

    doc.add_page_break()

    # ==================== EXECUTIVE SUMMARY ====================
    _add_h1(doc, "Executive Summary")
    _add_body(
        doc,
        "This report documents the complete design, verification, execution, and empirical evaluation of a "
        "privacy-preserving, uncertainty-aware Federated Learning suite for Remaining Useful Life (RUL) prediction "
        "across four heterogeneous engine operators represented by the NASA C-MAPSS benchmark (FD001–FD004). "
        "Using a shared Hybrid CNN-LSTM architecture trained strictly on CUDA, we evaluate four training paradigms "
        "(Local-Only, FedAvg, FedProx, Centralized) alongside five uncertainty quantification and split conformal "
        "calibration methods targeting 90% prediction interval coverage.",
    )
    _add_callout(
        doc,
        "KEY TAKEAWAYS",
        "1. Regime-Aware Normalization Is Critical: Removing local KMeans operating-condition normalization nearly "
        "doubles mean FedProx RMSE (21.77 → 37.24 cycles), inflates NASA PHM08 scores by 10×–18×, and widens prediction intervals by 1.6×–2.0×.\n"
        "2. Conformal Calibration Outperforms Uncalibrated UQ: Uncalibrated Deep Ensemble (30.2%–54.0%) and direct "
        "Quantile Regression (52.7%–67.8%) severely undercover. Proposed Regime-Aware Local Conformal hits 90.6% on FD001 "
        "and 89.0% on FD003 with < 2.5 ms calibration time.\n"
        "3. Near-Centralized Federated Accuracy With Zero Raw Data Sharing: FedAvg (mean RMSE 21.68) and FedProx (21.77) "
        "track Local-Only (21.54) and remain within ~1.1–1.2 cycles of Centralized (20.54) while exchanging only 87.34 MB total over 40 rounds.\n"
        "4. Important Label-Space Shift Discovery: On FD002 (81.7%) and FD004 (72.0%), capped calibration labels (MAX_RUL = 125) "
        "underestimate residuals for test engines whose uncapped true RUL exceeds 125 cycles, explaining the > 5 pp coverage gap.",
    )

    # ==================== 1. ENVIRONMENT & CODEBASE ====================
    _add_h1(doc, "1. Environment, CUDA Verification & Codebase Structure")
    _add_body(
        doc,
        "All training and inference were enforced strictly on the NVIDIA GPU via verify_cuda_or_die(), which fails "
        "loudly if CUDA is unavailable rather than silently falling back to CPU. Training uses GPU-resident batching "
        "(~228 MB total windowed dataset kept in VRAM) to eliminate CPU-to-GPU transfer overhead.",
    )
    env_rows = [
        ["GPU Device", "NVIDIA GeForce RTX 3050 Ti Laptop GPU (4095 MiB / 4.00 GB VRAM)"],
        ["Driver / CUDA", "NVIDIA Driver 621.40 | PyTorch CUDA Runtime 12.8 | cuDNN 91900"],
        ["Python / PyTorch", "Python 3.10 (.venv) | PyTorch 2.11.0+cu128"],
        ["Scientific Stack", "NumPy 2.2.6, Pandas 2.3.3, scikit-learn 1.7.2, SciPy 1.15.3, Matplotlib 3.10.9"],
        ["Random Seeds", "[42, 101, 202, 303, 404] across Python, NumPy, PyTorch, and cuDNN deterministic mode"],
    ]
    _add_styled_table(doc, ["Component", "Verified Value"], env_rows, font_size=8.5, col_widths=[1.7, 4.8])

    _add_h2(doc, "1.1 Modular Project Files (fed_conformal_rul/)")
    mod_rows = [
        ["utils.py", "Strict CUDA verification (fail-loud), GPU logging, deterministic seeding."],
        ["data_clients.py", "Isolated OperatorClient loading, engine-wise 65/15/20 splits, local KMeans regime norm, sliding windows."],
        ["models.py", "Shared CNN_LSTM (point) and CNN_LSTM_QR (3-quantile [q05, q50, q95]) architectures + pinball loss."],
        ["federated.py", "GPU-resident training loops for local_only, centralized, fedavg, and fedprox (mu=0.01)."],
        ["calibration.py", "Deep Ensemble, Quantile Reg., histogram Shared Conformal, Local Conformal, Proposed Regime Conformal."],
        ["metrics.py", "RMSE, MAE, asymmetric NASA PHM08 score, PICP@90%, coverage gap, MPIW, per-regime coverage."],
        ["run_experiments.py", "Fast CUDA smoke test + resumable 5-seed experiment runner with JSON/CSV checkpointing."],
        ["summarize_results.py", "Generates summary Markdown/CSV tables, 4 × 300 DPI academic figures, and anomaly checks."],
    ]
    _add_styled_table(doc, ["Module", "Responsibility"], mod_rows, font_size=8.3, col_widths=[1.7, 4.8])

    # ==================== 2. DATASET & LEAK-FREE SETUP ====================
    _add_h1(doc, "2. Dataset & Leak-Free Federated Operator Setup")
    _add_body(
        doc,
        "Each NASA C-MAPSS subset (FD001–FD004) is encapsulated as a private OperatorClient whose raw sensor "
        "trajectories never leave the client object. The dataset was imported to data/CMAPSSData/ and verified "
        "against official engine counts.",
    )
    split_rows = [
        ["FD001", "100 / 100", "65 / 15 / 20", "10,020", "2,400", "3,311", "1", "1 (Single Fault)"],
        ["FD002", "260 / 259", "169 / 39 / 52", "26,286", "6,411", "8,322", "6", "1 (Single Fault)"],
        ["FD003", "100 / 100", "65 / 15 / 20", "13,841", "2,416", "3,563", "1", "2 (Multi Fault)"],
        ["FD004", "249 / 248", "162 / 37 / 50", "31,387", "7,358", "10,303", "6", "2 (Multi Fault)"],
    ]
    _add_styled_table(
        doc,
        ["Operator", "Engines (Tr/Te)", "Split (Tr/Val/Cal)", "Train Win*", "Val Win*", "Cal Win*", "k", "Fault Modes"],
        split_rows,
        font_size=8.0,
    )
    p_fn = doc.add_paragraph()
    r_fn = p_fn.add_run("*Window counts shown for seed=42 (window length = 50 cycles, stride = 1). Zero engine overlap between splits.")
    r_fn.italic = True
    r_fn.font.size = Pt(7.8)
    r_fn.font.color.rgb = SLATE

    _add_bullet(doc, "Engine-Wise 3-Way Split: ", "65% train / 15% validation / 20% calibration performed strictly at the engine level so windows from the same engine never cross splits.")
    _add_bullet(doc, "RUL Target Policy: ", "Piecewise linear RUL capped at MAX_RUL = 125 for train/val/cal; official uncapped NASA RUL_FD00x.txt preserved for last-cycle test evaluation.")
    _add_bullet(doc, "Aligned Feature Space: ", "Fixed common informative intersection of 14 sensors (s_2, s_3, s_4, s_7, s_8, s_9, s_11, s_12, s_13, s_14, s_15, s_17, s_20, s_21), dropping constant sensors (s_1, s_5, s_6, s_10, s_16, s_18, s_19) with zero val/cal/test leakage.")
    _add_bullet(doc, "Local Regime-Aware Normalization: ", "KMeans fitted on [op_1, op_2, op_3] using ONLY local train data (k=6 for FD002/FD004; k=1 for FD001/FD003). Sensors are standardized within each operating cluster (epsilon/tiny-cluster fallback to global train mean/std). Cluster IDs are retained for regime-aware conformal calibration. Ablation sets use_regime_norm=False (global z-score only).")
    _add_bullet(doc, "Test Evaluation Windowing: ", "Last 50 cycles per test engine; engines shorter than 50 cycles are left-padded with their first cycle.")

    # ==================== 3. MODELS & TRAINING REGIMES ====================
    _add_h1(doc, "3. Shared Model Architecture & Training Regimes")
    arch_rows = [
        ["Backbone (Shared)", "Conv1d(14 → 64, kernel=3, pad=1) + ReLU → 2-layer LSTM(hidden=64, dropout=0.2) → LayerNorm(64)"],
        ["Point Head (CNN_LSTM)", "MLP(64 → 32 → 1) with ReLU; MSE loss; 71,553 params (0.273 MB float32)"],
        ["Quantile Head (CNN_LSTM_QR)", "MLP(64 → 32 → 3) outputting [q05, q50, q95]; Pinball loss (alpha=0.10); 71,619 params (0.273 MB)"],
        ["Optimizer & Schedule", "AdamW (lr=1e-3, weight_decay=1e-4), gradient clipping 1.0, batch size 256"],
        ["Training Budget", "40 global rounds × 2 local epochs (80 equivalent epochs for Local-Only / Centralized)"],
        ["Model Selection", "Best checkpoint selected by mean validation RMSE across operators (q50 RMSE for QR)"],
    ]
    _add_styled_table(doc, ["Design Choice", "Specification"], arch_rows, font_size=8.3, col_widths=[1.85, 4.65])

    _add_bullet(doc, "local_only: ", "Each operator trains an independent model on its own local train split only (0 MB communication).")
    _add_bullet(doc, "centralized: ", "Upper-bound reference pooling all 4 operators' locally normalized train splits together.")
    _add_bullet(doc, "fedavg: ", "Synchronous sample-weighted Federated Averaging across the 4 operators (87.34 MB point / 87.43 MB QR total round-trip communication over 40 rounds).")
    _add_bullet(doc, "fedprox: ", "Same synchronous rounds/epochs as FedAvg plus proximal penalty (mu/2) ||w − w_global||² with mu = 0.01.")

    # ==================== 4. CALIBRATION METHODS ====================
    _add_h1(doc, "4. Uncertainty Quantification & Conformal Calibration")
    _add_body(
        doc,
        "Five uncertainty/calibration methods were evaluated at nominal target coverage 1 − alpha = 0.90 (90%). "
        "All prediction intervals are sanitized to guarantee physical validity (0 ≤ lower ≤ y_pred ≤ upper). "
        "For split conformal calibration on C-MAPSS, full sliding windows from held-out calibration engines (client.cal) "
        "are used rather than degenerate last-cycle labels (since run-to-failure calibration engines all end at RUL = 0, "
        "whereas test engines are truncated across mid-life RUL values). For the proposed regime-aware method, "
        "fallback to the operator's marginal quantile triggers whenever a cluster has fewer than 10 unique calibration engines.",
    )
    uq_rows = [
        ["Deep Ensemble", "Mean ± 1.645 × std across the 5 seed point models per operator (no conformal calibration)."],
        ["Quantile Regression", "Direct [q05, q95] interval from CNN_LSTM_QR with non-crossing sort (no conformal calibration)."],
        ["Shared Conformal", "Privacy-preserving split conformal quantile aggregated from 2,000-bin integer residual histograms (no raw residuals shared)."],
        ["Local Conformal", "Per-operator finite-sample split conformal quantile ceil((n+1)(1−alpha))/n on absolute residuals |y − y_hat|."],
        ["Proposed Regime Conformal", "Per-operator, per-operating-cluster finite-sample split conformal quantile with < 10 calibration-engine fallback to marginal."],
    ]
    _add_styled_table(doc, ["Method", "Description"], uq_rows, font_size=8.3, col_widths=[1.85, 4.65])

    doc.add_page_break()

    # ==================== 5. RESULTS ====================
    _add_h1(doc, "5. Experimental Results (5 Seeds: 42, 101, 202, 303, 404)")

    _add_h2(doc, "5.1 Point Prediction Accuracy & Regime-Normalization Ablation")
    pt_df = pd.read_csv(root / "results" / "summary_point_table.csv")
    _add_styled_table(doc, list(pt_df.columns), pt_df.values.tolist(), font_size=6.8)
    _add_figure(
        doc,
        root / "results" / "figures" / "fig1_rmse_by_operator.png",
        "Figure 1: Per-operator test RMSE (mean ± std across 5 seeds) comparing Local-Only, FedAvg, FedProx, and Centralized training.",
    )

    _add_h2(doc, "5.2 Prediction Interval Trustworthiness & Calibration (FedProx, Target = 90%)")
    iv_df = pd.read_csv(root / "results" / "summary_interval_table.csv")
    _add_styled_table(doc, list(iv_df.columns), iv_df.values.tolist(), font_size=7.0)
    _add_figure(
        doc,
        root / "results" / "figures" / "fig2_coverage_vs_target.png",
        "Figure 2: Empirical coverage (PICP@90%) vs. the 90% nominal target line across all 5 uncertainty/calibration methods (FedProx, 5 seeds).",
    )
    _add_figure(
        doc,
        root / "results" / "figures" / "fig3_coverage_vs_mpiw.png",
        "Figure 3: Coverage vs. Mean Prediction Interval Width (MPIW) trade-off across operators for FedProx.",
        width_in=6.5,
    )
    _add_figure(
        doc,
        root / "results" / "figures" / "fig4_regime_coverage_heatmap.png",
        "Figure 4: Per-regime coverage heatmap across the 6 flight clusters on FD002 and FD004 (Plain Local vs. Proposed Regime-Aware Conformal).",
        width_in=6.4,
    )

    # ==================== 6. FINDINGS & ANOMALIES ====================
    _add_h1(doc, "6. Key Scientific Findings & Flagged Anomalies")
    _add_callout(
        doc,
        "AUTOMATED ANOMALY CHECK RESULTS",
        "• FedProx (mu=0.01) slightly trailed Local-Only RMSE on FD001 (16.81 vs. 15.98), FD003 (16.51 vs. 16.36), "
        "and FD004 (27.51 vs. 27.32), while outperforming it on FD002 (26.26 vs. 26.49).\n"
        "• Proposed Regime Conformal coverage fell > 5 pp below the 90% target on FD002 (81.7%, gap -8.3 pp) "
        "and FD004 (72.0%, gap -18.0 pp).",
        bg_hex=WARN_BG,
        border_hex=WARN_BORDER,
    )
    _add_bullet(
        doc,
        "1. Regime-Aware Normalization Delivers a Massive ~2× Win: ",
        "Removing local KMeans operating-condition normalization degraded FedProx mean RMSE from 21.77 → 37.24 cycles "
        "(FedAvg: 21.68 → 38.07), increased NASA PHM08 scores by 10×–18×, and inflated interval widths (MPIW) by 1.6×–2.0×. "
        "Local operating-condition normalization is essential before federated aggregation across heterogeneous operators.",
    )
    _add_bullet(
        doc,
        "2. Conformal Calibration Fixes Severe Uncalibrated Undercoverage: ",
        "Deep Ensemble (30.2%–54.0%) and direct Quantile Regression (52.7%–67.8%) dramatically undercover because "
        "between-seed variance and pinball training do not guarantee finite-sample coverage. Split conformal calibration "
        "immediately reaches 90.6% (FD001) and 89.0% (FD003) at < 2.5 ms calibration cost per operator.",
    )
    _add_bullet(
        doc,
        "3. Root Cause of FD002/FD004 Coverage Gap (Label-Space Shift): ",
        "Training and calibration targets use piecewise capping at MAX_RUL = 125, while NASA's official test RUL_FD00x.txt "
        "is uncapped (exceeding 125 cycles on several FD002/FD004 test engines). Consequently, predictions saturate near "
        "120–125 cycles and incur large tail residuals absent from the capped calibration set. Future work should evaluate "
        "adaptive/shifted conformal calibration or uncapped/higher-cap RUL targets for multi-regime fleets.",
    )
    _add_bullet(
        doc,
        "4. Federated vs. Local & Centralized Trade-off: ",
        "FedAvg (21.68) and FedProx (21.77) remain within ~0.1–0.2 RMSE of Local-Only (21.54) and ~1.1–1.2 RMSE of "
        "Centralized (20.54) without sharing any raw sensor data. Tuning mu across {0.001, 0.01, 0.1} or increasing "
        "local client heterogeneity weighting may further improve FedProx on FD001/FD003.",
    )

    # ==================== 7. REPRODUCIBILITY ====================
    _add_h1(doc, "7. Reproducibility Guide")
    _add_body(doc, "Run the following commands from the project root in PowerShell to reproduce all experiments, tables, figures, and this report:")
    _add_code_block(
        doc,
        "# 1. Create venv and install CUDA PyTorch + dependencies\n"
        'C:\\Users\\Himes\\AppData\\Local\\Programs\\Python\\Python310\\python.exe -m venv .venv\n'
        ".\\.venv\\Scripts\\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128\n"
        ".\\.venv\\Scripts\\python.exe -m pip install numpy pandas scikit-learn scipy matplotlib python-docx\n\n"
        "# 2. Run fast CUDA smoke test (1 round, 2 local epochs)\n"
        ".\\.venv\\Scripts\\python.exe -m fed_conformal_rul.run_experiments --smoke-test --data-dir data/CMAPSSData\n\n"
        "# 3. Run full resumable 5-seed experiment suite (skips completed configs automatically)\n"
        ".\\.venv\\Scripts\\python.exe -m fed_conformal_rul.run_experiments --data-dir data/CMAPSSData `\n"
        "  --results-dir results --rounds 40 --local-epochs 2 --batch-size 256 --mu 0.01 --seeds 42 101 202 303 404\n\n"
        "# 4. Generate Markdown/CSV summary tables and 300 DPI figures\n"
        ".\\.venv\\Scripts\\python.exe -m fed_conformal_rul.summarize_results --results-dir results --target-regime fedprox\n\n"
        "# 5. Regenerate this Word documentation (.docx)\n"
        ".\\.venv\\Scripts\\python.exe -m fed_conformal_rul.generate_docx_report",
    )

    out_path = root / "Trustworthy_Federated_RUL_Report.docx"
    doc.save(str(out_path))
    print(f"[REPORT GENERATED] {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return out_path


if __name__ == "__main__":
    build_report(Path("."))
