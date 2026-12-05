"""Build slides/FloodGuard-AI_presentation.pptx from the project's reports and figures.

Run after the pipeline (bash run.sh pipeline):
    .venv/bin/python slides/build_slides.py
"""
import json
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG, REP = ROOT / "reports/figures", ROOT / "reports"
OUT = ROOT / "slides/FloodGuard-AI_presentation.pptx"

# ---- palette: deep river navy dominates, river blue supports, flood red is the one sharp accent ----
NAVY, RIVER, ICE, FLOOD = "0B2545", "1D6FA3", "DCEAF5", "D64545"
INK, MUTED, LIGHT, WHITE, GREEN = "1B2733", "5B6775", "F2F6FA", "FFFFFF", "1A8A5A"
METRIC_COLORS = {"accuracy": "2A78D6", "precision": "EB6834", "recall": "1BAF7A", "f1": "EDA100", "f2": "7A4FC9"}
HEAD, BODY = "Cambria", "Calibri"
W, H = 13.333, 7.5

quality = json.loads((REP / "data_quality.json").read_text())
cleaning = json.loads((REP / "cleaning_report.json").read_text())
feats = json.loads((REP / "feature_selection.json").read_text())
meta = json.loads((ROOT / "models/floodguard_model_metadata.json").read_text())
split = json.loads((ROOT / "data/split/split_summary.json").read_text())
base_test = pd.read_csv(REP / "baseline/test_metrics.csv", index_col=0)
base_cv = pd.read_csv(REP / "baseline/cv_metrics.csv", index_col=0)
ms_cv = pd.read_csv(REP / "model_selection/cv_train_metrics.csv", index_col=0)
ms_test = pd.read_csv(REP / "model_selection/test_metrics.csv", index_col=0)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
prs.core_properties.title = "FloodGuard-AI: 3-day flood warning"
prs.core_properties.subject = "Advanced Applied AI, Week 1 project"


def rgb(h):
    return RGBColor.from_string(h)


def bg(slide, color):
    fill = slide.background.fill
    fill.solid(); fill.fore_color.rgb = rgb(color)


def text(slide, x, y, w, h, runs, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None, spacing=None):
    """runs: str, or list of paragraphs; a paragraph is a str or a list of (text, {bold, color, size}) runs."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing:
            p.space_after = Pt(spacing)
        parts = para if isinstance(para, list) else [(para, {})]
        for t, o in parts:
            r = p.add_run(); r.text = t
            f = r.font
            f.name = o.get("font", font); f.size = Pt(o.get("size", size)); f.bold = o.get("bold", bold)
            f.color.rgb = rgb(o.get("color", color))
    return box


def card(slide, x, y, w, h, fill=WHITE, line=None, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.06
    s.fill.solid(); s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line); s.line.width = Pt(1)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def badge(slide, x, y, label, fill=RIVER, size=0.62, font_size=15):
    """The deck's motif: a solid circle with a short label."""
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(size), Inches(size))
    c.fill.solid(); c.fill.fore_color.rgb = rgb(fill); c.line.fill.background(); c.shadow.inherit = False
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label
    r.font.size = Pt(font_size); r.font.bold = True; r.font.name = BODY; r.font.color.rgb = rgb(WHITE)
    return c


def title(slide, t, sub=None, dark=False):
    text(slide, 0.6, 0.42, W - 1.2, 0.75, t, size=34, font=HEAD, bold=True, color=WHITE if dark else NAVY,
         name="Title")
    if sub:
        text(slide, 0.6, 1.17, W - 1.2, 0.45, sub, size=16, color=ICE if dark else MUTED, name="Subtitle")


def footer(slide, n, dark=False):
    text(slide, 0.6, H - 0.42, 8, 0.3, "FloodGuard-AI · Ohio River at Cannelton, Indiana (USGS 03303280)",
         size=10, color=ICE if dark else MUTED)
    text(slide, W - 1.6, H - 0.42, 1.0, 0.3, str(n), size=10, color=ICE if dark else MUTED, align=PP_ALIGN.RIGHT)


def picture(slide, path, x, y, w, h, name=None):
    """Fit an image inside the box (x, y, w, h), keeping its proportions, centred."""
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    pic = slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    if name:
        pic.name = name
    return pic


def metrics_chart(slide, table, x, y, w, h, chart_title, names=None, metrics=("accuracy", "precision", "recall", "f1", "f2")):
    data = CategoryChartData()
    data.categories = names or list(table.index)
    labels = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "f2": "F2"}
    for m in metrics:
        data.add_series(labels[m], [round(float(v), 2) for v in table[m]])
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), data)
    ch = gf.chart
    ch.has_title = True
    ch.chart_title.text_frame.text = chart_title
    tp = ch.chart_title.text_frame.paragraphs[0]
    tp.runs[0].font.size = Pt(14); tp.runs[0].font.bold = True; tp.runs[0].font.name = BODY
    tp.runs[0].font.color.rgb = rgb(INK)
    ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.BOTTOM; ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(11); ch.legend.font.name = BODY; ch.legend.font.color.rgb = rgb(MUTED)
    ch.font.name = BODY
    va = ch.value_axis
    va.maximum_scale = 1.0; va.minimum_scale = 0; va.major_unit = 0.25
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb("E1E5EA")
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(10); va.tick_labels.font.color.rgb = rgb(MUTED)
    va.tick_labels.number_format = "0.00"; va.tick_labels.number_format_is_linked = False
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(11); ca.tick_labels.font.color.rgb = rgb(INK)
    ca.format.line.color.rgb = rgb("B9C2CC")
    plot = ch.plots[0]
    plot.gap_width = 60; plot.overlap = 0
    for s, m in zip(plot.series, metrics):
        s.format.fill.solid(); s.format.fill.fore_color.rgb = rgb(METRIC_COLORS[m])
        if m == "f2":                      # label only the deciding metric, so labels never collide
            dl = s.data_labels
            dl.show_value = True
            dl.number_format = "0.00"; dl.number_format_is_linked = False
            dl.font.size = Pt(11); dl.font.bold = True; dl.font.color.rgb = rgb(METRIC_COLORS[m])
            dl.position = XL_LABEL_POSITION.OUTSIDE_END
    return gf


n = 0


def new_slide(dark=False):
    global n
    n += 1
    s = prs.slides.add_slide(BLANK)
    bg(s, NAVY if dark else WHITE)
    footer(s, n, dark)
    return s


# =============== 0. Cover: title, group members, the app ===============
MEMBERS = [
    ("ISHIMWE Lucie Karlise", "ishimweluciekarlise@gmail.com"),
    ("Emmanuel Niyodusenga", "emmyniyod@gmail.com"),
    ("Pierre Damien IRAGUHA", "irpdamien99@gmail.com"),
    ("Enatha Mukantwari", "Mukantwari-ntwarie@gmail.com"),
    ("Jerome Uwimpuhwe", "jeromeuwimpuhwe@gmail.com"),
]
s = new_slide(dark=True)
fill = s.background.fill
fill.gradient(); fill.gradient_angle = 45
fill.gradient_stops[0].color.rgb = rgb("0A2A66"); fill.gradient_stops[0].position = 0
fill.gradient_stops[1].color.rgb = rgb("3E8AD6"); fill.gradient_stops[1].position = 1.0
text(s, 0.6, 0.55, 12.2, 1.1, "Can we see a flood coming?", size=56, bold=True, color=WHITE, name="Title")
text(s, 0.6, 1.75, 12.2, 0.6, "Early warning for the Ohio River, from raw data to a working app", size=26, color=WHITE)
text(s, 0.6, 2.85, 6.9, 0.45, "Group members", size=22, bold=True, color=WHITE)
rows = len(MEMBERS) + 1
tbl_shape = s.shapes.add_table(rows, 2, Inches(0.6), Inches(3.4), Inches(6.9), Inches(0.5 * rows))
tbl_shape.name = "Group members"
tbl = tbl_shape.table
tbl.columns[0].width, tbl.columns[1].width = Inches(3.15), Inches(3.75)
for r, (name, mail) in enumerate([("Names", "Email")] + MEMBERS):
    tbl.rows[r].height = Inches(0.5)
    for c, val in enumerate((name, mail)):
        cell = tbl.cell(r, c)
        cell.fill.solid(); cell.fill.fore_color.rgb = rgb("1F6FD1" if r == 0 else ("E8EFF8" if r % 2 else "D5E3F4"))
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = cell.margin_right = Inches(0.15)
        tf = cell.text_frame; tf.word_wrap = True
        para = tf.paragraphs[0]; para.text = ""
        run = para.add_run(); run.text = val
        run.font.name = BODY; run.font.size = Pt(16 if r == 0 else 15); run.font.bold = (r == 0 or c == 0)
        run.font.color.rgb = rgb(WHITE if r == 0 else NAVY)
card(s, 7.95, 2.95, 4.8, 3.72, fill=WHITE, name="App frame")
picture(s, ROOT / "slides/app_screenshot.jpg", 8.07, 3.07, 4.56, 3.48, name="FloodGuard-AI web app")
text(s, 7.95, 6.75, 4.8, 0.3, "Our app: FloodGuard-AI", size=12, color=WHITE, align=PP_ALIGN.CENTER)

# =============== 1. Problem statement and solution ===============
s = new_slide(dark=True)
text(s, 0.6, 0.55, 8, 0.9, "FloodGuard-AI", size=48, font=HEAD, bold=True, color=WHITE)
text(s, 0.6, 1.45, 11, 0.5, "A 3-day flood warning for the Ohio River at Cannelton, Indiana", size=20, color=ICE)
for i, (head, lab, col, lines) in enumerate([
    ("The problem", "!", FLOOD, [
        "The Ohio River at Cannelton floods when its level reaches 42 ft (NOAA flood stage).",
        "People, farms and river traffic get little warning: a flood is often clear only the day before.",
        "One day is too short to move people, goods and barges.",
    ]),
    ("Our solution", "AI", GREEN, [
        "An AI model that reads 8 days of river level and 2 days of river flow, and gives the chance that the river is ≥ 42 ft in 3 days.",
        "Logistic Regression trained on 21 years of USGS data (2000–2020), tested on 2021–2025.",
        "A web app: enter the readings, get HIGH / NO HIGH RISK OF FLOOD with the reasons.",
    ]),
]):
    x = 0.6 + i * 6.15
    card(s, x, 2.35, 5.95, 3.75, fill="13325B")
    badge(s, x + 0.35, 2.65, lab, fill=col)
    text(s, x + 1.15, 2.7, 4.5, 0.55, head, size=24, font=HEAD, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.4, 3.55, 5.2, 2.9, lines, size=16, color=WHITE, spacing=10)

# =============== 2. Our dataset ===============
s = new_slide()
title(s, "Our dataset", "USGS gauge 03303280, Ohio River at Cannelton Dam, Indiana: daily means 2000–2025")
model_rows = quality["model_rows"]
flood_days = split["train"]["flood_days"] + split["test"]["flood_days"]
cells = [
    (f"{quality['calendar_rows']:,}", "days of data", "1 Jan 2000 – 31 Dec 2025, one row per day"),
    ("2", "measured variables", "river level (ft) and river flow (ft³/s)"),
    ("17", "engineered features", "lags, 1- and 3-day change, 3- and 7-day means, flow and its growth, season"),
    ("42 ft", "flood stage", "NOAA minor flood stage for this gauge"),
    (f"{flood_days}", "flood-in-3-days rows", f"only {flood_days / (split['train']['rows'] + split['test']['rows']):.1%} of the {split['train']['rows'] + split['test']['rows']:,} usable rows"),
    ("80 / 20", "train / test split", f"train 2000–2020 ({split['train']['rows']:,} days) · test 2021–2025 ({split['test']['rows']:,} days)"),
]
for i, (big, lab, small) in enumerate(cells):
    r, c = divmod(i, 3)
    x, y = 0.6 + c * 4.1, 1.95 + r * 2.55
    card(s, x, y, 3.9, 2.3, fill=LIGHT)
    text(s, x + 0.3, y + 0.25, 3.4, 0.8, big, size=36, font=HEAD, bold=True, color=FLOOD if lab.startswith("flood-in") else NAVY)
    text(s, x + 0.3, y + 1.05, 3.4, 0.4, lab, size=17, bold=True, color=INK)
    text(s, x + 0.3, y + 1.48, 3.4, 0.75, small, size=14, color=MUTED)

# =============== 3. How we cleaned the data ===============
s = new_slide()
title(s, "How we cleaned the data", "Raw file never edited · every statistic learned on train only · problems flagged, not hidden")
miss = quality["missing_values"]["stage_ft"]
audit_tr = cleaning["audit_before_cleaning"]["train"]
cells = [
    ("1", "Duplicates", f"{quality['exact_duplicate_measurements_removed']} exact duplicates and "
                        f"{audit_tr['duplicate_dates']} duplicate dates. The code removes exact copies and stops on "
                        "conflicting values for the same day."),
    ("2", "Missing values", f"{miss} river levels missing ({quality['missing_percent']['stage_ft']:.1f}%, mostly the "
                            f"2006–09 gauge outage). {cleaning['after_cleaning']['train']['rows_filled']} train rows filled "
                            "from the latest known level, then the train median; flagged."),
    ("3", "Invalid values", f"{quality['invalid_values_set_missing']} no-data codes or negative flows found; ranges "
                            "checked (level 10–51 ft, flow 1,570–784,000 ft³/s)."),
    ("4", "Future leakage", "Removed the level on day t+3 and its date: they hold the answer. Features use day t "
                            "and earlier only."),
    ("5", "Outliers kept", f"{audit_tr['stage_iqr_flagged_days_kept']} high river levels flagged by the IQR rule, kept: "
                           "they are real floods, not sensor errors."),
    ("6", "Split without leaks", "Chronological, never shuffled. The 3 days whose label falls in 2021 were dropped "
                                 "(purged) from train."),
]
for i, (num, head, body) in enumerate(cells):
    r, c = divmod(i, 3)
    x, y = 0.6 + c * 4.1, 1.95 + r * 2.55
    card(s, x, y, 3.9, 2.3, fill=LIGHT)
    badge(s, x + 0.25, y + 0.25, num, fill=RIVER, size=0.5, font_size=14)
    text(s, x + 0.9, y + 0.25, 2.9, 0.5, head, size=18, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.25, y + 0.9, 3.45, 1.35, body, size=14, color=INK)

# =============== 4. Correlation matrix (before) ===============
s = new_slide()
title(s, "Correlation matrix of our dataset", "18 cleaned features + target, train years 2000–2020")
picture(s, FIG / "correlation_matrix.png", 0.5, 1.7, 7.9, 5.3)
corr = feats["correlation"]
card(s, 8.75, 1.95, 4.0, 4.8, fill=LIGHT)
text(s, 9.05, 2.2, 3.5, 0.9, f"{corr['pairs_abs_r_ge_0.95']} of {corr['pairs']}", size=36, font=HEAD, bold=True, color=FLOOD)
text(s, 9.05, 3.05, 3.5, 0.6, "feature pairs have |r| ≥ 0.95: near copies", size=15, color=INK)
text(s, 9.05, 3.95, 3.5, 0.9, f"r = {corr['level_vs_flow_r']:.2f}", size=36, font=HEAD, bold=True, color=NAVY)
text(s, 9.05, 4.8, 3.5, 0.6, "river level vs river flow: they carry the same information", size=15, color=INK)
text(s, 9.05, 5.65, 3.5, 0.9, "Lags and 3/7-day means of the level are almost the level itself.", size=14, color=MUTED)

# =============== 5. Feature engineering: |r| <= 0.7 ===============
s = new_slide()
title(s, "Feature engineering: keep features with |r| ≤ 0.7",
      "A feature stays only if its correlation with every kept feature is at most 0.7 (level and 1-day rise first)")
picture(s, FIG / "correlation_matrix_selected.png", 0.5, 1.75, 6.2, 5.2)
kept_words = {"stage_ft": "river level today", "stage_change_1d": "rise over the last day",
              "day_of_year_sin": "time of year (sin)", "day_of_year_cos": "time of year (cos)",
              "stage_lag_7d": "river level 7 days ago", "discharge_growth_1d": "how fast the flow is growing"}
card(s, 7.0, 1.95, 5.75, 2.75, fill=LIGHT)
text(s, 7.3, 2.15, 5.2, 0.45, f"Kept: {len(feats['chosen_features'])} of {len(feats['chosen_features']) + len(feats['dropped_features'])} features", size=18, bold=True, color=GREEN)
text(s, 7.3, 2.7, 5.2, 1.9, [[(f, {"bold": True}), (f"  {kept_words[f]}", {"color": MUTED})] for f in feats["chosen_features"]],
     size=14, spacing=3)
card(s, 7.0, 4.9, 5.75, 1.95, fill=LIGHT)
text(s, 7.3, 5.1, 5.2, 0.45, f"Dropped: {len(feats['dropped_features'])} features", size=18, bold=True, color=FLOOD)
text(s, 7.3, 5.6, 5.2, 1.2, [
    "Raw river flow (4 features): r = 0.91–0.99 with the level",
    "Other lags, 3/7-day means and max: r = 0.87–0.98",
    "3-day change: r = 0.80 with the 1-day change"], size=14, spacing=3)

# =============== 6. Data distribution after feature engineering ===============
s = new_slide()
title(s, "Data distribution after feature engineering", "Imbalanced, and the test set is imbalanced like the training set")
picture(s, FIG / "dataset_distribution.png", 0.5, 1.75, 12.3, 3.75)
share = feats["flood_share"]
stats = [(f"{share['train']:.1%}", "of train days are 'flood in 3 days'", FLOOD),
         (f"{share['test']:.1%}", "of test days are 'flood in 3 days'", FLOOD),
         ("98.8%", "accuracy of 'always no flood': why we use F2", NAVY)]
for i, (big, lab, col) in enumerate(stats):
    x = 0.6 + i * 4.1
    card(s, x, 5.55, 3.9, 1.3, fill=LIGHT)
    text(s, x + 0.25, 5.65, 1.7, 1.1, big, size=30, font=HEAD, bold=True, color=col, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 1.95, 5.65, 1.85, 1.1, lab, size=14, color=INK, anchor=MSO_ANCHOR.MIDDLE)

# =============== 7. Outliers ===============
s = new_slide()
title(s, "Outliers: found with the IQR rule, kept on purpose", "Outside Q1 − 1.5·IQR … Q3 + 1.5·IQR (fences learned on train)")
picture(s, FIG / "outliers_boxplots.png", 0.5, 1.75, 12.3, 4.1)
o = {(r["feature"], r["part"]): r for r in feats["outliers_iqr_kept"]}
lv = o[("stage_ft", "train")]
for i, (big, lab) in enumerate([
        (f"{lv['outliers']}", f"train days above {lv['fence_high']:.1f} ft flagged as outliers"),
        (f"{lv['of which flood in 3 days']}", "of them are followed by a flood 3 days later"),
        ("0", "outliers deleted: these extremes are the floods we must predict")]):
    x = 0.6 + i * 4.1
    card(s, x, 5.95, 3.9, 0.95, fill=LIGHT)
    text(s, x + 0.25, 6.0, 1.1, 0.85, big, size=28, font=HEAD, bold=True, color=FLOOD if i < 2 else GREEN, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 1.35, 6.0, 2.45, 0.85, lab, size=13, color=INK, anchor=MSO_ANCHOR.MIDDLE)

# =============== 8. Baseline confusion matrix ===============
s = new_slide()
lr_tr = base_cv.loc["Logistic Regression"]; lr_te = base_test.loc["Logistic Regression"]
title(s, "Baseline model: confusion matrix", "Logistic Regression, default settings, warning at probability 0.5")
picture(s, FIG / "baseline_logreg_confusion_matrix.png", 0.5, 1.7, 8.6, 5.25)
card(s, 9.4, 1.95, 3.35, 4.9, fill=LIGHT)
text(s, 9.65, 2.15, 2.9, 4.6, [
    [("Catches almost every flood", {"bold": True, "color": GREEN})],
    f"Test: {int(lr_te.TP)} of {int(lr_te.TP + lr_te.FN)} flood days caught (recall {lr_te.recall:.2f}).",
    [("But too many false alarms", {"bold": True, "color": FLOOD})],
    f"Test: {int(lr_te.FP)} false alarms; only {lr_te.precision:.0%} of warnings were right.",
    [("Next step", {"bold": True, "color": NAVY})],
    "Tune the warning threshold to raise precision while keeping recall high.",
], size=14, spacing=8)

# =============== 9. Baseline models on all metrics ===============
s = new_slide()
title(s, "Baselines on all metrics", "Test years 2021–2025: accuracy alone would pick the useless 'always no flood' model")
metrics_chart(s, base_test, 0.5, 1.65, 8.9, 5.35, "Baselines - test 2021–2025",
              names=["Majority class", "Persistence", "Linear trend rule", "Logistic Regression"])
card(s, 9.7, 1.95, 3.05, 4.9, fill=LIGHT)
text(s, 9.95, 2.15, 2.6, 4.6, [
    [("Majority class", {"bold": True})], "0.99 accuracy, but F2 = 0: it never warns.",
    [("Persistence", {"bold": True})], f"Misses {int(base_test.loc['Persistence rule', 'FN'])} of 22 flood days: can't see a flood coming.",
    [("Linear trend rule", {"bold": True})], f"Good recall, {int(base_test.loc['Linear trend rule', 'FP'])} false alarms.",
    [("Logistic Regression", {"bold": True})], "Best recall: the model we improve next.",
], size=13, spacing=5)

# =============== 10. Training ===============
s = new_slide()
title(s, "Training the final model", "Baseline vs 3 challengers, tuned and compared on the training years only")
steps = [
    ("1", "Tune", "Each model tuned with GridSearchCV + TimeSeriesSplit on 2000–2020 (gap of 3 days between folds)."),
    ("2", "Choose the threshold", f"Warning threshold = best F2 on out-of-fold train predictions ({meta['decision_threshold']} for Logistic Regression)."),
    ("3", "Decide", "Keep the baseline unless a challenger's train-CV F2 is more than 0.01 higher."),
    ("4", "Test once", "Only then score every model on 2021–2025."),
]
for i, (num, head, body) in enumerate(steps):
    y = 1.85 + i * 1.22
    badge(s, 0.6, y + 0.05, num, fill=RIVER, size=0.55, font_size=15)
    text(s, 1.35, y, 4.6, 0.4, head, size=17, bold=True, color=NAVY)
    text(s, 1.35, y + 0.4, 4.6, 0.8, body, size=14, color=INK)
picture(s, FIG / "final_model_confusion_matrix.png", 6.2, 1.7, 6.7, 4.4)
fin = ms_test.loc[meta["model"]]
card(s, 6.4, 6.15, 6.35, 0.8, fill=LIGHT)
text(s, 6.6, 6.2, 6.0, 0.7, [[("Result: ", {"bold": True, "color": NAVY}),
                              (f"false alarms down from {int(lr_te.FP)} to {int(fin.FP)} on test, "
                               f"{int(fin.TP)} of 22 flood days still caught.", {})]],
     size=14, anchor=MSO_ANCHOR.MIDDLE)

# =============== 11. Train vs test on different models ===============
s = new_slide()
title(s, "Train and test results on different models",
      f"Decision: keep {meta['model']}, the highest F2 in training and on test")
names = ["Logistic Reg.", "Random Forest", "Gradient Boost.", "Trend rule"]
metrics_chart(s, ms_cv, 0.5, 1.6, 6.15, 4.75, "Training (cross-validation)", names=names)
metrics_chart(s, ms_test, 6.7, 1.6, 6.15, 4.75, "Test 2021–2025", names=names)
card(s, 0.6, 6.45, 12.15, 0.6, fill=LIGHT)
others = ms_test.drop(index=meta["model"])
text(s, 0.8, 6.45, 11.8, 0.6, [[(f"Logistic Regression has by far the fewest false alarms ({int(fin.FP)} vs "
                                 f"{int(others.FP.min())}–{int(others.FP.max())}), so the best F2", {"bold": True}),
                                (f"; recall on test is {int(others.TP.min())}–{int(others.TP.max())} of 22 for the others "
                                 f"and {int(fin.TP)} for ours.", {})]],
     size=14, anchor=MSO_ANCHOR.MIDDLE)

# =============== 12. Result: the answer, told with one real flood ===============
s = new_slide(dark=True)
ev = meta["test_flood_events"]
notice = min(e["days_of_notice_before_start"] for e in ev)
title(s, f"Can we see a flood coming? Yes, {notice} days early",
      "What FloodGuard-AI did before the February 2025 flood, a flood it had never seen", dark=True)

story = next(e for e in ev if e["flood_start"].startswith("2025-02"))
levels = pd.read_csv(ROOT / "data/processed/daily_observations.csv", parse_dates=["date"],
                     index_col="date")["stage_ft"]
preds = pd.read_csv(REP / "model_selection/test_predictions.csv", parse_dates=["date"], index_col="date")
warn_day, flood_day = pd.Timestamp(story["first_warning_issued"]), pd.Timestamp(story["flood_start"])
flood_end = pd.Timestamp(story["flood_end"])
days = pd.date_range(warn_day - pd.Timedelta(days=3), flood_end + pd.Timedelta(days=2))
prob = preds.loc[warn_day, f"{meta['model']} probability"]
AMBER = "E8A33A"
cw, gap, x0, y0 = 12.1 / len(days), 0.06, 0.6, 2.3
cx = lambda d: x0 + (d - days[0]).days * cw

# callout above the warning day
text(s, cx(warn_day), 1.82, W - 0.6 - cx(warn_day), 0.4,
     [[(f"{warn_day:%-d %b}: FloodGuard-AI warns. ", {"bold": True, "color": AMBER}),
       (f"{prob:.0%} chance of a flood in 3 days, while the river is still at {levels[warn_day]:.1f} ft",
        {"color": ICE})]], size=14)
for d in days:
    lv = levels[d]
    fill, ink = (FLOOD, WHITE) if lv >= meta["flood_stage_ft"] else \
                (AMBER, NAVY) if warn_day <= d < flood_day else ("13325B", ICE)
    card(s, cx(d), y0, cw - gap, 1.05, fill=fill)
    text(s, cx(d), y0 + 0.12, cw - gap, 0.3, f"{d:%-d %b}", size=11, color=ink, align=PP_ALIGN.CENTER)
    text(s, cx(d), y0 + 0.47, cw - gap, 0.45, f"{lv:.1f} ft", size=15, bold=True, color=ink, align=PP_ALIGN.CENTER)

# brackets under the days
def bracket(d1, d2, color, label):
    x, w = cx(d1), cx(d2) + cw - gap - cx(d1)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y0 + 1.15), Inches(w), Inches(0.07))
    bar.fill.solid(); bar.fill.fore_color.rgb = rgb(color); bar.line.fill.background()
    text(s, x, y0 + 1.28, w, 0.35, label, size=13, bold=True, color=color, align=PP_ALIGN.CENTER)
bracket(warn_day, flood_day - pd.Timedelta(days=1), AMBER, f"{notice} days to prepare")
bracket(flood_day, flood_end, "F08080", f"River above 42 ft: flooding, peak {story['peak_ft']:.1f} ft")

# three plain take-aways
n_flood = int(fin.TP + fin.FN)
cards = [(f"All {len(ev)} floods warned", f"Between 2021 and 2025 the river flooded {len(ev)} times. Each time, "
                                         f"FloodGuard-AI warned {notice} days before the water went over 42 ft."),
         (f"{int(fin.TP)} of {n_flood} flood days", "Almost every day the river was flooded had been warned about "
                                                    "3 days in advance."),
         (f"About {fin.FP / 5:.0f} false alarms a year", f"A small price for {notice} days to move people, cars, "
                                                          "animals and goods to safety.")]
for i, (big, small) in enumerate(cards):
    x = 0.6 + i * 4.1
    card(s, x, 4.3, 3.95, 1.7, fill="13325B")
    text(s, x + 0.25, 4.45, 3.5, 0.5, big, size=20, font=HEAD, bold=True, color=WHITE)
    text(s, x + 0.25, 5.0, 3.5, 0.9, small, size=13, color=ICE)

text(s, 0.6, 6.25, 12.1, 0.6, [
    [("Anyone can use it: ", {"bold": True, "color": WHITE}),
     ("type the river readings into the FloodGuard-AI website and get a clear answer with the reasons. ",
      {"color": ICE}),
     ("Next: ", {"bold": True, "color": WHITE}),
     ("add rainfall and upstream rivers to warn even earlier.", {"color": ICE})]], size=14)

# ---- speaker notes: a plain-English explanation of every slide ----
NOTES = [
    # 1 cover
    "This is our title page. Our question is simple: can a computer warn people that the Ohio River will flood, "
    "early enough for them to act? We built that warning from real river data and turned it into a website anyone "
    "can use. The picture on the right is our website, FloodGuard-AI. These are the five members of our group.",
    # 2 problem and solution
    "Problem: the Ohio River at Cannelton, Indiana, floods when the water reaches 42 feet. People usually only know a "
    "flood is coming the day before, and one day is not enough time to move families, animals, goods or boats.\n\n"
    "Solution: FloodGuard-AI looks at the river level for the last 8 days and the river flow for the last 2 days, and "
    "gives the chance that the river will be at or above 42 feet in 3 days. We trained it on 21 years of real data (2000-2020) and tested it on the next 5 "
    "years (2021-2025), which it had never seen.",
    # 3 dataset
    "The data comes from a river gauge run by the US Geological Survey, a government agency. It gives one measurement "
    "per day for 26 years: 9,497 days. Each day has 2 measurements: how high the river is (in feet) and how much "
    "water is flowing. From those two we created 17 features: extra columns such as yesterday's level, how much the "
    "river rose today, how fast the flow is growing, and the time of year. 42 feet is the official flood level. Floods are rare: only 145 days "
    "(1.6%) were 'flood in 3 days' days. We used the first 80% of the years to teach the model and the last 20% to "
    "test it.",
    # 4 cleaning
    "We checked for six problems. 1) Duplicates: no day appeared twice. 2) Missing values: 253 days had no river "
    "level, mostly while the gauge was broken in 2006-2009. We filled the gaps using the last known level and marked "
    "those rows as filled. 3) Invalid values: no impossible numbers, such as negative flow. 4) Future leakage: we "
    "removed any column that contained the answer, the river level 3 days later, otherwise the model would be "
    "cheating. 5) Outliers: very high river levels were kept, because they are the floods we want to predict. "
    "6) Split: we split by date, never randomly. We trained on the past and tested on the future, as in real life.",
    # 5 correlation matrix
    "A correlation matrix shows which columns move together. A value close to 1 (dark red) means two columns are "
    "almost the same thing. 30 pairs of our columns are near copies. River level and river flow move together 99% "
    "of the time, so they carry the same information. Keeping copies makes the model confused and harder to explain.",
    # 6 feature engineering
    "Our rule: keep a column only if it is not too similar to any column we already kept (similarity of 0.7 or "
    "less). We started with the two most important ones: today's river level and how much it rose today. 6 columns "
    "survived: river level today, the rise over the last day, the time of year (two columns), the river level a week "
    "ago, and how fast the river flow is growing from one day to the next. The raw flow itself was dropped because "
    "it moves exactly like the level, but its growth tells the model something new. The other 11 were dropped "
    "because they repeated the same information. So the website asks for 8 river levels and 2 flow values.",
    # 7 distribution
    "Our data is imbalanced: about 98 out of 100 days are normal and only about 1-2 are flood days. That is true for "
    "both the training years (1.7%) and the test years (1.2%), so our test is fair. Because floods are so rare, a "
    "lazy model that always says 'no flood' would be 98.8% accurate and still useless. That is why we don't judge "
    "by accuracy. We use F2 instead. It mostly rewards catching floods (recall), and also rewards not raising false "
    "alarms (precision). Catching floods counts twice as much, because missing a flood is worse than a false alarm. "
    "The two histograms show that flood days start when the river is already high and rising.",
    # 8 outliers
    "An outlier is a value far from the normal range. We found them with a standard rule called IQR, a way of "
    "measuring the usual spread of values. 235 days had the river above 38.6 feet, and 106 of those were followed "
    "by a flood 3 days later. These 'strange' values are exactly the floods, so we kept every one of them.",
    # 9 baseline confusion matrix
    "Our first, simple model is Logistic Regression with default settings. A confusion matrix is a 2x2 table of right "
    "and wrong answers. TP: floods we caught. FN: floods we missed. FP: false alarms. TN: normal days correctly "
    "called normal. On the test years the baseline caught 20 of 22 flood days, which is very good. But it raised 84 "
    "false alarms, so only 1 warning in 5 was right. Next, we needed to cut the false alarms.",
    # 10 baselines on all metrics
    "We compared four simple approaches. Always saying 'no flood' is 99% accurate, but it never warns, so it is "
    "useless (F2 = 0). Persistence ('if it's flooded today, it will be in 3 days') misses 9 flood days, because it "
    "can't see a flood coming. The trend rule ('if it keeps rising at today's speed, will it pass 42 feet?') catches "
    "floods but gives 52 false alarms. Logistic Regression catches the most floods, so it is the one we improved.",
    # 11 training
    "We followed 4 steps. 1) Tune: we tested different settings using only the training years. 2) Choose the "
    "threshold: the model gives a percentage, and we raise the alarm only when it is 92% or higher, the cut-off that "
    "gave the best F2. 3) Decide: we keep our baseline unless another model is clearly better. 4) Test once: only at "
    "the end did we check the 2021-2025 years. Result: false alarms fell from 84 to 22, and the model still caught "
    "19 of 22 flood days.",
    # 12 train and test on different models
    "We compared our model with three challengers: Random Forest, Gradient Boosting (two more complex models) and "
    "the trend rule. On the test years they all caught about the same number of flood days (19 to 21 of 22). The "
    "big difference is false alarms: ours gave 22, the others 52 to 84. Random Forest caught 2 more flood days but "
    "raised 62 more false alarms. So our model has the best F2, in training (0.81) and in testing (0.74). The more "
    "complex models learned the past too closely and didn't do as well on new years.",
    # 13 results
    "This is the answer to the question on our first slide: can we see a flood coming? Yes, 2 days early. "
    "Here is a real example, February 2025, a flood the model never saw while learning. Each box is one day with "
    "the river level. On 16 February the river was at about 37 feet, below the 42-foot flood line, and nothing "
    "looked dangerous yet. But FloodGuard-AI said: 99 percent chance of a flood in 3 days. Two days later, on 18 "
    "February, the river went over 42 feet and stayed there for 6 days, peaking at 46 feet. So people had 2 days "
    "to prepare: move their cars, animals and belongings, and get sandbags ready. "
    "It was the same for all 3 floods between 2021 and 2025: every one was warned about 2 days early. It warned "
    "on 19 of the 22 flooded days, and it gave about 4 false alarms a year, which is a small price for that "
    "time to act. Anyone can use it through our website. Next, adding rainfall and upstream rivers would let it "
    "warn even earlier. It is a helper, not a replacement: people should always follow official flood warnings.",
]
assert len(NOTES) == len(prs.slides), (len(NOTES), len(prs.slides))
for slide, note in zip(prs.slides, NOTES):
    slide.notes_slide.notes_text_frame.text = note

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print("saved", OUT, "slides:", n)
