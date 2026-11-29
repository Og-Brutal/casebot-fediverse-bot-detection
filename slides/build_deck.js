// Builds slides/CASE-Bot.pptx. All numbers are copied from results/ (see WRITING_GUIDE.md).
// Run from slides/:  node build_deck.js
const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const THEME = {
  name: "CASE-Bot",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F1B2E", lt1: "FFFFFF", dk2: "33295E", lt2: "F0EEF8",
    accent1: "5B47C9", accent2: "13A08A", accent3: "F08A3C", accent4: "86839A",
    accent5: "CFC8F0", accent6: "D64550", hlink: "5B47C9", folHlink: "86839A",
  },
};
const HEX = THEME.colors;
const OUT = path.join(__dirname, "CASE-Bot.pptx");
const IMG = (f) => path.join(__dirname, "img", f);

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "CASE-Bot";
const C = pres.SchemeColor;

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.35, w: 8.8, h: 1.2,
        fontSize: 44, bold: true, color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 2.7, w: 8.8, h: 2.2,
        fontSize: 18, color: C.accent5, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.5, 0.6, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.75,
        fontSize: 28, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "CASE-Bot  ·  social bot detection on Mastodon",
        options: { x: 0.5, y: 5.2, w: 6, h: 0.3, fontSize: 10, color: C.accent4, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
});

let sec = "";
function slide(layout, section) {
  if (section && section !== sec) { pres.addSection({ title: section }); sec = section; }
  return pres.addSlide({ masterName: layout, sectionTitle: sec });
}
function card(s, name, x, y, w, h, fill) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08,
    fill: { color: fill || C.background2 }, line: { type: "none" }, objectName: name });
}
function badge(s, name, x, y, label, fill) {
  s.addShape(pres.shapes.OVAL, { x, y, w: 0.42, h: 0.42, fill: { color: fill || C.accent1 },
    line: { type: "none" }, objectName: name + " badge" });
  s.addText(label, { x, y, w: 0.42, h: 0.42, fontSize: 14, bold: true, color: C.background1,
    align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: name + " badge text" });
}
function stat(s, name, x, y, w, big, small, color, size) {
  s.addText(big, { x, y, w, h: 0.85, fontSize: size || 40, bold: true, fontFace: THEME.headFontFace,
    color: color || C.accent1, margin: 0, valign: "bottom", isTextBox: true, objectName: name + " value" });
  s.addText(small, { x, y: y + 0.9, w, h: 0.8, fontSize: 14, color: C.text1, margin: 0,
    valign: "top", isTextBox: true, objectName: name + " label" });
}
function bullets(s, name, items, x, y, w, h, size) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    { x, y, w, h, fontSize: size || 16, color: C.text1, paraSpaceAfter: 8, valign: "top",
      margin: 0, isTextBox: true, objectName: name });
}
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt", legendFontFace: "+mn-lt" };
const chartFrame = () => ({ ...chartText, catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.accent4,
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 10, dataLabelFontSize: 12,
  valGridLine: { color: "E3E1EC", size: 0.5 }, catGridLine: { style: "none" } });

// ------------------------------------------------------------------ 1 title
let s = slide("DARK", "Opening");
s.addText("CASE-Bot", { placeholder: "title" });
s.addText([
  { text: "A calibrated stacked ensemble for social bot detection on Mastodon", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 10 } },
  { text: "Daniyal Haider  ·  Abdul Wahab", options: { breakLine: true, color: C.background1, fontSize: 16 } },
  { text: "SNTP final project  ·  November 2026", options: { fontSize: 14 } },
], { placeholder: "body" });

// ------------------------------------------------------------------ 2 problem
s = slide("CONTENT", "Problem");
s.addText("Bots on the Fediverse", { placeholder: "title" });
const prob = [
  ["1", "Thousands of servers", "Mastodon is run by independent servers, each moderated by its own volunteers."],
  ["2", "No central filter", "There is no platform-wide bot detection team, unlike centralised networks."],
  ["3", "Decisions must be explainable", "A moderator needs to know why an account was flagged before acting on it."],
];
prob.forEach(([n, h, b], i) => {
  const x = 0.5 + i * 3.1;
  card(s, `Problem card ${n}`, x, 1.35, 2.8, 3.3);
  badge(s, `Problem ${n}`, x + 0.3, 1.6, n);
  s.addText(h, { x: x + 0.3, y: 2.2, w: 2.3, h: 0.7, fontSize: 18, bold: true, color: C.text2,
    margin: 0, valign: "top", isTextBox: true, objectName: `Problem ${n} heading` });
  s.addText(b, { x: x + 0.3, y: 2.95, w: 2.3, h: 1.5, fontSize: 15, color: C.text1,
    margin: 0, valign: "top", isTextBox: true, objectName: `Problem ${n} text` });
});

// ------------------------------------------------------------------ 2b literature
s = slide("CONTENT", "Problem");
s.addText("Literature review highlights", { placeholder: "title" });
const lit = [
  ["3", "Reviews and critiques", "No method family dominates; evidence is fragmented and hard to replicate"],
  ["4", "Explainability", "Metadata with SHAP can match complex models and stay interpretable"],
  ["6", "Transformers and LLM-era bots", "Text and contrastive models transfer better but cost more to run"],
  ["5", "Graph and fusion models", "Fusing sources helps, but needs follow graphs the Fediverse data lacks"],
  ["2", "Uncertainty and behaviour", "Account-level uncertainty supports targeted human review"],
];
lit.forEach(([n, h, b], i) => {
  const y = 1.15 + i * 0.62;
  badge(s, `Literature ${i + 1}`, 0.5, y + 0.06, n, C.accent1);
  s.addText(h, { x: 1.1, y, w: 3.0, h: 0.55, fontSize: 16, bold: true, color: C.text2, margin: 0,
    valign: "middle", isTextBox: true, objectName: `Literature ${i + 1} theme` });
  s.addText(b, { x: 4.15, y, w: 5.35, h: 0.55, fontSize: 14, color: C.text1, margin: 0,
    valign: "middle", isTextBox: true, objectName: `Literature ${i + 1} finding` });
});
card(s, "Literature gap card", 0.5, 4.3, 9.0, 0.75);
s.addText("20 journal articles, 2025–26. Almost all study Twitter/X; calibration and significance tests are rare.",
  { x: 0.75, y: 4.3, w: 8.5, h: 0.75, fontSize: 15, bold: true, color: C.text2, margin: 0, valign: "middle",
    isTextBox: true, objectName: "Literature takeaway" });

// ------------------------------------------------------------------ 5 gap
s = slide("CONTENT", "Problem");
s.addText("Research gap and objectives", { placeholder: "title" });
const gap = [
  ["Untuned models", "O1: re-implement the base paper and baselines on public data, then tune fairly"],
  ["Raw embeddings hurt", "O2: turn the 1,536 embedding values into compact out-of-fold probes"],
  ["No calibration or tests", "O3: repeated CV, significance tests and calibrated probabilities"],
  ["No moderator support", "O4: SHAP explanations and a confidence-based review queue"],
];
gap.forEach(([h, b], i) => {
  const x = 0.5 + (i % 2) * 4.6, y = 1.25 + Math.floor(i / 2) * 1.85;
  card(s, `Gap card ${i + 1}`, x, y, 4.4, 1.65);
  badge(s, `Gap ${i + 1}`, x + 0.25, y + 0.25, String(i + 1), C.accent6);
  s.addText(h, { x: x + 0.85, y: y + 0.22, w: 3.3, h: 0.45, fontSize: 18, bold: true, color: C.text2,
    margin: 0, valign: "middle", isTextBox: true, objectName: `Gap ${i + 1} heading` });
  s.addText(b, { x: x + 0.85, y: y + 0.72, w: 3.35, h: 0.85, fontSize: 14, color: C.text1,
    margin: 0, valign: "top", isTextBox: true, objectName: `Gap ${i + 1} text` });
});

// ------------------------------------------------------------------ 3 base paper
s = slide("CONTENT", "Problem");
s.addText("Base paper and baselines", { placeholder: "title" });
s.addText("Moreno et al., Social Network Analysis and Mining 16:27 (2026)", { x: 0.5, y: 1.05, w: 9, h: 0.35,
  fontSize: 14, italic: true, color: C.accent4, margin: 0, isTextBox: true, objectName: "Citation" });
stat(s, "Crawl", 0.5, 1.6, 2.8, "637,251", "Mastodon accounts crawled");
stat(s, "Accuracy", 3.6, 1.6, 2.8, "97.39%", "four-class accuracy (Mastodon + Twitter Cresci-2017)");
stat(s, "Model", 6.7, 1.6, 2.8, "XGBoost", "18 metadata features + two multilingual BERT embeddings");
card(s, "Baselines card", 0.5, 3.55, 9.0, 1.4);
s.addText([
  { text: "Baselines we re-implemented with the paper's Table 2 settings", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "Logistic Regression  ·  Random Forest  ·  Bot-DenseNet  ·  MLP  ·  XGBoost with raw embeddings", options: {} },
], { x: 0.75, y: 3.65, w: 8.5, h: 1.2, fontSize: 16, color: C.text1, margin: 0, valign: "middle",
  paraSpaceAfter: 6, isTextBox: true, objectName: "Baselines text" });

// ------------------------------------------------------------------ 4 reproduction finding
s = slide("CONTENT", "Problem");
s.addText("What we found when reproducing it", { placeholder: "title" });
card(s, "Reported column", 0.5, 1.3, 4.3, 3.55);
card(s, "Reproducible column", 5.2, 1.3, 4.3, 3.55, C.accent5);
s.addText("In the paper", { x: 0.8, y: 1.45, w: 3.8, h: 0.45, fontSize: 18, bold: true, color: C.text2,
  margin: 0, isTextBox: true, objectName: "Reported heading" });
s.addText("In the public release", { x: 5.5, y: 1.45, w: 3.8, h: 0.45, fontSize: 18, bold: true,
  color: C.text2, margin: 0, isTextBox: true, objectName: "Reproducible heading" });
bullets(s, "Reported list", ["637,251 accounts crawled", "97.39% accuracy, four classes",
  "Twitter accounts mixed with Mastodon accounts"], 0.8, 2.05, 3.8, 2.6);
bullets(s, "Reproducible list", ["5,105 labelled accounts (56% bots)", "Binary task: base XGBoost 93.00%",
  "Rebuilt four-class set: 14,491 accounts, base 96.60%"], 5.5, 2.05, 3.8, 2.6);

// ------------------------------------------------------------------ 6 architecture
s = slide("CONTENT", "Method");
s.addText("CASE-Bot in four stages", { placeholder: "title" });
const stages = [
  ["Static view", "18 metadata features + language indicators"],
  ["Out-of-fold probes", "Bio and post embeddings → logistic probes; kNN on metadata"],
  ["Three learners", "LightGBM (static), LightGBM and CatBoost (with probes)"],
  ["Stacked meta-learner", "Logistic regression on out-of-fold scores; also calibrates"],
];
stages.forEach(([h, b], i) => {
  const x = 0.5 + i * 2.33;
  card(s, `Stage ${i + 1} card`, x, 1.25, 2.0, 2.65);
  badge(s, `Stage ${i + 1}`, x + 0.2, 1.42, String(i + 1));
  s.addText(h, { x: x + 0.2, y: 1.95, w: 1.65, h: 0.65, fontSize: 16, bold: true, color: C.text2,
    margin: 0, valign: "top", isTextBox: true, objectName: `Stage ${i + 1} heading` });
  s.addText(b, { x: x + 0.2, y: 2.62, w: 1.65, h: 1.2, fontSize: 14, color: C.text1,
    margin: 0, valign: "top", isTextBox: true, objectName: `Stage ${i + 1} text` });
  if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.03, y: 2.45, w: 0.27, h: 0.3,
    fill: { color: C.accent4 }, line: { type: "none" }, objectName: `Arrow ${i + 1}` });
});
card(s, "Output card", 0.5, 4.1, 9.0, 0.8, C.text2);
s.addText("Output: calibrated bot probability  →  SHAP explanation  →  auto-decide or send to a moderator",
  { x: 0.75, y: 4.1, w: 8.5, h: 0.8, fontSize: 15, bold: true, color: C.background1, margin: 0,
    valign: "middle", isTextBox: true, objectName: "Output text" });

// ------------------------------------------------------------------ 7 key idea chart
s = slide("CONTENT", "Method");
s.addText("Embeddings work best as probes", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "Accuracy", labels: ["XGBoost + raw embeddings", "XGBoost, metadata only", "CASE-Bot (probes)"],
    values: [92.21, 93.0, 93.69] }], {
  x: 0.5, y: 1.2, w: 5.4, h: 3.8, barDir: "col", ...chartFrame(),
  chartColors: [HEX.accent4, HEX.accent5, HEX.accent1], showValue: true, dataLabelPosition: "outEnd",
  dataLabelFormatCode: "0.00", valAxisMinVal: 91.5, valAxisMaxVal: 94.0, valAxisMajorUnit: 0.5,
  valAxisLabelFormatCode: "0.0", showLegend: false, showTitle: true, title: "Binary accuracy (%), 5×5 CV",
  titleFontSize: 12, titleColor: HEX.dk1, objectName: "Probe chart" });
card(s, "Probe explanation card", 6.2, 1.3, 3.3, 3.6);
s.addText([
  { text: "1,536 → 3", options: { fontSize: 32, bold: true, color: C.accent1, fontFace: THEME.headFontFace, breakLine: true } },
  { text: "raw embedding dimensions become three out-of-fold probabilities", options: { fontSize: 15, breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Trees split well on a few strong signals, not on 1,536 weak ones.", options: { fontSize: 15 } },
], { x: 6.45, y: 1.5, w: 2.85, h: 3.2, color: C.text1, valign: "top", margin: 0, isTextBox: true,
  objectName: "Probe explanation" });

// ------------------------------------------------------------------ 8 protocol
s = slide("CONTENT", "Method");
s.addText("Implementation and experimental setup", { placeholder: "title" });
const steps = [
  ["Same data, same folds", "All 7 approaches see identical splits and the same metric code."],
  ["Separate tuning seeds", "Hyper-parameters were chosen on CV seeds 7–9 only."],
  ["Repeated evaluation", "5 × 5 stratified CV on seeds 42–46: 25 folds per approach."],
  ["Proper statistics", "Corrected resampled t-test, McNemar's test, bootstrap intervals."],
];
steps.forEach(([h, b], i) => {
  const y = 1.15 + i * 0.8;
  badge(s, `Step ${i + 1}`, 0.6, y + 0.12, String(i + 1), C.accent2);
  s.addText(h, { x: 1.25, y, w: 3.0, h: 0.65, fontSize: 18, bold: true, color: C.text2, margin: 0,
    valign: "middle", isTextBox: true, objectName: `Step ${i + 1} heading` });
  s.addText(b, { x: 4.3, y, w: 5.2, h: 0.65, fontSize: 15, color: C.text1, margin: 0,
    valign: "middle", isTextBox: true, objectName: `Step ${i + 1} text` });
});
card(s, "Tools card", 0.5, 4.4, 9.0, 0.65, C.text2);
s.addText("Python 3.12 · scikit-learn · XGBoost · LightGBM · CatBoost · PyTorch · SHAP   |   12-core CPU, no GPU",
  { x: 0.75, y: 4.4, w: 8.5, h: 0.65, fontSize: 14, color: C.background1, margin: 0, valign: "middle",
    isTextBox: true, objectName: "Tools text" });

// ------------------------------------------------------------------ 9 main results
s = slide("CONTENT", "Results");
s.addText("Main result: binary task", { placeholder: "title" });
const names = ["Random Forest", "Logistic Regression", "Bot-DenseNet", "MLP", "XGBoost full (base)",
  "XGBoost meta (base)", "CASE-Bot (ours)"];
const acc = [79.34, 82.40, 83.57, 83.81, 92.21, 93.00, 93.69];
s.addChart(pres.charts.BAR, [
  { name: "Other approaches", labels: names, values: acc.map((v, i) => (i < 6 ? v : 0)) },
  { name: "CASE-Bot", labels: names, values: acc.map((v, i) => (i === 6 ? v : 0)) }], {
  x: 0.5, y: 1.15, w: 6.0, h: 3.9, barDir: "bar", barGrouping: "stacked", ...chartFrame(),
  chartColors: [HEX.accent5, HEX.accent1], showValue: true, dataLabelPosition: "inEnd",
  dataLabelFormatCode: "0.00;;;", dataLabelColor: HEX.dk1, valAxisMinVal: 70, valAxisMaxVal: 95,
  valAxisMajorUnit: 5, showLegend: false, showTitle: true, title: "Accuracy (%), mean of 25 folds",
  titleFontSize: 12, titleColor: HEX.dk1, objectName: "Main accuracy chart" });
stat(s, "Main accuracy", 6.9, 1.4, 2.6, "93.69%", "CASE-Bot accuracy (base: 93.00%)");
stat(s, "Main AUC", 6.9, 3.15, 2.6, "0.981", "ROC-AUC (base: 0.977)", C.accent2);

// ------------------------------------------------------------------ 9b all metrics
s = slide("CONTENT", "Results");
s.addText("All metrics, binary task", { placeholder: "title" });
const hd = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } });
const allm = [
  ["Random Forest", "79.34", "80.34", "79.34", "78.77", "0.585", "0.898"],
  ["Logistic Regression", "82.40", "82.44", "82.40", "82.41", "0.643", "0.886"],
  ["Bot-DenseNet", "83.57", "83.61", "83.57", "83.58", "0.667", "0.901"],
  ["MLP", "83.81", "83.87", "83.81", "83.79", "0.672", "0.904"],
  ["XGBoost full (base)", "92.21", "92.22", "92.21", "92.21", "0.842", "0.977"],
  ["XGBoost meta (base)", "93.00", "93.01", "93.00", "93.00", "0.858", "0.977"],
  ["CASE-Bot (ours)", "93.69", "93.70", "93.69", "93.69", "0.872", "0.981"]];
s.addTable([[hd("Approach"), hd("Accuracy %"), hd("Precision %"), hd("Recall %"), hd("F1 %"), hd("MCC"), hd("ROC-AUC")],
  ...allm.map((r, i) => r.map((c) => ({ text: c, options: {
    bold: i === 6, color: i === 6 ? C.accent1 : C.text1, fill: { color: i % 2 ? C.background2 : C.background1 } } })))],
  { x: 0.5, y: 1.2, w: 9.0, colW: [2.4, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1], rowH: 0.42, fontSize: 14,
    fontFace: THEME.bodyFontFace, border: { type: "none" }, align: "left", valign: "middle",
    objectName: "All metrics table" });
s.addText("Mean of 25 folds (5×5 CV). Precision, recall and F1 are weighted averages, as in the base paper; "
  + "weighted recall equals accuracy by definition.", { x: 0.5, y: 4.7, w: 9.0, h: 0.4, fontSize: 11,
  italic: true, color: C.accent4, margin: 0, valign: "top", isTextBox: true, objectName: "Metrics note" });

// ------------------------------------------------------------------ 10 significance
s = slide("CONTENT", "Results");
s.addText("The gain is significant", { placeholder: "title" });
const sig = [["p = 0.004", "corrected t-test on accuracy vs. base XGBoost"],
  ["24 / 25", "folds where CASE-Bot beats the base"],
  ["78 vs 43", "accounts only CASE-Bot / only the base gets right (McNemar p = 0.001)"]];
sig.forEach(([b, l], i) => {
  card(s, `Significance card ${i + 1}`, 0.5 + i * 3.1, 1.3, 2.8, 2.25);
  stat(s, `Significance ${i + 1}`, 0.75 + i * 3.1, 1.4, 2.35, b, l, undefined, 28);
});
bullets(s, "Significance notes", [
  "ROC-AUC higher in 25 of 25 folds; log-loss lower in 25 of 25 folds (both p < 0.001)",
  "Against LR, RF, Bot-DenseNet and MLP: +9.9 to +14.4 points, every fold"], 0.5, 3.85, 9.0, 1.2, 15);

// ------------------------------------------------------------------ 11 four-class
s = slide("CONTENT", "Results");
s.addText("Four-class: Mastodon + Cresci", { placeholder: "title" });
const th = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } });
const rows4 = [["Random Forest", "76.78", "74.37", "–"], ["Logistic Regression", "84.04", "83.84", "–"],
  ["Bot-DenseNet", "90.05", "90.04", "–"], ["MLP", "93.64", "93.65", "–"],
  ["XGBoost (base)", "96.60", "96.61", "96.64"], ["CASE-Bot (ours)", "96.86", "96.87", "96.93"]];
s.addTable([[th("Approach"), th("Acc. 5-fold"), th("F1 5-fold"), th("Acc. 5×5")],
  ...rows4.map((r, i) => r.map((c) => ({ text: c, options: {
    bold: i === 5, color: i === 5 ? C.accent1 : C.text1, fill: { color: i % 2 ? C.background2 : C.background1 } } })))],
  { x: 0.5, y: 1.2, w: 5.2, colW: [2.0, 1.1, 1.0, 1.1], rowH: 0.42, fontSize: 14, fontFace: THEME.bodyFontFace,
    border: { type: "none" }, align: "left", valign: "middle", objectName: "Four-class table" });
card(s, "Four-class callout", 6.0, 1.2, 3.5, 3.75);
s.addText([
  { text: "+0.29 points", options: { fontSize: 30, bold: true, color: C.accent1, fontFace: THEME.headFontFace, breakLine: true } },
  { text: "p = 0.002, 24 / 25 folds", options: { fontSize: 15, bold: true, breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Same 18 metadata features as the paper's metadata-only setting (reported 97.29%).", options: { fontSize: 14, breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Errors sit on Mastodon: 93.2% accuracy there vs 98.9% on Twitter accounts.", options: { fontSize: 14 } },
], { x: 6.25, y: 1.35, w: 3.05, h: 3.5, color: C.text1, valign: "top", margin: 0, isTextBox: true,
  objectName: "Four-class callout text" });

// ------------------------------------------------------------------ 12 ablation
s = slide("CONTENT", "Results");
s.addText("Ablation: what each part contributes", { placeholder: "title" });
const abl = [["CASE-Bot (full)", "93.69", "0.9809", "0.173", "0.017"],
  ["without probes", "93.58", "0.9783", "0.182", "0.017"],
  ["without language", "93.73", "0.9810", "0.173", "0.017"],
  ["without stacking", "93.61", "0.9782", "0.247", "0.042"],
  ["tuned LightGBM only", "93.58", "0.9784", "0.243", "0.042"],
  ["base XGBoost", "93.00", "0.9770", "0.190", "0.017"]];
s.addTable([[th("Configuration"), th("Acc. %"), th("AUC"), th("Log-loss"), th("ECE")],
  ...abl.map((r, i) => r.map((c) => ({ text: c, options: {
    bold: i === 0, color: i === 0 ? C.accent1 : C.text1, fill: { color: i % 2 ? C.background2 : C.background1 } } })))],
  { x: 0.5, y: 1.2, w: 5.6, colW: [2.0, 0.9, 0.9, 0.9, 0.9], rowH: 0.42, fontSize: 13,
    fontFace: THEME.bodyFontFace, border: { type: "none" }, align: "left", valign: "middle",
    objectName: "Ablation table" });
bullets(s, "Ablation takeaways", [
  "Tuning gives most of the accuracy gain",
  "Probes raise AUC (25 / 25 folds)",
  "Stacking fixes calibration: log-loss 0.247 → 0.173",
  "Language adds nothing (p = 0.76); we report it anyway"], 6.4, 1.25, 3.1, 3.8, 15);

// ------------------------------------------------------------------ 13 calibration + triage
s = slide("CONTENT", "Results");
s.addText("Better probabilities, less review", { placeholder: "title" });
s.addImage({ path: IMG("reliability.png"), x: 0.5, y: 1.15, w: 4.6, h: 4.6 * 572 / 748,
  altText: "Reliability diagram: predicted vs observed bot frequency", objectName: "Reliability diagram" });
stat(s, "Coverage", 5.5, 1.15, 4.0, "65.0%", "of accounts decided automatically at 98.9% accuracy (base: 54.7%)");
stat(s, "Review", 5.5, 2.75, 4.0, "35.0%", "sent to moderators instead of 45.3%, about 10 points less manual work", C.accent2);
s.addText("Triage target: 99% accuracy on automatic decisions; thresholds set on one half, tested on the other.",
  { x: 5.5, y: 4.35, w: 4.0, h: 0.7, fontSize: 11, italic: true, color: C.accent4, margin: 0,
    valign: "top", isTextBox: true, objectName: "Triage note" });

// ------------------------------------------------------------------ 14 robustness
s = slide("CONTENT", "Results");
s.addText("Robust across languages", { placeholder: "title" });
const langs = ["English", "German", "Japanese", "French", "Spanish"];
s.addChart(pres.charts.BAR, [
  { name: "XGBoost (base)", labels: langs, values: [91.8, 94.3, 85.8, 93.7, 95.5] },
  { name: "CASE-Bot", labels: langs, values: [92.1, 95.4, 87.7, 94.5, 96.5] }], {
  x: 0.5, y: 1.15, w: 5.6, h: 3.9, barDir: "col", barGrouping: "clustered", ...chartFrame(),
  chartColors: [HEX.accent5, HEX.accent1], showValue: true, dataLabelPosition: "outEnd",
  dataLabelFormatCode: "0.0", dataLabelFontSize: 10, valAxisMinVal: 80, valAxisMaxVal: 100,
  valAxisMajorUnit: 5, showLegend: true, legendPos: "b", legendFontSize: 11,
  showTitle: true, title: "Accuracy (%) on a language held out from training", titleFontSize: 12,
  titleColor: HEX.dk1, objectName: "Language chart" });
bullets(s, "Robustness points", [
  "Better on all 5 held-out languages",
  "Duplicates removed: 93.66% vs 92.91%",
  "At a realistic 3.65% bot share: precision at 90% recall 0.447 vs 0.398"], 6.4, 1.3, 3.1, 3.7, 15);

// ------------------------------------------------------------------ 15 SHAP
s = slide("CONTENT", "Results");
s.addText("What drives the decisions", { placeholder: "title" });
s.addImage({ path: IMG("shap_beeswarm.png"), x: 0.5, y: 1.1, w: 4.75, h: 4.75 * 616 / 748,
  altText: "SHAP beeswarm of the ten most influential features", objectName: "SHAP beeswarm" });
bullets(s, "SHAP points", [
  "The three probes are among the top four features",
  "Following and follower counts carry the strongest raw signal",
  "Feature ranking is stable across seeds (Spearman ρ = 0.994)",
  "Each flagged account gets its own explanation for the moderator"], 5.6, 1.3, 3.9, 3.7, 15);

// ------------------------------------------------------------------ 16 limitations
s = slide("CONTENT", "Closing");
s.addText("Limitations and future work", { placeholder: "title" });
card(s, "Limitations column", 0.5, 1.2, 4.35, 3.85);
card(s, "Future column", 5.15, 1.2, 4.35, 3.85, C.accent5);
s.addText("Limitations", { x: 0.8, y: 1.35, w: 3.8, h: 0.45, fontSize: 18, bold: true, color: C.text2,
  margin: 0, isTextBox: true, objectName: "Limitations heading" });
s.addText("Future work", { x: 5.45, y: 1.35, w: 3.8, h: 0.45, fontSize: 18, bold: true, color: C.text2,
  margin: 0, isTextBox: true, objectName: "Future heading" });
bullets(s, "Limitations list", ["Only 5,105 of 637,251 accounts are public", "Labels are self-declared",
  "No server IDs or timestamps", "Gain is consistent but small; CASE-Bot is slower"], 0.8, 1.95, 3.8, 3.0, 15);
bullets(s, "Future list", ["Temporal and cross-server splits", "Fine-tuned multilingual encoders",
  "Follow-graph features", "Transfer to Bluesky and other platforms"], 5.45, 1.95, 3.8, 3.0, 15);

// ------------------------------------------------------------------ 17 conclusion
s = slide("DARK", "Closing");
s.addText("Conclusion", { placeholder: "title" });
s.addText([
  { text: "Reproduced the base paper and four baselines, in the binary and four-class settings", options: { bullet: true, breakLine: true } },
  { text: "CASE-Bot beats the base: 93.69% vs 93.00% and 96.93% vs 96.64%, both significant", options: { bullet: true, breakLine: true } },
  { text: "Better calibrated, with explanations and 10 points less manual review", options: { bullet: true, breakLine: true } },
  { text: "Open, reproducible code: every number comes from the result files", options: { bullet: true } },
], { placeholder: "body", fontSize: 16, paraSpaceAfter: 8 });

// ------------------------------------------------------------------ write
(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
