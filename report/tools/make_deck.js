const pptxgen = require("pptxgenjs");
const { applyTheme } = require("C:/Users/riins/.claude/skills/synced/9aaf243c-c3f9-42d4-a645-7aeea933e430_48f54156-39be-4c1a-be25-cb5f492c9111/pptx/scripts/apply_theme.js");

const FIG = "C:/Users/riins/Documents/uni/v/dip/project/unrippling/report/figs/";
const OUT = process.argv[2];

const THEME = {
  name: "Un-Rippling",
  headFontFace: "Georgia",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "0A2A3A", lt1: "FFFFFF", dk2: "0E4F5C", lt2: "E8F5F6",
    accent1: "0E7C86", accent2: "2FB8B0", accent3: "F26B5B", accent4: "8AA7B1", accent5: "F2B84B", accent6: "5B6C9D",
    hlink: "0E7C86", folHlink: "5B6C9D",
  },
};
const HEX = { ink: "0A2A3A", teal: "0E7C86", aqua: "2FB8B0", coral: "F26B5B", grey: "8AA7B1", slate: "5B6C9D", mist: "E8F5F6" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Un-Rippling: recovering scenes seen through wavy water";
pres.author = "Un-Rippling project team";
const C = pres.SchemeColor;
const W = 13.333, H = 7.5;

pres.defineSlideMaster({
  title: "DARK", background: { color: HEX.ink },
  slideNumber: { x: 12.3, y: 6.95, w: 0.6, h: 0.3, fontSize: 11, color: HEX.grey, align: "right" },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.7, y: 0.5, w: 9.5, h: 1.0, fontSize: 40, bold: true, color: C.background1, align: "left", valign: "middle", margin: 0 }, text: "" } }],
});
pres.defineSlideMaster({
  title: "TITLE", background: { color: HEX.ink },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.6, w: 8.5, h: 1.4, fontSize: 72, bold: true, color: C.background1, align: "left", valign: "middle", margin: 0 }, text: "" } }],
});
pres.defineSlideMaster({
  title: "LIGHT", background: { color: "FFFFFF" },
  slideNumber: { x: 12.3, y: 6.95, w: 0.6, h: 0.3, fontSize: 11, color: HEX.grey, align: "right" },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.7, y: 0.4, w: 10.8, h: 0.95, fontSize: 36, bold: true, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } }],
});

function ripples(slide, cx, cy, radii, color, transp) {
  radii.forEach((r, i) => {
    slide.addShape(pres.ShapeType.ellipse, {
      x: cx - r, y: cy - r, w: 2 * r, h: 2 * r, fill: { color: "FFFFFF", transparency: 100 },
      line: { color, width: 1.25, transparency: transp + i * 3 }, objectName: "Ripple ring " + (i + 1),
    });
  });
}
function mk(master, section, title, notes, ring = true) {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  if (ring) {
    if (master === "LIGHT") ripples(s, 12.75, 0.1, [0.5, 0.95, 1.4, 1.85], HEX.aqua, 72);
    else ripples(s, 12.9, 0.2, [0.6, 1.1, 1.6, 2.1], HEX.aqua, 70);
  }
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}
function subRuns(str, o = {}) {
  const parts = str.split(/_(\w)/); const out = [];
  parts.forEach((t, i) => { if (i % 2 === 0) { if (t) out.push({ text: t, options: Object.assign({}, o) }); } else out.push({ text: t, options: Object.assign({}, o, { subscript: true }) }); });
  return out;
}
function body(s, runs, o) {
  s.addText(runs, Object.assign({ isTextBox: true, fontSize: 16, color: C.text1, valign: "top", margin: 0, paraSpaceAfter: 6 }, o));
}
function card(s, x, y, w, h, head, text, o = {}) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.12, fill: { color: o.dark ? HEX.ink : HEX.mist }, line: { color: o.dark ? HEX.ink : HEX.mist, width: 0.5 }, objectName: "Card" });
  s.addText([
    { text: head, options: { bold: true, fontSize: o.hs || 16, color: o.dark ? HEX.aqua : HEX.teal, breakLine: true } },
    { text: text, options: { fontSize: o.fs || 14, color: o.dark ? "FFFFFF" : HEX.ink } },
  ], { isTextBox: true, x: x + 0.2, y: y + 0.12, w: w - 0.4, h: h - 0.24, valign: "top", margin: 0, paraSpaceAfter: 3 });
}
function stat(s, x, y, w, num, label, color = HEX.teal, numSize = 44) {
  s.addText(num, { isTextBox: true, x, y, w, h: 0.8, fontFace: "+mj-lt", fontSize: numSize, bold: true, color, margin: 0, valign: "bottom" });
  s.addText(label, { isTextBox: true, x, y: y + 0.82, w, h: 0.62, fontSize: 14, color: HEX.ink, margin: 0, valign: "top" });
}
function pic(s, f, x, y, w, ar, cap, capSize = 12) {
  s.addImage({ path: FIG + f, x, y, w, h: w / ar, altText: cap || f });
  if (cap) s.addText(cap, { isTextBox: true, x, y: y + w / ar + 0.04, w, h: 0.3, fontSize: capSize, color: THEME.colors.dk2, margin: 0, align: "left" });
}
const chartBase = {
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 12, legendFontSize: 12,
  catAxisLabelColor: HEX.ink, valAxisLabelColor: "5E7480", dataLabelColor: HEX.ink,
  valGridLine: { color: "D5E3E6", size: 0.75 }, catGridLine: { style: "none" }, showValue: true,
};
const M8 = ["Mean", "Median", "Flow avg", "Flow RPCA", "Flow V2", "Fourier avg", "Fourier RPCA", "Fourier V2"].reverse();
const COL8 = [HEX.grey, HEX.grey, HEX.teal, HEX.teal, HEX.teal, HEX.coral, HEX.coral, HEX.coral].reverse();

// ---------------- Slide 1: title
pres.addSection({ title: "Introduction" });
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Introduction" });
  ripples(s, 10.2, 4.2, [0.7, 1.3, 1.9, 2.5, 3.1, 3.7, 4.3], HEX.aqua, 55);
  s.addText("Un-Rippling", { placeholder: "title" });
  s.addText("Recovering scenes seen through wavy water, without deep learning", { isTextBox: true, x: 0.8, y: 3.1, w: 7.4, h: 1.2, fontSize: 26, color: "CFEFF0", margin: 0, valign: "top" });
  s.addText("Digital Image Processing course project", { isTextBox: true, x: 0.8, y: 4.6, w: 7, h: 0.4, fontSize: 16, color: HEX.aqua, margin: 0 });
  s.addText("Asritha Singam, Sai Ritvik Uppuganti, Mididoddi Sai Poojith", { isTextBox: true, x: 0.8, y: 5.55, w: 8, h: 0.4, fontSize: 16, color: "FFFFFF", margin: 0 });
  s.addText("International Institute of Information Technology Hyderabad", { isTextBox: true, x: 0.8, y: 5.95, w: 8, h: 0.4, fontSize: 14, color: HEX.grey, margin: 0 });
  s.addNotes("One image from many wobbling frames, using only classical methods. We build the pipeline in stages, measure each stage on the same inputs, and finish with a recording we made ourselves.");
}

// ---------------- Slide 2: problem
{
  const s = mk("LIGHT", "Introduction", "The problem", "A camera looks down through moving water. Every frame is bent differently, so no single rigid warp fixes the video. We want one sharp image of the still scene.");
  card(s, 0.7, 1.6, 5.5, 1.5, "The setting", "A camera looks down through an air-water interface. Rays bend with the changing surface normal, so every frame is distorted differently.");
  card(s, 0.7, 3.3, 5.5, 1.5, "The difficulty", "One ripple can shift a letter right and squeeze its neighbour in the same frame. No rigid transform aligns both.");
  card(s, 0.7, 5.0, 5.5, 1.5, "The task", "Input: an ordered video of a fixed scene. Output: one sharp image of that scene, with no training data.");
  pic(s, "a_full.png", 6.6, 1.6, 6.1, 16 / 9, "Frame 240 of our own recording (bottle floating in a tub)");
  pic(s, "a_lab0.png", 6.6, 5.4, 2.95, 2.06, "Label in that frame", 12);
  pic(s, "a_ref.png", 9.75, 5.4, 2.95, 2.06, "What we want back", 12);
}

// ---------------- Slide 3: motivation
{
  const s = mk("LIGHT", "Introduction", "Why averaging is not enough", "The mean and the median remove the wobble but spread every edge over several positions. Registration estimates where each pixel came from, then combines the aligned values.");
  card(s, 0.7, 1.6, 5.4, 1.6, "Averaging trades motion for blur", "The mean and median calm the wobble but spread each edge over several positions.");
  card(s, 0.7, 3.4, 5.4, 1.6, "Registration should help", "Estimate where each pixel came from, then combine the aligned intensities.");
  card(s, 0.7, 5.2, 5.4, 1.5, "No training data", "Learned restoration needs paired water footage. A classical pipeline needs none and can be checked stage by stage.");
  pic(s, "a_mean.png", 6.6, 1.65, 3.0, 2.06, "Temporal mean");
  pic(s, "a_median.png", 9.8, 1.65, 3.0, 2.06, "Temporal median");
  stat(s, 6.6, 4.1, 3.0, "0.54", "LPIPS of the mean against a calm reference (lower is better)", HEX.coral, 54);
  stat(s, 9.8, 4.1, 3.0, "0.49", "LPIPS of the median against the same reference", HEX.coral, 54);
}

// ---------------- Slide 4: background model
pres.addSection({ title: "Background" });
{
  const s = mk("LIGHT", "Background", "How the video is formed", "Each frame samples the fixed scene through a different displacement field. Reconstruction asks for the sampling map of every frame, then combines the aligned intensities.");
  s.addShape(pres.ShapeType.roundRect, { x: 0.7, y: 1.6, w: 6.4, h: 1.7, rectRadius: 0.12, fill: { color: HEX.ink }, line: { color: HEX.ink, width: 0.5 }, objectName: "Equation card" });
  s.addText([
    ...subRuns("I_t(u) = J(u + d_t(u)) + n_t(u)"), { text: " ", options: { breakLine: true } },
    ...subRuns("R_t(x) = I_t(x + f_t(x))"),
  ], { isTextBox: true, x: 0.95, y: 1.7, w: 5.9, h: 1.5, fontFace: "+mj-lt", italic: true, fontSize: 26, color: "FFFFFF", margin: 0, valign: "middle", paraSpaceAfter: 8 });
  body(s, [
    ...subRuns("J", { bold: true, color: HEX.teal }), { text: "   the fixed scene we want", options: { breakLine: true } },
    ...subRuns("d_t", { bold: true, color: HEX.teal }), { text: "   scene to sensor displacement in frame t", options: { breakLine: true } },
    ...subRuns("f_t", { bold: true, color: HEX.teal }), { text: "   sampling map: where output pixel x reads frame t", options: { breakLine: true } },
    ...subRuns("n_t", { bold: true, color: HEX.teal }), { text: "   illumination and model error", options: {} },
  ], { x: 0.7, y: 3.6, w: 6.4, h: 1.9, fontSize: 18, paraSpaceAfter: 8 });
  card(s, 0.7, 5.6, 6.4, 1.1, "Assumptions", "Motion is smooth and centred on the still-water position. It fails at folds and where several rays reach one pixel.", { fs: 14 });
  // backward warp diagram
  const gx = [7.7, 10.7], gy = 2.2;
  gx.forEach((x) => {
    for (let r = 0; r < 4; r++) for (let c = 0; c < 5; c++) s.addShape(pres.ShapeType.rect, { x: x + c * 0.45, y: gy + r * 0.45, w: 0.45, h: 0.45, fill: { color: "FFFFFF", transparency: 100 }, line: { color: HEX.aqua, width: 0.75 }, objectName: "Grid cell" });
  });
  s.addShape(pres.ShapeType.ellipse, { x: 8.12, y: gy + 0.62, w: 0.16, h: 0.16, fill: { color: HEX.teal }, line: { color: HEX.teal, width: 0.5 }, objectName: "Template pixel" });
  s.addShape(pres.ShapeType.ellipse, { x: 11.95, y: gy + 1.05, w: 0.16, h: 0.16, fill: { color: HEX.coral }, line: { color: HEX.coral, width: 0.5 }, objectName: "Source pixel" });
  s.addShape(pres.ShapeType.line, { x: 8.28, y: gy + 0.7, w: 3.67, h: 0.43, line: { color: HEX.teal, width: 1.75, endArrowType: "triangle" }, objectName: "Query arrow" });
  s.addText("Template grid", { isTextBox: true, x: 7.7, y: 4.1, w: 2.25, h: 0.35, fontSize: 14, color: HEX.ink, margin: 0 });
  s.addText("Original frame", { isTextBox: true, x: 10.7, y: 4.1, w: 2.25, h: 0.35, fontSize: 14, color: HEX.ink, margin: 0 });
  s.addText("Backward warping: each template pixel x asks the original frame for its value at x + f(x).", { isTextBox: true, x: 7.7, y: 4.8, w: 5.0, h: 0.9, fontSize: 16, color: HEX.ink, margin: 0, valign: "top" });
  s.addText("Asking backward means every output pixel gets exactly one value, and sampling the original each round avoids stacking interpolation blur.", { isTextBox: true, x: 7.7, y: 5.75, w: 5.0, h: 0.95, fontSize: 14, color: THEME.colors.dk2, margin: 0, valign: "top" });
}

// ---------------- Slide 5: pipeline
{
  const s = mk("LIGHT", "Background", "The pipeline: five stages, eight methods", "Two independent registration branches, dense optical flow and a sparse Fourier motion field, each feed two reconstruction methods. Baselines come from the temporal mean and median.");
  const box = (x, y, w, h, t, fill, tc) => {
    s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.1, fill: { color: fill }, line: { color: fill, width: 0.5 }, objectName: "Node" });
    s.addText(t, { isTextBox: true, x: x + 0.1, y, w: w - 0.2, h, fontSize: 14, color: tc, align: "center", valign: "middle", margin: 0 });
  };
  const arrow = (x1, y1, x2, y2) => s.addShape(pres.ShapeType.line, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001, flipH: x2 < x1, flipV: y2 < y1, line: { color: HEX.slate, width: 1.5, endArrowType: "triangle" }, objectName: "Arrow" });
  box(5.1, 1.55, 3.1, 0.65, "Distorted video", HEX.ink, "FFFFFF");
  box(0.7, 1.55, 3.4, 0.65, "1  Temporal mean and median", HEX.grey, HEX.ink);
  box(1.0, 2.9, 4.3, 0.75, "2  Optical flow registration (Farneb\u00e4ck, 4 rounds)", HEX.teal, "FFFFFF");
  box(8.0, 2.9, 4.6, 0.75, "5  Sparse Fourier registration (KLT tracks + FISTA)", HEX.coral, HEX.ink);
  box(1.0, 4.3, 2.05, 0.75, "3  RPCA", HEX.mist, HEX.ink);
  box(3.25, 4.3, 2.05, 0.75, "4  Lucky patch fusion", HEX.mist, HEX.ink);
  box(8.0, 4.3, 2.25, 0.75, "3  RPCA", HEX.mist, HEX.ink);
  box(10.35, 4.3, 2.25, 0.75, "4  Lucky patch fusion", HEX.mist, HEX.ink);
  arrow(5.1, 1.87, 4.1, 1.87); arrow(5.9, 2.2, 3.5, 2.9); arrow(7.4, 2.2, 9.8, 2.9);
  arrow(2.5, 3.65, 2.0, 4.3); arrow(3.8, 3.65, 4.3, 4.3); arrow(9.5, 3.65, 9.1, 4.3); arrow(11.1, 3.65, 11.5, 4.3);
  card(s, 0.7, 5.45, 3.9, 1.35, "RPCA", "Split the registered stack into a low-rank scene and sparse glints; keep the scene.", { fs: 14 });
  card(s, 4.75, 5.45, 3.9, 1.35, "Lucky patch fusion", "Per patch, keep the sharpest, template-consistent frames. V1 sharpness, V2 adds similarity, V3 adds confidence.", { fs: 14 });
  card(s, 8.8, 5.45, 3.85, 1.35, "Eight methods", "Two baselines, two registered averages, and four primary outputs (2 branches x 2 reconstructions).", { fs: 14 });
}

// ---------------- Slide 6: comparison with original (published)
pres.addSection({ title: "Results" });
{
  const s = mk("LIGHT", "Results", "Against the published MFIR benchmark", "The published values average 960 official conditions, ours 128, so this is not a paired comparison. Higher PSNR at every strength, by 2.8 to 10.8 dB; lower LPIPS at low, mid and high strength.");
  s.addChart(pres.charts.BAR, [
    { name: "Grid registration (published, 960)", labels: ["Low", "Mid", "High", "Extreme"], values: [25.51, 19.62, 14.28, 11.12] },
    { name: "DATUM (published, 960)", labels: ["Low", "Mid", "High", "Extreme"], values: [24.43, 19.44, 14.52, 11.57] },
    { name: "Ours: realign + fusion (128)", labels: ["Low", "Mid", "High", "Extreme"], values: [36.35, 24.86, 17.50, 14.36] },
  ], Object.assign({}, chartBase, { x: 0.7, y: 1.55, w: 7.9, h: 5.0, barDir: "col", barGrouping: "clustered", chartColors: [HEX.grey, HEX.slate, HEX.coral], showLegend: true, legendPos: "b", showTitle: true, title: "PSNR (dB, higher is better) by distortion strength", titleFontSize: 14, titleColor: HEX.ink, valAxisMinVal: 0, dataLabelFormatCode: "0.0", dataLabelFontSize: 11 }));
  stat(s, 9.0, 1.7, 3.7, "+3 to +11 dB", "PSNR gain over the published methods across the four strengths, largest at low strength", HEX.teal, 34);
  stat(s, 9.0, 3.4, 3.7, "32 / 32", "shallow conditions with higher PSNR than a matched grid-registration rerun (LPIPS: 31 of 32)", HEX.teal, 40);
  s.addText("Condition sets differ (960 vs 128), so we make no paired claim.", { isTextBox: true, x: 9.0, y: 5.3, w: 3.7, h: 0.9, fontSize: 14, color: THEME.colors.dk2, italic: true, margin: 0, valign: "top" });
}

// ---------------- Slide 7: public overall
{
  const s = mk("LIGHT", "Results", "Eight methods on six public sequences", "Fourier registration with RPCA leads on PSNR and SSIM. Dense flow with patch fusion leads on perceptual distance. Scores are means over the six CompressiveFlows sequences.");
  s.addChart(pres.charts.BAR, [{ name: "PSNR", labels: M8, values: [20.04, 19.82, 23.06, 23.04, 22.60, 25.18, 25.45, 24.18].reverse() }],
    Object.assign({}, chartBase, { x: 0.6, y: 1.5, w: 4.7, h: 4.3, barDir: "bar", chartColors: COL8, showLegend: false, showTitle: true, title: "PSNR (dB, higher is better)", titleFontSize: 14, titleColor: HEX.ink, valAxisMinVal: 0, dataLabelFormatCode: "0.00" }));
  s.addChart(pres.charts.BAR, [{ name: "LPIPS", labels: M8, values: [0.4647, 0.3722, 0.1178, 0.1051, 0.0941, 0.1493, 0.1223, 0.1227].reverse() }],
    Object.assign({}, chartBase, { x: 5.35, y: 1.5, w: 4.7, h: 4.3, barDir: "bar", chartColors: COL8, showLegend: false, showTitle: true, title: "LPIPS (lower is better)", titleFontSize: 14, titleColor: HEX.ink, valAxisMinVal: 0, dataLabelFormatCode: "0.000" }));
  stat(s, 10.4, 1.55, 2.6, "25.45 dB", "Fourier RPCA: best PSNR, SSIM 0.8672", HEX.coral, 32);
  stat(s, 10.4, 3.2, 2.6, "0.0941", "Flow fusion V2: best LPIPS", HEX.teal, 36);
  stat(s, 10.4, 4.8, 2.6, "+5.42 dB", "Fourier RPCA over the plain mean", HEX.teal, 32);
  s.addText("Grey: temporal baselines. Teal: optical flow. Coral: Fourier registration.", { isTextBox: true, x: 0.7, y: 6.1, w: 9.0, h: 0.4, fontSize: 14, color: THEME.colors.dk2, margin: 0 });
}

// ---------------- Slide 8: per sequence
{
  const s = mk("LIGHT", "Results", "The best method depends on the scene", "On Vision (simulated text) dense flow wins by a wide margin; on Middle (captured tank footage) Fourier RPCA leads on PSNR and SSIM while flow V2 keeps the lowest LPIPS. The six-clip mean hides this.");
  pic(s, "fig_vision_panels.png", 0.7, 1.55, 4.55, 1917 / 1596, "Vision: input, reference, eight outputs");
  pic(s, "fig_middle_panels.png", 5.45, 1.55, 4.55, 1917 / 1614, "Middle: input, reference, eight outputs");
  card(s, 10.3, 1.55, 2.4, 2.35, "Vision", "Flow V2: 20.04 dB, LPIPS 0.026. Fourier RPCA: 17.21 dB, LPIPS 0.172.", { fs: 14, hs: 18 });
  card(s, 10.3, 4.05, 2.4, 2.35, "Middle", "Fourier RPCA: 25.24 dB. Flow RPCA: 22.54 dB. Flow V2 has the lowest LPIPS, 0.1475.", { fs: 14, hs: 18 });
  s.addText("Switching from dense to sparse registration at fixed RPCA gains 2.71 dB on Middle and loses 2.74 dB on Vision.", { isTextBox: true, x: 0.7, y: 5.95, w: 9.3, h: 0.6, fontSize: 16, color: HEX.ink, margin: 0 });
}

// ---------------- Slide 9: ablations
{
  const s = mk("LIGHT", "Results", "What each addition buys", "Confidence in V3 improves perceptual distance on every branch and clip pair. Residual polynomial refinement lifts every Fourier output, with Fourier RPCA going from 25.45 to 26.30 dB.");
  s.addText("Patch fusion variants (means over six sequences)", { isTextBox: true, x: 0.7, y: 1.5, w: 6.4, h: 0.4, fontSize: 16, bold: true, color: HEX.ink, margin: 0 });
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.ink }, align: "center", fontSize: 14 } });
  const cell = (t, b) => ({ text: t, options: { align: "center", fontSize: 14, bold: !!b, color: HEX.ink, fill: { color: "FFFFFF" } } });
  s.addTable([
    [hdr("Variant"), hdr("Flow PSNR"), hdr("Flow LPIPS"), hdr("Fourier PSNR"), hdr("Fourier LPIPS")],
    [cell("V1 sharpness"), cell("22.55"), cell("0.0971"), cell("23.67"), cell("0.1364")],
    [cell("V2 + similarity"), cell("22.60"), cell("0.0941"), cell("24.18"), cell("0.1227")],
    [cell("V3 + confidence", true), cell("22.62", true), cell("0.0921", true), cell("24.43", true), cell("0.1165", true)],
  ], { x: 0.7, y: 2.0, w: 6.6, colW: [1.8, 1.1, 1.2, 1.25, 1.25], rowH: 0.5, border: { type: "solid", pt: 0.75, color: "D5E3E6" }, valign: "middle" });
  card(s, 0.7, 4.4, 6.6, 1.9, "Reading the table", "V3 lowers LPIPS on all 12 branch and clip pairs. Fourier gains more than flow from adding similarity to sharpness, because correlation guards against a sharp but displaced edge.", { fs: 14 });
  stat(s, 8.0, 1.6, 4.7, "25.45 to 26.30 dB", "Fourier RPCA with residual polynomial refinement", HEX.coral, 30);
  stat(s, 8.0, 3.35, 4.7, "18 of 18", "refined vs unrefined comparisons improve in both PSNR and LPIPS", HEX.teal, 40);
  s.addText("Refinement estimates a small residual displacement on the registered frames and composes it with the Fourier field before sampling the original once.", { isTextBox: true, x: 8.0, y: 5.1, w: 4.7, h: 1.3, fontSize: 14, color: THEME.colors.dk2, margin: 0, valign: "top" });
}

// ---------------- Slide 10: distortion sweep
{
  const s = mk("LIGHT", "Results", "Where it breaks: distortion sweep", "A controlled sweep on one scene. At one pixel RMS everything is fine; at six pixels only six tracks survive and Fourier patch fusion falls below the plain mean.");
  pic(s, "sweep-000.png", 0.7, 1.5, 7.2, 1400 / 980, "Cameraman, same motion realisation scaled to 1, 2, 3 and 6 px RMS");
  stat(s, 8.4, 1.6, 4.3, "33.65 to 22.54", "dB, flow RPCA from 1 px to 6 px RMS (Fourier RPCA: 33.04 to 20.50)", HEX.teal, 32);
  stat(s, 8.4, 3.35, 4.3, "6 tracks", "survive at 6 px; the Fourier fits stop at the iteration cap", HEX.coral, 38);
  stat(s, 8.4, 5.05, 4.3, "16.85 dB", "Fourier V2 at 6 px, below the plain mean (20.09 dB)", HEX.coral, 36);
}

// ---------------- Slide 11: earlier MFIR study
{
  const s = mk("LIGHT", "Results", "Perceptual detail outlasts PSNR", "On 128 MFIR conditions the realigned fusion lowers LPIPS at every strength, even when its PSNR falls below the median at extreme strength. Pixel error and feature distance rank methods differently.");
  s.addChart(pres.charts.BAR, [
    { name: "Median", labels: ["Low", "Mid", "High", "Extreme"], values: [0.168, 0.405, 0.575, 0.656] },
    { name: "Registration", labels: ["Low", "Mid", "High", "Extreme"], values: [0.059, 0.195, 0.460, 0.646] },
    { name: "Realign + fusion", labels: ["Low", "Mid", "High", "Extreme"], values: [0.032, 0.143, 0.387, 0.594] },
  ], Object.assign({}, chartBase, { x: 0.7, y: 1.55, w: 7.6, h: 5.0, barDir: "col", barGrouping: "clustered", chartColors: [HEX.grey, HEX.teal, HEX.coral], showLegend: true, legendPos: "b", showTitle: true, title: "LPIPS by distortion strength, 128 MFIR conditions (lower is better)", titleFontSize: 14, titleColor: HEX.ink, valAxisMinVal: 0, dataLabelFormatCode: "0.000", dataLabelFontSize: 11 }));
  stat(s, 8.8, 1.7, 3.9, "14.36 dB", "PSNR of realign + fusion at extreme strength, below the median's 15.06 dB", HEX.coral, 36);
  stat(s, 8.8, 3.45, 3.9, "0.594", "its LPIPS there, against 0.656 for the median", HEX.teal, 40);
  s.addText("Short, steep waves (ripple and sine families) make local translations a poor model: realigned fusion loses 1.20 dB to registration on extreme ripple waves.", { isTextBox: true, x: 8.8, y: 5.2, w: 3.9, h: 1.4, fontSize: 14, color: THEME.colors.dk2, margin: 0, valign: "top" });
}

// ---------------- Slide 12: our recording setup
pres.addSection({ title: "Our own recording" });
{
  const s = mk("LIGHT", "Our own recording", "Applying the pipeline to our own footage", "We filmed a floating bottle twice, calm and rippled. Window A starts at frame 240 where ripples cross the label. The calm take, aligned to the bottle, gives a reference for the label region only.");
  s.addImage({ path: FIG + "contact.png", x: 0.7, y: 1.55, w: 11.9, h: 11.9 / 6.222, altText: "One frame per second of the rippled recording" });
  s.addText("One frame per second of the rippled take. Orange square: the crop fed to the pipeline. White borders: windows A (4 s) and B (8 s).", { isTextBox: true, x: 0.7, y: 3.55, w: 11.9, h: 0.35, fontSize: 12, color: THEME.colors.dk2, margin: 0 });
  card(s, 0.7, 4.15, 3.85, 2.45, "Recordings", "A floating bottle, 3840 x 2160 at 60 fps. Calm take: 369 frames. Rippled take: 803 frames, visibly disturbed throughout.", { fs: 14 });
  card(s, 4.75, 4.15, 3.85, 2.45, "Crop and window", "Window A: 200 frames from frame 240. A 1400 px square around the bottle replaces the central crop, which cut off the first letter.", { fs: 14 });
  card(s, 8.8, 4.15, 3.85, 2.45, "Reference", "Median of 60 calm frames, aligned to the rippled median by one ECC affine fit on the bottle. Label-region correlation rises from 0.565 to 0.901.", { fs: 14 });
}

// ---------------- Slide 13: our results A
{
  const s = mk("LIGHT", "Our own recording", "Registration recovers the label", "In window A all four registered average and RPCA outputs beat the mean and median on every measure. Dense flow is strongest on this footage. Patch fusion V2 separates the letters but adds streaks.");
  const names = [["ref", "Calm reference"], ["mean", "Temporal mean"], ["median", "Temporal median"], ["of_avg", "Flow average"], ["of_rpca", "Flow RPCA"], ["of_v2", "Flow fusion V2"], ["f_avg", "Fourier average"], ["f_rpca", "Fourier RPCA"], ["f_v2", "Fourier fusion V2"]];
  names.forEach(([f, c], i) => { const col = i % 3, row = Math.floor(i / 3); pic(s, "a_" + f + ".png", 0.7 + col * 2.75, 1.55 + row * 1.75, 2.6, 2.06, c); });
  stat(s, 9.2, 1.6, 3.5, "20.5 to 23.4 dB", "PSNR, temporal median to flow average", HEX.teal, 30);
  stat(s, 9.2, 3.3, 3.5, "0.49 to 0.19", "LPIPS, temporal median to flow RPCA", HEX.teal, 36);
  stat(s, 9.2, 5.0, 3.5, "0.67 to 0.86", "SSIM, temporal median to flow RPCA", HEX.teal, 36);
}

// ---------------- Slide 14: budget
{
  const s = mk("LIGHT", "Our own recording", "Fifty frames are enough", "With 50, 100 or 200 frames the registered outputs stay close together while the mean and median get worse as the window grows, because the bottle drifts. Fourier drops at 200 frames, where none of its fits converged.");
  s.addChart(pres.charts.LINE, [
    { name: "Temporal median", labels: ["50 frames", "100 frames", "200 frames"], values: [21.47, 21.29, 20.54] },
    { name: "Flow average", labels: ["50 frames", "100 frames", "200 frames"], values: [24.11, 23.97, 23.42] },
    { name: "Fourier average", labels: ["50 frames", "100 frames", "200 frames"], values: [23.83, 23.72, 22.00] },
  ], Object.assign({}, chartBase, { x: 0.7, y: 1.55, w: 7.4, h: 5.0, chartColors: [HEX.grey, HEX.teal, HEX.coral], lineSize: 3, lineDataSymbolSize: 9, showLegend: true, legendPos: "b", showTitle: true, title: "Label-region PSNR (dB) against the number of frames", titleFontSize: 14, titleColor: HEX.ink, valAxisMinVal: 19, valAxisMaxVal: 25, showValue: false }));
  card(s, 8.5, 1.6, 4.2, 1.5, "Flow lead over the median", "2.64 dB at 50 frames, 2.68 at 100, 2.88 at 200.", { fs: 14 });
  card(s, 8.5, 3.3, 4.2, 1.5, "Fourier tracks", "66 reliable tracks in window A, 15 in window B. All six FISTA fits hit the cap at 200 frames.", { fs: 14 });
  card(s, 8.5, 5.0, 4.2, 1.6, "Run time", "Fourier average: 6.5, 15.6 and 60.2 s at 50, 100 and 200 frames. Flow average: 3.3, 6.6 and 18.0 s.", { fs: 14 });
}

// ---------------- Slide 15: window B
{
  const s = mk("LIGHT", "Our own recording", "A second window, no reference", "Window B starts at frame 480. The bottle sits in a different pose from the calm take so we cannot align a reference. Optical flow still recovers the small printed text; Fourier finds only 15 tracks and stays soft.");
  const nb = [["lab0", "Frame 480 label (rippled)"], ["median", "Temporal median"], ["of_avg", "Flow average"], ["of_rpca", "Flow RPCA"], ["f_rpca", "Fourier RPCA"], ["f_v2", "Fourier fusion V2"]];
  nb.forEach(([f, c], i) => { const col = i % 3, row = Math.floor(i / 3); pic(s, "b_" + f + ".png", 0.7 + col * 3.0, 1.55 + row * 2.6, 2.85, 2.0, c); });
  card(s, 9.9, 1.6, 2.8, 2.35, "What holds", "Flow average and RPCA recover the large lettering and the small text below it.", { fs: 14 });
  card(s, 9.9, 4.15, 2.8, 2.45, "What does not", "Fourier has 15 tracks and one converged fit, so its outputs stay soft.", { fs: 14 });
}

// ---------------- Slide 16: limitations
pres.addSection({ title: "Wrap up" });
{
  const s = mk("LIGHT", "Wrap up", "Where classical reconstruction runs out", "These are the failure modes we measured, not speculation. The last point is the main lesson from our own footage.");
  card(s, 0.7, 1.6, 5.9, 2.2, "Folds and multiple rays", "At extreme ripple, several rays reach one pixel while another region is hidden. A single displacement per pixel cannot describe that, and a low-contrast average can still score well in PSNR.", { fs: 15 });
  card(s, 6.85, 1.6, 5.85, 2.2, "Too few tracks", "Sparse Fourier registration needs enough surviving tracks. Six tracks at 6 px RMS and 15 in our window B both gave weak results.", { fs: 15 });
  card(s, 0.7, 4.0, 5.9, 2.5, "Patch selection can backfire", "A doubled edge has high gradient energy. V2 fusion added streak texture and scored below the plain registered average in both of our windows.", { fs: 15 });
  card(s, 6.85, 4.0, 5.85, 2.5, "Our reference is imperfect", "The calm take has different lighting and bottle pose, and the floating bottle drifts. A fixed bottle and a still-water exposure without moving the camera would remove the alignment step.", { fs: 15 });
}

// ---------------- Slide 17: conclusion
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Wrap up" });
  ripples(s, 11.2, 5.6, [0.6, 1.2, 1.8, 2.4, 3.0], HEX.aqua, 58);
  s.addText("Takeaways", { placeholder: "title" });
  const items = [
    ["Registration is what recovers detail.", "Both branches beat the mean and median on the public sequences and on our own recording."],
    ["No single method wins everywhere.", "Fourier RPCA leads on PSNR and SSIM (25.45 dB, 0.8672); dense flow with fusion leads on LPIPS (0.0941)."],
    ["Track count decides the sparse branch.", "66 tracks worked on our label; 15 and 6 did not."],
    ["On our footage, flow plus averaging or RPCA is best.", "Label-region PSNR 20.5 to 23.4 dB and LPIPS 0.49 to 0.19 against the temporal median."],
  ];
  items.forEach(([h, t], i) => {
    s.addText([{ text: h, options: { bold: true, color: HEX.aqua, fontSize: 20, breakLine: true } }, { text: t, options: { color: "FFFFFF", fontSize: 16 } }],
      { isTextBox: true, x: 0.7, y: 1.7 + i * 1.2, w: 8.6, h: 1.05, margin: 0, valign: "top", paraSpaceAfter: 3 });
  });
  s.addText("Code and results: github.com/rtvk2/unrippling", { isTextBox: true, x: 0.7, y: 6.65, w: 8, h: 0.4, fontSize: 14, color: HEX.grey, margin: 0 });
  s.addNotes("Close on the main message: registration recovers detail, the best method depends on the scene, and the sparse branch needs enough tracks.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
