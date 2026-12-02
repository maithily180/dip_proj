// Builds seeing_through_the_shake.pptx (16:9, 19 slides) with pptxgenjs.
//   cd Code/docs/presentation && npm install && python make_assets.py && node build_deck.js
const pptxgen = require("pptxgenjs");
const path = require("path");

const A = (f) => path.join(__dirname, "assets", f);
const W = 13.333, H = 7.5, ML = 0.9, MR = 0.6, CW = W - ML - MR;
const C = { paper: "F2EFE8", ink: "141414", sec: "5C5A55", acc: "E9B90F", brick: "B23A2E", rule: "CFCAC0", grey: "8A867E", mute: "9A968E" };
const F = { head: "Georgia", body: "Bahnschrift Light", semi: "Bahnschrift SemiLight", lab: "Bahnschrift SemiBold Condensed", mono: "Consolas" };
const TOTAL = 19;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "Seeing Through the Shake";
pres.author = "Inesh Roy, Maithily Gauravkumar Bhala, Shravan Kannan";
pres.theme = { headFontFace: F.head, bodyFontFace: F.body };

pres.defineSlideMaster({
  title: "PAPER", background: { color: C.paper },
  objects: [{ text: { text: "SEEING THROUGH THE SHAKE", options: { x: ML, y: 7.0, w: 5, h: 0.3, fontFace: F.lab, fontSize: 10, color: C.sec, charSpacing: 3, margin: 0, isTextBox: true } } }],
});
pres.defineSlideMaster({
  title: "INK", background: { color: C.ink },
  objects: [{ text: { text: "SEEING THROUGH THE SHAKE", options: { x: ML, y: 7.0, w: 5, h: 0.3, fontFace: F.lab, fontSize: 10, color: C.mute, charSpacing: 3, margin: 0, isTextBox: true } } }],
});

// ------------------------------------------------------------------ helpers
let n = 0;
function newSlide(dark = false) {
  n += 1;
  const s = pres.addSlide({ masterName: dark ? "INK" : "PAPER" });
  const num = String(n).padStart(2, "0") + " / " + String(TOTAL).padStart(2, "0");
  s.addText(num, { x: W - MR - 2, y: 7.0, w: 2, h: 0.3, align: "right", fontFace: F.lab, fontSize: 10, color: dark ? C.mute : C.sec, charSpacing: 3, margin: 0, isTextBox: true });
  return s;
}
function topFooter(s, color, withNum = true) {
  s.addText("SEEING THROUGH THE SHAKE", { x: ML, y: 7.0, w: 5, h: 0.3, fontFace: F.lab, fontSize: 10, color, charSpacing: 3, margin: 0, isTextBox: true });
  if (withNum) s.addText(String(n).padStart(2, "0") + " / " + String(TOTAL).padStart(2, "0"), { x: W - MR - 2, y: 7.0, w: 2, h: 0.3, align: "right", fontFace: F.lab, fontSize: 10, color, charSpacing: 3, margin: 0, isTextBox: true });
}
function headline(s, text, o = {}) {
  s.addText(text, { x: ML, y: 0.45, w: o.w || CW, h: 0.9, fontFace: F.head, fontSize: o.size || 32, color: o.color || C.ink, margin: 0, valign: "top", isTextBox: true });
}
function label(s, text, x, y, w, o = {}) {
  s.addText(text.toUpperCase(), { x, y, w, h: o.h || 0.3, fontFace: F.lab, fontSize: o.size || 11, color: o.color || C.sec, charSpacing: 3, margin: 0, valign: o.valign || "top", align: o.align || "left", isTextBox: true });
}
function body(s, text, x, y, w, h, o = {}) {
  s.addText(text, { x, y, w, h, fontFace: o.font || F.semi, fontSize: o.size || 18, color: o.color || C.ink, margin: 0, valign: o.valign || "top", lineSpacingMultiple: 1.12, isTextBox: true, align: o.align || "left" });
}
function mono(s, text, x, y, w, h, o = {}) {
  s.addText(text, { x, y, w, h, fontFace: F.mono, fontSize: o.size || 14, color: o.color || C.ink, margin: 0, valign: o.valign || "middle", align: o.align || "left", isTextBox: true });
}
function img(s, file, x, y, w, h, o = {}) { s.addImage({ path: A(file), x, y, w, h, ...o }); }
function fitW(pw, ph, w) { return [w, (w * ph) / pw]; }
function fitH(pw, ph, h) { return [(h * pw) / ph, h]; }
function hline(s, x, y, w, color = C.rule, pt = 0.75) { s.addShape(pres.shapes.LINE, { x, y, w, h: 0, line: { color, width: pt } }); }
function vline(s, x, y, h, color = C.rule, pt = 0.75) { s.addShape(pres.shapes.LINE, { x, y, w: 0, h, line: { color, width: pt } }); }
function arrow(s, x, y, w, h, color = C.ink, o = {}) {
  s.addShape(pres.shapes.LINE, { x, y, w, h, flipH: !!o.flipH, line: { color, width: o.pt || 1.25, endArrowType: o.back ? undefined : "triangle", beginArrowType: o.back ? "triangle" : undefined } });
}
function box(s, text, x, y, w, h, o = {}) {
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: o.fill || C.paper }, line: { color: o.line || C.ink, width: o.pt || 1 } });
  s.addText(text, { x: x + 0.08, y, w: w - 0.16, h, fontFace: F.mono, fontSize: o.size || 13, color: o.color || C.ink, align: "left", valign: "middle", margin: 0, isTextBox: true });
}
const chartBase = (o = {}) => ({
  barGrouping: "stacked", showLegend: false, showValue: true, dataLabelPosition: "inEnd",
  dataLabelFormatCode: o.fmt || "0.0;;;", dataLabelColor: C.paper, dataLabelFontFace: F.lab, dataLabelFontSize: o.dl || 14,
  catAxisLabelFontFace: F.semi, catAxisLabelFontSize: o.cat || 14, catAxisLabelColor: C.ink, catAxisLineShow: false,
  valAxisHidden: true, valAxisLineShow: false, valGridLine: { color: C.rule, size: 0.5 }, catGridLine: { style: "none" },
  plotArea: { fill: { color: C.paper } }, chartArea: { fill: { color: C.paper }, border: { pt: 0, color: C.paper } },
  barGapWidthPct: o.gap || 45,
});

// ================================================================== 1 title (dark)
{
  const s = newSlide(true);
  img(s, "title_plate.jpg", 0, 0, W, H);
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 5.05, w: W, h: 2.45, fill: { color: C.ink }, line: { color: C.ink, width: 0 } });
  s.addText("Seeing through the shake", { x: ML, y: 5.3, w: 8.5, h: 0.8, fontFace: F.head, fontSize: 42, color: C.paper, margin: 0, isTextBox: true });
  s.addText("Reading motion blur off a license plate's own spectrum", { x: ML, y: 6.1, w: 8.5, h: 0.45, fontFace: F.body, fontSize: 20, color: C.rule, margin: 0, isTextBox: true });
  s.addText([
    { text: "INESH ROY", options: { breakLine: true } },
    { text: "MAITHILY GAURAVKUMAR BHALA", options: { breakLine: true } },
    { text: "SHRAVAN KANNAN", options: { breakLine: true } },
    { text: "DIGITAL IMAGE PROCESSING, COURSE PROJECT", options: { color: C.acc } },
  ], { x: 7.6, y: 5.32, w: 5.15, h: 1.3, fontFace: F.lab, fontSize: 12, color: C.paper, charSpacing: 3, margin: 0, align: "right", valign: "top", lineSpacingMultiple: 1.25, isTextBox: true });
  topFooter(s, C.mute);
  s.addNotes("[Inesh] Hi everyone. That photo behind the title is a real frame from the CCPD dataset, and you can probably tell the plate is there but you can't read it. That's the whole problem we worked on. Motion blur on license plates. We're Inesh, Maithily and Shravan. I'll set up the problem and the method, Maithily takes the part where our plan went wrong and what we did instead, and Shravan covers the real-world results and where it still fails. Everything we show is classical image processing. No neural network anywhere in the pipeline.");
}

// ================================================================== 2 hook (b)
{
  const s = newSlide();
  headline(s, "OCR reads almost nothing on real blurred plates");
  s.addText("17.6%", { x: ML - 0.05, y: 1.75, w: 5.2, h: 2.4, fontFace: F.lab, fontSize: 150, color: C.ink, margin: 0, valign: "middle", isTextBox: true });
  s.addShape(pres.shapes.RECTANGLE, { x: ML, y: 4.25, w: 1.6, h: 0.14, fill: { color: C.acc }, line: { color: C.acc, width: 0 } });
  body(s, "of characters read correctly on 397 real motion-blurred plates from LPBlur. Whole plates read right: 3.3%.", ML, 4.6, 4.6, 1.3, { size: 18 });
  const pics = [["hook_0.png", "ES", "UZT825"], ["hook_1.png", "S", "FD0859"], ["hook_2.png", "AY730R", "UY730R"]];
  pics.forEach(([f, ocr, truth], i) => {
    const y = 1.75 + i * 1.62;
    img(s, f, 6.6, y, 2.9, 1.243);
    label(s, "OCR READS", 9.8, y + 0.18, 2.6);
    mono(s, `"${ocr}"`, 9.8, y + 0.45, 3, 0.35, { size: 16 });
    label(s, "PLATE SAYS", 9.8, y + 0.82, 2.6, { color: C.grey });
    mono(s, truth, 9.8, y + 1.06, 3, 0.3, { size: 13, color: C.sec });
  });
  s.addNotes("[Inesh] So here's the number that started this. We took an off-the-shelf OCR, the kind you'd actually use, and pointed it at 397 real motion-blurred plates from the LPBlur dataset. It gets 17.6 percent of the characters right. Whole plates, 3.3 percent. On the right are three of them. The first one it reads as ES, the second just S. The third is almost there, AY730R, but one wrong character means the wrong car. Keep the third plate in mind, it comes back later. Our goal was to undo the blur before the OCR ever sees it.");
}

// ================================================================== 3 blur model (c)
{
  const s = newSlide();
  headline(s, "A blurred plate is the sharp plate smeared along a short line");
  const [w, h] = fitH(1726, 1109, 5.25);
  img(s, "blur_model.png", ML, 1.5, w, h);
  const xr = ML + w, xl = xr + 0.35;
  const notes = [
    [2.35, "θ", "The dark stripes run across the motion. Their orientation gives the angle."],
    [4.1, "L", "Their spacing is 1/L. A longer blur packs them closer together."],
  ];
  notes.forEach(([y, sym, txt]) => {
    hline(s, xr - 1.05, y, 1.35, C.ink, 0.75);
    s.addShape(pres.shapes.OVAL, { x: xr - 1.1, y: y - 0.05, w: 0.1, h: 0.1, fill: { color: C.ink }, line: { color: C.ink, width: 0 } });
    mono(s, sym, xl, y - 0.25, 0.6, 0.5, { size: 26 });
    body(s, txt, xl + 0.55, y - 0.22, W - MR - xl - 0.55, 1.1, { size: 16 });
  });
  label(s, "No training data, no network", xl, 5.55, 3.5, { color: C.ink, size: 12 });
  body(s, "Both unknowns are already written into the image's own spectrum.", xl, 5.9, W - MR - xl, 0.8, { size: 16, color: C.sec });
  s.addNotes("[Inesh] The model is simple. A motion-blurred image is the sharp image convolved with a short straight line, the PSF. That line has two unknowns, its angle theta and its length L. Look at the third column. In the frequency domain the line becomes a sinc, which has these dark stripes, the zeros. The stripes run across the motion, so their direction tells you theta. The gap between them is one over L, so in the bottom row, the 25 pixel blur, they're packed tight. The last column is the actual blurred plate's spectrum, and you can see the same stripes in it. No training, we just read them off.");
}

// ================================================================== 4 pipeline (e)
{
  const s = newSlide();
  headline(s, "We read θ and L off the plate's own spectrum");
  const bw = 2.05, gap = 0.36, y1 = 1.95, bh = 1.05;
  const row1 = ["blurred\nimage b", "log-spectrum\nbands 1, 0.5, 0.3", "Radon transform\n180 directions", "1-D FFT of each\nprojection", "deepest dip in\n(angle × lag) map"];
  row1.forEach((t, i) => {
    const x = ML + i * (bw + gap);
    box(s, t, x, y1, bw, bh);
    if (i < row1.length - 1) arrow(s, x + bw + 0.03, y1 + bh / 2, gap - 0.06, 0);
  });
  const xm = ML + 4 * (bw + gap);                // map box x
  const y2 = 3.85;
  arrow(s, xm + bw / 2, y1 + bh + 0.03, 0, y2 - y1 - bh - 0.06);
  box(s, "gate\ndip ≥ 4.4σ, ≥ 2/4 halves agree", xm - 0.35, y2, bw + 0.35, bh, { size: 12 });
  const xrl = xm - 0.35 - gap - 2.6;
  arrow(s, xrl + 2.6 + 0.03, y2 + bh / 2, gap - 0.06, 0, C.acc, { back: true, pt: 2 });
  label(s, "accept", xrl + 2.62, y2 + bh + 0.1, 1, { color: C.ink, size: 10 });
  box(s, "Richardson–Lucy\nunknown boundary, 30 it.", xrl, y2, 2.6, bh, { line: C.acc, pt: 2 });
  const xout = xrl - gap - bw;
  arrow(s, xout + bw + 0.03, y2 + bh / 2, gap - 0.06, 0, C.acc, { back: true, pt: 2 });
  box(s, "restored\nimage", xout, y2, bw, bh, { line: C.acc, pt: 2 });
  const y3 = 5.6;
  arrow(s, xm + bw / 2 - 0.17, y2 + bh + 0.03, 0, y3 - y2 - bh - 0.06, C.brick, { pt: 1.5 });
  label(s, "refuse", xm + bw / 2 - 0.05, y2 + bh + 0.12, 1, { color: C.brick, size: 10 });
  box(s, "return b unchanged\nand say why", xm - 0.35, y3, bw + 0.35, 0.95, { line: C.brick, color: C.brick, pt: 1.5 });
  body(s, "OCR only measures the output. It never touches the pipeline.", ML, 5.75, 6.2, 0.7, { size: 16, color: C.sec });
  s.addNotes("[Inesh] Here's the pipeline left to right. We take the log of the image's spectrum. The Radon transform integrates it along every direction, and the direction where the projection wiggles the most is the blur angle. Then a 1-D FFT of each projection gives us a cepstrum, and the deepest negative dip in that angle by lag map gives us theta and L at once. Now the important part. The gate. If the estimate looks trustworthy, follow the yellow path, Richardson-Lucy with 30 iterations. If not, the brick branch. We hand back the input untouched and say why. A wrong PSF makes a plate worse, so refusing is a real option.");
}

// ================================================================== 5 proposed stage (b + chart)
{
  const s = newSlide();
  headline(s, "Sharpening the edges first made the estimator worse");
  s.addText("46.5%", { x: ML - 0.05, y: 1.6, w: 4.6, h: 2.1, fontFace: F.lab, fontSize: 130, color: C.brick, margin: 0, valign: "middle", isTextBox: true });
  body(s, "PSF estimation success with the LCN + Laplacian stage from our proposal, against 89.7% with plain grayscale.", ML, 3.95, 4.1, 1.5, { size: 18 });
  label(s, "Held-out synthetic sweep, 8,960 trials per variant", ML, 5.6, 4.2, { size: 11 });
  const cats = ["DoG", "Gaussian high-pass", "unsharp mask", "plain grayscale", "LCN", "multi-band (final)", "CLAHE", "Laplacian", "LCN + Laplacian (proposed)", "gradient magnitude"];
  const vals = [92.2, 92.2, 90.1, 89.7, 89.5, 85.9, 85.7, 58.5, 46.5, 21.8];
  const hl = cats.map((c) => c.startsWith("LCN + Lap"));
  s.addChart(pres.charts.BAR, [
    { name: "rest", labels: cats, values: vals.map((v, i) => (hl[i] ? 0 : v)) },
    { name: "proposed", labels: cats, values: vals.map((v, i) => (hl[i] ? v : 0)) },
  ], { x: 5.35, y: 1.45, w: 7.4, h: 5.3, barDir: "bar", catAxisOrientation: "maxMin", chartColors: [C.grey, C.brick], valAxisMaxVal: 100, valAxisMinVal: 0, ...chartBase({ cat: 13, dl: 13, gap: 35 }) });
  s.addNotes("[Inesh] And this is where our proposal fell over. We'd planned a text-aware pre-processing stage, local contrast normalisation plus a Laplacian to sharpen the strokes before estimating. We tested it with eight other operators on the same sweep. The proposed one, the brick bar, drops success from 89.7 to 46.5 percent. Basically half. Anything with a strong derivative is down at the bottom with it. Contrast tricks like CLAHE and LCN barely move anything. Only the mild high-pass filters at the top help a bit, and Maithily will tell you why they didn't make it onto real plates.");
}

// ================================================================== 6 why (c)
{
  const s = newSlide();
  headline(s, "On real plates the outer spectrum is noise, not blur");
  const [w, h] = fitW(1897, 496, CW);
  const y = 1.5;
  img(s, "band_limit.png", ML, y, w, h);
  const ann = [
    [0.12, "Synthetic plate, clear null stripes"],
    [0.43, "Real LPBlur plate, edges and JPEG, no stripes"],
    [0.74, "A 0.3 band keeps the signal but loses L < 6.7 px"],
  ];
  ann.forEach(([fx, t]) => {
    const x = ML + fx * w;
    vline(s, x, y + h + 0.02, 0.32, C.ink);
    label(s, t, x + 0.08, y + h + 0.22, 3.4, { color: C.ink, size: 11 });
  });
  s.addText([
    { text: "The full band gave silly kernels on real plates, median 51 px. Limiting it to 0.3 Nyquist lifted LPBlur dev OCR from 0.28 to " },
    { text: "0.64", options: { highlight: C.acc } },
    { text: "." },
  ], { x: ML, y: 5.45, w: 8.6, h: 1.0, fontFace: F.semi, fontSize: 18, color: C.ink, margin: 0, valign: "top", isTextBox: true });
  s.addNotes("[Maithily] So why did sharpening hurt? Look at the middle panel. That's a real LPBlur plate's spectrum. Real plate crops are small, upscaled and JPEG compressed, so past some radius there's nothing but noise and compression junk. No stripes. Sharpening boosts exactly that part. On real plates the full-band estimator was returning silly kernels, median 51 pixels. When we cut the band at 0.3 of Nyquist, dev OCR went from 0.28 to 0.64. But there's a catch, right panel. The first null of an L pixel blur sits at 2 over L of Nyquist, so short blurs fall outside a narrow band. At L equals 5 synthetic success hit zero.");
}

// ================================================================== 7 fix (h)
{
  const s = newSlide();
  headline(s, "So we search three bands and keep the most directional dip", { size: 30 });
  const cx = 3.35, cy = 4.15;
  [[2.25, "c = 1.0", C.grey], [1.35, "c = 0.5", C.grey], [0.68, "c = 0.3", C.ink]].forEach(([r, t, col], i) => {
    s.addShape(pres.shapes.OVAL, { x: cx - r, y: cy - r, w: 2 * r, h: 2 * r, fill: i === 2 ? { color: C.acc } : { type: "none" }, line: { color: col, width: i === 2 ? 1.25 : 1 } });
    mono(s, t, cx - 0.5, cy - r - 0.33, 1.0, 0.3, { size: 12, color: i === 2 ? C.ink : C.sec, align: "center" });
  });
  label(s, "Spectrum radius, fraction of Nyquist", cx - 2.25, cy + 2.35, 4.5, { align: "center" });
  const xr = 7.1;
  s.addText("0.28 → 0.515", { x: xr, y: 1.65, w: 5.6, h: 1.1, fontFace: F.lab, fontSize: 66, color: C.ink, margin: 0, isTextBox: true });
  label(s, "LPBlur dev OCR accuracy, full band → multi-band", xr, 2.8, 5.6);
  s.addText("3.1 points lower", { x: xr, y: 3.35, w: 5.6, h: 1.1, fontFace: F.lab, fontSize: 66, color: C.sec, margin: 0, isTextBox: true });
  label(s, "Synthetic estimation success, 90.7% → 87.6%", xr, 4.5, 5.6);
  mono(s, "cutoff = (1.0, 0.5, 0.3)   # keep max angular_z", xr, 5.3, 5.8, 0.4, { size: 14, color: C.sec });
  body(s, "Long blurs win in the low band, short blurs still win in the full band.", xr, 5.85, 5.6, 0.8, { size: 16 });
  s.addNotes("[Maithily] The fix is to stop picking one band. We run the estimator three times, with the spectrum cut at 1, 0.5 and 0.3 of Nyquist, those are the three circles. Then we keep whichever answer has the most directional dip, meaning it's deep in one direction and not in the others. Long blurs win in the small yellow band, short blurs still win in the full one. On LPBlur dev plates that takes OCR from 0.28 to 0.515. On synthetic data it costs 3.1 points, all of it on very short blurs. That's the real text-aware stage. Not sharpening. Choosing the band.");
}

// ================================================================== 8 gate (signals + figure)
{
  const s = newSlide();
  headline(s, "The gate refuses when the blur doesn't look like one line");
  const rows = [
    ["dip depth ≥ 4.4σ", "The winning dip must stand out from the whole map."],
    ["directional contrast", "Defocus is deep in every direction, a line in only one. Used in the strict setting."],
    ["≥ 2 of 4 halves agree", "A uniform blur gives the same answer in each half of the image."],
  ];
  let y = 1.6;
  rows.forEach(([k, v], i) => {
    hline(s, ML, y, 5.9);
    mono(s, k, ML, y + 0.12, 5.9, 0.4, { size: 16, color: i === 1 ? C.sec : C.ink });
    body(s, v, ML, y + 0.55, 5.9, 0.75, { size: 15, color: C.sec });
    y += 1.35;
  });
  hline(s, ML, y, 5.9);
  label(s, "Calibrated on dev data only", ML, y + 0.2, 5.9, { color: C.ink });
  body(s, "On held-out synthetic trials it refuses 96–100% of harmful restorations.", ML, y + 0.5, 5.9, 0.7, { size: 15 });
  const [w, h] = fitH(680, 566, 4.75);
  img(s, "gate_real_lpblur.png", 7.35, 1.5, w, h);
  label(s, "LPBlur test plates: OCR change if we restored", 7.35, 1.5 + h + 0.1, 5.6);
  label(s, "Blue, accepted:\nalmost all gains", 8.3, 2.95, 1.6, { color: C.ink, size: 10, h: 0.45 });
  s.addShape(pres.shapes.LINE, { x: 9.55, y: 3.3, w: 1.5, h: 1.05, line: { color: C.ink, width: 0.75, endArrowType: "oval" } });
  s.addNotes("[Maithily] Now the gate. Three signals, all computed from the map we already have. Dip depth, how far the winning dip sticks out. Directional contrast, which catches defocus, because defocus is deep in every direction while a real line is deep in one. And split halves, we rerun the estimate on the left, right, top and bottom halves and count how many agree. The frozen gate uses depth and halves, the strict one adds contrast. We picked thresholds on dev data only. On the right, blue is what the gate accepted on real test plates, nearly all to the right of zero. Grey is what it refused.");
}

// ================================================================== 9 by class (native chart)
{
  const s = newSlide();
  headline(s, "Text is the easy part, the small window is the hard part");
  const cats = ["Natural photo,\nfull frame", "Printed text,\nplate-sized crop", "License plate,\nplate-sized crop", "Natural photo,\nplate-sized crop"];
  const vals = [93.0, 98.9, 89.4, 80.7];
  s.addChart(pres.charts.BAR, [
    { name: "rest", labels: cats, values: vals.map((v, i) => (i === 1 ? 0 : v)) },
    { name: "text", labels: cats, values: vals.map((v, i) => (i === 1 ? v : 0)) },
  ], { x: ML - 0.1, y: 1.45, w: 7.6, h: 5.3, barDir: "col", chartColors: [C.grey, C.acc], valAxisMaxVal: 100, valAxisMinVal: 0, ...chartBase({ cat: 13, dl: 18, gap: 55 }) });
  label(s, "PSF estimation success, %", 8.9, 1.6, 3.8);
  body(s, "The same Kodak photos lose 12.3 points when cut to plate size. Content isn't what breaks the estimator.", 8.9, 2.0, 3.8, 2.0, { size: 18 });
  label(s, "8 angles × 5 lengths × 4 noise levels", 8.9, 4.4, 3.8);
  label(s, "Success: angle within 5°, length within 2 px", 8.9, 4.75, 3.8);
  s.addNotes("[Maithily] We expected text to be the hard case, that was literally the hypothesis in our proposal. It isn't. In a plate-sized window, printed text is the easiest input, 98.9 percent, the yellow bar. High-contrast strokes make really clean stripes. What hurts is the window size. Same Kodak photos, 93 percent at full frame, 80.7 cropped down to plate size. Fewer pixels carry the stripe pattern. Plates land in the middle because the crop also has bumper and background in it. So the gap we were chasing is a small-region gap, not a text gap.");
}

// ================================================================== 10 heatmap (image band + caption band)
{
  const s = newSlide();
  headline(s, "Short blurs under noise are where every class breaks");
  const [w, h] = fitW(1795, 579, CW);
  img(s, "heatmap.png", ML, 1.45, w, h);
  // point at the plate panel's L = 5, sigma = 0.04 cell
  const cx = ML + w * 0.853, cy = 1.45 + h * 0.17;
  s.addShape(pres.shapes.RECTANGLE, { x: cx - 0.33, y: cy - 0.33, w: 0.66, h: 0.62, fill: { type: "none" }, line: { color: C.brick, width: 2 } });
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 5.55, w: W, h: 1.3, fill: { color: C.ink }, line: { color: C.ink, width: 0 } });
  s.addText([
    { text: "Rows: blur length in px. Columns: noise σ. Plates at L = 5 px and σ = 0.04 drop to " },
    { text: "17%", options: { color: C.acc } },
    { text: ". From L = 13 px up, plates stay above 94% at every noise level." },
  ], { x: ML, y: 5.7, w: CW, h: 1.0, fontFace: F.semi, fontSize: 18, color: C.paper, margin: 0, valign: "middle", isTextBox: true });
  s.addNotes("[Maithily] This is the same sweep broken down by blur length, the rows, and noise, the columns. Green is good. The red corner in every panel is the top right, a five pixel blur with the most noise. For plates, the box I've marked, that's 17 percent. A five pixel blur puts its first null way out at 0.4 of Nyquist, exactly where the noise lives. From 13 pixels up, plates are fine at every noise level. Also compare the first two panels, same photos, full frame versus cropped. The cropped one is much redder. That's the region size effect again.");
}

// ================================================================== 11 main table (d)
{
  const s = newSlide();
  headline(s, "On 397 real plates, multi-band nearly triples OCR accuracy");
  const hdr = ["", "OCR character accuracy", "plates read exactly", "plates made worse", "PSNR / SSIM"];
  const data = [
    ["blurred input", "0.176", "3.3%", "–", "21.62 / 0.642"],
    ["classical baseline", "0.241", "7.1%", "19.1%", "20.09 / 0.581"],
    ["text-aware (multi-band)", "0.497", "25.4%", "9.8%", "21.08 / 0.657"],
    ["text-aware + gate", "0.407", "19.9%", "0.8%", "21.95 / 0.682"],
  ];
  const bnone = { type: "none" }, bline = { type: "solid", pt: 0.75, color: C.rule };
  const cell = (t, o = {}) => ({ text: t, options: { fontFace: o.font || F.semi, fontSize: o.size || 18, color: o.color || C.ink, align: o.align || "left", valign: "middle", border: [bnone, bnone, o.top ? { type: "solid", pt: 1, color: C.ink } : bline, bnone], margin: [0, 0.1, 0, 0.1], bold: false } });
  const rows = [hdr.map((t, i) => ({ text: t.toUpperCase(), options: { fontFace: F.lab, fontSize: 11, color: C.sec, charSpacing: 2, align: i ? "right" : "left", valign: "bottom", border: [bnone, bnone, { type: "solid", pt: 1, color: C.ink }, bnone], margin: [0, 0.1, 0.06, 0.1] } }))];
  data.forEach((r, ri) => rows.push(r.map((t, i) => cell(t, {
    align: i ? "right" : "left", font: i ? F.mono : F.semi, size: i ? 17 : 18,
    color: i === 3 && ri > 0 ? (ri === 3 ? C.ink : C.brick) : C.ink,
  }))));
  const ty = 1.75, rh = 0.72;
  s.addTable(rows, { x: ML + 0.25, y: ty, w: CW - 0.25, colW: [3.3, 2.15, 2.0, 2.0, 2.08], rowH: [0.55, rh, rh, rh, rh] });
  [2, 3].forEach((ri) => s.addShape(pres.shapes.RECTANGLE, { x: ML, y: ty + 0.55 + ri * rh + 0.12, w: 0.11, h: rh - 0.24, fill: { color: C.acc }, line: { color: C.acc, width: 0 } }));
  body(s, "The gate gives back some of that gain to cut plates made worse from 9.8% to 0.8%.", ML + 0.25, 5.5, 8.5, 0.8, { size: 18 });
  label(s, "LPBlur, 397 held-out test pairs, RL 30 iterations", ML + 0.25, 6.35, 8);
  s.addNotes("[Maithily] The main result, on 397 real motion-blurred plates we never touched during development. Blurred input, 0.176. The classical recipe barely helps, 0.241, and it makes 19 percent of plates worse. Our multi-band estimator, same deconvolution, gets 0.497, almost three times the input, and a quarter of plates read exactly. Then the gate. It refuses the risky ones, so accuracy drops to 0.407, but only 0.8 percent of plates get worse, and it has the best PSNR and SSIM in the table. So the two yellow rows are a trade. More reads, or almost no damage.");
}

// ================================================================== 12 two charts
{
  const s = newSlide();
  headline(s, "The gate trades some accuracy for almost no damage");
  const c1 = ["blurred input", "classical baseline", "text-aware", "text-aware + gate"];
  const v1 = [0.176, 0.241, 0.497, 0.407];
  label(s, "OCR character accuracy", ML, 1.5, 5.5, { color: C.ink });
  s.addChart(pres.charts.BAR, [
    { name: "rest", labels: c1, values: v1.map((v, i) => (i === 2 ? 0 : v)) },
    { name: "hl", labels: c1, values: v1.map((v, i) => (i === 2 ? v : 0)) },
  ], { x: ML - 0.1, y: 1.85, w: 6.1, h: 4.4, barDir: "col", chartColors: [C.grey, C.acc], valAxisMaxVal: 0.6, valAxisMinVal: 0, ...chartBase({ fmt: "0.000;;;", cat: 13, dl: 15, gap: 50 }) });
  const c2 = ["classical baseline", "text-aware", "text-aware + gate"];
  const v2 = [19.1, 9.8, 0.8];
  label(s, "Plates made worse, %", 7.3, 1.5, 5.4, { color: C.brick });
  s.addChart(pres.charts.BAR, [{ name: "worse", labels: c2, values: v2 }],
    { x: 7.2, y: 1.85, w: 5.4, h: 4.4, barDir: "col", chartColors: [C.brick], valAxisMaxVal: 22, valAxisMinVal: 0, ...chartBase({ cat: 13, dl: 15, gap: 60 }), barGrouping: "clustered", dataLabelPosition: "outEnd", dataLabelColor: C.ink, dataLabelFormatCode: "0.0" });
  body(s, "It also has the best PSNR and SSIM of any system, 21.95 dB and 0.682.", ML, 6.35, 9, 0.5, { size: 16, color: C.sec });
  s.addNotes("[Maithily] Same numbers as charts, because this is the trade-off we want you to remember. Left, OCR accuracy. Multi-band without the gate is the tallest, the yellow bar. With the gate we lose about 0.09 of that. Right, the share of plates we made worse, in brick. The classical baseline damages one plate in five. Multi-band, one in ten. With the gate it's 0.8 percent, so three plates out of 397. If you're running this on a traffic camera, that right chart is the one that matters, because a confidently wrong plate is worse than a blurry one.");
}

// ================================================================== 13 split (f)
{
  const s = newSlide();
  headline(s, "The baseline read 1721, our pipeline reads UY730R");
  const w = 5.55, h = (w * 450) / 1050, y = 1.9;
  img(s, "split_blurred.png", ML, y, w, h);
  img(s, "split_restored.png", W - MR - w, y, w, h);
  vline(s, W / 2 + 0.15, 1.6, 4.9, C.ink, 0.75);
  label(s, "Blurred input", ML, 1.55, 4);
  label(s, "Text-aware + gate", W - MR - w, 1.55, 4, { color: C.ink });
  mono(s, 'ocr  "AY730R"', ML, y + h + 0.15, w, 0.4, { size: 16, color: C.sec });
  mono(s, 'ocr  "UY730R"   correct', W - MR - w, y + h + 0.15, w, 0.4, { size: 16 });
  mono(s, "L = 34.6 px, θ = 167°, 3 of 4 halves agree", W - MR - w, y + h + 0.6, w, 0.35, { size: 13, color: C.sec });
  label(s, "Classical baseline, same plate", ML, 5.05, 4);
  const wb = 2.6;
  img(s, "split_baseline.png", ML, 5.4, wb, (wb * 450) / 1050);
  mono(s, 'ocr  "1721"', ML + wb + 0.25, 5.65, 2.6, 0.4, { size: 16, color: C.brick });
  s.addNotes("[Shravan] Remember the third plate from the start, the one OCR read as AY730R. Here it is from the test set. Left is the input, right is our pipeline with the gate. The estimate is a 34.6 pixel blur at 167 degrees, three of the four halves agreed, so the gate let it through, and OCR now reads UY730R, which is correct. Bottom left is the classical baseline on the same plate. Its full-band estimate is wrong, and you can see the ringing it adds. OCR reads 1721. So the same deconvolution, just a different PSF, and you go from wrong to right.");
}

// ================================================================== 14 gallery
{
  const s = newSlide();
  headline(s, "Seven test plates, picked by rule", { w: 4.5, size: 30 });
  const [w, h] = fitH(1887, 1690, 5.95);
  const x = W - MR - w, y = 0.5;
  img(s, "gallery_lpblur.png", x, y, w, h);
  body(s, "Columns: input, classical baseline, ours with the gate, sharp reference.", ML, 1.9, 4.6, 1.0, { size: 16 });
  body(s, "Rows: best gains, typical gains, two refusals, and our worst accepted failure. None were picked by hand.", ML, 2.95, 4.6, 1.0, { size: 16 });
  const rowY = (i) => y + h * (0.075 + i * 0.1335);
  hline(s, x - 1.25, rowY(4), 1.25, C.ink);
  label(s, "Refused, saved", x - 2.55, rowY(4) - 0.15, 1.25, { color: C.ink, size: 10 });
  hline(s, x - 1.25, rowY(6), 1.25, C.brick);
  label(s, "Failure we let through", x - 2.8, rowY(6) - 0.15, 1.5, { color: C.brick, size: 10, h: 0.4 });
  s.addNotes("[Shravan] More plates. We didn't hand-pick these. A script chose them from the test results: the two biggest gains, two typical ones, the worst and best refusal, and our worst accepted case. Columns go input, baseline, ours with the gate, and the sharp photo. The fifth row is a refusal that saved the plate, the baseline turns it into noise and the gate just leaves it alone. Row six is a refusal that cost us, a very dark plate where restoring would have helped. And the last row, in brick, is a failure the gate let through. We show it because it happens.");
}

// ================================================================== 15 CCPD (chart)
{
  const s = newSlide();
  headline(s, "On CCPD-Blur we still don't beat doing nothing");
  const cats = ["leave the image alone", "deblur every image, classical", "deblur every image, text-aware", "text-aware + gate", "text-aware + strict gate"];
  const vals = [0.759, 0.237, 0.185, 0.684, 0.726];
  const bad = [false, true, true, false, false];
  s.addChart(pres.charts.BAR, [
    { name: "ok", labels: cats, values: vals.map((v, i) => (bad[i] ? 0 : v)) },
    { name: "bad", labels: cats, values: vals.map((v, i) => (bad[i] ? v : 0)) },
  ], { x: ML - 0.1, y: 1.5, w: 7.9, h: 4.9, barDir: "bar", catAxisOrientation: "maxMin", chartColors: [C.grey, C.brick], valAxisMaxVal: 0.85, valAxisMinVal: 0, ...chartBase({ fmt: "0.000;;;", cat: 14, dl: 14, gap: 40 }) });
  label(s, "OCR character accuracy, 400 test images", 9.15, 1.6, 3.6, { h: 0.5 });
  body(s, "Most of this blur is defocus or uneven shake, not one line. The gate refuses 82% of images and wins back most of the loss.", 9.15, 2.3, 3.6, 2.4, { size: 17 });
  body(s, "It does not beat leaving them alone.", 9.15, 4.55, 3.6, 0.8, { size: 17, color: C.brick });
  s.addNotes("[Shravan] Now where it breaks. CCPD-Blur is a big dataset of blurry plates from street photos, but most of that blur isn't motion along a line. It's defocus, or shake that changes across the image. If you do nothing, OCR gets 0.759. If you deblur everything with a line kernel, the brick bars, it falls to around 0.2. Big damage. The gate notices most of these aren't line blur and refuses 82 percent, which gets us back to 0.684, or 0.726 with the strict setting. But to be straight with you, it still doesn't beat doing nothing on this set.");
}

// ================================================================== 16 Kohler
{
  const s = newSlide();
  headline(s, "Real hand shake traces a curve, not a straight line");
  const [w, h] = fitW(2043, 378, CW);
  img(s, "kohler_kernels.png", ML, 1.5, w, h);
  label(s, "Recorded shake", ML, 1.5 + h + 0.1, 3);
  const stats = [["24.4 dB", "Blurred input", C.ink], ["23.4 dB", "Best straight-line fit to the recorded kernel", C.brick], ["29.2 dB", "Recorded kernel, the ceiling", C.ink]];
  stats.forEach(([v, t, col], i) => {
    const x = ML + i * 3.95;
    s.addText(v, { x, y: 4.3, w: 3.7, h: 1.0, fontFace: F.lab, fontSize: 56, color: col, margin: 0, isTextBox: true });
    label(s, t, x, 5.35, 3.5, { h: 0.5 });
  });
  body(s, "Even the best line loses 1 dB on the Köhler benchmark. That marks the limit of a one-line model.", ML, 6.0, 10.5, 0.7, { size: 16, color: C.sec });
  s.addNotes("[Shravan] Last failure case, the Köhler benchmark. These are real hand-shake recordings replayed on a robot, so we know the true kernels. Top row is the recorded shake, and they're hooks and curves, not lines. Bottom row is what our estimator returns. The numbers say it clearly. Blurred input is 24.4 dB. If you take the true kernel and fit the best possible straight line to it, you get 23.4, so it's worse than doing nothing. The real kernel gets 29.2. So it's not our estimator failing here, it's the one-line model itself. And our gate doesn't catch this yet.");
}

// ================================================================== 17 novelty (highlighted)
{
  const s = newSlide();
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: 4.45, h: H, fill: { color: C.acc }, line: { color: C.acc, width: 0 } });
  label(s, "What's new in this project", ML, 0.6, 3.3, { color: C.ink, size: 12 });
  s.addText("The textbook recipe estimates and deconvolves. Ours also picks the band it trusts and knows when to stop.", { x: ML, y: 1.15, w: 3.2, h: 4.6, fontFace: F.head, fontSize: 28, color: C.ink, margin: 0, valign: "top", lineSpacingMultiple: 1.05, isTextBox: true });
  const items = [
    ["band selection", "Band limiting, not edge enhancement, is what makes spectral PSF estimation work on small compressed plates.", "Each image picks its band by how directional its dip is. LPBlur OCR 0.241 → 0.497."],
    ["refusing gate", "A gate built from the physics of the blur that refuses instead of damaging the plate.", "No training needed. Plates made worse 9.8% → 0.8%."],
    ["controlled evaluation", "A sweep that separates text content from region size, then real plates judged by OCR.", "Choices on dev splits, numbers on held-out tests, three real benchmarks."],
  ];
  let y = 0.6;
  items.forEach(([tag, claim, ev], i) => {
    if (i) hline(s, 5.0, y - 0.22, W - MR - 5.0);
    mono(s, tag, 5.0, y, 4, 0.35, { size: 14, color: C.sec });
    s.addText(claim, { x: 5.0, y: y + 0.4, w: W - MR - 5.0, h: 1.0, fontFace: F.head, fontSize: 21, color: C.ink, margin: 0, valign: "top", isTextBox: true });
    body(s, ev, 5.0, y + 1.42, W - MR - 5.0, 0.6, { size: 15, color: C.sec });
    y += 2.08;
  });
  topFooter(s, C.ink, false);
  s.addNotes("[Shravan] So what's actually new here. Classical blind deblurring always outputs something, it estimates a kernel and deconvolves. We changed two things and tested it properly. First, the estimator picks its frequency band per image, by how directional the dip is. That's the opposite of the edge-enhancement idea everyone tries first, and it doubles OCR over the classical baseline on real plates. Second, a gate that's built from the physics, a line blur is directional and the same everywhere, so it can say no without any training. Third, the evaluation splits text content from region size, and every reported number is from held-out data.");
}

// ================================================================== 18 quote (g)
{
  const s = newSlide();
  label(s, "What we'd tell the next group", ML, 1.6, 6);
  s.addText("Choose the frequency band before you sharpen anything, and give your pipeline permission to say no.", { x: ML, y: 2.2, w: 10.8, h: 3.0, fontFace: F.head, fontSize: 40, color: C.ink, margin: 0, valign: "top", lineSpacingMultiple: 1.08, isTextBox: true });
  s.addNotes("[Shravan] If another group picks this up, this is what we'd tell them. Look at the spectrum before you reach for a sharpening filter, because on real, compressed images the useful information sits in the low band. And build the refusal in from the start. A pipeline that's allowed to hand back the input is one you can actually run on real data. The third thing isn't on the slide but it saved us twice. Make every decision on development data and only look at test numbers at the end. It's how we caught our own wrong assumption about the Radon angle.");
}

// ================================================================== 19 close (dark)
{
  const s = newSlide(true);
  const [w, h] = fitW(1763, 938, 7.2);
  s.addShape(pres.shapes.RECTANGLE, { x: W - MR - w - 0.1, y: 0.9, w: w + 0.2, h: h + 0.2, fill: { color: "FFFFFF" }, line: { color: "FFFFFF", width: 0 } });
  img(s, "worked_example.png", W - MR - w, 1.0, w, h);
  s.addText("Everything here reruns from one script.", { x: ML, y: 1.0, w: 4.4, h: 1.6, fontFace: F.head, fontSize: 32, color: C.paper, margin: 0, valign: "top", isTextBox: true });
  mono(s, "github.com/maithily180/dip_proj", ML, 3.0, 4.6, 0.4, { size: 16, color: C.acc });
  body(s, "67 unit tests and a Streamlit demo. Settings chosen on dev splits, every number from held-out test images.", ML, 3.6, 4.2, 1.6, { size: 16, color: C.rule });
  s.addText("QUESTIONS", { x: ML, y: 5.6, w: 6, h: 0.6, fontFace: F.lab, fontSize: 24, color: C.paper, charSpacing: 6, margin: 0, isTextBox: true });
  label(s, "Worked example: L = 15 px, 30°, noise 0.01, estimate within 0.2° and 0.1 px", W - MR - w, 1.0 + h + 0.25, w, { color: C.mute });
  s.addNotes("[Shravan] That's it from us. On the right is one worked example end to end, the plate, its spectrum, the angle by lag map with the dip circled, and the restored plate. The estimate is within a fifth of a degree and a tenth of a pixel. All of the code is on GitHub at that address. There are 67 unit tests, a notebook that runs on real plates, and a Streamlit demo where you can blur your own image and watch the gate decide. Every number in this talk comes from one script, run on held-out test data. Happy to take questions.");
}

pres.writeFile({ fileName: path.join(__dirname, "seeing_through_the_shake.pptx") }).then((f) => console.log("wrote", f));
