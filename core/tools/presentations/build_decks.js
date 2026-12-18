// Renders Stage_N_*/Stage_N_Presentation.pptx from content.json (written by core/tools/build_presentations.py).
// Every number in content.json is read from the executed stage outputs.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

// Theme colours/fonts are written into the theme XML afterwards by core/tools/build_presentations.py (apply_theme).

const THEME = {
  name: "DAAF Ink",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2328", lt1: "FFFFFF", dk2: "1B2A41", lt2: "EEF1F5",
    accent1: "F2A600", accent2: "EC4647", accent3: "257DE0", accent4: "8A8F98",
    accent5: "F47230", accent6: "00B894", hlink: "257DE0", folHlink: "6A4CE2",
  },
};
const HEX = THEME.colors;
const MUTED = "5B6472";
const SENT = { Negative: "EC4647", Neutral: "9A9A9A", Positive: "257DE0" };
const ENGINE = ["257DE0", "F47230", "00B894", "F2A600"];
const W = 13.333, H = 7.5, M = 0.6;

function buildDeck(deck, outDir) {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  pres.title = deck.title;
  pres.author = "DAAF project";
  pres.subject = "Sentiment Analysis Using DAAF";
  const C = pres.SchemeColor;

  pres.defineSlideMaster({
    title: "DAAF_TITLE",
    background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "kicker", type: "body", x: M, y: 1.55, w: 9, h: 0.5, fontSize: 16, color: C.accent1, bold: true, fontFace: THEME.bodyFontFace }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", x: M, y: 2.1, w: 11.5, h: 1.9, fontSize: 40, bold: true, color: C.background1, fontFace: THEME.headFontFace, valign: "top", align: "left" }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: M, y: 4.2, w: 11, h: 1.4, fontSize: 18, color: C.background2, fontFace: THEME.bodyFontFace, valign: "top", align: "left" }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "DAAF_CONTENT",
    background: { color: C.background1 },
    margin: [0.5, 0.6, 0.8, 0.6],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: W - 2 * M, h: 0.85, fontSize: 28, bold: true, color: C.text2, fontFace: THEME.headFontFace, valign: "middle" }, text: "" } },
      { text: { text: `Sentiment Analysis Using DAAF  ·  ${deck.short}`, options: { x: M, y: H - 0.5, w: 8, h: 0.3, fontSize: 10, color: MUTED, fontFace: THEME.bodyFontFace } } },
    ],
    slideNumber: { x: W - M - 0.6, y: H - 0.5, w: 0.6, h: 0.3, fontSize: 10, color: MUTED, align: "right" },
  });
  pres.defineSlideMaster({
    title: "DAAF_CLOSING",
    background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: M, y: 0.6, w: W - 2 * M, h: 0.9, fontSize: 32, bold: true, color: C.background1, fontFace: THEME.headFontFace }, text: "" } },
    ],
  });

  deck.slides.forEach((s, i) => {
    if (s.section) pres.addSection({ title: s.section });
    const section = s.section || deck.lastSection;
    deck.lastSection = section;
    RENDER[s.type](pres, s, C, section);
  });
  const file = path.join(outDir, deck.file);
  return pres.writeFile({ fileName: file });
}

// ---------------------------------------------------------------- helpers
function content(pres, s, section) {
  const slide = pres.addSlide({ masterName: "DAAF_CONTENT", sectionTitle: section });
  slide.addText(s.title, { placeholder: "title" });
  if (s.notes) slide.addNotes(s.notes);
  return slide;
}

function card(slide, pres, C, x, y, w, h, opts = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.08, fill: { color: opts.fill || C.background2 }, line: { color: opts.fill || C.background2, width: 0.5 },
    objectName: opts.name || "card",
  });
}

function badge(slide, pres, C, x, y, label, color) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.5, h: 0.5, fill: { color: color || C.accent1 }, line: { color: color || C.accent1 }, objectName: "badge" });
  slide.addText(String(label), { x, y, w: 0.5, h: 0.5, isTextBox: true, align: "center", valign: "middle", fontSize: 14, bold: true, color: C.background1, margin: 0 });
}

function bullets(slide, items, x, y, w, h, C, size = 15) {
  if (!items || !items.length) return;
  slide.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 6 } })),
    { x, y, w, h, isTextBox: true, fontSize: size, color: C.text1, valign: "top", margin: [2, 4, 2, 2] });
}

function note(slide, text, C, y = H - 0.95) {
  if (!text) return;
  slide.addText(text, { x: M, y, w: W - 2 * M, h: 0.4, isTextBox: true, fontSize: 11, italic: true, color: MUTED, margin: 0 });
}

const chartBase = (C) => ({
  catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, dataLabelFontFace: "+mn-lt", dataLabelFontSize: 10, dataLabelColor: "1F2328",
  valGridLine: { color: "E3E6EA", size: 0.5 }, catGridLine: { style: "none" }, legendFontFace: "+mn-lt", legendFontSize: 11,
  titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: "1B2A41",
});

// ---------------------------------------------------------------- slide types
const RENDER = {
  title(pres, s, C, section) {
    const slide = pres.addSlide({ masterName: "DAAF_TITLE", sectionTitle: section });
    slide.addText(s.kicker || "", { placeholder: "kicker" });
    slide.addText(s.title, { placeholder: "title" });
    slide.addText(s.subtitle || "", { placeholder: "body" });
    if (s.notes) slide.addNotes(s.notes);
  },

  flow(pres, s, C, section) {
    const slide = content(pres, s, section);
    const n = s.steps.length, gap = 0.45, top = 1.55;
    const w = (W - 2 * M - gap * (n - 1)) / n, h = s.bullets ? 3.0 : 4.4;
    s.steps.forEach((st, i) => {
      const x = M + i * (w + gap);
      card(slide, pres, C, x, top, w, h, { name: `step_${i + 1}` });
      badge(slide, pres, C, x + 0.2, top + 0.2, i + 1, st.color ? st.color : undefined);
      slide.addText(st.head, { x: x + 0.8, y: top + 0.18, w: w - 0.95, h: 0.55, isTextBox: true, fontSize: 15, bold: true, color: C.text2, valign: "middle", margin: 0 });
      slide.addText(st.text, { x: x + 0.2, y: top + 0.85, w: w - 0.4, h: h - 1.0, isTextBox: true, fontSize: 13, color: C.text1, valign: "top", margin: 0 });
      if (i < n - 1) slide.addShape(pres.shapes.LINE, { x: x + w + 0.05, y: top + h / 2, w: gap - 0.1, h: 0, line: { color: HEX.accent4, width: 2, endArrowType: "triangle" } });
    });
    if (s.bullets) bullets(slide, s.bullets, M, top + h + 0.3, W - 2 * M, 2.0, C, 15);
    note(slide, s.note, C);
  },

  cards(pres, s, C, section) {
    const slide = content(pres, s, section);
    const n = s.cards.length, cols = s.cols || (n <= 3 ? n : 2), rows = Math.ceil(n / cols);
    const gap = 0.35, top = 1.5, availH = (s.note ? 5.1 : 5.4);
    const w = (W - 2 * M - gap * (cols - 1)) / cols, h = Math.min(s.cardH || 3.4, (availH - gap * (rows - 1)) / rows);
    s.cards.forEach((cd, i) => {
      const x = M + (i % cols) * (w + gap), y = top + Math.floor(i / cols) * (h + gap);
      card(slide, pres, C, x, y, w, h, { name: `card_${i + 1}` });
      badge(slide, pres, C, x + 0.2, y + 0.2, cd.badge || i + 1, cd.color);
      slide.addText(cd.head, { x: x + 0.85, y: y + 0.18, w: w - 1.0, h: 0.55, isTextBox: true, fontSize: 16, bold: true, color: C.text2, valign: "middle", margin: 0 });
      if (cd.items) bullets(slide, cd.items, x + 0.2, y + 0.85, w - 0.4, h - 1.0, C, cd.size || 13);
      else slide.addText(cd.text, { x: x + 0.2, y: y + 0.85, w: w - 0.4, h: h - 1.0, isTextBox: true, fontSize: cd.size || 13, color: C.text1, valign: "top", margin: 0 });
    });
    note(slide, s.note, C);
  },

  stats(pres, s, C, section) {
    const slide = content(pres, s, section);
    const n = s.stats.length, gap = 0.3, top = 1.5, h = 1.7;
    const w = (W - 2 * M - gap * (n - 1)) / n;
    s.stats.forEach((st, i) => {
      const x = M + i * (w + gap);
      card(slide, pres, C, x, top, w, h, { name: `stat_${i + 1}` });
      slide.addText(st.value, { x: x + 0.15, y: top + 0.15, w: w - 0.3, h: 0.9, isTextBox: true, fontSize: st.small ? 28 : 36, bold: true, color: st.color || C.text2, align: "left", valign: "middle", fontFace: THEME.headFontFace, margin: 0 });
      slide.addText(st.label, { x: x + 0.15, y: top + 1.05, w: w - 0.3, h: 0.55, isTextBox: true, fontSize: 12, color: MUTED, valign: "top", margin: 0 });
    });
    bullets(slide, s.bullets, M, top + h + 0.5, W - 2 * M, H - top - h - 1.5, C, 16);
    note(slide, s.note, C);
  },

  table(pres, s, C, section) {
    const slide = content(pres, s, section);
    const fs = s.fontSize || (s.rows.length > 8 ? 13 : 14);
    const isNum = (v) => typeof v === "number" || (typeof v === "string" && /^[-+−]?[\d,]*\.?\d+\s*%?$/.test(v.trim()));
    const hdr = s.columns.map((c, ci) => ({ text: c, options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 }, fontSize: fs, valign: "middle",
      align: ci > 0 && s.rows.length && isNum(s.rows[0][ci]) ? "right" : "left" } }));
    const rows = s.rows.map((r, ri) => r.map((v, ci) => ({
      text: String(v), options: { fontSize: fs, color: "1F2328", fill: { color: ri % 2 ? "FFFFFF" : "F4F6F9" }, valign: "middle",
        align: ci > 0 && isNum(v) ? "right" : "left", bold: s.boldRows && s.boldRows.includes(ri) },
    })));
    const tw = s.w || W - 2 * M;
    slide.addTable([hdr, ...rows], { x: M, y: 1.45, w: tw, colW: s.colW, rowH: s.rows.length > 8 ? 0.36 : 0.42, border: { type: "solid", pt: 0.5, color: "D5DAE1" }, fontFace: THEME.bodyFontFace, margin: [0.04, 0.08, 0.04, 0.08], autoPage: false });
    if (s.side) bullets(slide, s.side, M + tw + 0.3, 1.45, W - 2 * M - tw - 0.3, 4.8, C, 14);
    note(slide, s.note, C);
  },

  chart(pres, s, C, section) {
    const slide = content(pres, s, section);
    const cw = s.bullets ? 7.6 : W - 2 * M;
    const ch = s.chart;
    const type = { bar: pres.charts.BAR, line: pres.charts.LINE, pie: pres.charts.DOUGHNUT }[ch.type || "bar"];
    const data = ch.series.map((sr) => ({ name: sr.name, labels: ch.categories, values: sr.values }));
    const opts = {
      x: M, y: 1.45, w: cw, h: s.note ? 4.95 : 5.25, ...chartBase(C),
      barDir: ch.horizontal ? "bar" : "col", barGrouping: ch.stacked ? "stacked" : "clustered",
      chartColors: ch.colors || ENGINE.slice(0, Math.max(ch.series.length, 2)),
      showLegend: ch.series.length > 1, legendPos: "t", showTitle: !!ch.title, title: ch.title,
      showValue: ch.showValue !== false, dataLabelPosition: ch.stacked ? "ctr" : (ch.type === "line" ? "t" : "outEnd"),
      dataLabelFormatCode: ch.format || "0.000", valAxisLabelFormatCode: ch.axisFormat || ch.format || "0.00",
      valAxisMinVal: ch.min, valAxisMaxVal: ch.max, barGapWidthPct: 60, lineSize: 2, lineDataSymbolSize: 8,
    };
    if (ch.series.length === 1 && ch.colors && ch.colors.length > 1) { opts.chartColors = ch.colors; }
    if (ch.type === "pie") { Object.assign(opts, { showPercent: true, showValue: false, holeSize: 55, dataLabelColor: "FFFFFF", showLegend: true, legendPos: "r" }); }
    slide.addChart(type, data, opts);
    if (s.bullets) bullets(slide, s.bullets, M + cw + 0.35, 1.55, W - 2 * M - cw - 0.35, 4.9, C, 14);
    note(slide, s.note, C);
  },

  formula(pres, s, C, section) {
    const slide = content(pres, s, section);
    let y = 1.5;
    s.formulas.forEach((f, i) => {
      card(slide, pres, C, M, y, 7.4, 0.95, { name: `formula_${i + 1}` });
      slide.addText(f.label, { x: M + 0.2, y: y + 0.08, w: 7.0, h: 0.3, isTextBox: true, fontSize: 11, color: MUTED, margin: 0 });
      slide.addText(f.expr, { x: M + 0.2, y: y + 0.38, w: 7.0, h: 0.5, isTextBox: true, fontSize: 17, fontFace: "Cambria Math", color: C.text2, margin: 0 });
      y += 1.1;
    });
    bullets(slide, s.bullets, M + 7.75, 1.5, W - 2 * M - 7.75, 5.0, C, 14);
    note(slide, s.note, C);
  },

  compare(pres, s, C, section) {
    const slide = content(pres, s, section);
    const w = (W - 2 * M - 0.4) / 2;
    [s.left, s.right].forEach((col, i) => {
      const x = M + i * (w + 0.4);
      card(slide, pres, C, x, 1.5, w, 4.9, { name: i ? "right" : "left" });
      slide.addText(col.head, { x: x + 0.25, y: 1.65, w: w - 0.5, h: 0.5, isTextBox: true, fontSize: 17, bold: true, color: C.text2, margin: 0 });
      if (col.code) {
        slide.addText(col.code.map((t, k) => ({ text: t, options: { breakLine: k < col.code.length - 1 } })),
          { x: x + 0.25, y: 2.25, w: w - 0.5, h: 3.9, isTextBox: true, fontSize: 12, fontFace: "Courier New", color: "1F2328", valign: "top", margin: 0, paraSpaceAfter: 6 });
      } else bullets(slide, col.items, x + 0.25, 2.25, w - 0.5, 3.9, C, 14);
    });
    note(slide, s.note, C);
  },

  image(pres, s, C, section) {
    const slide = content(pres, s, section);
    const iw = s.bullets ? 8.0 : W - 2 * M, ih = s.note ? 4.9 : 5.2;
    let w = iw, h = iw / s.aspect;
    if (h > ih) { h = ih; w = ih * s.aspect; }
    slide.addImage({ path: s.image, x: M, y: 1.45, w, h, altText: s.alt || s.title });
    if (s.bullets) bullets(slide, s.bullets, M + iw + 0.35, 1.55, W - 2 * M - iw - 0.35, 4.9, C, 14);
    note(slide, s.note, C);
  },

  architecture(pres, s, C, section) {
    const slide = content(pres, s, section);
    const box = (x, y, w, h, text, fill, color = "FFFFFF", size = 13) => {
      slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: text.replace(/\n/g, " ") });
      slide.addText(text, { x, y, w, h, isTextBox: true, align: "center", valign: "middle", fontSize: size, bold: true, color, margin: 2 });
    };
    const arrow = (x1, y1, x2, y2) => slide.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipH: x2 < x1, line: { color: HEX.accent4, width: 1.75, endArrowType: "triangle" } });
    const cx = W / 2, bw = 2.6, bh = 0.62;
    const rows = [1.45, 2.4, 3.55, 4.65, 5.6];
    box(M, rows[0], 2.3, bh, "User text", HEX.dk2);
    box(M + 2.75, rows[0], 2.6, bh, "Streamlit frontend", HEX.dk2);
    box(M + 5.8, rows[0], 2.8, bh, "Preprocessing\n(Stage 1 + 2 rules)", HEX.dk2, "FFFFFF", 12);
    arrow(M + 2.3, rows[0] + bh / 2, M + 2.75, rows[0] + bh / 2);
    arrow(M + 5.35, rows[0] + bh / 2, M + 5.8, rows[0] + bh / 2);
    const bx = [M + 0.2, cx - bw / 2, W - M - bw - 0.2];
    const names = ["VADER\nlexicon + LR mapper", "DistilBERT\nfine-tuned transformer", "Emoji\nlexicon evidence + classifier"];
    bx.forEach((x, i) => { box(x, rows[1] + 0.15, bw, 0.8, names[i], ENGINE[i], "FFFFFF", 12); arrow(M + 7.2, rows[0] + bh, x + bw / 2, rows[1] + 0.15); });
    box(cx - 3.2, rows[2] + 0.1, 6.4, bh, "Reliability features → Mamdani fuzzy inference → r_v, r_b, r_e", HEX.lt2, HEX.dk2, 13);
    bx.forEach((x) => arrow(x + bw / 2, rows[1] + 0.95, cx, rows[2] + 0.1));
    box(cx - 3.2, rows[3], 6.4, bh, "Dynamic weights  w_i = a_i·π_i·r_i^γ / Σ_j a_j·π_j·r_j^γ", HEX.lt2, HEX.dk2, 13);
    arrow(cx, rows[2] + 0.1 + bh, cx, rows[3]);
    box(cx - 3.2, rows[4], 6.4, bh, "P_DAAF = Σ w_i·P_i  →  argmax  →  Negative / Neutral / Positive", HEX.accent1, HEX.dk2, 13);
    arrow(cx, rows[3] + bh, cx, rows[4]);
    note(slide, s.note, C);
  },

  closing(pres, s, C, section) {
    const slide = pres.addSlide({ masterName: "DAAF_CLOSING", sectionTitle: section });
    slide.addText(s.title, { placeholder: "title" });
    const n = s.items.length, gap = 0.35, w = (W - 2 * M - gap * (n - 1)) / n;
    s.items.forEach((it, i) => {
      const x = M + i * (w + gap);
      slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.9, w, h: 2.9, rectRadius: 0.08, fill: { color: "263A57" }, line: { color: "263A57" }, objectName: `closing_${i + 1}` });
      badge(slide, pres, C, x + 0.25, 2.1, i + 1);
      slide.addText(it.head, { x: x + 0.9, y: 2.07, w: w - 1.1, h: 0.56, isTextBox: true, fontSize: 16, bold: true, color: "FFFFFF", valign: "middle", margin: 0 });
      slide.addText(it.text, { x: x + 0.25, y: 2.85, w: w - 0.5, h: 1.8, isTextBox: true, fontSize: 14, color: "DDE3EA", valign: "top", margin: 0 });
    });
    if (s.footer) slide.addText(s.footer, { x: M, y: 5.3, w: W - 2 * M, h: 0.5, isTextBox: true, fontSize: 13, color: HEX.accent1, margin: 0 });
    if (s.notes) slide.addNotes(s.notes);
  },
};

(async () => {
  const spec = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
  for (const deck of spec.decks) {
    const f = await buildDeck(deck, spec.out_dir);
    console.log("wrote", path.basename(f));
  }
})().catch((e) => { console.error(e); process.exit(1); });
