// Pitch "Greifen mit Gefühl" – Tactile Robotics, Track 3
// node build.js  ->  greifen_mit_gefuehl_pitch.pptx
const pptxgen = require("pptxgenjs");
const path = require("path");
const IMG = (f) => path.join(__dirname, "img", f);

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "Greifen mit Gefühl";
pres.author = "Team Track 3";
pres.theme = { headFontFace: "Arial", bodyFontFace: "Arial" };

const RED = "D7263D";
const DARK = { bg: "000000", text: "FFFFFF", muted: "D4D4D8", foot: "C1C1C5", grey: "6E6E73", line: "333338" };
const LIGHT = { bg: "FFFFFF", text: "141416", muted: "66666B", foot: "5C5C62", grey: "A1A1A6", line: "DCDCE0" };
const X = 0.6, COLW = 4.6, AXIS = 2.65;
const FOOTER = "Greifen mit Gefühl · Tactile Robotics, Track 3";
let slideNo = 0;
const warn = (m) => console.warn("WARN:", m);

function base(mode, opts = {}) {
  const s = pres.addSlide();
  slideNo += 1;
  s.background = { color: mode.bg };
  if (opts.image) {
    s.addImage({ path: IMG(opts.image), x: 0, y: 0, w: 10, h: 5.625, sizing: { type: "cover", w: 10, h: 5.625 } });
    if (opts.scrim !== false) s.addImage({ path: IMG(mode === DARK ? "scrim-dark.png" : "scrim-light.png"), x: 0, y: 0, w: 5.1, h: 5.625 });
  }
  s.addText(FOOTER, { x: X, y: 5.22, w: 6, h: 0.2, fontSize: 7.5, color: mode.foot, fontFace: "Arial", margin: 0, isTextBox: true });
  s.addText(String(slideNo), { x: 8.9, y: 5.22, w: 0.5, h: 0.2, fontSize: 7.5, color: opts.numColor || mode.foot, align: "right", fontFace: "Arial", margin: 0, isTextBox: true });
  return s;
}

function notes(s, arr, imageLine) {
  const lines = arr.map((l) => (l.startsWith("←") || l.startsWith("→") ? l : "• " + l));
  if (imageLine) lines.push(imageLine);
  s.addNotes(lines.join("\n"));
}

const lh = (pt, n) => (pt * 1.18 * n) / 72; // Zeilenhöhe in Zoll

// Statement-Folie: Textspalte links, vertikal um AXIS zentriert
function statement(mode, o) {
  const s = base(mode, o);
  const hs = o.size || 36;
  const head = o.lines; // [{t, accent}]
  head.forEach((l) => { if (l.t.length * hs / 36 > 16) warn(`Zeile zu lang (${l.t.length}): ${l.t}`); });
  const hH = lh(hs, head.length);
  const supH = o.support ? lh(18, Math.ceil(o.support.length / ((o.supportW || COLW - 0.4) * 8.0))) : 0;
  const keyH = o.key ? lh(o.keyAccent ? 22 : 18, Math.ceil(o.key.length / ((o.keyW || COLW) * (o.keyAccent ? 7.5 : 8.8)))) : 0;
  const kickH = o.kicker ? 0.3 : 0;
  const gap = 0.32;
  const total = kickH + hH + (supH ? gap + supH : 0) + (keyH ? gap + keyH : 0);
  let y = (o.axis || AXIS) - total / 2;
  if (o.kicker) {
    s.addText(o.kicker, { x: X, y, w: COLW, h: 0.25, fontSize: 11, bold: true, charSpacing: 2, color: mode.muted, margin: 0, isTextBox: true });
    y += kickH;
  }
  s.addText(head.map((l, i) => ({ text: l.t, options: { color: l.accent ? RED : mode.text, breakLine: i < head.length - 1 } })),
    { x: X, y, w: COLW, h: hH, fontSize: hs, bold: true, margin: 0, valign: "top", fontFace: "Arial", isTextBox: true, lineSpacingMultiple: 1.0 });
  y += hH;
  if (o.support) {
    y += gap;
    s.addText(o.support, { x: X, y, w: o.supportW || COLW - 0.4, h: supH, fontSize: 18, color: mode.muted, margin: 0, valign: "top", isTextBox: true });
    y += supH;
  }
  if (o.key) {
    y += gap;
    s.addText(o.key, { x: X, y, w: o.keyW || COLW, h: keyH, fontSize: o.keyAccent ? 22 : 18, bold: true, color: o.keyAccent ? RED : mode.text, margin: 0, valign: "top", isTextBox: true });
  }
  return s;
}

// ---------------------------------------------------------------- 1 Cover
{
  const s = base(DARK, { image: "g_cover_raspberry.png" });
  s.addText("TACTILE ROBOTICS · TRACK 3", { x: X, y: 1.0, w: 4.6, h: 0.25, fontSize: 11, bold: true, charSpacing: 2, color: DARK.muted, margin: 0, isTextBox: true });
  s.addText("Greifen mit\nGefühl.", { x: X, y: 1.35, w: 4.8, h: 1.5, fontSize: 48, bold: true, color: DARK.text, margin: 0, isTextBox: true });
  s.addText([
    { text: "Roboter sehen alles.", options: { color: DARK.text, breakLine: true } },
    { text: "Fühlen können sie nichts.", options: { color: RED } },
  ], { x: X, y: 3.05, w: 4.6, h: 0.8, fontSize: 22, bold: true, margin: 0, isTextBox: true });
  s.addText("Team-Pitch · 18. Dezember 2026", { x: X, y: 4.55, w: 4.6, h: 0.25, fontSize: 12, color: DARK.muted, margin: 0, isTextBox: true });
  notes(s, [
    "Einstieg: Himbeere zeigen lassen. Ein Roboter kann sie perfekt erkennen.",
    "Aber ob er sie gerade hält oder zerquetscht, sieht er nicht.",
    "Unser Projekt: Roboter greifen lernen lassen, mit Kamera UND Tastsinn.",
    "→ Was passiert, wenn ein Roboter nur sieht?",
  ], "Bild: KI-generiert mit Gemini.");
}

// ---------------------------------------------------------------- 2 Problem
{
  const s = statement(DARK, {
    image: "g_crushed_raspberry.png",
    lines: [{ t: "Zu fest?" }, { t: "Zu locker?" }, { t: "Die Kamera", accent: true }, { t: "merkt es nicht.", accent: true }],
    supportW: 3.9,
    support: "Kraft hat keine Farbe. Und im Griff verdecken die Finger das Objekt.",
  });
  notes(s, [
    "← Roboter sehen alles, fühlen nichts.",
    "Heutige Greif-Policies lernen fast nur aus Kamerabildern.",
    "Genau beim Greifen fehlt dann die wichtigste Info: wie fest, rutscht es?",
    "Gleiche Optik, anderer Griff: Himbeere vs. roter Gummiball.",
    "→ Stimmt das wirklich? Wir haben es nachgestellt.",
  ], "Bild: KI-generiert mit Gemini.");
}

// ---------------------------------------------------------------- 3 Mirror evidence (Simulation)
{
  const m = LIGHT;
  const s = base(m);
  s.addText("Gleiches Kamerabild. Mehr als doppelte Kraft.", { x: X, y: 0.4, w: 8.8, h: 0.5, fontSize: 28, bold: true, color: m.text, margin: 0, isTextBox: true });
  s.addText("Simulation: derselbe Griff um eine Kugel, einmal mit 4 N, einmal mit 10 N.", { x: X, y: 0.92, w: 8.8, h: 0.3, fontSize: 16, color: m.muted, margin: 0, isTextBox: true });
  const iw = 2.1, ih = iw * 0.75, x1 = 2.15, x2 = x1 + iw + 0.2, y1 = 1.45, y2 = y1 + ih + 0.15;
  s.addImage({ path: IMG("pair_soft_cam.png"), x: x1, y: y1, w: iw, h: ih });
  s.addImage({ path: IMG("pair_hard_cam.png"), x: x2, y: y1, w: iw, h: ih });
  s.addImage({ path: IMG("pair_soft_tac.png"), x: x1, y: y2, w: iw, h: ih });
  s.addImage({ path: IMG("pair_hard_tac.png"), x: x2, y: y2, w: iw, h: ih });
  const lab = { fontSize: 11, bold: true, charSpacing: 2, margin: 0, isTextBox: true };
  s.addText("KAMERA", { ...lab, x: X, y: y1 + ih / 2 - 0.12, w: 1.4, h: 0.25, color: m.muted });
  s.addText("TASTSENSOR", { ...lab, x: X, y: y2 + ih / 2 - 0.12, w: 1.5, h: 0.25, color: RED });
  s.addText("4 N", { ...lab, x: x1, y: y2 + ih + 0.08, w: iw, h: 0.22, color: m.muted, align: "center" });
  s.addText("10 N", { ...lab, x: x2, y: y2 + ih + 0.08, w: iw, h: 0.22, color: m.muted, align: "center" });
  s.addText([
    { text: "Die Kamera", options: { color: m.text, breakLine: true } },
    { text: "sieht den Ball.", options: { color: m.text, breakLine: true } },
    { text: "Der Tastsensor", options: { color: RED, breakLine: true } },
    { text: "sieht die Kraft.", options: { color: RED } },
  ], { x: x2 + iw + 0.3, y: 2.35, w: 9.4 - (x2 + iw + 0.3), h: 1.3, fontSize: 16, bold: true, margin: 0, isTextBox: true, valign: "middle" });
  notes(s, [
    "← Behauptung: Kamera merkt die Kraft nicht. Hier der Beweis aus unserer Simulation.",
    "Oben: Handgelenk-Kamera (Fisheye). Links 4 N, rechts 10 N. Praktisch identisch.",
    "Unten: Tastsensor. Der Abdruck wird größer und tiefer, je fester wir drücken.",
    "Genau diese Info fehlt einer reinen Kamera-Policy.",
    "→ Wie bringen wir einem Roboter das bei?",
  ], "Bilder: eigene MuJoCo-Simulation (umi_sim.py).");
}

// ---------------------------------------------------------------- 4 Idee: Vormachen
{
  const s = statement(LIGHT, {
    image: "g_demo_handheld.png",
    lines: [{ t: "Wir zeigen es vor." }, { t: "Mit einem Greifer,", accent: true }, { t: "der fühlt.", accent: true }],
    support: "Xense UMI: ein Handgreifer mit Kamera und zwei Tastsensoren in den Fingern.",
  });
  notes(s, [
    "← Wie lernt ein Roboter Greifen mit Gefühl?",
    "Imitation Learning: Ein Mensch macht es vor, ein Netz lernt nachzumachen.",
    "UMI-Idee (Chi et al., RSS 2024): Handgreifer statt Roboter fernsteuern. Schnell, überall.",
    "Xense UMI (vermutlich XTAC UMI G1): Fisheye-Kamera, 2 Taktilsensoren bis 120 FPS, 0–25 N, Greiferöffnung.",
    "→ Was misst so ein Tastsensor eigentlich?",
  ], "Bild: KI-generierte Illustration (Gemini), nicht das echte Gerät.");
}

// ---------------------------------------------------------------- 5 Wie Taktil funktioniert
{
  const m = DARK;
  const s = base(m);
  s.addText("Eine Kamera filmt ein Gel von innen.", { x: X, y: 0.4, w: 8.8, h: 0.5, fontSize: 28, bold: true, color: m.text, margin: 0, isTextBox: true });
  s.addText("Drückt ein Objekt dagegen, verformt sich das Gel. Die Punkte zeigen, wohin es zieht.", { x: X, y: 0.92, w: 8.8, h: 0.3, fontSize: 16, color: m.muted, margin: 0, isTextBox: true });
  const iw = 2.75, ih = iw * 0.75, gap = (8.8 - 3 * iw) / 2, y = 1.55;
  const items = [["sphere_4_tacL_pre.png", "KEIN KONTAKT", m.muted], ["sphere_4_tacL_touch.png", "KUGEL", m.muted], ["cylinder_1_tacL_end.png", "ZYLINDER RUTSCHT", RED]];
  items.forEach(([f, l, c], i) => {
    const x = X + i * (iw + gap);
    s.addImage({ path: IMG(f), x, y, w: iw, h: ih });
    s.addText(l, { x, y: y + ih + 0.12, w: iw, h: 0.22, fontSize: 11, bold: true, charSpacing: 2, color: c, margin: 0, isTextBox: true });
  });
  s.addText("Form, Kraft und Rutschen werden zu einem Bild.", { x: X, y: 4.45, w: 8.8, h: 0.35, fontSize: 18, bold: true, color: m.text, margin: 0, isTextBox: true });
  notes(s, [
    "← Was misst der Tastsensor?",
    "Optischer Tastsensor (Prinzip GelSight): weiches Gel, innen Kamera und Licht.",
    "Links: nichts. Mitte: Kugelabdruck. Rechts: Zylinder ist abgerutscht, man sieht seine Kante.",
    "Für eine Policy ist das einfach ein weiteres Bild, wie die Kamera.",
    "→ Wie kommen diese Bilder in ein Training?",
  ], "Bilder: simulierte Taktilbilder aus umi_sim.py (Tiefenbild + Kraft, Prinzip wie TACTO), keine echten Xense-Aufnahmen.");
}

// ---------------------------------------------------------------- 6 Pipeline
{
  const m = LIGHT;
  const s = base(m);
  s.addText("Von der Hand zum Roboter.", { x: X, y: 0.4, w: 8.8, h: 0.5, fontSize: 28, bold: true, color: m.text, margin: 0, isTextBox: true });
  s.addText("Vier Schritte, einer davon ist unser Datenformat.", { x: X, y: 0.92, w: 8.8, h: 0.3, fontSize: 16, color: m.muted, margin: 0, isTextBox: true });
  const steps = [
    ["Vormachen", "Xense UMI"],
    ["LeRobot v3", "auf Hugging Face"],
    ["Policy lernen", "ACT oder SmolVLA"],
    ["Roboter", "DOBOT X-Trainer?"],
  ];
  const bw = 1.75, bh = 0.85, gapx = (8.8 - 4 * bw) / 3, by = 2.0;
  steps.forEach(([t, sub], i) => {
    const x = X + i * (bw + gapx);
    const key = i === 1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: by, w: bw, h: bh, rectRadius: 0.08, fill: { color: key ? "141416" : "F2F2F4" }, line: { color: key ? "141416" : LIGHT.line, width: 1 } });
    s.addText(t, { x, y: by, w: bw, h: bh, fontSize: 16, bold: true, color: key ? "FFFFFF" : m.text, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(sub, { x, y: by + bh + 0.12, w: bw, h: 0.25, fontSize: 11, color: key ? RED : m.muted, bold: key, align: "center", margin: 0, isTextBox: true });
    if (i < 3) s.addShape(pres.shapes.LINE, { x: x + bw + 0.08, y: by + bh / 2, w: gapx - 0.16, h: 0, line: { color: LIGHT.grey, width: 1.25, endArrowType: "triangle" } });
  });
  s.addText("Kamera, zwei Tastbilder, Pose, Greifer und Aufgabe als Text, pro Zeitschritt.", { x: X + (bw + gapx) - 0.6, y: by + bh + 0.42, w: bw + 1.2, h: 0.5, fontSize: 10, color: m.muted, align: "center", margin: 0, isTextBox: true });
  s.addText([
    { text: "Unsere Frage: ", options: { color: m.text } },
    { text: "Greift die Policy besser, wenn sie fühlt?", options: { color: RED } },
  ], { x: X, y: 4.3, w: 8.8, h: 0.4, fontSize: 18, bold: true, margin: 0, isTextBox: true });
  notes(s, [
    "← Wie kommen Kamera- und Tastbilder ins Training?",
    "1 Vormachen: 50–200 Episoden pro Aufgabe.",
    "2 LeRobot v3 (Hugging Face): einheitliches Format, das alle LeRobot-Policies lesen. Konverter umi_to_lerobot.py steht (wiz).",
    "3 Policy: ACT als schnelle Basis, SmolVLA als Vision-Language-Action-Modell. 4 Übertragen auf den Roboter.",
    "Vergleich: gleiche Policy mit und ohne Tastbilder. Verwandte Arbeiten: FreeTacMan 71 % vs. 21 %.",
    "→ Echte Daten haben wir noch nicht. Wie testen wir trotzdem?",
  ]);
}

// ---------------------------------------------------------------- 7 Simulation
{
  const s = statement(DARK, {
    image: "sim_hero.png", numColor: "3A3A3E",
    lines: [{ t: "Bevor echte Daten" }, { t: "da sind:" }, { t: "MuJoCo.", accent: true }],
    support: "Greifer, Fisheye-Kamera, zwei Gel-Tastsensoren, zitternde Hand. Nachgebaut.",
  });
  notes(s, [
    "← Echte Aufnahmen fehlen noch.",
    "MuJoCo 4.1: Greifer 0–120 mm, kraftbegrenzt. Kamera mit Fisheye-Verzerrung (120° statt 190°).",
    "Taktil: Tiefenkamera im Finger + echte Kontaktkräfte → Gel-Bild mit Markern.",
    "Zufällige Objekte: Quader, Zylinder, Kugel; 50–350 g, Reibung 0,35–1,0, Bruchgrenze 6–12 N.",
    "Schon jetzt: 30 Demos erzeugt und mit unserem Konverter ins LeRobot-v3-Format gebracht. Ganze Kette läuft.",
    "→ Bringt der Tastsinn in der Simulation etwas?",
  ], "Bild: eigene MuJoCo-Simulation (umi_sim.py).");
}

// ---------------------------------------------------------------- 8 Ergebnis (Chart)
{
  const m = LIGHT;
  const s = base(m);
  // Text links
  const head = [{ t: "Mit Gefühl: 87 %.", accent: true }, { t: "Ohne: max. 81 %." }];
  s.addText(head.map((l, i) => ({ text: l.t, options: { color: l.accent ? RED : m.text, breakLine: i < head.length - 1 } })),
    { x: X, y: 1.45, w: 3.7, h: lh(28, 2), fontSize: 28, bold: true, margin: 0, isTextBox: true, valign: "top" });
  s.addText("1.400 simulierte Griffe an zerbrechlichen Objekten.", { x: X, y: 1.45 + lh(28, 2) + 0.3, w: 3.3, h: 0.6, fontSize: 18, color: m.muted, margin: 0, isTextBox: true, valign: "top" });
  s.addText("Ohne Tastsinn passt kein fester Wert für alle Objekte.", { x: X, y: 1.45 + lh(28, 2) + 1.2, w: 3.4, h: 0.6, fontSize: 16, bold: true, color: m.text, margin: 0, isTextBox: true, valign: "top" });
  const cats = ["Tastsinn", "1 mm", "2 mm", "4 mm", "6 mm", "8 mm", "10 mm"];
  const vals = [86.5, 47.5, 58.5, 73.0, 80.5, 75.0, 60.0];
  s.addChart(pres.charts.BAR, [
    { name: "Mit Tastsinn", labels: cats, values: vals.map((v, i) => (i === 0 ? v : 0)) },
    { name: "Nur Kamera", labels: cats, values: vals.map((v, i) => (i === 0 ? 0 : v)) },
  ], {
    x: 4.4, y: 0.9, w: 5.1, h: 3.7, barDir: "col", barGrouping: "stacked", barGapWidthPct: 45,
    chartColors: [RED, "A1A1A6"],
    showValue: true, dataLabelPosition: "inEnd", dataLabelColor: "FFFFFF", dataLabelFontSize: 11, dataLabelFontBold: true,
    dataLabelFormatCode: "0;;;",
    valAxisHidden: true, valAxisMaxVal: 100, valAxisMinVal: 0, valGridLine: { style: "none" },
    catAxisLabelColor: "66666B", catAxisLabelFontSize: 11, catAxisLineShow: true, catAxisLineColor: "DCDCE0",
    catGridLine: { style: "none" }, showLegend: false,
    showTitle: false,
  });
  s.addText("ERFOLG IN %", { x: 4.55, y: 0.75, w: 2, h: 0.22, fontSize: 10, bold: true, charSpacing: 2, color: m.muted, margin: 0, isTextBox: true });
  s.addText("NUR KAMERA: FEST EINGESTELLTE VORSPANNUNG", { x: 5.5, y: 4.62, w: 4.0, h: 0.22, fontSize: 9, bold: true, charSpacing: 1, color: m.muted, margin: 0, isTextBox: true, align: "center" });
  notes(s, [
    "← Bringt der Tastsinn in der Simulation etwas?",
    "Zwei skriptierte Greifstrategien, keine gelernte Policy. Je 200 Versuche, neue Zufallsobjekte.",
    "Nur Kamera: auf geschätzte Breite (±3 mm) plus feste Vorspannung. Wenig = fällt runter (bis 52 %), viel = zerdrückt (bis 39 %).",
    "Mit Tastsinn: Kraft auf 2,5 N regeln, nachgreifen wenn es rutscht. 87 % ohne Einstellen; 13 % fallen noch, 1 % zerdrückt.",
    "Ehrlich: zeigt, dass die Info im Tastsinn steckt. Ob eine gelernte Policy sie nutzt, zeigt erst das echte Experiment.",
    "→ Was steht zwischen Simulation und echtem Roboter?",
  ], "Daten: experiment.py, Seeds 9000–9199, MuJoCo-Simulation.");
}

// ---------------------------------------------------------------- 9 Embodiment Gap
{
  const s = statement(LIGHT, {
    image: "g_embodiment_gap.png",
    lines: [{ t: "Größte Hürde:" }, { t: "Der Roboter hat", accent: true }, { t: "andere Finger.", accent: true }],
    support: "UMI und X-Trainer greifen mit unterschiedlich geformten Fingern.",
    key: "Plan: gleiche Finger und Sensoren auf den Roboter.",
    keyW: 3.8, supportW: 3.8,
  });
  notes(s, [
    "← Was steht zwischen Simulation/Demo und Roboter?",
    "Embodiment Gap: Policy lernt mit UMI-Fingern, Roboter hat andere Geometrie. Kamera und Tastbilder sehen dann anders aus.",
    "Wahrscheinliche Zielplattform: DOBOT X-Trainer (noch zu bestätigen).",
    "Gegenmittel: UMI-Finger + Xense-Sensoren auf den Roboter montieren; oder nur relative Bewegungen und Kraft nutzen.",
    "→ Was ist also der Plan bis zum Bericht?",
  ], "Bild: KI-generierte Illustration (Gemini).");
}

// ---------------------------------------------------------------- 10 Synthese / Plan
{
  const m = LIGHT;
  const s = base(m);
  s.addText("Bis zum Bericht: drei Schritte.", { x: X, y: 0.45, w: 8.8, h: 0.5, fontSize: 28, bold: true, color: m.text, margin: 0, isTextBox: true });
  const rows = [
    ["STEHT", "Konverter, Simulation, Datenformat.", false],
    ["1 · AUFNEHMEN", "50+ echte Demos mit der Xense UMI.", false],
    ["2 · TRAINIEREN", "Mit und ohne Tastsinn, sonst gleich.", false],
    ["3 · TESTEN", "Auf dem Roboter Erfolg messen.", true],
  ];
  rows.forEach(([lab, txt, acc], i) => {
    const y = 1.35 + i * 0.88;
    s.addText(lab, { x: X, y, w: 2.4, h: 0.25, fontSize: 11, bold: true, charSpacing: 2, color: acc ? RED : m.muted, margin: 0, isTextBox: true });
    s.addText(txt, { x: X, y: y + 0.25, w: 8.8, h: 0.5, fontSize: 26, bold: true, color: acc ? RED : m.text, margin: 0, isTextBox: true });
  });
  notes(s, [
    "← Was ist der Plan?",
    "Steht: umi_to_lerobot.py (getestet mit lerobot 0.7.1), Lern-Notebook, MuJoCo-Sim mit 30 Demos in LeRobot v3.",
    "Offen: Aufgabe und Objekte festlegen; prüfen, ob Xense-Studio schon LeRobot exportiert; Pose-Quelle (SLAM oder Tracker).",
    "Training: ACT zuerst (schnell), dann SmolVLA. Kernvergleich mit/ohne Taktil.",
    "Team-Aufgabenteilung: wiz = Datenformat + Simulation; weitere Rollen hier ergänzen.",
    "→ Zurück zur Himbeere.",
  ]);
}

// ---------------------------------------------------------------- 11 Ende
{
  const s = statement(DARK, {
    image: "g_cover_raspberry.png",
    lines: [{ t: "Roboter, die nicht" }, { t: "nur sehen." }, { t: "Sondern fühlen.", accent: true }],
    key: "Danke. Fragen?",
  });
  notes(s, [
    "← Zurück zum Anfang: die Himbeere.",
    "Kamera sagt, WAS da ist. Tastsinn sagt, WIE fest wir es halten.",
    "Unser Beitrag: Daten mit Gefühl aufnehmen, ins Standardformat bringen und zeigen, ob es der Policy hilft.",
    "Danke, Fragen.",
  ], "Bild: KI-generiert mit Gemini.");
}

pres.writeFile({ fileName: path.join(__dirname, "greifen_mit_gefuehl_pitch.pptx") }).then((f) => console.log("written", f));
