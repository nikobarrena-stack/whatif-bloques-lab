// WHAT IF · Bloques · laboratorio de aprendizaje v2 (corre gratis en GitHub Actions; no gasta usos de Claude)
// Qué optimiza, por tipo (persona, coche, árbol…):
//   · ESTILO: que los bloques se parezcan en sus cifras a los dibujados a mano (refstats.json: biblioteca propia del estudio).
//   · FIDELIDAD: que el dibujo sea fiel a la foto: precisión (lo dibujado está en la tinta firme del modelo) y exhaustividad
//     (la tinta firme queda dibujada). Así no puede «parecerse» al estilo inventándose líneas.
//   · USO REAL: si la gente borra muchos trazos cortos de un tipo (uso.json, totales anónimos de la goma), los cortos penalizan más.
// Cómo busca: estrategia evolutiva con adaptación por parámetro (tipo CMA-ES diagonal), lotes aleatorios de imágenes,
// y un 20 % de imágenes que NUNCA se usan para entrenar: solo se publica si mejora en ellas a lo que hay (sin sobreajuste).
// Uso: node lab/tune.mjs --data data/prep --minutes 280
import fs from 'node:fs'; import path from 'node:path'; import crypto from 'node:crypto'; import { createRequire } from 'node:module';
const require = createRequire(import.meta.url); const ort = require('onnxruntime-node'); const { PNG } = require('pngjs');
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? (process.argv[i + 1] && !process.argv[i + 1].startsWith('--') ? process.argv[i + 1] : true) : d; };
const DATA = arg('data', 'data/prep'), MIN = +arg('minutes', 20), ENGINE = arg('engine', 'engine/bloques-core.cjs'), MODEL = arg('model', 'engine/line-art.onnx'), MAXIMG = +arg('max', 400);
const SITE = process.env.WI_SITE || 'https://whatif-arch.com';
const B = require(path.resolve(ENGINE)); const REF = JSON.parse(fs.readFileSync(new URL('./refstats.json', import.meta.url), 'utf8'));
const t0 = Date.now(); const left = () => MIN * 60000 - (Date.now() - t0); const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
const rnd = (() => { let s = 12345; return () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648; }; })(); const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());

// 1 · imágenes (data/prep/<tipo>/*.png con transparencia); 20 % de validación fijo por nombre (hash), nunca se entrena con ellas
let items = []; for (const tipo of fs.existsSync(DATA) ? fs.readdirSync(DATA) : []) { const dir = path.join(DATA, tipo); if (!fs.statSync(dir).isDirectory() || !REF[tipo]) continue; for (const f of fs.readdirSync(dir)) if (/\.png$/i.test(f)) items.push({ tipo, file: path.join(dir, f), val: parseInt(crypto.createHash('md5').update(f).digest('hex').slice(0, 2), 16) < 52 }); }
if (!items.length) { log('no hay imágenes en', DATA); process.exit(0); } items = items.sort(() => rnd() - 0.5).slice(0, MAXIMG); log(items.length, 'imágenes ·', [...new Set(items.map((x) => x.tipo))].join(', '), '·', items.filter((x) => x.val).length, 'de validación');

// 2 · tinta del modelo (en caché) + máscaras y mapas de distancia para medir la fidelidad
const sess = await ort.InferenceSession.create(MODEL); const ink = [];
function dt(bin, W, H) { const D = new Float32Array(W * H); for (let i = 0; i < D.length; i++) D[i] = bin[i] ? 0 : 1e9; for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = y * W + x; if (x) D[i] = Math.min(D[i], D[i - 1] + 1); if (y) D[i] = Math.min(D[i], D[i - W] + 1); } for (let y = H - 1; y >= 0; y--) for (let x = W - 1; x >= 0; x--) { const i = y * W + x; if (x < W - 1) D[i] = Math.min(D[i], D[i + 1] + 1); if (y < H - 1) D[i] = Math.min(D[i], D[i + W] + 1); } return D; }
for (const it of items) { if (left() < 120000) break; const cache = it.file + '.ink.bin'; try { const p = PNG.sync.read(fs.readFileSync(it.file)); const k = Math.min(768 / p.height, 1400 / p.width); const H = Math.max(8, Math.round(p.height * k / 8) * 8), W = Math.max(8, Math.round(p.width * k / 8) * 8);
    const mask = new Uint8Array(W * H); const inp = new Float32Array(3 * W * H); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const si = (Math.min(p.height - 1, Math.floor(y / k)) * p.width + Math.min(p.width - 1, Math.floor(x / k))) * 4, a = p.data[si + 3] / 255, i = y * W + x; mask[i] = a > 0.6 ? 1 : 0; for (let c = 0; c < 3; c++) inp[c * W * H + i] = mask[i] ? p.data[si + c] / 255 : 1; }
    let data; if (fs.existsSync(cache)) data = new Float32Array(fs.readFileSync(cache).buffer.slice(0)); else { const r = await sess.run({ input: new ort.Tensor('float32', inp, [1, 3, H, W]) }); data = r.output.data; fs.writeFileSync(cache, Buffer.from(data.buffer)); }
    if (data.length !== W * H) continue; const firm = new Uint8Array(W * H), any = new Uint8Array(W * H); let nf = 0; for (let i = 0; i < W * H; i++) { if (!mask[i]) continue; if (data[i] < 0.45) { firm[i] = 1; nf++; } if (data[i] < 0.8) any[i] = 1; }
    const fpts = []; for (let i = 0; i < W * H; i += 3) if (firm[i]) fpts.push(i); ink.push({ ...it, W, H, mask, data, anyDT: dt(any, W, H), fpts }); } catch (e) { log('salto', it.file, e.message); } }
log(ink.length, 'tintas listas');

// 3 · medidas de un bloque
function stats(R, W, H) { const D = Math.hypot(W, H); const len = (p) => { let t = 0; for (let i = 1; i < p.length; i++) t += Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]); return t; };
  let outL = 0, inL = 0, n = 0, short = 0, turn = 0, shortL = 0; R.lines.forEach((l) => { const L = len(l.closed ? l.pts.concat([l.pts[0]]) : l.pts); if (l.outline) { outL += L; return; } inL += L; n++; if (L < D * 0.03) short++; if (L < D * 0.06) shortL += L; for (let i = 1; i < l.pts.length - 1; i++) { const a = Math.atan2(l.pts[i][1] - l.pts[i - 1][1], l.pts[i][0] - l.pts[i - 1][0]), c = Math.atan2(l.pts[i + 1][1] - l.pts[i][1], l.pts[i + 1][0] - l.pts[i][0]); let d = Math.abs(c - a); if (d > Math.PI) d = 2 * Math.PI - d; if (d > 0.6) turn++; } });
  outL = outL || D; return { ratio: inL / outL, dens: n / (outL / 1000), largo: n ? inL / n / D : 0, quiebros: n ? turn / n : 0, cortos: n ? short / n : 0, cortoL: inL ? shortL / inL : 0 }; }
function fidelity(R, x) { const { W, H } = x; const lb = new Uint8Array(W * H); let ns = 0, prec = 0; R.lines.forEach((l) => { if (l.outline) return; const p = l.closed ? l.pts.concat([l.pts[0]]) : l.pts; for (let i = 1; i < p.length; i++) { const n = Math.ceil(Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1])) + 1; for (let k = 0; k <= n; k++) { const X = Math.round(p[i - 1][0] + (p[i][0] - p[i - 1][0]) * k / n), Y = Math.round(p[i - 1][1] + (p[i][1] - p[i - 1][1]) * k / n); if (X < 0 || Y < 0 || X >= W || Y >= H) continue; const j = Y * W + X; if (!lb[j]) { lb[j] = 1; ns++; if (x.anyDT[j] <= 3) prec++; } } } });
  if (!ns || !x.fpts.length) return 0; const LD = dt(lb, W, H); let rec = 0; x.fpts.forEach((i) => { if (LD[i] <= 3) rec++; }); const P = prec / ns, Rr = rec / x.fpts.length; return P + Rr ? 2 * P * Rr / (P + Rr) : 0; }
const lg = (a, b) => Math.abs(Math.log((a + 1e-3) / (b + 1e-3)));

// 4 · uso real (anónimo): fracción de borrados que son trazos cortos, por tipo → peso extra para los trazos cortos
let USO = {}; try { const r = await fetch(SITE + '/media/wi-bloques-lib/uso.json'); if (r.ok) USO = await r.json(); } catch (e) { /* sin datos de uso */ }
const shortWeight = (tipo) => { const L = (USO['borra.lr'] || {}); const tot = Object.values(L).reduce((a, b) => a + b, 0); if (tot < 20) return 1.2; const sh = ((L['muy corto'] || 0) + (L['corto'] || 0)) / tot; return 1.2 + 2 * sh; };
log('uso real:', JSON.stringify(USO['borra.lr'] || {}));

// valoraciones con motivo (anónimas): si la gente dice «falta detalle» o «sobra detalle», el objetivo de líneas interiores se mueve hasta un ±20 %
const motivoShift = () => { const M = USO['valora.motivo'] || {}; const f = M['falta detalle'] || 0, so = M['sobra detalle'] || 0; const t = f + so; return t < 10 ? 1 : 1 + 0.2 * (f - so) / t; };
log('valoraciones:', JSON.stringify(USO['valora.motivo'] || {}), '· ajuste del objetivo', motivoShift().toFixed(2));
function score(tipo, par, set) { const ref0 = REF[tipo]; const ref = Object.assign({}, ref0, { ratio: ref0.ratio * motivoShift(), dens: ref0.dens * motivoShift() }); let s = 0, n = 0; const sw = shortWeight(tipo);
  for (const x of set) { const R = B.lineArt2(x.data, x.W, x.H, Object.assign({ mask: x.mask, contorno: true }, ref.fijo || {}, par)); const st = stats(R, x.W, x.H); const style = 1.4 * lg(st.ratio, ref.ratio) + 0.8 * lg(st.dens, ref.dens) + 0.8 * lg(st.largo, ref.largo) + 0.6 * lg(st.quiebros + 0.5, ref.quiebros + 0.5) + sw * Math.max(0, st.cortos - ref.cortos);
    /* límites duros (lección del 7/12/2026: el ajuste llegó a duplicar los trazos a base de rayitas para «parecerse» en cantidad): más trazos de la cuenta, trazos más cortos o mucho tramo corto se castigan fuerte */
    const guard = 3 * Math.max(0, st.dens / ref.dens - 1.25) + 3 * Math.max(0, 0.8 - st.largo / ref.largo) + 4 * Math.max(0, st.cortos - (ref.cortos + 0.05)) + 2 * Math.max(0, st.cortoL - 0.25);
    s += style + guard + 0.5 * (1 - fidelity(R, x)); n++; } return n ? s / n : null; }

// 5 · búsqueda: estrategia evolutiva con paso adaptativo por parámetro (λ = 8, μ = 4), lotes aleatorios de entrenamiento
const SP = { detalle: [0, 1], ratio: [0.2, 4], umbral: [0.75, 0.95], fuerte: [0.4, 0.8], suave: [0.4, 1.6], minLF: [0.4, 1.8] }; const KEYS = Object.keys(SP); const clamp = (v, [a, b]) => Math.max(a, Math.min(b, v));
let prev = {}; try { prev = JSON.parse(fs.readFileSync('out/resultado.json', 'utf8')).tipos || {}; } catch (e) { /* primera vez */ }
const tipos = [...new Set(ink.map((x) => x.tipo))]; const cnt = Object.fromEntries(tipos.map((t) => [t, ink.filter((x) => x.tipo === t && !x.val).length])); const totN = Object.values(cnt).reduce((a, b) => a + b, 0) || 1;
const out = { tipos: {}, informe: {}, imgs: ink.length, nota: '' }; let ss = 0, nn = 0;
for (const tipo of tipos) { const tr = ink.filter((x) => x.tipo === tipo && !x.val), va = ink.filter((x) => x.tipo === tipo && x.val); if (tr.length < 2) continue; const end = Date.now() + left() * 0.95 * (cnt[tipo] / totN);
  const base = Object.assign({ detalle: 0.5, ratio: REF[tipo].ratioIni || 1, umbral: 0.88, fuerte: 0.6, suave: 1, minLF: 1 }, REF[tipo].ini || {}); /* se parte de lo mejor entre los valores de partida (revisados a mano) y lo publicado: un mal resultado anterior no arrastra a los siguientes */ const prevP = Object.assign({}, base, prev[tipo] || {}); const start = score(tipo, base, tr.slice(0, 8)) <= score(tipo, prevP, tr.slice(0, 8)) ? base : prevP;
  let m = { ...start }; const sg = Object.fromEntries(KEYS.map((k) => [k, (SP[k][1] - SP[k][0]) * 0.2])); let best = { p: { ...m }, s: score(tipo, m, tr.slice(0, 8)) }; let gen = 0;
  while (Date.now() < end) { gen++; const batch = tr.slice().sort(() => rnd() - 0.5).slice(0, Math.min(10, tr.length)); const pop = [];
    for (let i = 0; i < 8; i++) { const c = {}; KEYS.forEach((k) => { c[k] = +clamp(m[k] + gauss() * sg[k], SP[k]).toFixed(3); }); pop.push({ c, s: score(tipo, c, batch) }); } pop.sort((a, b) => a.s - b.s); const elite = pop.slice(0, 4);
    KEYS.forEach((k) => { const nm = elite.reduce((a, e) => a + e.c[k], 0) / 4; const sd = Math.sqrt(elite.reduce((a, e) => a + (e.c[k] - nm) ** 2, 0) / 4); m[k] = nm; sg[k] = Math.max((SP[k][1] - SP[k][0]) * 0.02, 0.7 * sg[k] + 0.3 * sd * 1.5); });
    if (elite[0].s < best.s) best = { p: { ...elite[0].c }, s: elite[0].s }; }
  // validación con imágenes nunca vistas: ¿mejora a lo que hay publicado (o a los valores de partida)?
  const V = va.length >= 2 ? va : tr.slice(-2); const sNew = score(tipo, best.p, V), sOld = score(tipo, start, V); const mejora = sNew < sOld - 0.01;
  out.informe[tipo] = { generaciones: gen, entrenamiento: tr.length, validacion: V.length, antes: +sOld.toFixed(4), despues: +sNew.toFixed(4), publicado: mejora };
  log(tipo, 'gen', gen, 'validación', sOld.toFixed(4), '→', sNew.toFixed(4), mejora ? 'MEJORA' : 'se mantiene'); const keep = mejora ? best.p : start; out.tipos[tipo] = keep; ss += mejora ? sNew : sOld; nn++; }
out.score = nn ? +(ss / nn).toFixed(4) : null; out.nota = 'v2 · ' + ink.length + ' imágenes · ' + Object.values(out.informe).filter((x) => x.publicado).length + ' tipos mejorados';
fs.mkdirSync('out', { recursive: true }); fs.writeFileSync('out/resultado.json', JSON.stringify(out, null, 2)); log('resultado en out/resultado.json ·', out.nota);
