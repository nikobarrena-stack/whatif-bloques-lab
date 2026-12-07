// WHAT IF · Bloques · laboratorio de aprendizaje (corre gratis en GitHub Actions; no gasta usos de Claude)
// Para cada tipo (persona, coche, árbol…): dibuja todas las imágenes preparadas con el motor real de la web (bloques-core.js +
// modelo line-art.onnx), mide el estilo de cada bloque y busca los parámetros que más se acercan a los bloques dibujados a mano
// (refstats.json) y a lo que prefiere la gente que usa la app (valoraciones anónimas). Publica lo mejor en la web con la clave.
// Uso: node lab/tune.mjs --data data/prep --minutes 300 [--publish]
import fs from 'node:fs'; import path from 'node:path'; import { createRequire } from 'node:module';
const require = createRequire(import.meta.url); const ort = require('onnxruntime-node'); const { PNG } = require('pngjs');
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? (process.argv[i + 1] && !process.argv[i + 1].startsWith('--') ? process.argv[i + 1] : true) : d; };
const DATA = arg('data', 'data/prep'), MIN = +arg('minutes', 20), PUB = !!arg('publish', false), ENGINE = arg('engine', 'engine/bloques-core.cjs'), MODEL = arg('model', 'engine/line-art.onnx');
const SITE = process.env.WI_SITE || 'https://whatif-arch.com', TOKEN = process.env.WI_LAB_TOKEN || '';
const B = require(path.resolve(ENGINE)); const REF = JSON.parse(fs.readFileSync(new URL('./refstats.json', import.meta.url), 'utf8'));
const t0 = Date.now(); const left = () => MIN * 60000 - (Date.now() - t0);
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);

// 1 · imágenes preparadas: PNG con transparencia (recorte) + tipo en el nombre de su carpeta (data/prep/<tipo>/*.png)
const items = []; for (const tipo of fs.existsSync(DATA) ? fs.readdirSync(DATA) : []) { const dir = path.join(DATA, tipo); if (!fs.statSync(dir).isDirectory() || !REF[tipo]) continue; for (const f of fs.readdirSync(dir)) if (/\.png$/i.test(f)) items.push({ tipo, file: path.join(dir, f) }); }
if (!items.length) { log('no hay imágenes en', DATA); process.exit(0); } log(items.length, 'imágenes ·', [...new Set(items.map((x) => x.tipo))].join(', '));

// 2 · tinta del modelo (una vez por imagen, en caché)
const sess = await ort.InferenceSession.create(MODEL); const ink = [];
for (const it of items) { if (left() < 60000) break; const cache = it.file + '.ink.bin'; try { const p = PNG.sync.read(fs.readFileSync(it.file)); const k = Math.min(768 / p.height, 1400 / p.width); const H = Math.max(8, Math.round(p.height * k / 8) * 8), W = Math.max(8, Math.round(p.width * k / 8) * 8);
    const mask = new Uint8Array(W * H); const inp = new Float32Array(3 * W * H); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const si = (Math.min(p.height - 1, Math.floor(y / k)) * p.width + Math.min(p.width - 1, Math.floor(x / k))) * 4, a = p.data[si + 3] / 255, i = y * W + x; mask[i] = a > 0.6 ? 1 : 0; for (let c = 0; c < 3; c++) inp[c * W * H + i] = mask[i] ? p.data[si + c] / 255 : 1; }
    let data; if (fs.existsSync(cache)) data = new Float32Array(fs.readFileSync(cache).buffer.slice(0)); else { const r = await sess.run({ input: new ort.Tensor('float32', inp, [1, 3, H, W]) }); data = r.output.data; fs.writeFileSync(cache, Buffer.from(data.buffer)); }
    if (data.length === W * H) ink.push({ ...it, W, H, mask, data }); } catch (e) { log('salto', it.file, e.message); } }
log(ink.length, 'tintas listas');

// 3 · estilo de un bloque: proporción interior/contorno, trazos por cada 1000 px de contorno, largo medio, quiebros por trazo, fracción de trazos cortos
function stats(R, W, H) { const D = Math.hypot(W, H); const len = (p) => { let t = 0; for (let i = 1; i < p.length; i++) t += Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]); return t; };
  let outL = 0, inL = 0, n = 0, short = 0, turn = 0; R.lines.forEach((l) => { const L = len(l.closed ? l.pts.concat([l.pts[0]]) : l.pts); if (l.outline) { outL += L; return; } inL += L; n++; if (L < D * 0.03) short++; for (let i = 1; i < l.pts.length - 1; i++) { const a = Math.atan2(l.pts[i][1] - l.pts[i - 1][1], l.pts[i][0] - l.pts[i - 1][0]), c = Math.atan2(l.pts[i + 1][1] - l.pts[i][1], l.pts[i + 1][0] - l.pts[i][0]); let d = Math.abs(c - a); if (d > Math.PI) d = 2 * Math.PI - d; if (d > 0.6) turn++; } });
  outL = outL || D; return { ratio: inL / outL, dens: n / (outL / 1000), largo: n ? inL / n / D : 0, quiebros: n ? turn / n : 0, cortos: n ? short / n : 0 }; }
const lg = (a, b) => Math.abs(Math.log((a + 1e-3) / (b + 1e-3)));
function score(tipo, par) { const ref = REF[tipo]; const L = ink.filter((x) => x.tipo === tipo); if (!L.length) return null; let s = 0, n = 0;
  for (const x of L) { const R = B.lineArt2(x.data, x.W, x.H, Object.assign({ mask: x.mask, contorno: true }, ref.fijo || {}, par)); const st = stats(R, x.W, x.H); s += 1.4 * lg(st.ratio, ref.ratio) + 0.8 * lg(st.dens, ref.dens) + 0.8 * lg(st.largo, ref.largo) + 0.6 * lg(st.quiebros + 0.5, ref.quiebros + 0.5) + 1.2 * Math.max(0, st.cortos - ref.cortos); n++; }
  return s / n; }

// 4 · preferencias reales: el detalle que deja la gente al descargar y valorar (anónimo), como ancla suave
let pref = {}; if (TOKEN) { try { const fd = new FormData(); fd.append('action', 'wi_bloques_lab'); fd.append('op', 'feedback'); fd.append('k', TOKEN); const r = await fetch(SITE + '/panel/ajax', { method: 'POST', body: fd }); const j = await r.json(); if (j.success) { pref = j.data.learn || {}; log('preferencias de uso:', JSON.stringify(pref)); } } catch (e) { log('sin preferencias', e.message); } }

// 5 · búsqueda: estrategia evolutiva sencilla (1+λ) por tipo, dentro del presupuesto de tiempo
const SP = { detalle: [0, 1], ratio: [0.2, 4], umbral: [0.75, 0.95], fuerte: [0.4, 0.8] }; const clamp = (v, [a, b]) => Math.max(a, Math.min(b, v));
const best = {}; const tipos = [...new Set(ink.map((x) => x.tipo))]; const per = left() / Math.max(1, tipos.length);
for (const tipo of tipos) { const end = Date.now() + per * 0.95; let cur = Object.assign({ detalle: 0.5, ratio: REF[tipo].ratioIni || 1, umbral: 0.88, fuerte: 0.6 }, REF[tipo].ini || {}); const P = pref[tipo]; const anchor = (p) => (P && P.n >= 5 ? 0.6 * Math.abs(p.detalle - P.detalle) : 0);
  let cs = score(tipo, cur) + anchor(cur); let sig = 0.25, gen = 0; while (Date.now() < end && cs != null) { gen++; let improved = false; for (let k = 0; k < 4; k++) { const cand = {}; for (const q of Object.keys(SP)) { const w = SP[q][1] - SP[q][0]; cand[q] = +clamp(cur[q] + (Math.random() * 2 - 1) * sig * w, SP[q]).toFixed(3); } const sc = score(tipo, cand) + anchor(cand); if (sc < cs) { cs = sc; cur = cand; improved = true; } } sig = improved ? Math.min(0.4, sig * 1.3) : Math.max(0.02, sig * 0.8); }
  best[tipo] = cur; log(tipo, 'generaciones', gen, 'puntuación', cs && cs.toFixed(4), JSON.stringify(cur)); best[tipo]._s = cs; }

// 6 · publicar (solo si mejora lo que hay; el servidor valida rangos y guarda historial para volver atrás)
const out = { tipos: {}, imgs: ink.length, score: 0, nota: 'GitHub Actions · ' + ink.length + ' imágenes' }; let ss = 0, nn = 0; for (const [t, p] of Object.entries(best)) { if (p._s == null) continue; ss += p._s; nn++; const q = { ...p }; delete q._s; out.tipos[t] = q; } out.score = nn ? +(ss / nn).toFixed(4) : null;
fs.mkdirSync('out', { recursive: true }); fs.writeFileSync('out/resultado.json', JSON.stringify(out, null, 2)); log('resultado en out/resultado.json');
if (PUB && TOKEN && nn) { const fd = new FormData(); fd.append('action', 'wi_bloques_lab'); fd.append('op', 'publish'); fd.append('k', TOKEN); fd.append('data', JSON.stringify(out)); const r = await fetch(SITE + '/panel/ajax', { method: 'POST', body: fd }); log('publicado:', r.status, await r.text()); }
