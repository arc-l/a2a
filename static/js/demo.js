/* Interactive demos for the A2A project page.
 * Everything runs in the browser on recorded model outputs (static/demo/*.json); there is no server.
 *
 * Grounding demo: every detection of A2A-GroundingModel is stored with its score, so the score
 * threshold can be moved freely.
 * Annotator demo: every click trajectory of A2A-AffordGen is stored without early stopping, so the
 * routing and stopping parameters are applied here exactly as in mag/infer_mag.py.
 */
(function (root) {
  'use strict';

  /* ---------- masks: base64 varint run lengths, row-major, background first ---------- */
  function decodeRLE(b64, n) {
    var bin = typeof atob === 'function' ? atob(b64) : Buffer.from(b64, 'base64').toString('binary');
    var out = new Uint8Array(n), pos = 0, val = 0, cur = 0, shift = 0;
    for (var i = 0; i < bin.length; i++) {
      var c = bin.charCodeAt(i);
      cur += (c & 127) * Math.pow(2, shift);
      if (c & 128) { shift += 7; continue; }
      if (val) out.fill(1, pos, pos + cur);
      pos += cur; val ^= 1; cur = 0; shift = 0;
    }
    return out;
  }

  /* ---------- annotator logic, mirrors run_mag / run_affordgen ---------- */
  function containment(a, b) {
    var ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
    var iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    return ix * iy / Math.max(1e-6, (a[2] - a[0]) * (a[3] - a[1]));
  }
  function iou(a, b) {
    var ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
    var iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    var inter = ix * iy, u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return u > 0 ? inter / u : 0;
  }
  function runClicks(steps, seedShown, p) {
    var used = [], reason = 'policy';
    for (var i = 0; i < steps.length; i++) {
      if (i >= p.max_steps) { reason = 'cap'; break; }
      var s = steps[i];
      if (s.next !== null) {
        var cur = s.cur !== null ? s.cur : (i ? (steps[i - 1].next || 0) : (seedShown ? 0.95 : 0));
        if (s.next - cur < p.delta_min) { reason = 'gain'; break; }
      }
      used.push(s);
      if (s.next !== null && s.next > p.tau_iou) { reason = 'iou'; break; }
    }
    if (reason === 'policy' && used.length >= p.max_steps) reason = 'cap';
    return { steps: used, reason: reason };
  }
  function annotate(R, p) {
    var cands = R.cands.filter(function (c) { return c.s >= p.sam3_candidate_thresh; });
    var boxes = [], used = {}, out = [];
    R.boxes.forEach(function (b, j) { if (b.s >= p.box_thresh) boxes.push(j); });
    cands.forEach(function (c) {
      var best = null;
      boxes.forEach(function (j) {
        var a = containment(c.box, R.boxes[j].box), b = iou(c.box, R.boxes[j].box);
        if (a < 0.5) return;
        if (!best || a > best.a || (a === best.a && b > best.b)) best = { a: a, b: b, j: j };
      });
      var j = best ? best.j : null;
      if (j !== null) used[j] = true;
      if (c.s >= p.tau) { out.push({ branch: 'accept', score: c.s, seed: null, mask: c.m, steps: [], box: j }); return; }
      var r = c.refine[p.dilate_kernel + '|' + (j === null ? '' : j)], q = runClicks(r.steps, true, p);
      out.push({ branch: 'refine', score: c.s, seed: r.seed, steps: q.steps, reason: q.reason, crop: r.off,
        mask: q.steps.length ? q.steps[q.steps.length - 1].m : r.seed, box: j });
    });
    boxes.forEach(function (j) {
      if (used[j]) return;
      var q = runClicks(R.boxes[j].scratch, false, p);
      if (q.steps.length) out.push({ branch: 'scratch', score: R.boxes[j].s, seed: null, steps: q.steps, reason: q.reason, mask: q.steps[q.steps.length - 1].m, box: j });
    });
    if (!cands.length && !boxes.length) {
      var w = runClicks(R.whole, false, p);
      if (w.steps.length) out.push({ branch: 'whole', score: null, seed: null, steps: w.steps, reason: w.reason, mask: w.steps[w.steps.length - 1].m, box: null });
    }
    return out.filter(function (o) { return R.area[o.mask] > 0; });
  }

  if (typeof module !== 'undefined' && module.exports) { module.exports = { decodeRLE: decodeRLE, annotate: annotate }; return; }

  /* ---------- drawing ---------- */
  var COLORS = [[34, 197, 94], [249, 115, 22], [59, 130, 246], [217, 70, 239], [234, 179, 8], [6, 182, 212], [244, 63, 94], [132, 204, 22]];
  var WHITE = [255, 255, 255], BASE = 'static/demo/';
  function el(tag, attrs, kids) {
    var e = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === 'text') e.textContent = attrs[k];
      else if (k.slice(0, 2) === 'on') e.addEventListener(k.slice(2), attrs[k]);
      else if (attrs[k] !== null) e.setAttribute(k, attrs[k]);
    });
    (kids || []).forEach(function (c) { if (c) e.appendChild(c); });
    return e;
  }
  function loadImage(src) {
    return new Promise(function (ok, bad) { var i = new Image(); i.onload = function () { ok(i); }; i.onerror = bad; i.src = src; });
  }
  function loadJSON(name) {
    if (root.A2A_DEMO_DATA && root.A2A_DEMO_DATA[name]) return Promise.resolve(root.A2A_DEMO_DATA[name]);
    return fetch(BASE + name).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); });
  }
  function imageURL(name) { return root.A2A_DEMO_DATA && root.A2A_DEMO_DATA[name] || BASE + name; }
  function css(c, a) { return 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + a + ')'; }
  function paint(ctx, W, H, layers, alpha) {
    var id = ctx.getImageData(0, 0, W, H), d = id.data;
    function mix(k, c, a) { d[k] += (c[0] - d[k]) * a; d[k + 1] += (c[1] - d[k + 1]) * a; d[k + 2] += (c[2] - d[k + 2]) * a; }
    layers.forEach(function (l) {
      var m = l.mask, a = alpha * (l.dim ? 0.35 : 1), x, y, i;
      for (y = 0, i = 0; y < H; y++) for (x = 0; x < W; x++, i++) {
        if (m[i]) mix(i * 4, l.color, a);
        else if ((x && m[i - 1]) || (x < W - 1 && m[i + 1]) || (y && m[i - W]) || (y < H - 1 && m[i + W])) mix(i * 4, WHITE, l.dim ? 0.4 : 0.95);   // outline just outside the mask
      }
    });
    ctx.putImageData(id, 0, 0);
  }
  function credit(box, c) {   // where the picture comes from; CC BY asks for title, author, source, license and changes
    var p = box.querySelector('.demo-credit'); p.textContent = '';
    if (!c) { p.textContent = 'Frame from our real-robot experiments'; return; }
    [document.createTextNode('Photo: '), el('a', { href: c.page, target: '_blank', rel: 'noopener', text: c.title }), document.createTextNode(' by ' + c.author + ', '),
      el('a', { href: 'https://creativecommons.org/licenses/by/2.0/', target: '_blank', rel: 'noopener', text: 'CC BY 2.0' }), document.createTextNode(c.cropped ? ', cropped, highlights added' : ', highlights added')].forEach(function (n) { p.appendChild(n); });
  }
  function slider(o) {
    var out = el('output', { text: o.show(o.value) });
    var input = el('input', { type: 'range', min: o.min, max: o.max, step: o.step, value: o.value, 'aria-label': o.name, oninput: function () { out.textContent = o.show(+input.value); fill(); o.change(+input.value); } });
    function fill() { input.style.setProperty('--fill', 100 * (input.value - input.min) / (input.max - input.min) + '%'); }
    fill();
    return { node: el('label', { 'class': 'demo-slider' }, [el('span', { 'class': 'demo-slider-head' }, [el('span', { 'class': 'demo-slider-name', text: o.name }), out]), input, o.help ? el('span', { 'class': 'demo-help', text: o.help }) : null]),
      set: function (v) { input.value = v; out.textContent = o.show(v); fill(); } };
  }
  function buttons(box, items, pick) {
    box.textContent = '';
    items.forEach(function (it, i) {
      box.appendChild(el('button', { type: 'button', 'class': it.thumb ? 'demo-thumb' : 'demo-chip', 'aria-pressed': 'false', onclick: function () { pick(i); } },
        it.thumb ? [el('img', { src: imageURL(it.thumb), alt: '', loading: 'lazy' }), el('span', { text: it.label })] : [document.createTextNode(it.label)]));
    });
  }
  function press(box, i) { Array.prototype.forEach.call(box.children, function (b, k) { b.setAttribute('aria-pressed', k === i ? 'true' : 'false'); });
    var b = box.children[i];   // keep the chosen button in view where the row scrolls sideways
    if (b && box.scrollWidth > box.clientWidth + 4) box.scrollLeft += b.getBoundingClientRect().left - box.getBoundingClientRect().left - (box.clientWidth - b.offsetWidth) / 2;
  }
  var two = function (v) { return v.toFixed(2); };

  /* ---------- 1. grounding: choose a scene and an instruction ---------- */
  function groundingDemo(box, D, link) {
    var st = { scene: 0, prompt: 0, thr: D.threshold, alpha: 0.7, hover: -1 }, img = null, dets = [], shown = [], token = 0;
    var scenes = box.querySelector('.demo-scenes'), chips = box.querySelector('.demo-chips'), cv = box.querySelector('canvas'), ctx = cv.getContext('2d', { willReadFrequently: true });
    var info = box.querySelector('.demo-status'), ctl = box.querySelector('.demo-controls');
    var sThr = slider({ name: 'Score threshold', min: 0.2, max: 0.95, step: 0.01, value: st.thr, show: two, help: 'Regions with a lower confidence score are hidden. The released code uses 0.50 by default.', change: function (v) { st.thr = v; draw(); link(); } });
    var sAlpha = slider({ name: 'Highlight strength', min: 0.1, max: 0.9, step: 0.01, value: st.alpha, show: function (v) { return Math.round(v * 100) + '%'; }, change: function (v) { st.alpha = v; draw(); } });
    ctl.appendChild(sThr.node); ctl.appendChild(sAlpha.node);
    function draw() {
      if (!img) return;
      ctx.drawImage(img, 0, 0, cv.width, cv.height);
      shown = dets.filter(function (d) { return d.s >= st.thr; });
      paint(ctx, cv.width, cv.height, shown.map(function (d, i) { return { mask: d.mask, color: COLORS[i % COLORS.length], dim: st.hover >= 0 && st.hover !== i }; }), st.alpha);
      var u = Math.max(cv.width / 640, cv.width / (cv.clientWidth || 640) * 0.8);   // score labels keep a readable size on every photo and screen
      ctx.font = '600 ' + 15 * u + 'px system-ui, sans-serif'; ctx.textBaseline = 'middle';
      shown.forEach(function (d, i) {
        var t = two(d.s), w = ctx.measureText(t).width + 12 * u, x = Math.max(2, Math.min(cv.width - w - 2, d.cx - w / 2)), y = Math.max(13 * u, d.top - 15 * u);
        ctx.fillStyle = css(COLORS[i % COLORS.length], 1); ctx.beginPath(); ctx.rect(x, y - 11 * u, w, 22 * u); ctx.fill(); ctx.fillStyle = '#fff'; ctx.fillText(t, x + 6 * u, y + u);
      });
      info.textContent = shown.length ? shown.length + (shown.length === 1 ? ' region' : ' regions') + ' for \u201c' + D.scenes[st.scene].prompts[st.prompt].text + '\u201d' : 'No region reaches this score. Lower the threshold.';
    }
    function setPrompt(i) {
      var S = D.scenes[st.scene]; st.prompt = i; st.hover = -1; press(chips, i);
      dets = S.prompts[i].det.map(function (d) {
        var m = decodeRLE(d.m, S.w * S.h), top = S.h, sx = 0, n = 0;
        for (var k = 0; k < m.length; k++) if (m[k]) { if (n === 0) top = Math.floor(k / S.w); sx += k % S.w; n++; }
        return { s: d.s, mask: m, top: top, cx: n ? sx / n : 0 };
      });
      draw(); link();
    }
    function setScene(i, prompt) {
      var S = D.scenes[i], my = ++token; st.scene = i; press(scenes, i);
      buttons(chips, S.prompts.map(function (p) { return { label: p.text }; }), setPrompt);
      return loadImage(imageURL(S.img)).then(function (im) { if (my !== token) return; img = im; cv.width = S.w; cv.height = S.h; cv.setAttribute('aria-label', S.title); credit(box, S.credit); setPrompt(Math.min(prompt || 0, S.prompts.length - 1)); });
    }
    cv.addEventListener('pointermove', function (e) {
      var r = cv.getBoundingClientRect(), k = Math.floor((e.clientY - r.top) * cv.height / r.height) * cv.width + Math.floor((e.clientX - r.left) * cv.width / r.width), h = -1;
      shown.forEach(function (d, i) { if (d.mask[k]) h = i; });
      if (h !== st.hover) { st.hover = h; draw(); }
    });
    cv.addEventListener('pointerleave', function () { if (st.hover >= 0) { st.hover = -1; draw(); } });
    buttons(scenes, D.scenes.map(function (s) { return { label: s.title, thumb: s.thumb }; }), function (i) { setScene(i, 0); });
    return { get: function () { return [st.scene, st.prompt, st.thr.toFixed(2)]; },
      set: function (a) { if (a[2] !== undefined && a[2] >= 0.2 && a[2] <= 0.95) { st.thr = +a[2]; sThr.set(st.thr); } return setScene(Math.min(Math.max(0, a[0] | 0), D.scenes.length - 1), Math.max(0, a[1] | 0)); } };
  }

  /* ---------- 2. annotator: move the parameters ---------- */
  var DEF = { tau: 0.6, sam3_candidate_thresh: 0.5, box_thresh: 0.25, max_steps: 8, tau_iou: 0.95, delta_min: 0, dilate_kernel: 51 };
  var BRANCH = { accept: 'Accepted', refine: 'Refined', scratch: 'From scratch', whole: 'Whole image' };
  var WHY = { cap: 'stopped at the click limit', gain: 'next click promised too little gain', iou: 'predicted IoU high enough', policy: 'the agent repeated its last click' };
  function annotatorDemo(box, D, link) {
    var st = { item: 0, step: Infinity, p: Object.assign({}, DEF) }, R = null, img = null, cache = {}, res = [], timer = null, token = 0;
    var picks = box.querySelector('.demo-scenes'), cv = box.querySelector('canvas'), ctx = cv.getContext('2d'), ctl = box.querySelector('.demo-controls');
    var info = box.querySelector('.demo-status'), list = box.querySelector('.demo-instances'), S = {}, KS = D.kernels, off = document.createElement('canvas'), octx = off.getContext('2d', { willReadFrequently: true });
    var play = box.querySelector('.demo-play'), scrub = box.querySelector('.demo-step'), stepText = box.querySelector('.demo-step-text');
    var T = [
      ['tau', 'Accept threshold \u03c4', 0.3, 1.01, 0.01, two, 'SAM3 masks scoring at least this are kept as they are. Others are refined with clicks. Above 1.00, every mask is refined.'],
      ['sam3_candidate_thresh', 'SAM3 candidate threshold', 0.3, 1, 0.01, two, 'SAM3 masks scoring below this are ignored. At 1.00, the agent labels from scratch.'],
      ['box_thresh', 'Detector threshold', 0.15, 0.9, 0.01, two, 'Object boxes scoring below this are ignored. A box without a SAM3 mask is labeled from scratch.'],
      ['max_steps', 'Maximum clicks', 1, D.max_steps, 1, String, 'The agent makes at most this many clicks per object.'],
      ['tau_iou', 'Stop at predicted IoU', 0.3, 1, 0.01, two, 'The agent stops once it expects the mask to be this good.'],
      ['delta_min', 'Minimum gain per click', 0, 0.5, 0.01, two, 'The agent stops when the next click promises less improvement than this.'],
      ['dilate_kernel', 'Context around the mask', 0, KS.length - 1, 1, function (i) { return KS[i] + ' px'; }, 'How much of the surroundings the agent sees when it refines a mask.']];
    T.forEach(function (t) {
      var isK = t[0] === 'dilate_kernel';
      S[t[0]] = slider({ name: t[1], min: t[2], max: t[3], step: t[4], value: isK ? KS.indexOf(DEF.dilate_kernel) : DEF[t[0]], show: t[5], help: t[6], change: function (v) { st.p[t[0]] = isK ? KS[v] : v; st.step = Infinity; stop(); compute(); link(); } });
      ctl.appendChild(S[t[0]].node);
    });
    function sync() { T.forEach(function (t) { S[t[0]].set(t[0] === 'dilate_kernel' ? KS.indexOf(st.p[t[0]]) : st.p[t[0]]); }); }
    var MODES = [['Default settings', {}], ['Refine every mask', { tau: 1.01 }], ['Label from scratch', { sam3_candidate_thresh: 1 }]], modes = box.querySelector('.demo-modes');
    function preset(k) { return Object.assign({}, DEF, MODES[k][1]); }
    function showMode() { press(modes, MODES.findIndex(function (m, k) { var q = preset(k); return Object.keys(q).every(function (n) { return Math.abs(q[n] - st.p[n]) < 1e-9; }); })); }
    buttons(modes, MODES.map(function (m) { return { label: m[0] }; }), function (k) { st.p = preset(k); st.step = Infinity; stop(); sync(); compute(); link(); });
    function mask(i) { return cache[i] || (cache[i] = decodeRLE(R.masks[i], R.size[0] * R.size[1])); }
    function longest() { return res.reduce(function (n, o) { return Math.max(n, o.steps.length); }, 0); }
    function compute() {
      if (!R) return;
      res = annotate(R, st.p); showMode(); var n = longest();
      scrub.max = n; if (st.step > n) st.step = n; scrub.value = st.step; scrub.disabled = play.disabled = n === 0; draw(); describe();
    }
    function draw() {
      var layers = [], n = longest(), z = cv.width / R.size[0], u = cv.width / (cv.clientWidth || 600);   // z: photo to canvas, u: screen to canvas pixels
      off.width = R.size[0]; off.height = R.size[1]; octx.drawImage(img, 0, 0, off.width, off.height);
      res.forEach(function (o, i) {
        var k = Math.min(st.step, o.steps.length), m = o.branch === 'accept' ? o.mask : k ? o.steps[k - 1].m : o.seed;
        if (m !== null && m !== undefined && R.area[m]) layers.push({ mask: mask(m), color: COLORS[i % COLORS.length] });
      });
      paint(octx, off.width, off.height, layers, 0.6);
      ctx.imageSmoothingQuality = 'high'; ctx.drawImage(off, 0, 0, cv.width, cv.height);
      res.forEach(function (o, i) {
        var c = COLORS[i % COLORS.length], b = o.crop ? [o.crop[0], o.crop[1], o.crop[0] + o.crop[2], o.crop[1] + o.crop[3]] : o.box !== null && o.branch === 'scratch' ? R.boxes[o.box].box : null;
        if (b) { ctx.setLineDash([6 * u, 4 * u]); ctx.lineWidth = 1.5 * u; ctx.strokeStyle = css(c, 0.95); ctx.strokeRect(b[0] * z, b[1] * z, (b[2] - b[0]) * z, (b[3] - b[1]) * z); ctx.setLineDash([]); }
        o.steps.slice(0, st.step).forEach(function (s, k) {
          ctx.beginPath(); ctx.arc(s.x * z, s.y * z, 7 * u, 0, 7); ctx.fillStyle = s.pos ? '#16a34a' : '#dc2626'; ctx.fill(); ctx.lineWidth = 1.5 * u; ctx.strokeStyle = '#fff'; ctx.stroke();
          ctx.fillStyle = '#fff'; ctx.font = '700 ' + 10 * u + 'px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(String(k + 1), s.x * z, s.y * z + 0.5 * u); ctx.textAlign = 'start';
        });
      });
      fillStep();
      stepText.textContent = n ? 'Click ' + Math.min(st.step, n) + ' of ' + n : 'No clicks made';
    }
    function describe() {
      var clicks = res.reduce(function (n, o) { return n + o.steps.length; }, 0);
      info.textContent = res.length ? res.length + (res.length === 1 ? ' instance, ' : ' instances, ') + clicks + (clicks === 1 ? ' click' : ' clicks') : 'Nothing found with these settings.';
      list.textContent = '';
      res.forEach(function (o, i) {
        var d = o.branch === 'accept' ? 'SAM3 score ' + two(o.score) : o.steps.length + (o.steps.length === 1 ? ' click' : ' clicks') + ', ' + WHY[o.reason];
        list.appendChild(el('li', {}, [el('i', { style: 'background:' + css(COLORS[i % COLORS.length], 1) }), el('strong', { text: BRANCH[o.branch] }), el('span', { text: d })]));
      });
    }
    function fillStep() { scrub.style.setProperty('--fill', (+scrub.max ? 100 * scrub.value / scrub.max : 0) + '%'); }
    function stop() { if (timer) { clearInterval(timer); timer = null; } play.textContent = 'Play'; }
    play.addEventListener('click', function () {
      if (timer) { stop(); return; }
      var n = longest(); if (!n) return;
      st.step = 0; scrub.value = 0; draw(); play.textContent = 'Pause';
      timer = setInterval(function () { st.step++; scrub.value = st.step; draw(); if (st.step >= n) stop(); }, 850);
    });
    scrub.addEventListener('input', function () { stop(); st.step = +scrub.value; draw(); });
    box.querySelector('.demo-reset').addEventListener('click', function () { st.p = Object.assign({}, DEF); st.step = Infinity; stop(); sync(); compute(); link(); });
    function setItem(i) {
      var it = D.items[i], my = ++token; st.item = i; st.step = Infinity; stop(); press(picks, i); box.classList.add('is-loading');
      return Promise.all([loadJSON(it.data), loadImage(imageURL(it.img))]).then(function (a) {
        if (my !== token) return; R = a[0]; img = a[1]; cache = {}; cv.width = 1120; cv.height = 840; cv.setAttribute('aria-label', it.prompt); credit(box, it.credit); box.classList.remove('is-loading'); compute(); link();
      });
    }
    buttons(picks, D.items.map(function (it) { return { label: it.prompt, thumb: it.thumb }; }), setItem);
    return { get: function () { return [st.item].concat(T.map(function (t) { return +st.p[t[0]].toFixed(2); })); },
      set: function (a) { T.forEach(function (t, k) { var v = +a[k + 1]; if (a[k + 1] === undefined || isNaN(v)) return; if (t[0] === 'dilate_kernel') { if (KS.indexOf(v) >= 0) st.p[t[0]] = v; } else st.p[t[0]] = Math.min(t[3], Math.max(t[2], v)); }); sync(); return setItem(Math.min(Math.max(0, a[0] | 0), D.items.length - 1)); } };
  }

  /* ---------- links: the state lives in the URL, e.g. #demo&g=0,2,0.50 or #annotator&a=1,0.6,... ---------- */
  function start(box, file, key, make) {
    var api = null, ready = false;
    function link() { if (!ready) return; box.setAttribute('data-link', location.href.split('#')[0] + '#' + box.id + '&' + key + '=' + api.get().join(',')); }
    function begin() {
      loadJSON(file).then(function (D) {
        function state() { var m = location.hash.match(new RegExp('&' + key + '=([0-9.,-]+)')); return m && m[1].split(',').map(Number); }
        api = make(box, D, link);
        root.addEventListener('hashchange', function () { var s = state(); if (s) { box.scrollIntoView(); api.set(s); } });   // a copied link pasted while the page is open
        return api.set(state() || [0]).then(function () { ready = true; box.classList.add('is-ready'); link(); });
      }).catch(function () { box.querySelector('.demo-status').textContent = 'The demo data could not be loaded.'; });
    }
    var copy = box.querySelector('.demo-copy');
    copy.addEventListener('click', function () {
      var url = box.getAttribute('data-link') || location.href;
      function done(t) { copy.textContent = t; setTimeout(function () { copy.textContent = 'Copy link to this view'; }, 1600); }
      if (navigator.clipboard && root.isSecureContext) navigator.clipboard.writeText(url).then(function () { done('Link copied'); }, function () { history.replaceState(null, '', url); done('Link is in the address bar'); });
      else { try { history.replaceState(null, '', url); } catch (e) { /* preview file */ } done('Link is in the address bar'); }
    });
    if ('IntersectionObserver' in root && location.hash.indexOf('&' + key + '=') < 0) {
      var io = new IntersectionObserver(function (es) { if (es.some(function (e) { return e.isIntersecting; })) { io.disconnect(); begin(); } }, { rootMargin: '600px' }); io.observe(box);
    } else begin();
    if (location.hash.indexOf('#' + box.id + '&') === 0) {   // opened from a copied link: stay on the demo while the media above it loads
      var hold = true, go = function () { if (hold) box.scrollIntoView({ behavior: 'instant' }); };
      ['wheel', 'touchstart', 'keydown', 'pointerdown'].forEach(function (e) { root.addEventListener(e, function () { hold = false; }, { once: true, passive: true }); });
      if ('ResizeObserver' in root) new ResizeObserver(go).observe(document.body);
      setTimeout(go, 50); root.addEventListener('load', go); setTimeout(function () { hold = false; }, 8000);
    }
  }
  document.addEventListener('DOMContentLoaded', function () {
    var g = document.getElementById('demo'), a = document.getElementById('annotator');
    if (g) start(g, 'grounding.json', 'g', groundingDemo);
    if (a) start(a, 'annotator.json', 'a', annotatorDemo);
  });
})(typeof window !== 'undefined' ? window : globalThis);
