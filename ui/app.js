(function () {
  'use strict';

  const THEME_KEY = 'zero-theme';
  const themeBtn = document.getElementById('themeToggle');

  function syncThemeBtn() {
    const cur = document.documentElement.getAttribute('data-theme') || 'light';
    themeBtn.textContent = cur === 'dark' ? 'LIGHT' : 'DARK';
  }
  themeBtn.addEventListener('click', function () {
    const cur = document.documentElement.getAttribute('data-theme') || 'light';
    const next = cur === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem(THEME_KEY, next);
    syncThemeBtn();
  });
  syncThemeBtn();

  const TRACK_COLORS = ['#8ea2f0', '#4fbf72', '#E39B12', '#ff5fa2', '#8b5cf6', '#38bdf8', '#ef6b6c', '#a3e635'];

  let currentRun = null;
  let frameIdx = 0;
  let playTimer = null;

  function el(tag, attrs, text) {
    const node = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        if (k === 'className') node.className = attrs[k];
        else node.setAttribute(k, attrs[k]);
      });
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function svgEl(tag, attrs) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        node.setAttribute(k, String(attrs[k]));
      });
    }
    return node;
  }

  async function apiGet(path) {
    const res = await fetch(path, { headers: { Accept: 'application/json' } });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
    return data;
  }

  async function apiPost(path, payload) {
    const res = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
    return data;
  }

  function stopPlayback() {
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
      document.getElementById('playBtn').textContent = 'PLAY';
    }
  }

  function renderFrame(idx) {
    if (!currentRun || !currentRun.frame_data.length) return;
    frameIdx = Math.max(0, Math.min(currentRun.frame_data.length - 1, idx));
    const frame = currentRun.frame_data[frameIdx];
    const svg = document.getElementById('stageSvg');
    svg.setAttribute('viewBox', '0 0 ' + currentRun.width + ' ' + currentRun.height);
    svg.replaceChildren();

    // Subtle coordinate grid
    for (let x = 160; x < currentRun.width; x += 160) {
      svg.appendChild(svgEl('line', { x1: x, y1: 0, x2: x, y2: currentRun.height, stroke: '#1f1f27', 'stroke-width': 1 }));
    }
    for (let y = 120; y < currentRun.height; y += 120) {
      svg.appendChild(svgEl('line', { x1: 0, y1: y, x2: currentRun.width, y2: y, stroke: '#1f1f27', 'stroke-width': 1 }));
    }

    // Floor zones
    (currentRun.zone_polygons || []).forEach(function (z) {
      const pts = z.polygon.map(function (p) { return p[0] + ',' + p[1]; }).join(' ');
      svg.appendChild(svgEl('polygon', {
        points: pts,
        fill: 'rgba(142, 162, 240, 0.08)',
        stroke: '#8ea2f0',
        'stroke-width': 2,
        'stroke-dasharray': '8 6',
      }));
      const lbl = svgEl('text', {
        x: z.polygon[0][0] + 10,
        y: z.polygon[0][1] + 24,
        fill: '#8ea2f0',
        'font-family': 'Geist Mono, monospace',
        'font-size': 16,
      });
      lbl.textContent = 'ZONE: ' + z.name.toUpperCase();
      svg.appendChild(lbl);
    });

    // Trajectories up to current frame
    const trails = currentRun.trails || {};
    Object.keys(trails).forEach(function (tid) {
      const pts = trails[tid].filter(function (pt) { return pt[0] <= frame.frame; });
      if (pts.length < 2) return;
      const color = TRACK_COLORS[(Number(tid) - 1) % TRACK_COLORS.length];
      svg.appendChild(svgEl('polyline', {
        points: pts.map(function (pt) { return pt[1] + ',' + pt[2]; }).join(' '),
        fill: 'none',
        stroke: color,
        'stroke-width': 2,
        'stroke-opacity': 0.55,
      }));
    });

    // Raw detections (stage-1 high vs stage-2 low)
    frame.detections.forEach(function (d) {
      const b = d.box;
      const isLow = d.score < currentRun.high_threshold;
      svg.appendChild(svgEl('rect', {
        x: b[0],
        y: b[1],
        width: Math.max(1, b[2] - b[0]),
        height: Math.max(1, b[3] - b[1]),
        fill: 'none',
        stroke: isLow ? '#E39B12' : '#6b6a66',
        'stroke-width': isLow ? 2 : 1.2,
        'stroke-dasharray': '5 4',
      }));
    });

    // Confirmed tracks
    frame.tracks.forEach(function (t) {
      const b = t.box;
      const color = TRACK_COLORS[(t.id - 1) % TRACK_COLORS.length];
      svg.appendChild(svgEl('rect', {
        x: b[0],
        y: b[1],
        width: Math.max(1, b[2] - b[0]),
        height: Math.max(1, b[3] - b[1]),
        fill: 'none',
        stroke: color,
        'stroke-width': 3,
      }));
      // Foot point used by Zone.contains()
      svg.appendChild(svgEl('rect', {
        x: (b[0] + b[2]) / 2 - 4,
        y: b[3] - 4,
        width: 8,
        height: 8,
        fill: color,
      }));
      svg.appendChild(svgEl('rect', {
        x: b[0],
        y: Math.max(0, b[1] - 24),
        width: 112,
        height: 22,
        fill: color,
      }));
      const txt = svgEl('text', {
        x: b[0] + 6,
        y: Math.max(16, b[1] - 8),
        fill: '#101014',
        'font-family': 'Geist Mono, monospace',
        'font-size': 14,
        'font-weight': 600,
      });
      txt.textContent = 'ID ' + t.id + ' (' + t.score.toFixed(2) + ')';
      svg.appendChild(txt);
    });

    document.getElementById('frameHeader').textContent =
      'FRAME ' + frame.frame + ' / ' + currentRun.frames + '  (' + currentRun.scene.toUpperCase() + ')';
    document.getElementById('frameDetChip').textContent = frame.detections.length + ' DETS';
    document.getElementById('frameTrkChip').textContent = frame.tracks.length + ' TRACKS';
    document.getElementById('frameSlider').value = String(frameIdx);
  }

  function renderTables(data) {
    const e = data.evaluation;
    if (e) {
      document.getElementById('kvMota').textContent = e.mota.toFixed(4);
      document.getElementById('kvIdf1').textContent = e.idf1.toFixed(4);
      document.getElementById('kvIdsw').textContent = String(e.id_switches);
      document.getElementById('kvPurity').textContent = e.id_purity.toFixed(4);
    }

    const evalBody = document.getElementById('evalBody');
    evalBody.replaceChildren();
    if (e) {
      [
        ['MOTA', e.mota],
        ['MOTP', e.motp],
        ['IDF1', e.idf1],
        ['ID Purity', e.id_purity],
        ['ID Switches', e.id_switches],
        ['Fragmentations', e.fragmentations],
        ['Misses / False Positives', e.misses + ' / ' + e.false_positives],
        ['Recall / Precision', e.recall + ' / ' + e.precision],
        ['Track IDs / GT Objects', e.unique_track_ids + ' / ' + e.unique_gt_objects],
      ].forEach(function (pair) {
        const tr = el('tr');
        tr.appendChild(el('td', { className: 'mono-raw' }, pair[0]));
        tr.appendChild(el('td', { className: 'mono-raw' }, pair[1]));
        evalBody.appendChild(tr);
      });
    }

    const zoneBody = document.getElementById('zoneBody');
    zoneBody.replaceChildren();
    Object.keys(data.zones || {}).forEach(function (zname) {
      const z = data.zones[zname];
      const tr = el('tr');
      tr.appendChild(el('td', { className: 'mono-raw' }, zname));
      tr.appendChild(el('td', { className: 'mono-raw' }, z.entries));
      tr.appendChild(el('td', { className: 'mono-raw' }, z.unique_objects));
      tr.appendChild(el('td', { className: 'mono-raw' }, z.mean_dwell_seconds + 's'));
      tr.appendChild(el('td', { className: 'mono-raw' }, z.max_dwell_seconds + 's'));
      zoneBody.appendChild(tr);
    });

    const tracksBody = document.getElementById('tracksBody');
    tracksBody.replaceChildren();
    data.tracks.forEach(function (t) {
      const tr = el('tr');
      tr.appendChild(el('td', { className: 'mono-raw' }, '#' + t.id));
      tr.appendChild(el('td', { className: 'mono-raw' }, t.first_frame));
      tr.appendChild(el('td', { className: 'mono-raw' }, t.frames_visible));
      const dwell = Object.keys(t.dwell_seconds || {}).map(function (z) {
        return z + ': ' + t.dwell_seconds[z] + 's';
      }).join(', ') || '—';
      tr.appendChild(el('td', { className: 'mono-raw mute' }, dwell));
      tracksBody.appendChild(tr);
    });
  }

  async function runTrack() {
    stopPlayback();
    const btn = document.getElementById('runTrackBtn');
    const status = document.getElementById('trackStatus');
    btn.disabled = true;
    status.textContent = 'TRACKING...';
    try {
      const payload = {
        scene: document.getElementById('sceneSelect').value,
        frames: Number(document.getElementById('framesInput').value),
        min_iou: Number(document.getElementById('minIouInput').value),
        max_age: Number(document.getElementById('maxAgeInput').value),
        min_hits: Number(document.getElementById('minHitsInput').value),
        use_gating: document.getElementById('gatingSelect').value === 'true',
        seed: Number(document.getElementById('seedInput').value),
      };
      const data = await apiPost('/api/track', payload);
      currentRun = data;
      const slider = document.getElementById('frameSlider');
      slider.max = String(Math.max(0, data.frame_data.length - 1));
      slider.value = '0';
      document.getElementById('sceneChip').textContent = data.scene.toUpperCase() + ' (' + data.frames + 'F)';
      renderTables(data);
      renderFrame(Math.min(48, data.frame_data.length - 1));
      status.textContent = 'OK (' + data.elapsed_ms + 'ms)';
    } catch (err) {
      status.textContent = 'ERROR: ' + err.message;
    } finally {
      btn.disabled = false;
    }
  }

  async function runCompare() {
    const btn = document.getElementById('runCompareBtn');
    btn.disabled = true;
    try {
      const payload = {
        scene: document.getElementById('sceneSelect').value,
        frames: Number(document.getElementById('framesInput').value),
        seed: Number(document.getElementById('seedInput').value),
      };
      const data = await apiPost('/api/compare', payload);
      const tbody = document.getElementById('compareBody');
      tbody.replaceChildren();
      Object.keys(data.results).forEach(function (name) {
        const r = data.results[name];
        const tr = el('tr');
        tr.appendChild(el('td', { className: 'mono-raw' }, name));
        tr.appendChild(el('td', { className: 'mono-raw' }, r.mota.toFixed(4)));
        tr.appendChild(el('td', { className: 'mono-raw' }, r.idf1.toFixed(4)));
        tr.appendChild(el('td', { className: 'mono-raw' }, r.id_purity.toFixed(4)));
        tr.appendChild(el('td', { className: 'mono-raw' }, r.id_switches));
        tr.appendChild(el('td', { className: 'mono-raw' }, r.unique_track_ids + ' / ' + r.unique_gt_objects));
        tbody.appendChild(tr);
      });
    } finally {
      btn.disabled = false;
    }
  }

  async function runCustom() {
    const status = document.getElementById('customStatus');
    const out = document.getElementById('customOutput');
    status.textContent = 'RUNNING...';
    try {
      const parsed = JSON.parse(document.getElementById('customJson').value);
      const res = await apiPost('/api/track-detections', parsed);
      out.textContent = JSON.stringify(res, null, 2);
      status.textContent = 'OK (' + res.unique_tracks + ' tracks)';
    } catch (err) {
      status.textContent = 'ERROR';
      out.textContent = 'Custom JSON error: ' + err.message;
    }
  }

  document.querySelectorAll('[data-scene]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      document.getElementById('sceneSelect').value = btn.getAttribute('data-scene');
      runTrack();
    });
  });

  document.getElementById('runTrackBtn').addEventListener('click', runTrack);
  document.getElementById('runCompareBtn').addEventListener('click', runCompare);
  document.getElementById('runCustomBtn').addEventListener('click', runCustom);

  document.getElementById('frameSlider').addEventListener('input', function (e) {
    stopPlayback();
    renderFrame(Number(e.target.value));
  });
  document.getElementById('prevBtn').addEventListener('click', function () {
    stopPlayback();
    renderFrame(frameIdx - 1);
  });
  document.getElementById('nextBtn').addEventListener('click', function () {
    stopPlayback();
    renderFrame(frameIdx + 1);
  });
  document.getElementById('playBtn').addEventListener('click', function () {
    if (playTimer) {
      stopPlayback();
      return;
    }
    document.getElementById('playBtn').textContent = 'PAUSE';
    playTimer = setInterval(function () {
      if (!currentRun) return;
      renderFrame((frameIdx + 1) % currentRun.frame_data.length);
    }, 80);
  });

  apiGet('/api/scenes').then(function (info) {
    document.getElementById('customJson').value = JSON.stringify(info.sample_detections, null, 2);
    runTrack();
    runCompare();
  });
})();
