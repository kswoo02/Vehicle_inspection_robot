// 메인 화면: 검문 시작 → 진행 상황 → 위험 알림 → 결과 팝업
(function () {
  const $ = (s) => document.querySelector(s);
  const plan = UI.buildPlan($('#plan'));
  $('#t-total').textContent = `/${REF.ZONES.length} 좌석`;
  const initialPlayback = { paused: false, confirmed: true, revision: 0 };
  const state = { stopped: false, current: null, detail: null, confirmed: false, alarms: [], historyFor: '',
    counts: { done: 0, fail: 0, ret: 0 }, activeZone: null, scanned: new Set(), counted: new Set(),
    playback: initialPlayback, requestingPlayback: false };

  // 수색 중이던 구간을 마무리: 성공 촬영이 있었고 위험·실패가 아니면 '이상 없음'
  function finishZone(code) {
    if (!code) return;
    if (plan.get(code) === 'active' && state.scanned.has(code)) plan.set(code, 'ok');
  }

  // ---------- 상단: 연결 상태, 시계 ----------
  const conn = $('#conn');
  API.onConn((s) => {
    conn.dataset.state = s;
    conn.textContent = { on: '서버 연결됨', off: '서버 연결 끊김 — 다시 연결 중', connecting: '연결 중' }[s] || s;
    if (s === 'on' && state.current?.status === '진행 중') {
      const id = state.current.id;
      API.detail(id).then((d) => {
        if (state.current?.id === id) updatePlayback(d.playback);
      }).catch(() => {});
    }
  });
  // [수정 2026-12-03 사용자] 우상단 시계 = 시뮬레이션 시간 (브리지 pose 의 sim_t). 아직 안 왔으면 현재 시각
  // [원본] const tickClock = () => { $('#clock').textContent = UI.clock(); };
  const tickClock = () => {
    if (state.simT == null) { $('#clock').textContent = UI.clock(); return; }
    const t = Math.max(0, Math.floor(state.simT)), p = (n) => String(n).padStart(2, '0');
    $('#clock').textContent = `SIM ${p(Math.floor(t / 3600))}:${p(Math.floor(t / 60) % 60)}:${p(t % 60)}`;
  };
  tickClock(); setInterval(tickClock, 1000);

  // ---------- 검문 시작 카드 ----------
  const form = $('#start-form');
  const plateEl = $('#plate');
  const btn = $('#btn-start');
  const hint = $('#start-hint');

  // live: 실시간(WebSocket) 값 여부. 처음 불러온 값이 늦게 도착해도 이미 받은 실시간 값을 덮지 않게 한다.
  function setStopped(v, live = true) {
    if (live) state.stopLive = true;
    else if (state.stopLive) return;
    state.stopped = !!v;
    $('#stop-state').dataset.stopped = String(state.stopped);
    $('#stop-text').textContent = state.stopped ? '정차 확인' : '대기 중';
    validate();
  }

  function validate() {
    const missing = [];
    if (!plateEl.value.trim()) missing.push('차량번호');
    if (!$('#chk-identity').checked) missing.push('신원 확인');
    if (!$('#chk-alight').checked) missing.push('하차 확인');
    if (!state.stopped) missing.push('차량 정차');
    const busy = !!state.current && state.current.status !== '준비';
    btn.disabled = missing.length > 0 || busy;
    hint.classList.remove('form-error');
    hint.textContent = busy ? '' : missing.length ? `남은 확인: ${missing.join(', ')}` : '모든 확인이 끝났습니다. 검사를 시작할 수 있습니다.';
  }
  form.addEventListener('input', validate);
  form.addEventListener('change', validate);

  // 차량번호 입력이 끝나면 이력 조회 (BR-20)
  let htimer;
  async function lookup() {
    const p = plateEl.value.trim();
    const box = $('#history-box');
    if (!p) { box.hidden = true; state.historyFor = ''; return; }
    if (p === state.historyFor) return;
    state.historyFor = p;
    try {
      const h = await API.history(p);
      if (plateEl.value.trim() !== p) return;
      if (h.vehicle && h.vehicle.vehicle_type) $('#vtype').value = h.vehicle.vehicle_type;
      if (h.vehicle && h.vehicle.color) $('#color').value = h.vehicle.color;
      if (!h.history.length) {
        box.hidden = false;
        box.className = 'history-box history-none';
        box.innerHTML = h.vehicle ? '이전 위험 이력이 없습니다. 일반 검사로 진행합니다.' : '처음 방문한 차량입니다. 일반 검사로 진행합니다.';
        return;
      }
      box.hidden = false;
      box.className = 'history-box history-warn';
      box.innerHTML = `
        <p class="hw-title"><b>이력 있음</b> 정밀 검사 모드로 검사합니다</p>
        <ul>${h.history.map((r) => `<li>${UI.badge(r.grade)} <span>${UI.esc(String(r.date).slice(0, 10))}</span>
          <span>${UI.esc(r.items.join(', ') || '-')}</span> <small>${UI.esc(r.action || '')}</small></li>`).join('')}</ul>`;
    } catch (e) {
      box.hidden = false; box.className = 'history-box history-none'; box.textContent = `이력 조회 실패: ${e.detail || e.message}`;
      state.historyFor = '';
    }
  }
  plateEl.addEventListener('blur', lookup);
  plateEl.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); lookup(); } });
  plateEl.addEventListener('input', () => {
    clearTimeout(htimer);
    if (/\d{2,3}\s?[가-힣]\s?\d{4}$/.test(plateEl.value.trim())) htimer = setTimeout(lookup, 300);
  });

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    if (btn.disabled) return;
    btn.disabled = true;
    hint.textContent = '검사 시작 요청 중…';
    try {
      let insp = state.current && state.current.status === '준비' ? state.current : null;
      if (!insp) {
        insp = await API.create({
          plate: plateEl.value.trim(), vehicle_type: $('#vtype').value, color: $('#color').value,
          driver_name: $('#driver').value.trim(), affiliation: $('#purpose').value.trim(),
          identity_ok: $('#chk-identity').checked, alighted_ok: $('#chk-alight').checked,
        });
        state.current = insp;
      }
      const started = await API.start(insp.id, { identity_ok: $('#chk-identity').checked, alighted_ok: $('#chk-alight').checked });
      beginInspection(started);
    } catch (err) {
      hint.textContent = err.detail || err.message;
      hint.classList.add('form-error');
      // 서버가 거절하면 생성된 '준비' 건은 유지 → 조건을 채운 뒤 다시 시작
      btn.disabled = false;
    }
  });

  function lockForm(locked) {
    form.querySelectorAll('input, select').forEach((i) => { i.disabled = locked; });
    form.classList.toggle('locked', locked);
  }

  function beginInspection(insp, playback = initialPlayback) {
    state.current = insp;
    state.playback = playback;
    state.detail = null;
    state.confirmed = false;
    state.counts = { done: 0, fail: 0, ret: 0 };
    state.activeZone = null; state.scanned = new Set(); state.counted = new Set();
    lockForm(true);
    plan.reset();
    $('#eventlog').innerHTML = '';
    updateTally();
    renderCurrent();
    validate();
    $('#progress-meta').innerHTML = `${UI.esc(insp.inspection_no)} · ${UI.plate(insp.plate, true)}${insp.precise_mode ? ' <span class="tag-precise">정밀 검사</span>' : ''}`;
    log(`검사 시작 — ${insp.inspection_no}`);
    renderInspectionActions();
  }

  const playbackBtn = $('#btn-playback');
  const playbackLabel = $('#playback-state');
  const abortBtn = $('#btn-abort');

  function renderInspectionActions() {
    const active = state.current?.status === '진행 중';
    const { paused, confirmed } = state.playback;
    abortBtn.hidden = playbackBtn.hidden = !active;
    playbackBtn.disabled = state.requestingPlayback;
    playbackBtn.textContent = paused ? '재개' : '일시정지';
    playbackBtn.classList.toggle('btn-primary', paused);
    playbackLabel.hidden = !active || (confirmed && !paused);
    playbackLabel.textContent = confirmed ? '일시정지' : paused ? '일시정지 확인 대기' : '재개 확인 대기';
  }

  function updatePlayback(next) {
    if (!next || state.current?.status !== '진행 중') return;
    const previous = state.playback;
    if (next.revision < previous.revision ||
        (next.revision === previous.revision && previous.confirmed)) return;
    state.playback = next;
    renderInspectionActions();
    if (next.confirmed) log(next.paused ? '검사 일시정지' : '검사 재개');
  }

  playbackBtn.addEventListener('click', async () => {
    const cur = state.current;
    if (cur?.status !== '진행 중' || state.requestingPlayback) return;
    const paused = !state.playback.paused;
    state.requestingPlayback = true;
    renderInspectionActions();
    try {
      const next = await API.playback(cur.id, paused);
      if (state.current?.id === cur.id) updatePlayback(next);
    } catch (e) {
      log(`${paused ? '일시정지' : '재개'} 실패 — ${e.detail || e.message}`, 'fail');
    } finally {
      state.requestingPlayback = false;
      renderInspectionActions();
    }
  });

  abortBtn.addEventListener('click', async () => {
    const cur = state.current;
    if (!cur || cur.status === '완료' || cur.status === '중단') return;
    if (!confirm('검사를 중단할까요? 로봇이 멈추고 결과는 중단으로 기록됩니다.')) return;
    abortBtn.disabled = true;
    try {
      const r = await fetch('/api/events', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ type: 'done', inspection_id: cur.id, status: '중단', reason: '근무자 중단' }) });
      if (!r.ok) log(`검사 중단 실패 (${r.status})`, 'fail');
    } catch (e) {
      log('검사 중단 실패 (서버 연결)', 'fail');
    } finally { abortBtn.disabled = false; }
  });

  function renderCurrent() {
    const cc = $('#current-card');
    const i = state.current;
    if (!i || i.status === '준비') { cc.hidden = true; return; }
    cc.hidden = false;
    const finished = i.status === '완료' || i.status === '중단';
    cc.innerHTML = `
      <p><b>${UI.esc(i.inspection_no)}</b> ${UI.esc(i.status)}${i.action ? ` · ${UI.esc(i.action)}` : ''}</p>
      ${finished ? `<div class="cc-actions">
        <button class="btn" id="cc-open">결과 다시 보기</button>
        ${i.action ? '<button class="btn btn-primary" id="cc-next">다음 차량 검문</button>' : ''}
      </div>` : `<p class="muted">검사 중에는 이미지를 보여 주지 않습니다. 결과는 로봇 복귀 후 표시됩니다.</p>
      <button class="btn btn-ghost btn-small" id="cc-drop">화면에서 내리기</button>`}`;
    const o = $('#cc-open'); if (o) o.onclick = () => openResult(i.id);
    const dr = $('#cc-drop');
    if (dr) dr.onclick = () => { if (confirm('로봇이 응답하지 않을 때만 사용하세요. 이 검문을 화면에서 내릴까요? (기록은 운행기록에 남습니다)')) resetForNext(); };
    const n = $('#cc-next'); if (n) n.onclick = resetForNext;
  }

  function resetForNext() {
    state.current = null; state.detail = null; state.historyFor = '';
    form.reset();
    lockForm(false);
    $('#history-box').hidden = true;
    plan.reset();
    setRobot('robot1', '대기', '대기 위치');
    setRobot('robot2', '대기', '대기 위치');
    state.counts = { done: 0, fail: 0, ret: 0 }; updateTally();
    $('#progress-meta').textContent = '대기 중인 검문이 없습니다';
    $('#eventlog').innerHTML = '';
    renderCurrent();
    renderInspectionActions();
    validate();
    plateEl.focus();
  }

  // ---------- 진행 상황 ----------
  function setRobot(robot, st, zoneName) {
    const card = document.getElementById(robot);
    card.querySelector('.robot-state').textContent = st;
    if (zoneName != null) card.querySelector('.robot-zone').textContent = zoneName || '-';
    card.dataset.state = st;
  }
  function updateTally() {
    $('#t-done').textContent = state.counts.done;
    $('#t-fail').textContent = state.counts.fail;
    $('#t-ret').textContent = state.counts.ret;
    $('#tally').classList.toggle('has-fail', state.counts.fail > 0);
  }
  function log(text, kind) {
    const li = document.createElement('li');
    if (kind) li.className = 'ev-' + kind;
    li.innerHTML = `<time>${UI.clock()}</time><span>${UI.esc(text)}</span>`;
    const ol = $('#eventlog');
    ol.prepend(li);
    while (ol.children.length > 40) ol.lastChild.remove();
  }
  const mine = (m) => state.current && m.inspection_id === state.current.id;

  // [수정] 라이다 탐지 화면 (lidar = 실시간 지도, plan = 마지막 경로 계획). 처음 열 때도 최신 그림을 불러온다.
  function showView(name, v, caption) {
    const img = $(name === 'plan' ? '#plan-view' : '#lidar-view');
    const empty = $(name === 'plan' ? '#plan-empty' : '#lidar-empty');
    if (!img || !v) return;
    img.src = `/api/view/${name}.png?v=${v}`;
    img.hidden = false;
    if (empty) empty.hidden = true;
    const cap = $(name === 'plan' ? '#plan-cap' : '#lidar-cap');
    if (cap && caption) cap.textContent = caption;
  }
  ['lidar', 'plan'].forEach((n) => fetch(`/api/view/${n}`).then((r) => r.json()).then((d) => showView(n, d.v, d.caption)).catch(() => {}));
  // [원본] (없음)

  API.subscribe((m) => {
    switch (m.type) {
      case 'checkpoint':
        setStopped(m.stopped);
        if (m.stopped) log('차량 정차·시동 꺼짐 확인');
        break;
      case 'state':
        if (!mine(m)) break;
        setRobot(m.robot, m.state, m.zone_name || ({ '대기': '대기 위치', '추종': 'Stretch 뒤 추종' }[m.state] ?? null));
        if (m.robot === 'robot1' && m.zone && m.zone !== state.activeZone) {
          finishZone(state.activeZone); // 다른 구간으로 넘어가면 이전 구간 수색 끝
          state.activeZone = m.zone;
          if (plan.get(m.zone) === 'pending') plan.set(m.zone, 'active');
        }
        if (m.event) log(`${m.robot === 'robot1' ? 'Stretch' : 'Lynx'}: ${m.event}`);
        break;
      case 'pose':
        if (!mine(m)) break;
        plan.robot(m.robot, m.x, m.y);
        if (m.sim_t != null) { state.simT = m.sim_t; tickClock(); }
        break;
      case 'playback':
        if (mine(m)) updatePlayback(m);
        break;
      // [수정] 라이다 탐지 화면: 새 그림 번호(v)가 오면 다시 불러온다
      case 'view':
        showView(m.name, m.v, m.caption);
        break;
      // [원본] (없음)
      case 'capture': {
        if (!mine(m)) break;
        const c = m.capture;
        if (c.ok) {
          state.scanned.add(c.zone);
          if (plan.get(c.zone) === 'pending' || plan.get(c.zone) === 'fail') plan.set(c.zone, 'active');
          log(c.kind === '확인 촬영' ? `잡은 직후 촬영 — ${c.zone_name}` : `손목 카메라 탐색 촬영 — ${c.zone_name}`);
        } else {
          plan.set(c.zone, 'fail', c.reason); // BR-14: 실패는 절대 정상으로 표시하지 않음
          log(`촬영 실패 — ${c.zone_name}: ${c.reason}`, 'fail');
        }
        if (!state.counted.has(c.zone)) { state.counted.add(c.zone); state.counts.done += 1; }
        updateTally();
        break;
      }
      case 'detection': {
        if (!mine(m)) break;
        const d = m.detection;
        if (d.grade === '위험') { plan.set(d.zone, 'danger', d.item); log(`위험 물품 감지 — ${d.zone_name}: ${d.item}`, 'danger'); }
        else log(`물품 발견 — ${d.zone_name}: ${d.item}${d.confidence != null ? ` (YOLO ${Math.round(d.confidence * 100)}%)` : ''}`);
        break;
      }
      case 'retrieval':
        if (!mine(m)) break;
        if (m.retrieval.ok) { state.counts.ret += 1; log(`바구니에 넣음 — ${m.retrieval.zone_name}: ${m.retrieval.item}`); }
        else { state.counts.fail += 1; log(`회수 실패 — ${m.retrieval.zone_name}: ${m.retrieval.item} (${m.retrieval.reason})`, 'fail'); }
        updateTally();
        break;
      case 'alert':
        if (!state.current || m.alert.inspection_id === state.current.id || m.alert.inspection_id == null) {
          state.alarms.push(m.alert);
          log(`알림 — ${m.alert.message}`, 'danger');
          showAlarm();
        }
        break;
      case 'done':
        if (!mine(m)) break;
        state.current = { ...state.current, status: m.status, grade: m.grade };
        renderInspectionActions();
        finishZone(state.activeZone);
        // 중단된 경우 촬영하지 않은 구간을 미검사로 표시
        REF.ZONES.forEach((z) => { const s = plan.get(z.code); if (s === 'pending' || s === 'active') plan.set(z.code, 'skip'); });
        log(m.status === '중단' ? `검사 중단 — ${m.reason}` : '검사 완료', m.status === '중단' ? 'danger' : '');
        renderCurrent();
        openResult(m.inspection_id);
        break;
    }
  });

  // ---------- 위험 알림 모달 ----------
  function showAlarm() {
    const a = state.alarms[0];
    const el = $('#alarm');
    if (!a) { el.hidden = true; document.body.classList.remove('alarm-on'); return; }
    $('#alarm-kind').textContent = a.kind;
    $('#alarm-title').textContent = a.kind === '위험 감지' ? a.message : `${a.kind}: 두 로봇 정지`;
    $('#alarm-msg').textContent = a.kind === '위험 감지'
      ? '검사가 끝나면 압류를 확인하고 출입을 차단하세요.'
      : a.message;
    $('#alarm-time').textContent = `발생 ${UI.hms(a.created_at)}${a.zone_name ? ' · ' + a.zone_name : ''}`;
    $('#alarm-more').textContent = state.alarms.length > 1 ? `확인하지 않은 알림 ${state.alarms.length - 1}건이 더 있습니다` : '';
    const wasHidden = el.hidden;
    el.hidden = false;
    document.body.classList.add('alarm-on');
    if (wasHidden) { el.classList.remove('alarm-in'); void el.offsetWidth; el.classList.add('alarm-in'); }
    $('#alarm-ack').focus();
  }
  $('#alarm-ack').addEventListener('click', async () => {
    const a = state.alarms[0];
    if (!a) return;
    const b = $('#alarm-ack');
    b.disabled = true;
    try { await API.ack(a.id); state.alarms.shift(); }
    catch (e) { $('#alarm-more').textContent = `확인 저장 실패: ${e.detail || e.message}. 다시 누르세요.`; }
    b.disabled = false;
    showAlarm();
    if (!state.alarms.length && !$('#result').hidden) $('#result-close').focus();
  });
  // ESC로 닫히지 않도록
  $('#alarm').addEventListener('keydown', (e) => { if (e.key === 'Escape') e.preventDefault(); if (e.key === 'Tab') { e.preventDefault(); $('#alarm-ack').focus(); } });

  // ---------- 결과 팝업 ----------
  async function openResult(id, error) {
    try {
      state.detail = await API.detail(id);
    } catch (e) { log(`결과 조회 실패: ${e.detail || e.message}`, 'fail'); return; }
    state.current = { ...state.current, ...state.detail.inspection };
    renderCurrent();
    drawResult(error);
    $('#result').hidden = false;
    document.body.classList.add('sheet-on');
    if (!state.alarms.length) $('#result-close').focus();
  }
  function drawResult(error) {
    UI.result($('#result-body'), state.detail, {
      confirmed: state.confirmed,
      error,
      onConfirm: (v) => { state.confirmed = v; drawResult(); },
      onSeize: async (detId) => {
        try { state.detail = await API.seize(state.detail.inspection.id, detId); drawResult(); }
        catch (e) { drawResult(e.detail || e.message); }
      },
      onDecision: async (action, confirmed) => {
        try {
          state.detail = await API.decision(state.detail.inspection.id, action, confirmed);
          state.current = { ...state.current, ...state.detail.inspection };
          drawResult();
          renderCurrent();
          log(`조치 완료 — ${state.detail.inspection.action}`);
        } catch (e) { drawResult(e.detail || e.message); }
      },
    });
  }
  function closeResult() { $('#result').hidden = true; document.body.classList.remove('sheet-on'); }
  $('#result-close').addEventListener('click', closeResult);
  $('#result').addEventListener('keydown', (e) => { if (e.key === 'Escape' && !state.alarms.length) closeResult(); });

  // ---------- 새로고침·다른 PC에서 열었을 때 진행 중이거나 조치 전인 검문 복구 ----------
  async function restore() {
    let rows;
    try { rows = await API.list({}); } catch (e) { return; }
    const r = rows.find((x) => x.status === '진행 중' || ((x.status === '완료' || x.status === '중단') && !x.action));
    if (!r || state.current) return;
    const d = await API.detail(r.id);
    const i = d.inspection;
    plateEl.value = i.plate;
    $('#vtype').value = i.vehicle_type || '세단';
    if (i.color) $('#color').value = i.color;
    $('#driver').value = i.driver_name || '';
    $('#purpose').value = i.affiliation || '';
    $('#chk-identity').checked = !!i.identity_ok;
    $('#chk-alight').checked = !!i.alighted_ok;
    beginInspection(i, d.playback);
    const zs = REF.zoneSummary(d);
    for (const [code, z] of Object.entries(zs)) {
      if (z.state !== 'pending') plan.set(code, z.state, z.failReason || '');
      if (z.captures.length) state.counted.add(code);
      if (z.okCaptures.length) state.scanned.add(code);
    }
    state.counts = {
      done: Object.values(zs).filter((z) => z.captures.length).length,
      fail: d.retrievals.filter((x) => !x.ok).length,
      ret: d.retrievals.filter((x) => x.ok).length,
    };
    updateTally();
    for (const robot of ['robot1', 'robot2']) {
      const p = [...d.robot_logs].reverse().find((l) => l.robot === robot && l.x != null);
      if (p) plan.robot(robot, p.x, p.y);
      const st = [...d.robot_logs].reverse().find((l) => l.robot === robot && l.state);
      if (st) setRobot(robot, st.state, st.zone ? (REF.zone(st.zone) || {}).name : null);
    }
    log(`화면 복구 — ${i.inspection_no} (${i.status})`);
    d.alerts.filter((a) => !a.acked_at).forEach((a) => state.alarms.push(a));
    if (state.alarms.length) showAlarm();
    if (i.status === '완료' || i.status === '중단') openResult(i.id);
  }

  // 시작 시 정차 상태 받아 오기
  API.checkpoint().then((c) => setStopped(c && c.stopped, false)).catch(() => {});
  validate();
  restore();
})();
