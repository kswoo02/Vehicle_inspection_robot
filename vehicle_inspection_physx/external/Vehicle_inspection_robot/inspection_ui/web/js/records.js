// 운행기록: 검색 → 목록 → 상세(읽기 전용 결과 + 알림 타임라인 + 로봇 운행 기록)
(function () {
  const $ = (s) => document.querySelector(s);
  const conn = $('#conn');
  API.onConn((s) => {
    conn.dataset.state = s;
    conn.textContent = { on: '서버 연결됨', off: '서버 연결 끊김', connecting: '연결 중' }[s] || s;
  });
  API.subscribe(() => {}); // 연결 상태 표시용

  const filters = () => ({ plate: $('#q-plate').value.trim(), from: $('#q-from').value, to: $('#q-to').value, grade: $('#q-grade').value });

  async function search() {
    const box = $('#rec-list');
    try {
      const rows = await API.list(filters());
      $('#rec-count').textContent = `${rows.length}건`;
      if (!rows.length) {
        box.innerHTML = '<div class="rec-empty">조건에 맞는 검문이 없습니다. 조건을 줄이거나 메인 화면에서 검문을 진행하세요.</div>';
        return;
      }
      box.innerHTML = `<table class="tbl rec-table">
        <thead><tr><th>검문 번호</th><th>시각</th><th>차량번호</th><th>차종</th><th>등급</th><th>조치</th><th>소요 시간</th></tr></thead>
        <tbody>${rows.map((r) => `<tr tabindex="0" data-id="${r.id}">
          <td>${UI.esc(r.inspection_no)}</td><td>${UI.esc(UI.ymdhm(r.started_at || r.created_at))}</td>
          <td>${UI.plate(r.plate, true)}</td><td>${UI.esc(r.vehicle_type)}</td>
          <td>${UI.badge(r.grade)}</td>
          <td>${UI.esc(r.action || (r.status === '준비' || r.status === '진행 중' ? r.status : '조치 전'))}${r.status === '중단' ? ' <small>(중단)</small>' : ''}</td>
          <td>${UI.dur(r.duration_s)}</td></tr>`).join('')}</tbody></table>`;
      box.querySelectorAll('tr[data-id]').forEach((tr) => {
        tr.addEventListener('click', () => open(Number(tr.dataset.id)));
        tr.addEventListener('keydown', (e) => { if (e.key === 'Enter') open(Number(tr.dataset.id)); });
      });
    } catch (e) {
      box.innerHTML = `<div class="rec-empty form-error">목록을 불러오지 못했습니다: ${UI.esc(e.detail || e.message)}</div>`;
    }
  }

  let current = null;
  async function open(id) {
    try { current = await API.detail(id); } catch (e) { alert(`상세 조회 실패: ${e.detail || e.message}`); return; }
    UI.result($('#detail-body'), current, { readonly: true });
    const al = current.alerts;
    $('#detail-alerts').innerHTML = al.length
      ? `<ol class="timeline">${al.map((a) => `<li><time>${UI.hms(a.created_at)}</time><span class="tl-kind">${UI.esc(a.kind)}</span>
          <span>${UI.esc(a.message)}</span><small>${a.acked_at ? `확인 ${UI.hms(a.acked_at)}` : '미확인'}</small></li>`).join('')}</ol>`
      : '<p class="muted">발생한 알림이 없습니다.</p>';
    drawLogs();
    $('#detail').hidden = false;
    document.body.classList.add('sheet-on');
    $('#detail-close').focus();
  }
  function drawLogs() {
    if (!current) return;
    const withPose = $('#show-pose').checked;
    const rows = current.robot_logs.filter((l) => withPose || l.event !== 'pose');
    const num = (v) => (v == null ? '' : Number(v).toFixed(2));
    $('#detail-logs').innerHTML = rows.length
      ? `<table class="tbl"><thead><tr><th>시각</th><th>로봇</th><th>상태</th><th>구역</th><th>이벤트</th><th>x</th><th>y</th><th>yaw</th></tr></thead><tbody>
        ${rows.map((l) => `<tr><td>${UI.hms(l.at)}</td><td>${l.robot === 'robot1' ? 'Stretch' : 'Lynx'}</td><td>${UI.esc(l.state || '')}</td>
          <td>${UI.esc(l.zone ? (REF.zone(l.zone) || {}).name || l.zone : '')}</td><td>${UI.esc(l.event === 'pose' ? '위치' : l.event)}</td>
          <td>${num(l.x)}</td><td>${num(l.y)}</td><td>${l.yaw == null ? '' : Math.round(l.yaw)}</td></tr>`).join('')}</tbody></table>`
      : '<p class="muted" style="padding:10px">운행 기록이 없습니다.</p>';
  }
  $('#show-pose').addEventListener('change', drawLogs);
  const close = () => { $('#detail').hidden = true; document.body.classList.remove('sheet-on'); };
  $('#detail-close').addEventListener('click', close);
  $('#detail').addEventListener('keydown', (e) => { if (e.key === 'Escape') close(); });

  $('#search').addEventListener('submit', (e) => { e.preventDefault(); search(); });
  $('#q-clear').addEventListener('click', () => { $('#search').reset(); search(); });
  search();
})();
