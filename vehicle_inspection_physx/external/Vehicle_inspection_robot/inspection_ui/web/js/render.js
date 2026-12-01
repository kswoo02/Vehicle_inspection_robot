// 두 화면이 함께 쓰는 그리기 함수: 등급 배지, 번호판, 차량 평면도(실내 좌석 4곳 + 로봇 위치), 결과 보기
(function () {
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const clock = (d = new Date()) => d.toTimeString().slice(0, 8);
  const hms = (t) => (t ? String(t).slice(11, 19) : '-');
  const ymdhm = (t) => (t ? String(t).slice(0, 16) : '-');
  const dur = (s) => {
    if (s == null) return '-';
    s = Math.round(s);
    return s >= 60 ? `${Math.floor(s / 60)}분 ${s % 60}초` : `${s}초`;
  };
  const secsBetween = (a, b) => (a && b ? (new Date(b.replace(' ', 'T')) - new Date(a.replace(' ', 'T'))) / 1000 : null);
  const GCLS = { '정상': 'ok', '위험': 'danger' };
  const badge = (g, big) => (g ? `<span class="badge badge-${GCLS[g]}${big ? ' badge-big' : ''}">${esc(g)}</span>` : '<span class="badge badge-none">판정 전</span>');
  const plate = (p, small) => `<span class="plate${small ? ' plate-sm' : ''}">${esc(p)}</span>`;

  // ---------- 차량 평면도 ----------
  // 위에서 본 차량(앞이 위쪽). 차체 약 1.9×4.7m. 로봇이 차 옆 2~4 m 에 서므로 ±5 m 까지 보이게.
  // 축척: 가로 11%/m, 세로 8.8%/m (평면도 4:5 비율에서 같은 비율로 보이도록, 차 옆 ±4.5 m 까지)
  const SX = 11, SY = 8.8;
  const CAR_W = 1.9, CAR_L = 4.7;
  const pctX = (x) => 50 + x * SX;
  const pctY = (y) => 50 - y * SY;
  const toPct = (x, y) => ({ left: Math.max(3, Math.min(97, pctX(x))), top: Math.max(3, Math.min(97, pctY(y))) });

  const CAR_SVG = `
  <svg class="car" viewBox="0 0 200 400" preserveAspectRatio="none" aria-hidden="true">
    <rect x="-6" y="52" width="24" height="58" rx="5" class="car-wheel"/><rect x="182" y="52" width="24" height="58" rx="5" class="car-wheel"/>
    <rect x="-6" y="290" width="24" height="58" rx="5" class="car-wheel"/><rect x="182" y="290" width="24" height="58" rx="5" class="car-wheel"/>
    <path d="M40 20 Q100 0 160 20 L178 70 L182 330 Q180 380 150 392 L50 392 Q20 380 18 330 L22 70 Z" class="car-body"/>
    <path d="M44 92 Q100 74 156 92 L150 130 Q100 120 50 130 Z" class="car-glass"/>
    <path d="M50 300 Q100 310 150 300 L154 330 Q100 342 46 330 Z" class="car-glass"/>
  </svg>`;

  function buildPlan(el) {
    const seat = (z) => {
      const b = REF.SEATS[z.code];
      const left = pctX(Math.min(b.x1, b.x2)), top = pctY(Math.max(b.y1, b.y2));
      const w = Math.abs(b.x2 - b.x1) * SX, h = Math.abs(b.y2 - b.y1) * SY;
      return `<div class="zband zseatbox" data-zone="${z.code}" data-state="pending" role="listitem" tabindex="0"
        style="left:${left}%;top:${top}%;width:${w}%;height:${h}%" aria-label="${esc(z.name)}: 대기" title="${esc(z.name)}">
        <span class="zband-label">${z.seq}</span><span class="zicon" aria-hidden="true"></span></div>`;
    };
    const carStyle = `left:${pctX(-CAR_W / 2)}%;top:${pctY(CAR_L / 2)}%;width:${CAR_W * SX}%;height:${CAR_L * SY}%`;
    el.innerHTML = `
      <div class="car-box" style="${carStyle}">${CAR_SVG}</div>
      <span class="plan-front" style="top:${pctY(CAR_L / 2) - 4}%" aria-hidden="true">차량 앞</span>
      ${REF.ZONES.map(seat).join('')}
      <div class="rmark rmark-1" id="rmark-1" aria-hidden="true" hidden>1</div>
      <div class="rmark rmark-2" id="rmark-2" aria-hidden="true" hidden>2</div>
    `;
    const STATE_KO = { pending: '대기', active: '탐색 중', ok: '탐색 완료', danger: '위험 물품', fail: '촬영 실패', skip: '미검사' };
    const api = {
      set(code, state, note) {
        const c = el.querySelector(`[data-zone="${code}"]`);
        if (!c) return;
        c.dataset.state = state;
        const z = REF.zone(code);
        c.setAttribute('aria-label', `${z.name}: ${STATE_KO[state]}${note ? ' — ' + note : ''}`);
        c.title = `${z.name} — ${STATE_KO[state]}${note ? '\n' + note : ''}`;
      },
      get: (code) => (el.querySelector(`[data-zone="${code}"]`) || {}).dataset?.state,
      reset() {
        REF.ZONES.forEach((z) => api.set(z.code, 'pending'));
        el.querySelectorAll('.rmark').forEach((m) => { m.hidden = true; });   // 위치는 Isaac 에서 받은 값만 표시
      },
      robot(robot, x, y) {
        const m = el.querySelector(robot === 'robot1' ? '#rmark-1' : '#rmark-2');
        m.hidden = false;
        const p = toPct(x, y);
        m.style.left = p.left + '%';
        m.style.top = p.top + '%';
      },
    };
    api.reset();
    return api;
  }

  // ---------- 결과 보기 (결과 팝업과 운행기록 상세가 함께 씀) ----------
  // opts: { readonly, confirmed, onSeize(detId), onDecision(action, confirmed), onConfirm(bool), error }
  function result(container, d, opts = {}) {
    const insp = d.inspection;
    const zs = REF.zoneSummary(d);
    const rule = REF.rules(d, !!opts.confirmed);
    const retrOf = (det) => [...d.retrievals].reverse().find((r) => r.detection_id === det.id);
    const seizOf = (det) => d.seizures.find((s) => s.detection_id === det.id);

    // 먼저 확인할 것: 위험 → 촬영 실패 → 회수 실패 → 미검사
    const top = [];
    rule.danger.forEach((x) => {
      const r = retrOf(x);
      top.push(['danger', '위험', `${x.zone_name} — ${x.item}`, r ? (r.ok ? '로봇 회수 완료. 바구니 물품과 대조 후 압류 완료' : `회수 실패(${r.reason})`) : '회수 기록 없음. 근무자 직접 압류']);
    });
    Object.values(zs).filter((s) => s.state === 'fail').forEach((s) => top.push(['fail', '촬영 실패', s.zone.name, s.failReason || '사유 없음']));
    rule.danger.forEach((x) => {
      const r = retrOf(x);
      if (r && !r.ok) top.push(['fail', '회수 실패', `${x.zone_name} — ${x.item}`, `${r.reason}. 표시된 위치에서 근무자 직접 압류`]);
    });
    const skipped = Object.values(zs).filter((s) => s.state === 'skip');
    if (skipped.length) top.push(['skip', '미검사', `${skipped.length}개 구간`, skipped.map((s) => s.zone.name).join(', ')]);

    const failN = Object.values(zs).filter((s) => s.state === 'fail').length;
    const retFailN = d.retrievals.filter((r) => !r.ok).length;
    const retOkN = d.retrievals.filter((r) => r.ok).length;
    const normals = d.detections.filter((x) => x.grade === '정상');

    const halted = insp.status === '중단' && insp.grade !== '위험';
    const summaryLine = halted
      ? `검사 중단: ${insp.abort_reason || ''} — 미검사 ${skipped.length}구간, 재검사 여부를 결정하세요`
      : insp.grade === '위험'
        ? `위험: ${rule.danger.map((x) => `${x.zone_name}(${x.item})`).join(', ')}, 회수 ${retOkN}건`
        : insp.grade === '정상'
          ? `실내 물품 ${normals.length}건 발견 · 바구니 회수 ${retOkN}건${retFailN ? ` · 회수 실패 ${retFailN}건` : ''}${skipped.length ? ` · 미검사 ${skipped.length}곳` : ''}`
          : '검사가 아직 끝나지 않았습니다';

    const STATE_KO = { ok: '탐색 완료', danger: '위험', fail: '촬영 실패', skip: '미검사', pending: '대기' };
    const tiles = REF.ZONES.map((z) => {
      const s = zs[z.code];
      let media;
      if (s.okCaptures.length) {
        let scanNo = 0;
        media = `<div class="shots">${s.okCaptures.map((c) => {
          const dets = d.detections.filter((x) => x.capture_id === c.id);
          const boxes = dets.filter((x) => x.box).map((x) => {
            const [x1, y1, x2, y2] = x.box;
            return `<div class="dbox dbox-${GCLS[x.grade]}" style="left:${x1 * 100}%;top:${y1 * 100}%;width:${(x2 - x1) * 100}%;height:${(y2 - y1) * 100}%">
              <span>${esc(x.item)}${x.confidence != null ? ` ${Math.round(x.confidence * 100)}%` : ''}</span></div>`;
          }).join('');
          const label = c.kind === '확인 촬영' ? '잡은 직후' : `탐색 ${++scanNo}`;
          return `<figure class="shot${c.kind === '확인 촬영' ? ' shot-confirm' : ''}"><img src="${esc(API.imageUrl(c.image))}" alt="${esc(z.name)} ${label}" loading="lazy">${boxes}
            <figcaption>${label} · ${hms(c.at)}</figcaption></figure>`;
        }).join('')}</div>`;
      } else if (s.state === 'fail') {
        media = `<div class="shot shot-fail"><b>촬영 실패</b><span>${esc(s.failReason || '')}</span></div>`;
      } else {
        media = `<div class="shot shot-skip"><b>미검사</b><span>근무자가 직접 확인하세요</span></div>`;
      }
      return `<article class="tile tile-${s.state}">
        <header><span class="zseq">${z.seq}</span><h4>${esc(z.name)}</h4><span class="tile-state">${STATE_KO[s.state]}</span></header>
        ${media}
      </article>`;
    }).join('');

    const dangerRows = rule.danger.map((x) => {
      const r = retrOf(x);
      const s = seizOf(x);
      const rtxt = r ? (r.ok ? '로봇 회수' : `회수 실패 · ${r.reason}`) : '회수 기록 없음';
      let act;
      if (s) act = `<span class="done-mark">압류 완료 <small>${esc(s.method)} · ${hms(s.at)}</small></span>`;
      else if (opts.readonly || insp.action) act = '<span class="muted">압류 안 됨</span>';
      else act = `<button class="btn btn-small" data-seize="${x.id}">${r && r.ok ? '압류 완료' : '직접 압류'}</button>`;
      return `<tr><td>${esc(x.item)}</td><td>${esc(x.zone_name)}</td><td class="${r && !r.ok ? 'txt-fail' : ''}">${esc(rtxt)}</td><td>${act}</td></tr>`;
    }).join('');

    const decided = !!insp.action;
    const footer = opts.readonly
      ? `<div class="decided">${decided ? `조치: <b>${esc(insp.action)}</b> <small>${esc(insp.decided_at || '')}</small>` : '조치 전'}</div>`
      : decided
        ? `<div class="decided">조치 완료: <b>${esc(insp.action)}</b> <small>${esc(insp.decided_at || '')}</small></div>`
        : `${rule.unverified.length && insp.grade !== '위험' ? `<label class="check confirm"><input type="checkbox" id="confirm-unverified" ${opts.confirmed ? 'checked' : ''}>
              <span>확인하지 못한 구간 ${rule.unverified.length}곳을 근무자가 직접 확인했습니다</span></label>` : ''}
           <div class="decide-row">
             <div class="decide">
               <button class="btn btn-pass" data-decide="통과" ${rule.pass.ok ? '' : 'disabled'}>통과</button>
               <small>${esc(rule.pass.ok ? '' : rule.pass.reason)}</small>
             </div>
             <div class="decide">
               <button class="btn btn-block" data-decide="차단" ${rule.block.ok ? '' : 'disabled'}>차단·보고</button>
               <small>${esc(rule.block.ok ? '' : rule.block.reason)}</small>
             </div>
           </div>
           ${opts.error ? `<p class="form-error" role="alert">${esc(opts.error)}</p>` : ''}`;

    container.innerHTML = `
      <section class="res-head res-${halted ? 'none' : GCLS[insp.grade] || 'none'}">
        <div class="res-grade">${halted ? '<span class="badge badge-none badge-big">중단</span>' : badge(insp.grade, true)}</div>
        <div class="res-id">
          <h2 id="result-title">${esc(summaryLine)}</h2>
          <p>${plate(insp.plate, true)} <span>${esc(insp.vehicle_type || '')} ${esc(insp.color || '')}</span>
             <span>${esc(insp.inspection_no)}</span>
             <span>${esc(ymdhm(insp.started_at))} 시작 · 소요 ${dur(secsBetween(insp.started_at, insp.ended_at))}</span></p>
          <p class="res-status">${halted ? `<span>감지 등급 ${badge(insp.grade)}</span>` : ''}${insp.status === '중단' ? `<b class="txt-danger">검사 중단</b> — ${esc(insp.abort_reason || '')}` : esc(insp.status)}
             ${insp.precise_mode ? '<span class="tag-precise">정밀 검사</span>' : ''}
             ${failN ? `<span class="tag-fail">촬영 실패 ${failN}구간</span>` : ''}
             ${retFailN ? `<span class="tag-fail">회수 실패 ${retFailN}건</span>` : ''}</p>
        </div>
      </section>

      ${top.length ? `<section class="res-block">
        <h3>먼저 확인할 것</h3>
        <ul class="attention">${top.map(([k, t, w, why]) => `<li class="at-${k}"><b>${esc(t)}</b><span>${esc(w)}</span><small>${esc(why)}</small></li>`).join('')}</ul>
      </section>` : ''}

      ${rule.danger.length ? `<section class="res-block">
        <h3>회수·압류 <small>로봇 2 바구니의 물품과 대조한 뒤 압류 완료를 누르세요</small></h3>
        <table class="tbl"><thead><tr><th>물품</th><th>구간</th><th>회수</th><th>압류</th></tr></thead><tbody>${dangerRows}</tbody></table>
      </section>` : ''}

      ${normals.length ? `<section class="res-block">
        <h3>실내 물품 회수 <small>손목 카메라(YOLO)로 찾은 물품과 Lynx 바구니 회수 결과</small></h3>
        <table class="tbl"><thead><tr><th>물품</th><th>좌석</th><th>발견</th><th>신뢰도</th><th>회수</th></tr></thead><tbody>
        ${normals.map((x) => { const r = retrOf(x); return `<tr><td>${esc(x.item)}</td><td>${esc(x.zone_name)}</td><td>${hms(x.at)}</td>
          <td>${x.confidence != null ? Math.round(x.confidence * 100) + '%' : '-'}</td>
          <td class="${r && !r.ok ? 'txt-fail' : ''}">${r ? (r.ok ? '바구니에 넣음' : `실패 · ${esc(r.reason)}`) : '기록 없음'}</td></tr>`; }).join('')}
        </tbody></table>
      </section>` : ''}

      <section class="res-block">
        <h3>좌석별 이미지 <small>손목 카메라 (빨간색 = YOLO 생수 마스크)</small></h3>
        <div class="tiles">${tiles}</div>
      </section>

      <footer class="res-foot">${footer}</footer>
    `;

    if (!opts.readonly) {
      container.querySelectorAll('[data-seize]').forEach((b) => b.addEventListener('click', () => { b.disabled = true; opts.onSeize && opts.onSeize(Number(b.dataset.seize)); }));
      container.querySelectorAll('[data-decide]').forEach((b) => b.addEventListener('click', () => opts.onDecision && opts.onDecision(b.dataset.decide, !!opts.confirmed)));
      const cf = container.querySelector('#confirm-unverified');
      if (cf) cf.addEventListener('change', () => opts.onConfirm && opts.onConfirm(cf.checked));
    }
  }

  window.UI = { clock, esc, hms, ymdhm, dur, secsBetween, badge, plate, buildPlan, result, GCLS };

  // [수정] 사진 크게 보기: 결과·기록의 촬영 사진(.shot img)이나 라이다 화면을 더블클릭하면 화면 가득 원본 크기로.
  //        감지 상자(dbox)도 같이 보이고, 클릭·Esc 로 닫음. '원본 열기' 는 새 탭에서 사진 파일을 바로 연다.
  function openZoom(img) {
    const fig = img.closest('.shot');
    const box = document.createElement('div');
    box.className = 'zoom';
    box.setAttribute('role', 'dialog');
    box.setAttribute('aria-modal', 'true');
    box.setAttribute('aria-label', '사진 크게 보기');
    const boxes = fig ? [...fig.querySelectorAll('.dbox')].map((b) => b.outerHTML).join('') : '';
    const cap = fig && fig.querySelector('figcaption') ? fig.querySelector('figcaption').textContent : (img.alt || '');
    box.innerHTML = `<div class="zoom-inner"><div class="zoom-pic"><img src="${esc(img.src)}" alt="${esc(img.alt || '')}">${boxes}</div>
      <div class="zoom-bar"><span>${esc(cap)}</span><a href="${esc(img.src)}" target="_blank" rel="noopener">원본 열기</a>
      <button type="button" class="zoom-close">닫기 (Esc)</button></div></div>`;
    const close = () => { box.remove(); document.removeEventListener('keydown', onKey); };
    const onKey = (e) => { if (e.key === 'Escape') close(); };
    box.addEventListener('click', (e) => { if (!e.target.closest('a')) close(); });
    document.addEventListener('keydown', onKey);
    document.body.appendChild(box);
    box.querySelector('.zoom-close').focus();
  }
  document.addEventListener('dblclick', (e) => {
    const img = e.target.closest('.shot img, .shot .dbox, #lidar-view');
    if (!img) return;
    const target = img.tagName === 'IMG' ? img : img.closest('.shot').querySelector('img');
    if (target && target.src) openZoom(target);
  });
  // [원본] (없음)
})();
