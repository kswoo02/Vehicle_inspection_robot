// 화면이 쓰는 단일 데이터 계층: 실제 서버(fetch + WS /ws). 로봇은 Isaac Sim 브리지가 서버에 붙는다.
// (예전 브라우저 데모 모드는 하부 수색용이라 뺐다)
(function () {
  const qs = new URLSearchParams(location.search);
  const BASE = (qs.get('server') || '').replace(/\/$/, ''); // 기본: 화면을 서빙한 서버와 같은 주소

  class ApiError extends Error {
    constructor(status, detail) { super(detail); this.status = status; this.detail = detail; }
  }

  // ---------- 실제 서버 ----------
  async function req(method, path, body) {
    let res;
    try {
      res = await fetch(BASE + path, {
        method,
        headers: body ? { 'Content-Type': 'application/json' } : {},
        body: body ? JSON.stringify(body) : undefined,
      });
    } catch (e) {
      throw new ApiError(0, '서버에 연결할 수 없습니다');
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new ApiError(res.status, data.detail || `요청 실패 (${res.status})`);
    return data;
  }

  const subs = new Set();
  const connSubs = new Set();
  let ws = null;
  function connect() {
    const url = (BASE || location.origin).replace(/^http/, 'ws') + '/ws';
    connSubs.forEach((cb) => cb('connecting'));
    ws = new WebSocket(url);
    ws.onopen = () => connSubs.forEach((cb) => cb('on'));
    ws.onmessage = (m) => {
      let msg; try { msg = JSON.parse(m.data); } catch (e) { return; }
      subs.forEach((cb) => cb(msg));
    };
    ws.onclose = () => { connSubs.forEach((cb) => cb('off')); setTimeout(connect, 2000); };
  }

  const real = {
    mode: 'server',
    history: (plate) => req('GET', `/api/vehicles/${encodeURIComponent(plate)}/history`),
    create: (body) => req('POST', '/api/inspections', body),
    start: (id, body) => req('POST', `/api/inspections/${id}/start`, body || {}),
    playback: (id, paused) => req('POST', `/api/inspections/${id}/playback`, { paused }),
    seize: (id, detectionId) => req('POST', `/api/inspections/${id}/seize`, { detection_id: detectionId }),
    decision: (id, action, confirmed) => req('POST', `/api/inspections/${id}/decision`, { action, unverified_confirmed: !!confirmed }),
    ack: (alertId) => req('POST', `/api/alerts/${alertId}/ack`),
    list: (f) => req('GET', '/api/inspections?' + new URLSearchParams(Object.entries(f || {}).filter(([, v]) => v))),
    detail: (id) => req('GET', `/api/inspections/${id}`),
    checkpoint: () => req('GET', '/api/checkpoint'),
    imageUrl: (path) => (path ? `${BASE}/${path}` : ''),
    subscribe(cb) { subs.add(cb); if (!ws) connect(); return () => subs.delete(cb); },
    onConn(cb) { connSubs.add(cb); },
  };

  window.API = real;
  window.ApiError = ApiError;
})();
