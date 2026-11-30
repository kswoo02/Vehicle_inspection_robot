// 기준 데이터: 실내 좌석 4곳과 물품. 서버 app/seed.py와 같은 값을 유지할 것.
// 현재 Isaac Sim 에 구현된 범위: 실내 물품 회수(생수). 하부·외관·트렁크는 구현되지 않아 뺐다.
(function () {
  const ZONES = [
    { code: 'IN-LF', seq: 1, name: '운전석 (좌측 앞좌석)', side: 'L', offset_in: 1, offset_out: 1 },
    { code: 'IN-LR', seq: 2, name: '좌측 뒷좌석', side: 'L', offset_in: 2, offset_out: 2 },
    { code: 'IN-RF', seq: 3, name: '조수석 (우측 앞좌석)', side: 'R', offset_in: 3, offset_out: 3 },
    { code: 'IN-RR', seq: 4, name: '우측 뒷좌석', side: 'R', offset_in: 4, offset_out: 4 },
  ];

  const ITEMS = [
    { name: '생수', grade: '정상', retrievable: true },
    { name: '휴지 뭉치', grade: '정상', retrievable: false },
    { name: '썬연료', grade: '위험', retrievable: true },
    { name: '도검류', grade: '위험', retrievable: true },
    { name: '위치추적기', grade: '위험', retrievable: true },
    { name: '도청장치', grade: '위험', retrievable: true },
    { name: '테이프 붙은 도검류', grade: '위험', retrievable: true },
  ];

  const GRADE_RANK = { '정상': 0, '위험': 1 };

  // 평면도의 좌석 칸 (차량 기준 좌표, m: 차 중심 원점, x 오른쪽, y 차량 앞쪽). 표시용 대략값.
  const SEATS = {
    'IN-LF': { x1: -0.80, y1: 0.75, x2: -0.10, y2: -0.15 },
    'IN-LR': { x1: -0.80, y1: -0.30, x2: -0.10, y2: -1.20 },
    'IN-RF': { x1: 0.10, y1: 0.75, x2: 0.80, y2: -0.15 },
    'IN-RR': { x1: 0.10, y1: -0.30, x2: 0.80, y2: -1.20 },
  };

  // 구역별 결과 요약. 촬영 실패 구역은 절대 정상으로 보지 않는다(BR-14).
  function zoneSummary(d) {
    const out = {};
    const finished = d.inspection.status === '중단' || d.inspection.status === '완료';
    for (const z of ZONES) {
      const caps = d.captures.filter((c) => c.zone === z.code);
      const okCaps = caps.filter((c) => c.ok);
      const dets = d.detections.filter((x) => x.zone === z.code);
      let state;
      if (okCaps.length) state = dets.some((x) => x.grade === '위험') ? 'danger' : 'ok';
      else if (caps.length) state = 'fail';
      else state = finished ? 'skip' : 'pending';
      out[z.code] = { zone: z, state, captures: caps, okCaptures: okCaps, detections: dets,
        failReason: !okCaps.length && caps.length ? caps[caps.length - 1].reason : null };
    }
    return out;
  }

  // 조치 버튼 규칙. 서버 app/rules.py와 같은 결과·문구.
  function rules(d, confirmed) {
    const insp = d.inspection;
    const finished = insp.status === '완료' || insp.status === '중단';
    const zs = zoneSummary(d);
    const unverified = Object.values(zs).filter((s) => s.state === 'fail' || s.state === 'skip');
    const danger = d.detections.filter((x) => x.grade === '위험');
    const unseized = danger.filter((x) => !d.seizures.some((s) => s.detection_id === x.id));
    const r = { unverified, danger, unseized, pass: { ok: false, reason: '' }, block: { ok: false, reason: '' } };
    if (insp.action) {
      r.pass.reason = r.block.reason = `조치 완료: ${insp.action}`;
      return r;
    }
    if (!finished) {
      r.pass.reason = r.block.reason = '검사가 끝나야 조치할 수 있습니다';
      return r;
    }
    if (insp.grade === '위험') r.pass.reason = '위험 판정은 차단만 할 수 있습니다';
    else if (unverified.length && !confirmed) r.pass.reason = `확인하지 못한 구간 ${unverified.length}곳을 직접 확인해야 통과할 수 있습니다`;
    else r.pass.ok = true;
    if (unseized.length) r.block.reason = `위험 물품 ${unseized.length}건을 압류 완료해야 차단할 수 있습니다`;
    else if (insp.grade === '위험' || insp.status === '중단') r.block.ok = true;
    else r.block.reason = '정상 판정은 통과만 할 수 있습니다';
    return r;
  }

  window.REF = {
    ZONES,
    ITEMS,
    GRADE_RANK,
    SEATS,
    zoneSummary,
    rules,
    zone: (code) => ZONES.find((z) => z.code === code),
    item: (name) => ITEMS.find((i) => i.name === name),
    maxGrade: (grades) => grades.reduce((a, g) => (GRADE_RANK[g] > GRADE_RANK[a] ? g : a), '정상'),
  };
})();
