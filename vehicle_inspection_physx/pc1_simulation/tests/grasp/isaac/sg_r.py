import builtins, json
D = builtins.SG
rows = [dict(door=r.get('door'), spot=r.get('spot'), ok=r.get('success'), lifted=r.get('lifted_mm'), held=r.get('held_end'), why=r.get('why'), t=r.get('t_s'), err=str(r.get('err'))[-200:] if r.get('err') else None,
             tries=[dict(a=t_.get('action'), why=t_.get('why'), lift=t_.get('lifted_mm'), g=(t_.get('plan') or {}).get('grasp') if isinstance(t_.get('plan'), dict) else None) for t_ in r.get('tries', [])]) for r in D['rows']]
print('@@' + json.dumps(dict(done=D['done'], phase=D['phase'], err=D['err'], rows=rows, cloud=getattr(builtins, 'CM_CLOUD_N', None)), ensure_ascii=False, default=str))
