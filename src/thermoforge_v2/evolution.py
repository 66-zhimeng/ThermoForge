"""Durable multi-round research: five branches, reviews, selected ancestry.

All selection reads development feedback only. Campaign budgets include review
and summaries; a round that cannot finish reviews cannot silently evolve.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from .evidence_projection import safe_feedback

FACETS = ('精度与区间偏差', '物理边界与安全', '数据与可辨识性', '实现与数值稳定性', '实验设计与新方向')
TERMINAL = {'completed', 'budget_exhausted', 'failed', 'cancelled', 'needs_input'}


def job_summary(job):
    feedback = safe_feedback(job.get('result') or {})
    d = feedback.get('diagnostics') or {}
    boundary = (d.get('train') or {}).get('boundary_summary') or {}
    return {'id': job['id'], 'track_id': job['track_id'], 'status': job['status'],
            'model': feedback.get('model'), 'metrics': feedback.get('metrics', {}),
            'error': feedback.get('error'), 'repair_comparison': feedback.get('repair_comparison'),
            'failed_cases': boundary.get('failed_case_count'),
            'unknown_cases': boundary.get('unknown_case_count'),
            'parent_job_ids': job.get('parent_job_ids', []),
            'certified': False}


def select_parents(jobs, reviews, keep=3):
    """Preserve metric champion, safer alternative and a distinct voted model."""
    eligible = [j for j in jobs if j['status'] == 'completed' and
                isinstance(j['metrics'].get('RMSE'), (int, float)) and math.isfinite(j['metrics']['RMSE'])]
    votes = {j['id']: sum(j['id'] in r.get('preferred_jobs', []) for r in reviews) for j in eligible}
    ordered = sorted(eligible, key=lambda j:j['metrics']['RMSE'])[:1]
    ordered += sorted(eligible, key=lambda j:(j['failed_cases'] if j['failed_cases'] is not None else 10**9,
                                            j['unknown_cases'] if j['unknown_cases'] is not None else 10**9,
                                            j['metrics']['RMSE']))[:1]
    ordered += sorted(eligible, key=lambda j:(-votes[j['id']],j['metrics']['RMSE']))
    selected, identities = [], set()
    for j in ordered:
        model = j.get('model') or {}
        identity = json.dumps([model.get('content_hash'),model.get('spec')], sort_keys=True)
        if identity not in identities:
            selected.append(j['id']); identities.add(identity)
        if len(selected) == keep:
            break
    return selected


def historical_parents(rounds, keep=3):
    """Select across all archived rounds, not merely the latest generation."""
    jobs=[j for r in rounds for j in r.get('archive',{}).get('jobs',[])]
    reviews=[v for r in rounds for v in r.get('archive',{}).get('reviews',[])]
    selected=select_parents(jobs,reviews,keep)
    owners={j['id']:r['run_id'] for r in rounds for j in r.get('archive',{}).get('jobs',[])}
    return [{'run_id':owners[jid],'job_id':jid} for jid in selected]


class CampaignStore:
    def __init__(self, root):
        self.root = Path(root) / 'campaigns'
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / 'campaigns.sqlite3'
        with sqlite3.connect(self.path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS campaigns(id TEXT PRIMARY KEY, request_key TEXT UNIQUE, request_hash TEXT, data TEXT)')

    def list(self):
        with sqlite3.connect(self.path) as db:
            return [json.loads(r[0]) for r in db.execute('SELECT data FROM campaigns ORDER BY rowid DESC')]

    def get(self, identity):
        with sqlite3.connect(self.path) as db:
            row = db.execute('SELECT data FROM campaigns WHERE id=?', (identity,)).fetchone()
        if not row:
            raise ValueError('研发计划不存在')
        return json.loads(row[0])

    def create(self, request, key):
        if not isinstance(key, str) or not 1 <= len(key) <= 200:
            raise ValueError('必须提供幂等键')
        digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        with sqlite3.connect(self.path) as db:
            db.execute('BEGIN IMMEDIATE')
            old = db.execute('SELECT request_hash,data FROM campaigns WHERE request_key=?', (key,)).fetchone()
            if old:
                if old[0] != digest:
                    raise ValueError('幂等键已用于不同研发计划')
                return json.loads(old[1])
            doc = {'id':'CAMPAIGN-'+uuid.uuid4().hex[:16], 'status':'running', 'created_at':time.time(),
                   'request':request, 'rounds':[], 'tokens_used':0, 'error':None}
            db.execute('INSERT INTO campaigns VALUES(?,?,?,?)', (doc['id'],key,digest,json.dumps(doc)))
        return doc

    def save(self, doc):
        with sqlite3.connect(self.path) as db:
            db.execute('UPDATE campaigns SET data=? WHERE id=?', (json.dumps(doc, ensure_ascii=False),doc['id']))
        path = self.root / (doc['id']+'.json')
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(doc, ensure_ascii=False, indent=2),encoding='utf-8')
        temp.replace(path)


class CampaignManager:
    def __init__(self, service):
        self.service = service
        self.store = CampaignStore(service.store.root)
        self.lock = threading.RLock()
        self.closed = False

    def create(self, base_run_id, name, max_rounds=3, total_tokens=10000000,
               round_tokens=3000000, keep=3, idempotency_key=None, unlimited_tokens=False):
        if not isinstance(name,str) or not name.strip() or len(name)>200:
            raise ValueError('请输入计划名称')
        for value, lo, hi in [(max_rounds,1,20),(total_tokens,100000,100000000),(round_tokens,100000,100000000),(keep,2,3)]:
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError('轮数、预算或保留数量超出范围')
        if round_tokens > total_tokens:
            raise ValueError('每轮预算不能超过总预算')
        if type(unlimited_tokens) is not bool: raise ValueError('unlimited_tokens必须是布尔值')
        base = self.service.store.get_run(base_run_id)
        if base['config'].get('round_campaign_id'):
            raise ValueError('请选择普通研究作为计划模板')
        request = dict(base_run_id=base_run_id,name=name.strip(),max_rounds=max_rounds,total_tokens=total_tokens,
                       round_tokens=round_tokens,keep=keep,unlimited_tokens=unlimited_tokens,base_config=base['config'],
                       protocol_fingerprint=base['protocol']['fingerprint'])
        with self.lock:
            doc = self.store.create(request,idempotency_key)
            self.store.save(doc)
        return doc

    def control(self, campaign_id, action):
        with self.lock:
            d=self.store.get(campaign_id)
            if action not in {'pause','resume','cancel'}:
                raise ValueError('未知计划操作')
            if d['status'] in {'completed','cancelled','budget_exhausted'}:
                raise ValueError('计划已结束，不能恢复或修改')
            if d['rounds']:
                rid=d['rounds'][-1]['run_id']; state=self.service.store.get_run(rid)['status']
                if action=='pause' and state in {'running','queued'}: self.service.control(rid,'pause')
                if action=='cancel' and state not in TERMINAL: self.service.control(rid,'cancel')
                if action=='resume' and state in {'paused','interrupted','needs_input'}: self.service.control(rid,'resume')
            d['status']={'pause':'paused','resume':'running','cancel':'cancelled'}[action]
            d['error']=None; self.store.save(d); return d

    async def watch(self):
        while not self.closed:
            try:
                await asyncio.to_thread(self.tick)
            except Exception:
                pass  # Per-campaign errors are persisted below; loop stays available.
            await asyncio.sleep(2)

    def tick(self):
        with self.lock:
            for d in self.store.list():
                if d['status']!='running': continue
                try:
                    self.advance(d)
                except Exception as exc:
                    d['status']='needs_input';d['error']=str(exc)[:2000];self.store.save(d)

    def advance(self, d):
        cfg=d['request']
        d['tokens_used']=sum(self.service.store.get_run(r['run_id'])['tokens_used'] for r in d['rounds'])
        if d['rounds']:
            r=d['rounds'][-1]; run=self.service.store.get_run(r['run_id'])
            if run['status'] not in TERMINAL:
                r['status']=run['status']; self.store.save(d); return
            if 'archive' not in r:
                jobs=self.service.store.records(run['run_id'],'jobs')
                summaries=[job_summary(j) for j in jobs]
                proposals=self.service.store.records(run['run_id'],'proposals')
                for j in summaries:
                    p=next((p for p in proposals if p['id']==next(x for x in jobs if x['id']==j['id']).get('proposal_id')), {})
                    j['parent_job_ids']=p.get('parent_job_ids',[])
                reviews=self.service.store.records(run['run_id'],'round_reviews')
                selected=select_parents(summaries,reviews,cfg['keep'])
                tracks=self.service.store.list_tracks(run['run_id'])
                from .evidence_projection import project_record
                r.update(status='archived', archive={'jobs':summaries,'reviews':reviews,'selected_jobs':selected,
                    'best_and_last':[{ 'track_id':t['track_id'],
                        'last_job':next((j['id'] for j in reversed(summaries) if j['track_id']==t['track_id']),None),
                        'best_job':next(iter(sorted([j['id'] for j in summaries if j['track_id']==t['track_id'] and
                            j['status']=='completed' and isinstance(j['metrics'].get('RMSE'),(int,float))],
                            key=lambda jid:next(j for j in summaries if j['id']==jid)['metrics']['RMSE'])),None)}
                        for t in tracks if t['role']=='candidate'],
                    'proposals':[project_record('proposals',p) for p in proposals],
                    'findings':[project_record('findings',p) for p in self.service.store.records(run['run_id'],'findings')],
                    'sources':[project_record('sources',p) for p in self.service.store.records(run['run_id'],'sources')],
                    'tracks':[{'track_id':t['track_id'],'tokens':(t.get('usage') or {}).get('total',{}).get('totalTokens'),
                               'stop_reason':t.get('stop_reason'),'status':t['status']} for t in tracks],
                    'tokens_used':run['tokens_used'], 'closed_at':time.time(),
                    'review_complete':len({v['track_id'] for v in reviews})==5,
                    'selection_note':'Development search only; unsafe/unknown selections are research parents, never deployment approval.'})
                self.store.save(d)
            d['historical_parents']=historical_parents(d['rounds'],cfg['keep'])
            if len(d['rounds'])>=cfg['max_rounds']:
                d['status']='completed'
                if not r['archive']['review_complete'] or not r['archive']['selected_jobs']:
                    d['stop_reason']='已到轮数上限，但评审或有效模型不完整；不能视为研发成功。'
                self.store.save(d);return
            if len(d['rounds'])>=3:
                bests=[min((j['metrics']['RMSE'] for j in x['archive']['jobs'] if j['status']=='completed'
                            and isinstance(j['metrics'].get('RMSE'),(int,float))),default=float('inf')) for x in d['rounds'][-3:]]
                if all(math.isfinite(v) for v in bests) and all(bests[i]>=bests[i-1]-.01*max(abs(bests[i-1]),1e-9) for i in (1,2)):
                    d.update(status='completed',stop_reason='连续两轮最佳RMSE改善不足1%；保留边界限制，不自动扩展。')
                    self.store.save(d);return
            if len({r['track_id'] for r in r['archive']['reviews']})!=5 or not r['archive']['selected_jobs']:
                d['status']='needs_input';d['error']='本轮缺少五个视角评审或有效模型；已留档，不自动编造评审或派生。';self.store.save(d);return
        remaining=cfg['total_tokens']-d['tokens_used']
        if remaining<100000 and not cfg.get('unlimited_tokens'):
            d['status']='budget_exhausted';self.store.save(d);return
        index=len(d['rounds'])+1
        config=copy.deepcopy(cfg['base_config'])
        budget=cfg['round_tokens'] if cfg.get('unlimited_tokens') else min(cfg['round_tokens'],remaining)
        config.update(candidates=5,max_experiments=25,max_experiments_per_track=5,repair_experiments_per_track=0,
                      token_budget_unlimited=cfg.get("unlimited_tokens",False),
                      token_budget=budget,token_budget_main=None if cfg.get("unlimited_tokens") else budget//6,token_budget_per_track=None if cfg.get("unlimited_tokens") else budget//6,
                      max_turns=40,strategy='independent',research_mode='autonomous',baseline_model=None,
                      round_campaign_id=d['id'])
        config['guidance'] += (f'\n以下轮次安排替代模板中旧的次数与预算安排。分轮演化计划第{index}轮：5个方向各最多5次实际实验（失败计入），每次依据反馈修订。'
            '先调用research_round_context获取上一轮保留模型、源码与评审；无父模型时建立首个基线。'
            '不要只汇报最后模型，要保留本轮最优、最后、失败路线与诊断；如有证据表明无法继续可提前停止，明确原因。'
            '未知边界不算通过，最终留出不参与轮次筛选。为一轮交叉评审预留至少一次调用，评审时禁止新增实验。')
        if cfg.get('unlimited_tokens'):
            config['guidance'] += '\n本计划不设token预算上限；模板中的token额度失效，仍保留实验次数、轮数、停滞与边界约束。'
        prepared=self.service.prepare(config)
        if not prepared.get('ready'): raise ValueError(str(prepared.get('errors')))
        if prepared['protocol']['fingerprint']!=cfg['protocol_fingerprint']:
            raise ValueError('评价协议已变化，不能自动跨轮比较')
        # Create+persist ancestry before launching; idempotent recovery after crash.
        run=self.service.store.create_run(prepared['config'],prepared['protocol'],d['id']+f'-round-{index}')
        parents=[]
        if d['rounds']:
            parents=historical_parents(d['rounds'],cfg['keep'])
        d['rounds'].append({'index':index,'run_id':run['run_id'],'parents':parents,'status':'queued','created_at':time.time()})
        self.store.save(d)
        self.service.loop.call_soon_threadsafe(self.service.engine.launch,run['run_id'])


def round_context(engine, rid, tid):
    run=engine.store.get_run(rid); cid=run['config'].get('round_campaign_id')
    if not cid: raise ValueError('不是分轮演化任务')
    campaign=CampaignStore(engine.store.root).get(cid)
    current=next(r for r in campaign['rounds'] if r['run_id']==rid)
    parents=[]
    for ref in current['parents']:
        source=engine.store.get_run(ref['run_id'])
        if source['protocol']['fingerprint']!=run['protocol']['fingerprint']: raise ValueError('父模型协议不匹配')
        job=next(j for j in engine.store.records(ref['run_id'],'jobs') if j['id']==ref['job_id'])
        entry={'source_run':ref['run_id'],**job_summary(job)}
        # Only the selected immutable experiment source, no arbitrary paths.
        track=engine.store.get_track(ref['run_id'],job['track_id'])
        exp=job.get('experiment_id')
        import re
        if exp and re.fullmatch(r'EXP-[0-9]+',exp):
            path=Path(track['research_root'])/'experiments'/exp/'model'/'lab_source.py'
            if path.is_file():
                code=path.read_text(encoding='utf-8')
                entry['model_source']=code if len(code)<=20000 else None
                entry['source_sha256']=hashlib.sha256(code.encode()).hexdigest()
                entry['source_note']='Inherited source; resubmit version in this track before fitting. Never silently import another track module.'
        parents.append(entry)
    preceding=campaign['rounds'][:current['index']-1]
    directions=[direction for r in reversed(preceding) for review in r.get('archive',{}).get('reviews',[]) for direction in review.get('directions',[])]
    directions=[v for v in directions if v.get('parent_job_id') in {p['job_id'] for p in current['parents']}]
    return {'ok':True,'round':current['index'],'parents':parents,
            'this_round_reviews':engine.store.records(rid,'round_reviews') if tid=='main' else [],
            'assigned_direction':directions[(int(tid.split('-')[-1])-1)%len(directions)] if directions and tid!='main' else None,
            'review_directions':directions[:15],'focus':FACETS[int(tid.split('-')[-1])-1] if tid!='main' else '综合协调',
            'note':'Review directions are hypotheses, not measured results. No final holdout included.'}


def peer_tool(engine,rid,tid,name,args):
    if name=='research_round_context': return round_context(engine,rid,tid)
    run=engine.store.get_run(rid)
    if not run.get('round_review_phase') or not run['config'].get('round_campaign_id'):
        raise ValueError('交叉评审尚未开放')
    jobs=[job_summary(j) for j in engine.store.records(rid,'jobs')]
    ids={j['id'] for j in jobs}
    if name=='research_round_evidence':
        if args.get('job_id'):
            job=next((j for j in engine.store.records(rid,'jobs') if j['id']==args['job_id']),None)
            if not job: raise ValueError('实验不属于本轮')
            from .evidence_projection import compact_record
            return {'ok':True,'job':compact_record('jobs',job),'scope':'development-only evidence'}
        offset=args.get('offset',0)
        if type(offset)is not int or offset<0: raise ValueError('invalid offset')
        return {'ok':True,'jobs':jobs[offset:offset+5],'next_offset':offset+5 if offset+5<len(jobs) else None,
                'scope':'current round all experiments, development feedback only'}
    preferred=args.get('preferred_jobs',[]); directions=args.get('directions',[]); evidence=args.get('evidence_ids',[])
    if tid=='main' or not evidence or not set(evidence)<=ids or not set(preferred)<=set(evidence) or len(preferred)>3:
        raise ValueError('评审必须引用本轮实际实验，保留模型最多3个')
    if not isinstance(args.get('critique'),str) or not 1<=len(args['critique'])<=4000 or not 1<=len(directions)<=3:
        raise ValueError('需要具体评议和1至3个后续可验证方向')
    for direction in directions:
        if direction.get('parent_job_id') not in evidence or any(not isinstance(direction.get(k),str) or not 1<=len(direction[k])<=2000 for k in ('hypothesis','falsification')):
            raise ValueError('每个方向必须关联证据并声明假设和反证条件')
    old=engine.store.records(rid,'round_reviews',tid)
    if old: return {'ok':True,'id':old[0]['id'],'duplicate':True}
    row=engine.store.add_record(rid,'round_reviews',{'facet':FACETS[int(tid.split('-')[-1])-1],
        'critique':args['critique'],'preferred_jobs':preferred,'evidence_ids':evidence,'directions':directions},track_id=tid)
    return {'ok':True,'id':row['id']}


async def review_round(engine,rid):
    run=engine.store.get_run(rid)
    if not run['config'].get('round_campaign_id'): return
    engine.store.update_run(rid,{'round_review_phase':True})
    try:
        for track in engine.store.list_tracks(rid):
            tid=track['track_id']
            if tid=='main' or engine.store.records(rid,'round_reviews',tid): continue
            if not engine._can_continue(rid,tid) or (rid,tid) not in engine.sessions:
                engine.store.event(rid,'round.review_missing',{'reason':'review budget/session unavailable'},tid);continue
            try:
                await engine._turn(rid,tid,'本轮实验阶段已结束，进行交叉评审，禁止新增实验或检索。'
                    f'你的视角是{FACETS[int(tid.split("-")[-1])-1]}。分页读取research_round_evidence，比较全部过程，不只最后一次。'
                    '调用research_round_review，引用具体实验提出异议、最多3个保留模型及1至3个带反证条件的新方向。'
                    '模型通过部分用例不等于认证；失败和未知如实记录。提交后立即结束。')
            except Exception as exc:
                engine.store.event(rid,'round.review_failed',{'error':str(exc)[:1000]},tid)
            finally:
                engine.store.update_track(rid,tid,{'status':track['status']})
    finally:
        engine.store.update_run(rid,{'round_review_phase':False})
