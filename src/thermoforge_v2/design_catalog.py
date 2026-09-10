"""Read-only design API import: preserve original evidence, never invent limits."""
import json
from datetime import datetime, timezone
from urllib.request import Request, build_opener, HTTPRedirectHandler

DEFAULT_URL = 'http://172.16.21.154:8011/api/v1/design-params/catalog'
CHILLER_FIELDS = {'P_des': ('rated_power_kw', 'kW'), 'Q_des': ('rated_cooling_kw', 'kW'),
                  'delta_t_des': ('design_temperature_lift', '℃'),
                  'min_load_ratio': ('minimum_load_ratio', ''), 'max_load_ratio': ('maximum_load_ratio', '')}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def fetch_catalog(url=DEFAULT_URL):
    from urllib.parse import urlsplit
    u = urlsplit(url)
    if u.scheme not in {'http','https'} or not u.hostname or u.username or u.password or u.fragment:
        raise ValueError('请填写不含账号和片段的 HTTP(S) 地址')
    with build_opener(_NoRedirect()).open(Request(url, headers={'Accept':'application/json'}), timeout=30) as response:
        raw = response.read(8 * 1024 * 1024 + 1)
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError('设计目录超过 8 MB')
    doc = json.loads(raw)
    if doc.get('code') != 0 or not isinstance(doc.get('data', {}).get('devices'), list):
        raise ValueError('设计目录响应不符合 code=0 / data.devices 约定')
    return {'url':url, 'queried_at':datetime.now(timezone.utc).isoformat(), 'response':doc}


def import_chillers(store, snapshot, namespace):
    """Import only matching chiller semantics; archive all other fields unchanged.

    Interface claims remain pending: no automatic manufacturer certification.
    Existing matching devices require the normal manual revision workflow.
    """
    from .device_profiles import PARAMETERS
    if not namespace.strip() or '@' in namespace:
        raise ValueError('填写训练数据集命名空间，不含 @ 修订')
    evidence = store.add_attachment('design-catalog-response.txt', json.dumps(snapshot, ensure_ascii=False, allow_nan=False).encode())
    existing = {(d.get('namespace'), d.get('external_id')): d for d in store.list('device')}
    results = []
    for d in snapshot['response']['data']['devices']:
        if d.get('device_type') != 'refrigeration_cycle':
            continue
        identity = d['device_id']
        if (namespace, identity) in existing:
            results.append({'device':identity, 'status':'existing_not_overwritten', 'id':existing[(namespace,identity)]['id']})
            continue
        fields = {m['key']: m for m in d.get('field_metadata', [])}
        values = d.get('current_design_params', {})
        params, skipped = {}, []
        for source, (key, unit) in CHILLER_FIELDS.items():
            value = values.get(source)
            if value is None:
                continue
            meta = fields.get(source, {})
            if meta.get('unit') != unit or meta.get('value') != value:
                raise ValueError(f'{identity}.{source}: 值/单位与字段元数据不一致')
            params[key] = {'value':value, 'unit':PARAMETERS[key][1], 'source_kind':'rated',
                'confirmation':'pending', 'source_text':f"{snapshot['url']} · {identity}.{source} · {snapshot['queried_at']}",
                'applicability':meta.get('description','接口设计参数；未独立核验'), 'evidence_refs':[evidence['id']]}
        skipped = sorted(set(values) - set(CHILLER_FIELDS))
        saved = store.save('device', {'name':d.get('device_name') or identity, 'device_type':'chiller',
            'namespace':namespace, 'external_id':identity, 'parameters':params, 'evidence_refs':[evidence['id']],
            'design_source_fields':d}, reason='从设计参数接口导入；未提供字段保持未知')
        results.append({'device':identity,'id':saved['id'],'status':'imported','unmapped_fields':skipped})
    return results
