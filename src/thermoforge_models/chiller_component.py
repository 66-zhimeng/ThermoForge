"""Inlet-driven quasi-steady adapter; explicit parameters are not site evidence."""
from dataclasses import dataclass, asdict
import math


@dataclass(frozen=True)
class ChillerComponent:
    capacity_kw: float
    cop: float
    minimum_load_kw: float
    standby_kw: float
    off_kw: float
    refrigerant_power_fraction: float
    cp: float
    temperature_domain: tuple[float, float]
    flow_domain: tuple[float, float]
    parameter_source: str
    domain_source: str
    version: str

    def __post_init__(self):
        values = (self.capacity_kw, self.cop, self.minimum_load_kw, self.standby_kw,
                  self.off_kw, self.refrigerant_power_fraction, self.cp)
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in values):
            raise ValueError('finite numeric parameters required')
        if min(self.capacity_kw, self.cop, self.cp) <= 0 or min(self.minimum_load_kw, self.standby_kw, self.off_kw) < 0:
            raise ValueError('invalid capacity, power or fluid parameters')
        if self.minimum_load_kw > self.capacity_kw or not 0 <= self.refrigerant_power_fraction <= 1:
            raise ValueError('invalid minimum load or energy boundary')
        for lo, hi in (self.temperature_domain, self.flow_domain):
            if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (lo, hi)) or lo >= hi:
                raise ValueError('invalid domain')
        if self.flow_domain[0] <= 0 or not all((self.parameter_source, self.domain_source, self.version)):
            raise ValueError('positive flow domain and provenance required')

    def manifest(self):
        return asdict(self)

    def evaluate(self, inputs):
        def reject(reason):
            return dict(status='rejected', reason=reason, outputs=None)
        required = {'t_chw_in', 't_cw_in', 't_chw_set', 'm_chw', 'm_cw', 'enabled'}
        if not isinstance(inputs, dict) or set(inputs) != required:
            return reject('input_contract')
        if type(inputs['enabled']) is not bool or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for k, v in inputs.items() if k != 'enabled'):
            return reject('invalid_data')
        if any(not self.temperature_domain[0] <= inputs[k] <= self.temperature_domain[1] for k in ('t_chw_in', 't_cw_in', 't_chw_set')):
            return reject('temperature_domain')
        flows = [inputs[k] for k in ('m_chw', 'm_cw')]
        if any(m < 0 or (m > 0 and not self.flow_domain[0] <= m <= self.flow_domain[1]) for m in flows):
            return reject('flow_domain')
        if inputs['enabled'] and 0 in flows:
            return reject('no_flow_outlet_undefined')
        rates = [m*self.cp for m in flows]
        if any(not math.isfinite(c) or (m > 0 and c <= 0) for m, c in zip(flows, rates)):
            return reject('invalid_heat_capacity_rate')
        request = rates[0] * max(inputs['t_chw_in'] - inputs['t_chw_set'], 0)
        if not math.isfinite(request):
            return reject('numerical_overflow')
        if not inputs['enabled']:
            q, power, status = 0., self.off_kw, 'off'
        elif request == 0:
            q, power, status = 0., self.standby_kw, 'standby'
        elif request < self.minimum_load_kw:
            return reject('minimum_load_control_unverified')
        else:
            q = min(request, self.capacity_kw)
            power = q / self.cop
            status = 'capacity_limited' if request > q else 'valid'
        # Off/standby auxiliaries are explicitly outside the refrigerant boundary.
        reject_heat = q + (power * self.refrigerant_power_fraction if q > 0 else 0)
        t_chw = inputs['t_chw_in'] - q / rates[0] if flows[0] else None
        t_cw = inputs['t_cw_in'] + reject_heat / rates[1] if flows[1] else None
        out = dict(q_request_kw=request, q_available_kw=self.capacity_kw if inputs['enabled'] else 0.,
                   q_actual_kw=q, p_electric_kw=power, q_reject_kw=reject_heat,
                   t_chw_out=t_chw, t_cw_out=t_cw, unmet_load_kw=max(request-q, 0),
                   capacity_margin_kw=(self.capacity_kw-q) if inputs['enabled'] else 0.,
                   setpoint_error=None if t_chw is None else t_chw-inputs['t_chw_set'],
                   cop=q/power if q > 0 and power > 0 else None)
        if any(v is not None and not math.isfinite(v) for v in out.values()):
            return reject('numerical_overflow')
        return dict(status=status, reason=status, outputs=out,
                    raw=dict(capacity_kw=self.capacity_kw, cop=self.cop),
                    limitations='Constant capacity/COP reference; no site fit, lift envelope or cycling identification.')
