"""Explicit, constant-property counterflow exchanger reference component.

Parameters are supplied by the caller, never inferred from observed load. This
numerical component is not a calibrated site model or a hydraulic solver.
"""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class PlateExchanger:
    ua_kw_k: float
    cp_kj_kg_k: float
    temperature_domain: tuple[float, float]
    flow_domain: tuple[float, float]
    parameter_source: str
    domain_source: str
    version: str

    def __post_init__(self):
        for value in (self.ua_kw_k, self.cp_kj_kg_k):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError("UA and heat capacity must be finite and positive")
        for lo, hi in (self.temperature_domain, self.flow_domain):
            if not math.isfinite(lo) or not math.isfinite(hi) or lo >= hi:
                raise ValueError("invalid engineering domain")
        if self.flow_domain[0] <= 0:
            raise ValueError("positive-flow domain must exclude zero")
        if not all((self.parameter_source, self.domain_source, self.version)):
            raise ValueError("parameter/domain provenance and version required")

    def manifest(self):
        return asdict(self)

    def evaluate(self, inputs):
        required = {"t_a", "t_b", "m_a", "m_b"}
        def reject(reason):
            return {"status": "rejected", "reason": reason, "outputs": None}
        if set(inputs) != required:
            return reject("input_contract")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in inputs.values()):
            return reject("invalid_data")
        ta, tb, ma, mb = (inputs[k] for k in ("t_a", "t_b", "m_a", "m_b"))
        if any(not self.temperature_domain[0] <= t <= self.temperature_domain[1] for t in (ta, tb)):
            return reject("temperature_domain")
        if ma == 0 or mb == 0:
            return reject("no_flow_outlet_undefined")
        if any(not self.flow_domain[0] <= m <= self.flow_domain[1] for m in (ma, mb)):
            return reject("flow_domain")
        ca, cb = ma * self.cp_kj_kg_k, mb * self.cp_kj_kg_k
        cmin, cmax = min(ca, cb), max(ca, cb)
        ratio, ntu = cmin / cmax, self.ua_kw_k / cmin
        if ratio == 1:
            effectiveness = ntu / (1 + ntu)
        else:
            delta = -math.expm1(-ntu * (1 - ratio))
            effectiveness = delta / (1 - ratio + ratio * delta)
        q = effectiveness * cmin * (ta - tb)
        return {"status": "valid", "reason": "constant_property_counterflow",
                "raw": {"effectiveness": effectiveness, "ntu": ntu},
                "outputs": {"q_a_to_b_kw": q, "t_a_out": ta - q / ca,
                            "t_b_out": tb + q / cb}}
