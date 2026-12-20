"""Trigger decisions are independent of the collector, model and operator."""
def decide(records, current, terminal=False):
    good=[r for r in records if r["status"]=="ok"]
    off=lambda why:dict(mode="off",reason=why)
    def request(mode,reason,target):
        return dict(mode=mode,reason=reason,target=target["id"])
    if current["status"]!="ok": return off("invalid")
    if terminal: return off("terminal")
    if not good: return request("metrics","first_valid",current)
    if any(r.get("profile",{}).get("mode")=="full" for r in good): return off("cap")
    if records[-1].get("profile",{}).get("mode","off")!="off": return off("cooldown")
    best=min(good,key=lambda r:r["device_us"])
    stats=current["stats"]
    obvious=stats["spill"] or stats.get("warnings") or stats["instructions"]>1600
    if not obvious and current["device_us"]>1.08*best["device_us"]:
        return request("full","unexplained_regression",current)
    if len(good)>1 and min(good[-1]["device_us"],current["device_us"])>=.99*min(r["device_us"] for r in good[:-1]):
        return request("full","plateau_on_incumbent",min(good+[current],key=lambda r:r["device_us"]))
    return off("static_signal" if obvious else "progress")
