
from __future__ import annotations

import itertools
import math
from typing import Any

from skyfleet.helpers import (
    CHARGE_RATE_PER_TICK,
    DELIVERY_RADIUS,
    DIST_DRAIN_COEFF,
    DRONE_SPECS,
    HOVER_DRAIN,
    HUB_DOCK_RADIUS,
    NFZ_EXTRA_DRAIN,
    NFZ_SPEED_MULT,
    PERISHABLE_MIN_FRESHNESS,
    STORM_BATTERY_MULT,
    STORM_SPEED_MULT,
    STORM_WIND_COUPLING,
    WEIGHT_DRAIN_COEFF,
    WIND_DRIFT_FACTOR,
    WORK_WEIGHT_FLOOR,
    distance,
    in_nfz,
    in_storm,
    intersects_nfz,
    intersects_storm,
    segment_intersects_circle,
)

# Feature flags for ablation & stress testing
FEATURES: dict[str, bool] = {
    "aim_points": True,
    "beam_batching": True,
    "regret_assignment": False,
    "scarcity_guard": True,
    "partial_charge": False,
    "hazard_routing": True,
    "blackout_plan": True,
    "recon_sweep": True,
    "endgame_mode": True,
    "relay": False,
    "reposition": True,
}

PRIORITY_WEIGHTS: dict[str, float] = {
    "CRITICAL": 4.0,
    "URGENT": 2.0,
    "STANDARD": 1.0,
}

PRIORITY_RANK: dict[str, int] = {
    "CRITICAL": 3,
    "URGENT": 2,
    "STANDARD": 1,
}

STEER_ANGLES_DEG: tuple[float, ...] = (
    0.0,
    15.0,
    -15.0,
    30.0,
    -30.0,
    45.0,
    -45.0,
    60.0,
    -60.0,
    75.0,
    -75.0,
    90.0,
    -90.0,
    115.0,
    -115.0,
    140.0,
    -140.0,
    165.0,
    -165.0,
    180.0,
)
STEER_TRIG: tuple[tuple[float, float], ...] = tuple(
    (math.cos(math.radians(a)), math.sin(math.radians(a))) for a in STEER_ANGLES_DEG
)


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _is_finite_num(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _spec_val(drone_class: str, key: str, default: float) -> float:
    spec = DRONE_SPECS.get(drone_class)
    if spec is None:
        return default
    return float(spec.get(key, default))


def _label(text: str) -> str:
    cleaned = str(text).strip()
    return cleaned[:32] if cleaned else "act"


class SkyFleetController:
    """Master V3.1 online controller for Decode the Storm."""

    def select_fleet(self, config: dict) -> list[dict] | None:
        """Pure, stateless tick-0 fleet draft (HEAVY->RUNNER->SCOUT) adapting to budget & pads."""
        if not isinstance(config, dict):
            return None

        raw_hubs = config.get("hubs") or []
        if not raw_hubs:
            return None

        hubs: list[dict[str, Any]] = []
        for h in raw_hubs:
            if not isinstance(h, dict) or not h.get("id"):
                continue
            hubs.append(
                {
                    "id": str(h["id"]),
                    "x": float(h.get("x", 500.0)),
                    "y": float(h.get("y", 500.0)),
                    "charge_pads": max(1, int(h.get("charge_pads", 1))),
                }
            )
        if not hubs:
            return None

        hubs.sort(key=lambda h: (-h["charge_pads"], h["id"]))
        known_hub_ids = {h["id"] for h in hubs}

        budget = int(config.get("fleet_budget", 1000))
        max_size = max(1, int(config.get("max_fleet_size", 14)))
        specs = config.get("drone_specs") or DRONE_SPECS

        cost_s = int(specs.get("SCOUT", DRONE_SPECS["SCOUT"]).get("cost", 80))
        cost_r = int(specs.get("RUNNER", DRONE_SPECS["RUNNER"]).get("cost", 110))
        cost_h = int(specs.get("HEAVY", DRONE_SPECS["HEAVY"]).get("cost", 150))

        if budget < min(cost_s, cost_r, cost_h):
            return None

        recon_zones = config.get("initial_recon_zones") or []
        has_recon = len(recon_zones) > 0
        total_pads = sum(h["charge_pads"] for h in hubs)
        num_hubs = len(hubs)

        # H:2, S:2, rest RUNNER (adapting cleanly for low budgets & max_fleet_size)
        s_cnt, r_cnt, h_cnt = 0, 0, 0
        spent = 0
        target_h = 2 if budget >= 680 and max_size >= 5 else (1 if budget >= cost_h + cost_s else 0)
        if len(recon_zones) >= 3 and budget >= 700 and max_size >= 6:
            target_s = 3
        elif budget >= 500 and max_size >= 4:
            target_s = 2
        else:
            target_s = 1
        while h_cnt < target_h and s_cnt + r_cnt + h_cnt < max_size and spent + cost_h <= budget:
            h_cnt += 1
            spent += cost_h
        while s_cnt < target_s and s_cnt + r_cnt + h_cnt < max_size and spent + cost_s <= budget:
            s_cnt += 1
            spent += cost_s
        while s_cnt + r_cnt + h_cnt < max_size and spent + cost_r <= budget:
            r_cnt += 1
            spent += cost_r
        while s_cnt + r_cnt + h_cnt < max_size and spent + cost_s <= budget:
            s_cnt += 1
            spent += cost_s
        # Pack leftover budget: swap 1 RUNNER -> 2 SCOUTs when it increases total fleet size
        while r_cnt >= 1 and s_cnt + r_cnt + h_cnt + 1 <= max_size and spent - cost_r + 2 * cost_s <= budget:
            r_cnt -= 1
            s_cnt += 2
            spent = spent - cost_r + 2 * cost_s
        # Upgrade excess SCOUT -> RUNNER if leftover budget allows without reducing fleet size
        while s_cnt > target_s and spent - cost_s + cost_r <= budget:
            s_cnt -= 1
            r_cnt += 1
            spent = spent - cost_s + cost_r

        hub_slots: list[str] = []
        max_pads = max(h["charge_pads"] for h in hubs)
        for layer in range(max_pads):
            for h in hubs:
                if layer < h["charge_pads"]:
                    hub_slots.append(h["id"])
        if not hub_slots:
            hub_slots = [h["id"] for h in hubs]

        # Place initial Scout(s) at hubs nearest to initial recon zones (short-window first)
        recon_hub_order: list[str] = []
        if has_recon:
            sorted_rz = sorted(
                recon_zones,
                key=lambda rz: (
                    int(rz.get("expire_tick", 240)) - int(rz.get("active_tick", 0)),
                    int(rz.get("active_tick", 0)),
                    str(rz.get("id", "")),
                ),
            )
            for rz in sorted_rz:
                rx = float(rz.get("x", 500.0))
                ry = float(rz.get("y", 500.0))
                best_h = min(hubs, key=lambda h: (distance(h["x"], h["y"], rx, ry), h["id"]))
                recon_hub_order.append(best_h["id"])

        draft: list[dict[str, str]] = []
        slot_idx = 0
        for _ in range(h_cnt):
            draft.append({"drone_class": "HEAVY", "home_hub": hub_slots[slot_idx % len(hub_slots)]})
            slot_idx += 1
        for _ in range(r_cnt):
            draft.append({"drone_class": "RUNNER", "home_hub": hub_slots[slot_idx % len(hub_slots)]})
            slot_idx += 1
        for s_i in range(s_cnt):
            if s_i < len(recon_hub_order):
                hid = recon_hub_order[s_i]
            else:
                hid = hub_slots[slot_idx % len(hub_slots)]
                slot_idx += 1
            draft.append({"drone_class": "SCOUT", "home_hub": hid})

        if not draft or len(draft) > max_size:
            return None
        total_check = 0
        for item in draft:
            dc = item.get("drone_class")
            hh = item.get("home_hub")
            if dc not in DRONE_SPECS or hh not in known_hub_ids:
                return None
            total_check += int(DRONE_SPECS[dc]["cost"])
        if total_check > budget:
            return None
        return draft

    def __init__(self, config: dict) -> None:
        cfg = config if isinstance(config, dict) else {}
        self.features: dict[str, bool] = dict(FEATURES)
        self.map_size: float = float(cfg.get("map_size", 1000.0))
        self.max_ticks: int = int(cfg.get("max_ticks", 240))
        self.hub_dock_radius: float = float(cfg.get("hub_dock_radius", HUB_DOCK_RADIUS))
        self.delivery_radius: float = float(cfg.get("delivery_radius", DELIVERY_RADIUS))
        self.charge_rate: float = float(cfg.get("charge_rate", CHARGE_RATE_PER_TICK))
        self.wind_drift: float = float(cfg.get("wind_drift_factor", WIND_DRIFT_FACTOR))
        self.storm_wind_coupling: float = float(
            cfg.get("storm_wind_coupling", STORM_WIND_COUPLING)
        )

        self.initial_recon_zones: list[dict[str, Any]] = []
        for rz in cfg.get("initial_recon_zones") or []:
            if isinstance(rz, dict) and rz.get("id"):
                self.initial_recon_zones.append(
                    {
                        "id": str(rz["id"]),
                        "x": float(rz.get("x", 500.0)),
                        "y": float(rz.get("y", 500.0)),
                        "radius": float(rz.get("radius", 60.0)),
                        "active_tick": int(rz.get("active_tick", 0)),
                        "expire_tick": int(rz.get("expire_tick", self.max_ticks)),
                        "hidden_order_count": int(rz.get("hidden_order_count", 1)),
                    }
                )

        # Online state
        self._plans: dict[str, dict[str, Any]] = {}
        self._charging_target: dict[str, float] = {}
        self._seen_orders: set[str] = set()
        self._seen_weight_total: float = 0.0
        self._hub_demand_ema: dict[str, float] = {}
        self._scanned_recon_ids: set[str] = set()
        self._seen_active_recon_ids: set[str] = set()
        self._rho_bar: float = 0.30

    # ------------------------------------------------------------------
    # Defensive State Normalization & Demand Tracking
    # ------------------------------------------------------------------
    def _normalize_state(self, state: dict) -> dict[str, Any]:
        st = state if isinstance(state, dict) else {}
        tick = int(st.get("tick", 0))
        max_ticks = int(st.get("max_ticks", self.max_ticks))
        map_size = float(st.get("map_size", self.map_size))

        raw_wind = st.get("wind") or {}
        wind = {
            "vx": float(raw_wind.get("vx", 0.0)),
            "vy": float(raw_wind.get("vy", 0.0)),
        }
        wind_forecast: list[dict[str, Any]] = []
        for wf in st.get("wind_forecast") or []:
            if isinstance(wf, dict):
                wind_forecast.append(
                    {
                        "tick": int(wf.get("tick", tick + 1)),
                        "vx": float(wf.get("vx", wind["vx"])),
                        "vy": float(wf.get("vy", wind["vy"])),
                    }
                )
        wind_forecast.sort(key=lambda w: w["tick"])

        storms: list[dict[str, Any]] = []
        for s in st.get("storms") or []:
            if not isinstance(s, dict):
                continue
            rad = float(s.get("radius", 0.0))
            storms.append(
                {
                    "id": str(s.get("id", "")),
                    "x": float(s.get("x", 0.0)),
                    "y": float(s.get("y", 0.0)),
                    "vx": float(s.get("vx", 0.0)),
                    "vy": float(s.get("vy", 0.0)),
                    "radius": rad,
                    "base_radius": float(s.get("base_radius", rad)),
                    "surge_status": str(s.get("surge_status", "CALM")),
                    "target_radius": float(s.get("target_radius", rad)),
                }
            )

        nfzs: list[dict[str, Any]] = []
        active_nfzs: list[dict[str, Any]] = []
        imminent_nfzs: list[dict[str, Any]] = []
        for z in st.get("no_fly_zones") or []:
            if not isinstance(z, dict):
                continue
            z_norm = {
                "id": str(z.get("id", "")),
                "x": float(z.get("x", 0.0)),
                "y": float(z.get("y", 0.0)),
                "radius": float(z.get("radius", 0.0)),
                "warn_tick": int(z.get("warn_tick", 0)),
                "start_tick": int(z.get("start_tick", 0)),
                "end_tick": int(z.get("end_tick", max_ticks)),
                "status": str(z.get("status", "ACTIVE")),
            }
            nfzs.append(z_norm)
            if z_norm["status"] == "ACTIVE":
                active_nfzs.append(z_norm)
                imminent_nfzs.append(z_norm)
            elif z_norm["start_tick"] - tick <= 4:
                imminent_nfzs.append(z_norm)

        hubs: list[dict[str, Any]] = []
        hub_map: dict[str, dict[str, Any]] = {}
        for h in st.get("hubs") or []:
            if not isinstance(h, dict) or not h.get("id"):
                continue
            hid = str(h["id"])
            h_norm = {
                "id": hid,
                "x": float(h.get("x", 500.0)),
                "y": float(h.get("y", 500.0)),
                "charge_pads": max(1, int(h.get("charge_pads", 1))),
                "occupied_pads": int(h.get("occupied_pads", 0)),
                "waiting_orders": int(h.get("waiting_orders", 0)),
                "power_status": str(h.get("power_status", "ONLINE")),
                "blackout_in": h.get("blackout_in"),
                "blackout_end": h.get("blackout_end"),
            }
            hubs.append(h_norm)
            hub_map[hid] = h_norm

        drones: list[dict[str, Any]] = []
        for d in st.get("drones") or []:
            if not isinstance(d, dict) or not d.get("id"):
                continue
            dcls = str(d.get("drone_class", "RUNNER"))
            drones.append(
                {
                    "id": str(d["id"]),
                    "drone_class": dcls,
                    "x": float(d.get("x", 500.0)),
                    "y": float(d.get("y", 500.0)),
                    "battery": float(d.get("battery", 0.0)),
                    "max_battery": float(
                        d.get("max_battery", _spec_val(dcls, "max_battery", 115.0))
                    ),
                    "max_speed": float(
                        d.get("max_speed", _spec_val(dcls, "max_speed", 32.0))
                    ),
                    "max_payload": float(
                        d.get("max_payload", _spec_val(dcls, "max_payload", 7.5))
                    ),
                    "base_drain": _spec_val(dcls, "base_drain", 1.1),
                    "sensor_radius": float(
                        d.get("sensor_radius", _spec_val(dcls, "sensor_radius", 100.0))
                    ),
                    "payload_weight": float(d.get("payload_weight", 0.0)),
                    "cargo": [str(oid) for oid in (d.get("cargo") or [])],
                    "status": str(d.get("status", "IDLE")),
                    "crashed": bool(d.get("crashed", False)),
                }
            )

        orders: list[dict[str, Any]] = []
        order_map: dict[str, dict[str, Any]] = {}
        new_hub_spawn: dict[str, float] = {}
        for o in st.get("orders") or []:
            if not isinstance(o, dict) or not o.get("id"):
                continue
            oid = str(o["id"])
            o_norm = {
                "id": oid,
                "x": float(o.get("x", 500.0)),
                "y": float(o.get("y", 500.0)),
                "hub_id": str(o.get("hub_id", "")),
                "origin_hub_id": str(o.get("origin_hub_id", o.get("hub_id", ""))),
                "weight": float(o.get("weight", 1.0)),
                "priority": str(o.get("priority", "STANDARD")),
                "spawn_tick": int(o.get("spawn_tick", 0)),
                "deadline_tick": int(o.get("deadline_tick", max_ticks)),
                "expire_tick": int(o.get("expire_tick", max_ticks)),
                "base_reward": float(o.get("base_reward", 50.0)),
                "perishable": bool(o.get("perishable", False)),
                "decay_rate": float(o.get("decay_rate", 0.0)),
                "first_loaded_tick": o.get("first_loaded_tick"),
                "status": str(o.get("status", "AVAILABLE")),
                "assigned_drone": o.get("assigned_drone"),
            }
            orders.append(o_norm)
            order_map[oid] = o_norm
            if oid not in self._seen_orders:
                self._seen_orders.add(oid)
                w_val = o_norm["base_reward"] * PRIORITY_WEIGHTS.get(o_norm["priority"], 1.0)
                self._seen_weight_total += w_val
                oh = o_norm["origin_hub_id"]
                new_hub_spawn[oh] = new_hub_spawn.get(oh, 0.0) + w_val

        decay = 0.97265  # half-life 25 ticks
        for h in hubs:
            hid = h["id"]
            self._hub_demand_ema[hid] = (
                self._hub_demand_ema.get(hid, 0.0) * decay + new_hub_spawn.get(hid, 0.0)
            )

        recon_zones: list[dict[str, Any]] = []
        active_rz_ids: set[str] = set()
        for rz in st.get("recon_zones") or []:
            if not isinstance(rz, dict) or not rz.get("id"):
                continue
            rzid = str(rz["id"])
            active_rz_ids.add(rzid)
            self._seen_active_recon_ids.add(rzid)
            recon_zones.append(
                {
                    "id": rzid,
                    "x": float(rz.get("x", 500.0)),
                    "y": float(rz.get("y", 500.0)),
                    "radius": float(rz.get("radius", 60.0)),
                    "active_tick": int(rz.get("active_tick", 0)),
                    "expire_tick": int(rz.get("expire_tick", max_ticks)),
                    "scanned": bool(rz.get("scanned", False)),
                    "hidden_order_count": int(rz.get("hidden_order_count", 1)),
                }
            )
        for rzid in sorted(self._seen_active_recon_ids):
            if rzid not in active_rz_ids:
                self._scanned_recon_ids.add(rzid)

        if tick >= 15 and self._seen_weight_total > 0.0:
            w_hat = max(8000.0, self._seen_weight_total * (max_ticks / max(15.0, float(tick + 1))))
        else:
            w_hat = 22000.0

        return {
            "tick": tick,
            "max_ticks": max_ticks,
            "map_size": map_size,
            "wind": wind,
            "wind_forecast": wind_forecast,
            "storms": storms,
            "nfzs": nfzs,
            "active_nfzs": active_nfzs,
            "imminent_nfzs": imminent_nfzs,
            "hubs": hubs,
            "hub_map": hub_map,
            "drones": drones,
            "orders": orders,
            "order_map": order_map,
            "recon_zones": recon_zones,
            "w_hat": w_hat,
            "leg_cache": {},
        }

    # ------------------------------------------------------------------
    # Exact 1-Tick Physics, Approach Aim Points, & Multi-Tick Estimator
    # ------------------------------------------------------------------
    def _wind_at(self, ns: dict[str, Any], target_tick: int) -> dict[str, float]:
        w = ns["wind"]
        for entry in ns["wind_forecast"]:
            if entry["tick"] <= target_tick:
                w = entry
            else:
                break
        return w

    def _approach_aim_point(
        self, sx: float, sy: float, gx: float, gy: float, stop_radius: float, map_size: float
    ) -> tuple[float, float]:
        if not self.features["aim_points"] or stop_radius <= 1.0:
            return gx, gy
        d = distance(sx, sy, gx, gy)
        if d <= stop_radius:
            return sx, sy
        ratio = (d - stop_radius) / d
        return (
            _clamp(sx + (gx - sx) * ratio, 0.0, map_size),
            _clamp(sy + (gy - sy) * ratio, 0.0, map_size),
        )

    def _simulate_move(
        self,
        drone: dict[str, Any],
        tx: float,
        ty: float,
        wind: dict[str, float],
        storms: list[dict[str, Any]],
        active_nfzs: list[dict[str, Any]],
        map_size: float,
    ) -> tuple[float, float, float, float, bool, bool]:
        sx, sy = drone["x"], drone["y"]
        storm_start = in_storm(sx, sy, storms)
        nfz_start = in_nfz(sx, sy, active_nfzs)
        eff_speed = (
            drone["max_speed"]
            * (STORM_SPEED_MULT if storm_start else 1.0)
            * (NFZ_SPEED_MULT if nfz_start else 1.0)
        )

        dx = tx - sx
        dy = ty - sy
        dist_to_t = math.hypot(dx, dy)
        if dist_to_t > 1e-6:
            step_len = min(dist_to_t, eff_speed)
            move_dx = (dx / dist_to_t) * step_len + self.wind_drift * wind["vx"]
            move_dy = (dy / dist_to_t) * step_len + self.wind_drift * wind["vy"]
        else:
            move_dx = self.wind_drift * wind["vx"]
            move_dy = self.wind_drift * wind["vy"]

        nx = _clamp(sx + move_dx, 0.0, map_size)
        ny = _clamp(sy + move_dy, 0.0, map_size)
        actual_dist = math.hypot(nx - sx, ny - sy)

        storm_hit = intersects_storm(sx, sy, nx, ny, storms)
        nfz_hit = intersects_nfz(sx, sy, nx, ny, active_nfzs)
        mult = STORM_BATTERY_MULT if storm_hit else 1.0
        drain = (
            drone["base_drain"]
            + DIST_DRAIN_COEFF * actual_dist
            + WEIGHT_DRAIN_COEFF * drone["payload_weight"]
        ) * mult
        if nfz_hit:
            drain += NFZ_EXTRA_DRAIN

        return nx, ny, actual_dist, drain, storm_hit, nfz_hit

    def _predict_next_storms(
        self, storms: list[dict[str, Any]], wind: dict[str, float], map_size: float
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for s in storms:
            nx = _clamp(
                s["x"] + s["vx"] + self.storm_wind_coupling * wind["vx"], 0.0, map_size
            )
            ny = _clamp(
                s["y"] + s["vy"] + self.storm_wind_coupling * wind["vy"], 0.0, map_size
            )
            rad = s["radius"]
            if s["surge_status"] in ("WARNING", "SURGE"):
                rad = max(rad, min(s["target_radius"], rad + 8.0))
            out.append({"x": nx, "y": ny, "radius": rad})
        return out

    def _estimate_leg(
        self,
        sx: float,
        sy: float,
        tx: float,
        ty: float,
        drone_class: str,
        payload_w: float,
        ns: dict[str, Any],
        stop_radius: float = 0.0,
        start_tick: int | None = None,
        strict_storm: bool = False,
    ) -> tuple[int, float, bool]:
        t0 = ns["tick"] if start_tick is None else start_tick
        cache_key = (
            round(sx, 1),
            round(sy, 1),
            round(tx, 1),
            round(ty, 1),
            drone_class,
            round(payload_w, 2),
            round(stop_radius, 1),
            t0 // 4,
            strict_storm,
        )
        cached = ns["leg_cache"].get(cache_key)
        if cached is not None:
            return cached

        raw_dist = distance(sx, sy, tx, ty)
        eff_dist = max(0.0, raw_dist - stop_radius)
        if eff_dist <= 1e-6:
            res = (0, 0.0, False)
            ns["leg_cache"][cache_key] = res
            return res

        max_speed = _spec_val(drone_class, "max_speed", 32.0)
        base_drain = _spec_val(drone_class, "base_drain", 1.1)
        wind = self._wind_at(ns, t0)
        storms = ns["storms"]
        nfzs = ns["nfzs"]

        ux = (tx - sx) / raw_dist
        uy = (ty - sy) / raw_dist
        wind_along = self.wind_drift * (wind["vx"] * ux + wind["vy"] * uy)
        wind_cross = abs(self.wind_drift * (wind["vx"] * (-uy) + wind["vy"] * ux))

        approx_ticks = max(1, math.ceil(eff_dist / max(8.0, max_speed + wind_along)))
        nfz_blocked = False
        for z in nfzs:
            if z["end_tick"] < t0 or z["start_tick"] > t0 + approx_ticks:
                continue
            if segment_intersects_circle(sx, sy, tx, ty, z["x"], z["y"], z["radius"] + 6.0):
                nfz_blocked = True
                break

        detour_mult = 1.26 if nfz_blocked else 1.0
        storm_hit = intersects_storm(sx, sy, tx, ty, storms)
        start_in_s = in_storm(sx, sy, storms)
        end_in_s = in_storm(tx, ty, storms)
        drain_mult = 1.0
        speed_mult = 1.0
        if storm_hit:
            if start_in_s and end_in_s:
                speed_mult = STORM_SPEED_MULT
                drain_mult = STORM_BATTERY_MULT
            elif start_in_s or end_in_s:
                if strict_storm:
                    speed_mult = STORM_SPEED_MULT
                    drain_mult = STORM_BATTERY_MULT
                else:
                    speed_mult = 0.60
                    drain_mult = 2.15
            else:
                detour_mult = max(detour_mult, 1.26)

        planned_dist = eff_dist * detour_mult + 0.16 * wind_cross
        eff_speed = max(6.0, max_speed * speed_mult + wind_along)
        ticks = max(1, math.ceil(planned_dist / eff_speed))
        step_dist = planned_dist / ticks
        per_tick = (
            base_drain + DIST_DRAIN_COEFF * step_dist + WEIGHT_DRAIN_COEFF * payload_w
        ) * drain_mult
        res = (ticks, ticks * per_tick, storm_hit or nfz_blocked)
        ns["leg_cache"][cache_key] = res
        return res

    def _safety_margin(
        self,
        est_drain: float,
        wind: dict[str, float],
        touches_hazard: bool,
        drone_class: str,
        beyond_forecast: bool = False,
        multi_stop: bool = False,
    ) -> float:
        """Adaptive battery safety margin (+2.5 reserve specifically on multi-stop Runner legs)."""
        wind_mag = math.hypot(wind["vx"], wind["vy"])
        base = 6.5 if drone_class == "SCOUT" else (7.5 if drone_class == "RUNNER" else 10.0)
        frac = 0.20 if touches_hazard else (0.14 if beyond_forecast else 0.11)
        haz_extra = 8.0 if (touches_hazard and drone_class == "HEAVY") else (2.5 if touches_hazard else 0.0)
        multi_extra = 2.0 if (multi_stop and drone_class == "RUNNER") else 0.0
        return base + haz_extra + multi_extra + frac * est_drain + 0.24 * wind_mag

    def _hub_charge_viable(self, hub: dict[str, Any], eta: int, tick: int) -> bool:
        if not self.features["blackout_plan"]:
            return hub["power_status"] != "OUTAGE"
        pstat = hub["power_status"]
        if pstat == "ONLINE":
            return True
        if pstat == "WARNING":
            bin_t = hub.get("blackout_in")
            return True if bin_t is None else int(bin_t) > eta + 2
        bend = hub.get("blackout_end")
        return bend is not None and int(bend) <= tick + eta + 2

    def _expected_pad_wait(self, hub: dict[str, Any], hub_charge_load: dict[str, int]) -> float:
        planned = hub_charge_load.get(hub["id"], 0)
        pads = max(1, hub["charge_pads"])
        if planned < pads:
            return 0.0
        return 3.5 * (planned - pads + 1) / pads

    def _best_return_hub(
        self,
        sx: float,
        sy: float,
        drone: dict[str, Any],
        payload_w: float,
        battery: float,
        ns: dict[str, Any],
        hub_charge_load: dict[str, int],
        require_viable: bool = True,
        start_tick: int | None = None,
        multi_stop: bool = False,
    ) -> tuple[dict[str, Any] | None, int, float]:
        best_hub: dict[str, Any] | None = None
        best_key: tuple[int, float, str] | None = None
        best_eta = 0
        best_drain = 0.0

        t0 = ns["tick"] if start_tick is None else start_tick
        wind = self._wind_at(ns, t0)
        dcls = drone["drone_class"]
        dock_r = max(0.0, self.hub_dock_radius - 1.5)

        for h in ns["hubs"]:
            eta, drain, haz = self._estimate_leg(
                sx, sy, h["x"], h["y"], dcls, payload_w, ns, stop_radius=dock_r, start_tick=t0, strict_storm=(dcls == "HEAVY")
            )
            margin = self._safety_margin(
                drain, wind, haz, dcls, beyond_forecast=(eta > 18), multi_stop=multi_stop
            )
            if battery < drain + margin:
                continue
            viable = self._hub_charge_viable(h, eta, t0)
            if require_viable and not viable:
                continue

            wait_t = self._expected_pad_wait(h, hub_charge_load)
            demand_bonus = min(3.5, h["waiting_orders"] * 0.20)
            eff_cost = eta + drain / self.charge_rate + wait_t - demand_bonus + (0.0 if viable else 35.0)
            key = (0 if viable else 1, eff_cost, h["id"])
            if best_key is None or key < best_key:
                best_key = key
                best_hub = h
                best_eta = eta
                best_drain = drain

        return best_hub, best_eta, best_drain

    def _emergency_nearest_hub(
        self, sx: float, sy: float, drone: dict[str, Any], ns: dict[str, Any]
    ) -> dict[str, Any] | None:
        if not ns["hubs"]:
            return None
        dcls = drone["drone_class"]
        pw = drone["payload_weight"]
        dock_r = max(0.0, self.hub_dock_radius - 1.0)
        return min(
            ns["hubs"],
            key=lambda h: (
                self._estimate_leg(sx, sy, h["x"], h["y"], dcls, pw, ns, stop_radius=dock_r)[1],
                h["id"],
            ),
        )

    def _docked_hub(
        self, drone: dict[str, Any], hubs: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        best_h: dict[str, Any] | None = None
        best_d = self.hub_dock_radius + 1e-9
        for h in hubs:
            d = distance(drone["x"], drone["y"], h["x"], h["y"])
            if d <= self.hub_dock_radius and (
                best_h is None or d < best_d or (d == best_d and h["id"] < best_h["id"])
            ):
                best_d = d
                best_h = h
        return best_h

    # ------------------------------------------------------------------
    # Hazard-Aware Steering (Dynamic WARNING NFZ Exit + Strict Radial Evac)
    # ------------------------------------------------------------------
    def _tangent_candidates(
        self, sx: float, sy: float, cx: float, cy: float, clearance_r: float, map_size: float
    ) -> list[tuple[float, float]]:
        dx = cx - sx
        dy = cy - sy
        d = math.hypot(dx, dy)
        if d <= clearance_r + 1e-3:
            return []
        angle_to_c = math.atan2(dy, dx)
        alpha = math.asin(_clamp(clearance_r / d, -1.0, 1.0))
        tan_len = math.sqrt(max(1.0, d * d - clearance_r * clearance_r))
        pts: list[tuple[float, float]] = []
        for sign in (1.0, -1.0):
            ang = angle_to_c + sign * alpha
            px = _clamp(sx + math.cos(ang) * tan_len, 0.0, map_size)
            py = _clamp(sy + math.sin(ang) * tan_len, 0.0, map_size)
            pts.append((px, py))
        return pts

    def _steer_move(
        self,
        drone: dict[str, Any],
        gx: float,
        gy: float,
        ns: dict[str, Any],
        stop_radius: float = 0.0,
        avoid_storms: bool = True,
    ) -> tuple[float, float, float, float, float, bool, bool]:
        """Compute safe wind-compensated 1-tick MOVE target (tx, ty) toward (gx, gy)."""
        sx, sy = drone["x"], drone["y"]
        tick = ns["tick"]
        wind = ns["wind"]
        storms = ns["storms"]
        active_nfzs = ns["active_nfzs"]
        imminent_nfzs = ns["imminent_nfzs"]
        map_size = ns["map_size"]
        next_storms = self._predict_next_storms(storms, wind, map_size)

        aim_gx, aim_gy = self._approach_aim_point(sx, sy, gx, gy, stop_radius, map_size)

        storm_start = in_storm(sx, sy, storms)
        nfz_start = in_nfz(sx, sy, active_nfzs)
        eff_speed = (
            drone["max_speed"]
            * (STORM_SPEED_MULT if storm_start else 1.0)
            * (NFZ_SPEED_MULT if nfz_start else 1.0)
        )

        # P0-1: Detect if currently inside any ACTIVE NFZ OR any WARNING NFZ whose activation
        # is within our dynamic radial exit time (+2 tick safety buffer)
        evac_nfzs: list[dict[str, Any]] = []
        for z in ns["nfzs"]:
            d_c = distance(sx, sy, z["x"], z["y"])
            if z["status"] == "ACTIVE" and d_c <= z["radius"] + 1.0:
                evac_nfzs.append(z)
            elif z["status"] == "WARNING" and d_c <= z["radius"] + 12.0:
                ticks_left = z["start_tick"] - tick
                dist_to_exit = max(0.0, (z["radius"] + 14.0) - d_c)
                ticks_needed = math.ceil(dist_to_exit / max(10.0, eff_speed - 5.0)) + 2
                if ticks_left <= ticks_needed:
                    evac_nfzs.append(z)

        goal_in_storm = any(
            distance(gx, gy, s["x"], s["y"]) <= s["radius"] + max(stop_radius, 12.0)
            for s in storms
        ) or any(
            distance(gx, gy, s["x"], s["y"]) <= s["radius"] + max(stop_radius, 10.0)
            for s in next_storms
        )
        eff_avoid_storms = (
            self.features["hazard_routing"] and avoid_storms and not goal_in_storm
        )

        w_dx = self.wind_drift * wind["vx"]
        w_dy = self.wind_drift * wind["vy"]
        req_dx = aim_gx - sx - w_dx
        req_dy = aim_gy - sy - w_dy
        req_dist = math.hypot(req_dx, req_dy)

        if req_dist <= eff_speed:
            direct_tx = _clamp(sx + req_dx, 0.0, map_size)
            direct_ty = _clamp(sy + req_dy, 0.0, map_size)
        else:
            direct_tx = _clamp(sx + (req_dx / req_dist) * eff_speed, 0.0, map_size)
            direct_ty = _clamp(sy + (req_dy / req_dist) * eff_speed, 0.0, map_size)

        d_nx, d_ny, _, d_drain, d_storm, d_nfz = self._simulate_move(
            drone, direct_tx, direct_ty, wind, storms, active_nfzs, map_size
        )
        d_imm_nfz = any(
            segment_intersects_circle(
                sx,
                sy,
                d_nx,
                d_ny,
                z["x"],
                z["y"],
                z["radius"] + (10.0 if (z["start_tick"] - tick) <= 2 else 4.0),
            )
            for z in imminent_nfzs
        )
        d_next_storm = any(
            distance(d_nx, d_ny, s["x"], s["y"]) <= s["radius"] + 3.0 for s in next_storms
        )
        if (
            not evac_nfzs
            and not d_nfz
            and not d_imm_nfz
            and (not eff_avoid_storms or (not d_storm and not d_next_storm))
        ):
            return direct_tx, direct_ty, d_nx, d_ny, d_drain, d_storm, d_nfz

        candidates: list[tuple[float, float]] = [
            (direct_tx, direct_ty),
            (_clamp(aim_gx, 0.0, map_size), _clamp(aim_gy, 0.0, map_size)),
            (_clamp(gx, 0.0, map_size), _clamp(gy, 0.0, map_size)),
        ]

        # Strictly radial wind-compensated escape candidates when inside/evacuating NFZ
        if evac_nfzs:
            sum_ex, sum_ey = 0.0, 0.0
            for z in evac_nfzs:
                ex_dx = sx - z["x"]
                ex_dy = sy - z["y"]
                ex_len = math.hypot(ex_dx, ex_dy)
                ux_e, uy_e = (ex_dx / ex_len, ex_dy / ex_len) if ex_len > 1e-6 else (1.0, 0.0)
                sum_ex += ux_e
                sum_ey += uy_e
                candidates.append(
                    (
                        _clamp(sx + ux_e * eff_speed - w_dx, 0.0, map_size),
                        _clamp(sy + uy_e * eff_speed - w_dy, 0.0, map_size),
                    )
                )
            comb_len = math.hypot(sum_ex, sum_ey)
            if comb_len > 1e-6:
                candidates.append(
                    (
                        _clamp(sx + (sum_ex / comb_len) * eff_speed - w_dx, 0.0, map_size),
                        _clamp(sy + (sum_ey / comb_len) * eff_speed - w_dy, 0.0, map_size),
                    )
                )

        if self.features["hazard_routing"]:
            for z in imminent_nfzs:
                if segment_intersects_circle(sx, sy, gx, gy, z["x"], z["y"], z["radius"] + 12.0):
                    candidates.extend(
                        self._tangent_candidates(
                            sx, sy, z["x"], z["y"], z["radius"] * 1.1 + 12.0, map_size
                        )
                    )
            if eff_avoid_storms:
                for s in storms:
                    if segment_intersects_circle(sx, sy, gx, gy, s["x"], s["y"], s["radius"] + 8.0):
                        candidates.extend(
                            self._tangent_candidates(
                                sx, sy, s["x"], s["y"], s["radius"] * 1.08 + 10.0, map_size
                            )
                        )

        base_dx = aim_gx - sx
        base_dy = aim_gy - sy
        base_len = math.hypot(base_dx, base_dy)
        ux, uy = (base_dx / base_len, base_dy / base_len) if base_len > 1e-6 else (1.0, 0.0)
        step_probe = min(eff_speed, max(12.0, base_len))
        for cos_a, sin_a in STEER_TRIG:
            rx = ux * cos_a - uy * sin_a
            ry = ux * sin_a + uy * cos_a
            cx = _clamp(sx + rx * step_probe - 0.5 * w_dx, 0.0, map_size)
            cy = _clamp(sy + ry * step_probe - 0.5 * w_dy, 0.0, map_size)
            candidates.append((cx, cy))

        evac_ids = {z["id"] for z in evac_nfzs}
        best_choice: tuple[float, float, float, float, float, bool, bool] | None = None
        best_cost = float("inf")

        for idx, (ctx, cty) in enumerate(candidates):
            nx, ny, _, drain, storm_hit, nfz_hit = self._simulate_move(
                drone, ctx, cty, wind, storms, active_nfzs, map_size
            )
            rem_dist = max(0.0, distance(nx, ny, gx, gy) - stop_radius)

            # Strict radial evacuation mode when inside active/about-to-activate NFZ
            if evac_nfzs:
                min_clear = min(distance(nx, ny, z["x"], z["y"]) - z["radius"] for z in evac_nfzs)
                cost = -240.0 * min_clear + 0.15 * rem_dist
                for z in imminent_nfzs:
                    if z["id"] in evac_ids:
                        continue
                    if segment_intersects_circle(sx, sy, nx, ny, z["x"], z["y"], z["radius"] + 6.0):
                        cost += 900_000.0
                if min_clear > 6.0:
                    cost -= 50_000.0
                cost += idx * 1e-6
                if cost < best_cost:
                    best_cost = cost
                    best_choice = (ctx, cty, nx, ny, drain, storm_hit, nfz_hit)
                continue

            cost = rem_dist + (eff_speed / self.charge_rate) * drain

            if nfz_hit:
                cost += 1_000_000.0
            else:
                for z in imminent_nfzs:
                    ticks_left = max(0, z["start_tick"] - tick)
                    buf = 10.0 if ticks_left <= 2 else 5.0
                    if segment_intersects_circle(sx, sy, nx, ny, z["x"], z["y"], z["radius"] + buf):
                        cost += 850_000.0 if ticks_left <= 2 else 260_000.0
                        break

            if eff_avoid_storms:
                if storm_hit:
                    if storm_start:
                        cost += 65.0
                        for s in storms:
                            d_sc = distance(nx, ny, s["x"], s["y"])
                            if d_sc < s["radius"]:
                                cost += 1.5 * (s["radius"] - d_sc)
                    else:
                        cost += 260.0
                else:
                    for s in next_storms:
                        if distance(nx, ny, s["x"], s["y"]) <= s["radius"] + 4.0:
                            cost += 90.0
                            break

            cost += idx * 1e-6
            if cost < best_cost:
                best_cost = cost
                best_choice = (ctx, cty, nx, ny, drain, storm_hit, nfz_hit)

        return best_choice if best_choice is not None else (direct_tx, direct_ty, d_nx, d_ny, d_drain, d_storm, d_nfz)

    def _endgame_hover_safe(
        self, nx: float, ny: float, rem_bat: float, tick: int, ns: dict[str, Any]
    ) -> bool:
        if not self.features["endgame_mode"]:
            return False
        rem_ticks = max(0, ns["max_ticks"] - tick)
        if rem_ticks <= 0:
            return rem_bat >= 1.0
        if rem_ticks > 12:
            return False
        for z in ns["nfzs"]:
            if z["end_tick"] >= tick and distance(nx, ny, z["x"], z["y"]) <= z["radius"] + 8.0:
                return False
        hover_need = rem_ticks * HOVER_DRAIN * STORM_BATTERY_MULT + 10.0
        return rem_bat >= hover_need

    def _safe_move_action(
        self,
        drone: dict[str, Any],
        gx: float,
        gy: float,
        ns: dict[str, Any],
        hub_charge_load: dict[str, int],
        debug_label: str,
        stop_radius: float = 0.0,
        is_rtb: bool = False,
        avoid_storms: bool = True,
    ) -> dict[str, Any]:
        did = drone["id"]
        bat = drone["battery"]
        tick = ns["tick"]

        tx, ty, nx, ny, drain, _, _ = self._steer_move(
            drone, gx, gy, ns, stop_radius=stop_radius, avoid_storms=avoid_storms
        )

        if bat - 0.002 < drain:
            if not is_rtb:
                em_hub = self._emergency_nearest_hub(drone["x"], drone["y"], drone, ns)
                if em_hub is not None:
                    return self._safe_move_action(
                        drone,
                        em_hub["x"],
                        em_hub["y"],
                        ns,
                        hub_charge_load,
                        "C:em_rtb",
                        stop_radius=max(0.0, self.hub_dock_radius - 1.5),
                        is_rtb=True,
                        avoid_storms=True,
                    )
            dx = gx - drone["x"]
            dy = gy - drone["y"]
            if math.hypot(dx, dy) > 1e-6:
                for frac in (0.65, 0.45, 0.25):
                    sx_t = _clamp(drone["x"] + dx * frac, 0.0, ns["map_size"])
                    sy_t = _clamp(drone["y"] + dy * frac, 0.0, ns["map_size"])
                    _, _, _, s_drain, _, s_nfz = self._simulate_move(
                        drone, sx_t, sy_t, ns["wind"], ns["storms"], ns["active_nfzs"], ns["map_size"]
                    )
                    if not s_nfz and bat - 0.002 >= s_drain:
                        return {
                            "type": "MOVE",
                            "drone_id": did,
                            "x": round(sx_t, 4),
                            "y": round(sy_t, 4),
                            "debug_label": _label("C:crawl"),
                        }
            return {"type": "IDLE", "drone_id": did, "debug_label": _label("C:hold")}

        if not is_rtb:
            rem_bat = bat - drain
            safe_after = self._endgame_hover_safe(nx, ny, rem_bat, tick + 1, ns)
            if not safe_after:
                ret_hub, _, _ = self._best_return_hub(
                    nx,
                    ny,
                    drone,
                    drone["payload_weight"],
                    rem_bat,
                    ns,
                    hub_charge_load,
                    require_viable=True,
                    multi_stop=(len(drone["cargo"]) >= 2),
                )
                if ret_hub is None:
                    ret_hub, _, _ = self._best_return_hub(
                        nx,
                        ny,
                        drone,
                        drone["payload_weight"],
                        rem_bat,
                        ns,
                        hub_charge_load,
                        require_viable=False,
                        multi_stop=(len(drone["cargo"]) >= 2),
                    )
                safe_after = ret_hub is not None

            if not safe_after:
                self._plans.pop(did, None)
                self._charging_target[did] = 0.85 * drone["max_battery"]
                rtb_hub, _, _ = self._best_return_hub(
                    drone["x"],
                    drone["y"],
                    drone,
                    drone["payload_weight"],
                    bat,
                    ns,
                    hub_charge_load,
                    require_viable=True,
                )
                if rtb_hub is None:
                    rtb_hub = self._emergency_nearest_hub(drone["x"], drone["y"], drone, ns)
                if rtb_hub is not None:
                    if distance(drone["x"], drone["y"], rtb_hub["x"], rtb_hub["y"]) <= self.hub_dock_radius:
                        if rtb_hub["power_status"] != "OUTAGE":
                            hub_charge_load[rtb_hub["id"]] = hub_charge_load.get(rtb_hub["id"], 0) + 1
                            return {
                                "type": "CHARGE",
                                "drone_id": did,
                                "hub_id": rtb_hub["id"],
                                "debug_label": _label("C:shield"),
                            }
                        return {"type": "IDLE", "drone_id": did, "debug_label": _label("B:dock")}
                    hub_charge_load[rtb_hub["id"]] = hub_charge_load.get(rtb_hub["id"], 0) + 1
                    return self._safe_move_action(
                        drone,
                        rtb_hub["x"],
                        rtb_hub["y"],
                        ns,
                        hub_charge_load,
                        f"C:rtb_{rtb_hub['id']}",
                        stop_radius=max(0.0, self.hub_dock_radius - 1.5),
                        is_rtb=True,
                        avoid_storms=True,
                    )

        return {
            "type": "MOVE",
            "drone_id": did,
            "x": round(tx, 4),
            "y": round(ty, 4),
            "debug_label": _label(debug_label),
        }

    # ------------------------------------------------------------------
    # Exact Objective Function V(order, t) & Trip Evaluation rho(trip)
    # ------------------------------------------------------------------
    def _order_points(
        self, order: dict[str, Any], load_tick: int, deliver_tick: int, w_hat: float
    ) -> float:
        if deliver_tick > order["expire_tick"] or deliver_tick >= self.max_ticks:
            return 0.0

        pw = PRIORITY_WEIGHTS.get(order["priority"], 1.0)
        w = order["base_reward"] * pw

        fresh = 1.0
        if order["perishable"] and order["decay_rate"] > 0.0:
            fl = order["first_loaded_tick"]
            start_t = int(fl) if fl is not None else load_tick
            transit = max(0, deliver_tick - start_t)
            fresh = max(PERISHABLE_MIN_FRESHNESS, min(1.0, 1.0 - order["decay_rate"] * transit))

        share = (w * fresh) / max(1.0, w_hat)
        if deliver_tick <= order["deadline_tick"]:
            pts = share * 700.0
            if order["priority"] in ("CRITICAL", "URGENT"):
                span = max(1, order["deadline_tick"] - order["spawn_tick"])
                slack = _clamp((order["deadline_tick"] - deliver_tick) / span, 0.0, 1.0)
                pts += share * 60.0 * slack
            return pts

        return share * 225.0

    def _evaluate_trip(
        self,
        start_x: float,
        start_y: float,
        start_tick: int,
        start_bat: float,
        drone: dict[str, Any],
        seq: tuple[dict[str, Any], ...],
        ns: dict[str, Any],
        hub_charge_load: dict[str, int],
        load_tick_override: int | None = None,
        extra_init_ticks: int = 0,
        extra_init_bat: float = 0.0,
    ) -> dict[str, Any] | None:
        cur_x, cur_y = start_x, start_y
        cur_t = start_tick
        cur_w = sum(o["weight"] for o in seq)
        cur_bat = start_bat
        tot_pts = 0.0
        tot_bat = extra_init_bat
        tot_work = 0.0
        dcls = drone["drone_class"]
        w_hat = ns["w_hat"]
        storms = ns["storms"]
        deliv_r = max(0.0, self.delivery_radius - 1.5)
        any_hazard = False
        is_multi = len(seq) >= 2

        for o in seq:
            leg_t, leg_bat, haz = self._estimate_leg(
                cur_x, cur_y, o["x"], o["y"], dcls, cur_w, ns, stop_radius=deliv_r, start_tick=cur_t
            )
            any_hazard = any_hazard or haz
            deliv_t = cur_t + leg_t
            if deliv_t >= self.max_ticks or deliv_t > o["expire_tick"]:
                return None

            deliv_drain = 0.3 * (STORM_BATTERY_MULT if in_storm(o["x"], o["y"], storms) else 1.0)
            step_bat = leg_bat + deliv_drain
            if cur_bat < step_bat + 4.0:
                return None

            pts = self._order_points(
                o,
                load_tick=load_tick_override if load_tick_override is not None else start_tick,
                deliver_tick=deliv_t,
                w_hat=w_hat,
            )
            if pts <= 0.0:
                return None

            tot_pts += pts
            tot_bat += step_bat
            cur_bat -= step_bat
            cur_t = deliv_t + 1
            cur_w = max(0.0, cur_w - o["weight"])
            cur_x, cur_y = o["x"], o["y"]

            orig_h = ns["hub_map"].get(o["origin_hub_id"])
            if orig_h is not None:
                tot_work += (o["weight"] + WORK_WEIGHT_FLOOR) * distance(
                    orig_h["x"], orig_h["y"], o["x"], o["y"]
                )

        end_hub: dict[str, Any] | None = None
        ret_t = 0
        ret_bat = 0.0
        pad_wait = 0.0
        endgame_finish = False

        if self._endgame_hover_safe(cur_x, cur_y, cur_bat, cur_t, ns) and (
            self.max_ticks - cur_t <= 20
        ):
            endgame_finish = True
        else:
            end_hub, ret_t, ret_bat = self._best_return_hub(
                cur_x,
                cur_y,
                drone,
                0.0,
                cur_bat,
                ns,
                hub_charge_load,
                require_viable=True,
                start_tick=cur_t,
                multi_stop=is_multi,
            )
            if end_hub is None:
                end_hub, ret_t, ret_bat = self._best_return_hub(
                    cur_x,
                    cur_y,
                    drone,
                    0.0,
                    cur_bat,
                    ns,
                    hub_charge_load,
                    require_viable=False,
                    start_tick=cur_t,
                    multi_stop=is_multi,
                )
            if end_hub is None:
                if self._endgame_hover_safe(cur_x, cur_y, cur_bat, cur_t, ns):
                    endgame_finish = True
                else:
                    return None
            else:
                pad_wait = self._expected_pad_wait(end_hub, hub_charge_load)

        flight_and_act = (cur_t - start_tick) + extra_init_ticks + ret_t
        total_energy = tot_bat + ret_bat

        rem_after = self.max_ticks - (cur_t + ret_t)
        recharge_t = 0.0 if (endgame_finish or rem_after <= 12) else (total_energy / self.charge_rate)
        t_eff = max(1.0, float(flight_and_act) + recharge_t + 0.45 * pad_wait)

        eff_term = 0.00018 * tot_work - 0.012 * total_energy
        rho = (tot_pts + eff_term) / t_eff

        trip_bat = (tot_bat - extra_init_bat) + ret_bat
        return {
            "seq": seq,
            "rho": rho,
            "pts": tot_pts,
            "tot_ticks": flight_and_act,
            "tot_bat": total_energy,
            "t_eff": t_eff,
            "end_hub": end_hub["id"] if end_hub is not None else None,
            "need_bat": trip_bat
            + self._safety_margin(trip_bat, ns["wind"], any_hazard, dcls, multi_stop=is_multi),
        }

    # ------------------------------------------------------------------
    # Beam Search Batching + Heavy Seed Reservation + CRITICAL Freshness Guard
    # ------------------------------------------------------------------
    def _build_drone_candidates(
        self,
        drone: dict[str, Any],
        ns: dict[str, Any],
        available: list[dict[str, Any]],
        hub_charge_load: dict[str, int],
        scarcity: dict[str, float],
        prev_plan: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        dcls = drone["drone_class"]
        tick = ns["tick"]
        bat = drone["battery"]
        max_bat = drone["max_battery"]
        docked_h = self._docked_hub(drone, ns["hubs"])
        dock_r = max(0.0, self.hub_dock_radius - 1.5)

        n_avail = len(available)
        seed_cap = 14 if n_avail > 100 else 18
        beam_w = 6 if n_avail > 100 else 8
        if not self.features["beam_batching"]:
            max_stops = 1
        else:
            max_stops = 2 if dcls == "SCOUT" else (3 if dcls == "RUNNER" else 4)

        by_hub: dict[str, list[dict[str, Any]]] = {}
        for o in available:
            if o["weight"] <= drone["max_payload"] + 1e-6:
                by_hub.setdefault(o["hub_id"], []).append(o)

        candidates: list[dict[str, Any]] = []
        prev_oids = prev_plan["order_ids"] if prev_plan is not None else None

        for hub in ns["hubs"]:
            hid = hub["id"]
            pool = by_hub.get(hid)
            if not pool:
                continue

            is_local = docked_h is not None and docked_h["id"] == hid
            if is_local:
                leg1_t, leg1_bat, leg1_haz = 0, 0.0, False
            else:
                leg1_t, leg1_bat, leg1_haz = self._estimate_leg(
                    drone["x"], drone["y"], hub["x"], hub["y"], dcls, 0.0, ns, stop_radius=dock_r
                )
                margin1 = self._safety_margin(leg1_bat, ns["wind"], leg1_haz, dcls)
                if bat < leg1_bat + margin1:
                    continue

            bat_at_hub = bat - leg1_bat

            def _seed_key(o: dict[str, Any]) -> tuple[float, int, str]:
                return (
                    -(
                        o["base_reward"]
                        * PRIORITY_WEIGHTS.get(o["priority"], 1.0)
                        / (distance(hub["x"], hub["y"], o["x"], o["y"]) + 50.0)
                    ),
                    o["deadline_tick"],
                    o["id"],
                )

            seeds = sorted(pool, key=_seed_key)[:seed_cap]

            beam: list[dict[str, Any]] = []
            for o in seeds:
                res = self._evaluate_trip(
                    hub["x"],
                    hub["y"],
                    tick + leg1_t + 1,
                    bat_at_hub,
                    drone,
                    (o,),
                    ns,
                    hub_charge_load,
                    load_tick_override=tick + leg1_t,
                    extra_init_ticks=leg1_t + 1,
                    extra_init_bat=leg1_bat,
                )
                chg_t = 0
                if res is None and self._hub_charge_viable(hub, leg1_t, tick):
                    est_chg_t = min(
                        10, max(2, math.ceil((0.92 * max_bat - bat_at_hub) / self.charge_rate))
                    )
                    est_bat = min(max_bat, bat_at_hub + est_chg_t * self.charge_rate)
                    res = self._evaluate_trip(
                        hub["x"],
                        hub["y"],
                        tick + leg1_t + est_chg_t + 1,
                        est_bat,
                        drone,
                        (o,),
                        ns,
                        hub_charge_load,
                        load_tick_override=tick + leg1_t + est_chg_t,
                        extra_init_ticks=leg1_t + est_chg_t + 1,
                        extra_init_bat=leg1_bat,
                    )
                    chg_t = est_chg_t

                if res is not None:
                    res["hub_id"] = hid
                    res["mode"] = "DELIVER"
                    res["chg_ticks"] = chg_t
                    res["order_ids"] = tuple(x["id"] for x in res["seq"])
                    beam.append(res)

            beam.sort(key=lambda c: (-c["rho"], c["order_ids"]))
            beam = beam[:beam_w]
            hub_best = list(beam)

            cur_beam = [c for c in beam if c["chg_ticks"] == 0]
            for _step in range(1, max_stops):
                if not cur_beam:
                    break
                next_beam: list[dict[str, Any]] = []
                seen_sets: set[tuple[str, ...]] = set()
                for state_c in cur_beam:
                    used_ids = set(state_c["order_ids"])
                    used_w = sum(x["weight"] for x in state_c["seq"])
                    has_crit_perish = any(
                        x["priority"] == "CRITICAL" and x["perishable"] for x in state_c["seq"]
                    )
                    rem_cap = drone["max_payload"] - used_w
                    last_stop = state_c["seq"][-1]
                    neighbors: list[tuple[float, dict[str, Any]]] = []
                    for o in pool:
                        if o["id"] in used_ids or o["weight"] > rem_cap + 1e-6:
                            continue
                        min_d = min(distance(st["x"], st["y"], o["x"], o["y"]) for st in state_c["seq"])
                        on_corr = min_d <= 220.0 or segment_intersects_circle(
                            hub["x"], hub["y"], last_stop["x"], last_stop["y"], o["x"], o["y"], 130.0
                        )
                        if on_corr:
                            neighbors.append((min_d / max(1.0, o["base_reward"] * PRIORITY_WEIGHTS.get(o["priority"], 1.0)), o))
                    neighbors.sort(key=lambda item: (item[0], item[1]["id"]))
                    cand_orders = list(seeds)
                    seen_cids = {o["id"] for o in cand_orders}
                    for _, no in neighbors[:8]:
                        if no["id"] not in seen_cids:
                            cand_orders.append(no)
                            seen_cids.add(no["id"])
                    for o in cand_orders:
                        if o["id"] in used_ids:
                            continue
                        if used_w + o["weight"] > drone["max_payload"] + 1e-6:
                            continue
                        if (
                            has_crit_perish
                            and distance(state_c["seq"][0]["x"], state_c["seq"][0]["y"], o["x"], o["y"]) > 260.0
                        ):
                            continue
                        sig = tuple(sorted(used_ids | {o["id"]}))
                        if sig in seen_sets:
                            continue
                        seen_sets.add(sig)

                        best_ins: dict[str, Any] | None = None
                        base_seq = state_c["seq"]
                        for pos in range(len(base_seq) + 1):
                            trial_seq = base_seq[:pos] + (o,) + base_seq[pos:]
                            ev = self._evaluate_trip(
                                hub["x"],
                                hub["y"],
                                tick + leg1_t + 1,
                                bat_at_hub,
                                drone,
                                trial_seq,
                                ns,
                                hub_charge_load,
                                load_tick_override=tick + leg1_t,
                                extra_init_ticks=leg1_t + 1,
                                extra_init_bat=leg1_bat,
                            )
                            if ev is not None and (best_ins is None or ev["rho"] > best_ins["rho"]):
                                best_ins = ev
                        if best_ins is not None and best_ins["rho"] > state_c["rho"] * 1.03:
                            best_ins["hub_id"] = hid
                            best_ins["mode"] = "DELIVER"
                            best_ins["chg_ticks"] = 0
                            best_ins["order_ids"] = tuple(x["id"] for x in best_ins["seq"])
                            next_beam.append(best_ins)

                next_beam.sort(key=lambda c: (-c["rho"], c["order_ids"]))
                cur_beam = next_beam[:beam_w]
                hub_best.extend(cur_beam)

            for cand in hub_best:
                adj_rho = cand["rho"]
                if prev_oids is not None and cand["order_ids"] == prev_oids:
                    adj_rho *= 1.10
                if self.features["scarcity_guard"]:
                    max_w = max(o["weight"] for o in cand["seq"])
                    if dcls == "HEAVY" and max_w <= 7.5 and scarcity["heavy"] > 0.0:
                        adj_rho -= (0.22 * scarcity["heavy"]) / max(1.0, cand["t_eff"])
                    elif dcls == "RUNNER" and max_w <= 4.0 and scarcity["mid"] > 0.0:
                        adj_rho -= (0.15 * scarcity["mid"]) / max(1.0, cand["t_eff"])
                cand["adj_rho"] = adj_rho
                candidates.append(cand)

        candidates.sort(key=lambda c: (-c["adj_rho"], c["hub_id"], c["order_ids"]))
        return candidates[:5]

    def _assign_free_drones(
        self,
        free_drones: list[dict[str, Any]],
        ns: dict[str, Any],
        available: list[dict[str, Any]],
        hub_charge_load: dict[str, int],
    ) -> dict[str, dict[str, Any]]:
        if not free_drones or not available:
            return {}

        w_hat = ns["w_hat"]
        heavy_vals = [
            self._order_points(o, ns["tick"], ns["tick"] + 15, w_hat)
            for o in available
            if o["weight"] > 7.5
        ]
        mid_vals = [
            self._order_points(o, ns["tick"], ns["tick"] + 12, w_hat)
            for o in available
            if 4.0 < o["weight"] <= 7.5
        ]
        scarcity = {
            "heavy": max(heavy_vals) if heavy_vals else 0.0,
            "mid": max(mid_vals) if mid_vals else 0.0,
        }

        cand_map: dict[str, list[dict[str, Any]]] = {}
        for d in free_drones:
            prev_p = self._plans.get(d["id"])
            cands = self._build_drone_candidates(d, ns, available, hub_charge_load, scarcity, prev_plan=prev_p)
            if cands:
                cand_map[d["id"]] = cands

        assignments: dict[str, dict[str, Any]] = {}
        used_orders: set[str] = set()

        while cand_map:
            best_did: str | None = None
            best_trip: dict[str, Any] | None = None
            best_priority: tuple[float, float, str] | None = None

            empty_dids: list[str] = []
            for did in sorted(cand_map.keys()):
                valid_cands = [
                    c for c in cand_map[did] if not any(oid in used_orders for oid in c["order_ids"])
                ]
                if not valid_cands:
                    empty_dids.append(did)
                    continue
                valid_cands.sort(key=lambda c: (-c["adj_rho"], c["hub_id"], c["order_ids"]))
                top1 = valid_cands[0]
                if self.features["regret_assignment"]:
                    second_rho = valid_cands[1]["adj_rho"] if len(valid_cands) > 1 else 0.0
                    regret = (top1["adj_rho"] - second_rho) * top1["t_eff"]
                    prio = (regret, top1["adj_rho"], did)
                else:
                    prio = (top1["adj_rho"], top1["pts"], did)

                if best_priority is None or prio > best_priority:
                    best_priority = prio
                    best_did = did
                    best_trip = top1

            for did in empty_dids:
                cand_map.pop(did, None)

            if best_did is None or best_trip is None:
                break

            assignments[best_did] = best_trip
            for oid in best_trip["order_ids"]:
                used_orders.add(oid)
            cand_map.pop(best_did, None)

            if best_trip["rho"] > 0.0:
                self._rho_bar = 0.92 * self._rho_bar + 0.08 * best_trip["rho"]

        return assignments

    # ------------------------------------------------------------------
    # Recon Sweep Assignment (Short-Window & Expiring-Soon Urgency)
    # ------------------------------------------------------------------
    def _pick_recon_assignments(
        self, ns: dict[str, Any], hub_charge_load: dict[str, int]
    ) -> dict[str, tuple[dict[str, Any], float, float]]:
        if not self.features["recon_sweep"]:
            return {}
        tick = ns["tick"]
        targets: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for rz in ns["recon_zones"]:
            if not rz["scanned"]:
                targets.append(rz)
                seen_ids.add(rz["id"])
        for rz in self.initial_recon_zones:
            rzid = rz["id"]
            if rzid in seen_ids or rzid in self._scanned_recon_ids:
                continue
            if rz["active_tick"] - tick <= 12 and tick <= rz["expire_tick"] - 5:
                targets.append(rz)
                seen_ids.add(rzid)

        if not targets:
            return {}

        targets.sort(key=lambda z: (z["active_tick"], -z["hidden_order_count"], z["id"]))
        assignments: dict[str, tuple[dict[str, Any], float, float]] = {}
        used_drones: set[str] = set()

        for rz in targets:
            min_bat_frac = 0.48
            early_slack = 2

            best_did: str | None = None
            best_key: tuple[int, float, str] | None = None
            best_pt = (rz["x"], rz["y"])

            for drone in ns["drones"]:
                if drone["crashed"] or drone["cargo"] or drone["id"] in used_drones:
                    continue
                if drone["battery"] < min_bat_frac * drone["max_battery"]:
                    continue

                sr_eff = max(10.0, drone["sensor_radius"] - 15.0)
                aim_x, aim_y = self._approach_aim_point(
                    drone["x"], drone["y"], rz["x"], rz["y"], sr_eff, ns["map_size"]
                )
                eta, drain, _ = self._estimate_leg(
                    drone["x"], drone["y"], aim_x, aim_y, drone["drone_class"], 0.0, ns
                )
                if tick + eta > rz["expire_tick"] - 1 or tick + eta < rz["active_tick"] - early_slack:
                    continue
                rem_bat = drone["battery"] - drain
                ret_h, _, _ = self._best_return_hub(
                    aim_x, aim_y, drone, 0.0, rem_bat, ns, hub_charge_load, require_viable=True
                )
                if ret_h is None:
                    continue

                cls_pref = 0 if drone["drone_class"] == "SCOUT" else (1 if drone["drone_class"] == "RUNNER" else 2)
                key = (cls_pref, float(eta) + 0.05 * drain, drone["id"])
                if best_key is None or key < best_key:
                    best_key = key
                    best_did = drone["id"]
                    best_pt = (aim_x, aim_y)

            if best_did is not None:
                used_drones.add(best_did)
                assignments[best_did] = (rz, best_pt[0], best_pt[1])

        return assignments

    # ------------------------------------------------------------------
    # Cargo Sequencing & Repositioning
    # ------------------------------------------------------------------
    def _choose_best_cargo_target(
        self,
        drone: dict[str, Any],
        cargo_orders: list[dict[str, Any]],
        ns: dict[str, Any],
        hub_charge_load: dict[str, int],
    ) -> dict[str, Any]:
        if len(cargo_orders) == 1:
            return cargo_orders[0]

        best_first = cargo_orders[0]
        best_rho = -1.0
        subset = sorted(
            cargo_orders,
            key=lambda o: (-PRIORITY_RANK.get(o["priority"], 1), o["deadline_tick"], o["id"]),
        )[:4]
        for perm in itertools.permutations(subset):
            ev = self._evaluate_trip(
                drone["x"], drone["y"], ns["tick"], drone["battery"], drone, perm, ns, hub_charge_load
            )
            if ev is not None and ev["rho"] > best_rho:
                best_rho = ev["rho"]
                best_first = perm[0]

        if best_rho >= 0.0:
            return best_first

        return min(
            cargo_orders,
            key=lambda o: (
                -PRIORITY_RANK.get(o["priority"], 1),
                o["deadline_tick"],
                distance(drone["x"], drone["y"], o["x"], o["y"]),
                o["id"],
            ),
        )

    def _best_reposition_hub(
        self, drone: dict[str, Any], current_hub: dict[str, Any], ns: dict[str, Any]
    ) -> dict[str, Any] | None:
        if not self.features["reposition"] or len(ns["hubs"]) < 2:
            return None
        if ns["max_ticks"] - ns["tick"] < 25:
            return None
        if drone["battery"] < 0.78 * drone["max_battery"]:
            return None

        hub_drone_cnt: dict[str, int] = {h["id"]: 0 for h in ns["hubs"]}
        for d in ns["drones"]:
            if d["crashed"]:
                continue
            dh = self._docked_hub(d, ns["hubs"])
            if dh is not None:
                hub_drone_cnt[dh["id"]] += 1

        def _hub_score(h: dict[str, Any]) -> float:
            demand = self._hub_demand_ema.get(h["id"], 0.0) + h["waiting_orders"] * 120.0
            return demand / (hub_drone_cnt.get(h["id"], 0) + 1.0)

        cur_sc = _hub_score(current_hub)
        best_h: dict[str, Any] | None = None
        best_gain = 0.0
        dock_r = max(0.0, self.hub_dock_radius - 1.5)
        for h in ns["hubs"]:
            if h["id"] == current_hub["id"]:
                continue
            if h["power_status"] == "OUTAGE" and h["waiting_orders"] == 0:
                continue
            eta, drain, haz = self._estimate_leg(
                drone["x"], drone["y"], h["x"], h["y"], drone["drone_class"], 0.0, ns, stop_radius=dock_r
            )
            if drone["battery"] < drain + self._safety_margin(drain, ns["wind"], haz, drone["drone_class"]) + 15.0:
                continue
            gain = _hub_score(h) - cur_sc - (eta * 18.0 + drain * 2.5)
            if gain > 140.0 and gain > best_gain:
                best_gain = gain
                best_h = h
        return best_h

    # ------------------------------------------------------------------
    # Main Per-Tick Pipeline
    # ------------------------------------------------------------------
    def decide(self, state: dict) -> list[dict]:
        ns = self._normalize_state(state)
        hubs = ns["hubs"]
        available = [o for o in ns["orders"] if o["status"] == "AVAILABLE"]

        hub_charge_load: dict[str, int] = {h["id"]: 0 for h in hubs}

        recon_assign = self._pick_recon_assignments(ns, hub_charge_load)

        free_drones: list[dict[str, Any]] = []
        for drone in ns["drones"]:
            if drone["crashed"]:
                self._plans.pop(drone["id"], None)
                self._charging_target.pop(drone["id"], None)
                continue
            did = drone["id"]
            if drone["cargo"] or did in recon_assign:
                continue

            ct = self._charging_target.get(did)
            if ct is not None and drone["battery"] >= ct - 0.5:
                self._charging_target.pop(did, None)
                ct = None

            if ct is None:
                free_drones.append(drone)

        new_assigns = self._assign_free_drones(free_drones, ns, available, hub_charge_load)
        for d in free_drones:
            did = d["id"]
            if did in new_assigns:
                self._plans[did] = new_assigns[did]
            else:
                self._plans.pop(did, None)

        actions: list[dict[str, Any]] = []
        for drone in ns["drones"]:
            if drone["crashed"]:
                continue
            did = drone["id"]
            try:
                act = self._decide_single_drone(
                    drone, ns, available, recon_assign, hub_charge_load
                )
            except Exception:
                dh = self._docked_hub(drone, hubs)
                if dh is not None:
                    act = {"type": "IDLE", "drone_id": did, "debug_label": "safe_exc"}
                else:
                    em = self._emergency_nearest_hub(drone["x"], drone["y"], drone, ns)
                    if em is not None:
                        act = {
                            "type": "MOVE",
                            "drone_id": did,
                            "x": em["x"],
                            "y": em["y"],
                            "debug_label": "safe_rtb",
                        }
                    else:
                        act = {"type": "IDLE", "drone_id": did, "debug_label": "safe_exc"}
            actions.append(act)

        return self._sanitize_actions(actions, ns)

    def _decide_single_drone(
        self,
        drone: dict[str, Any],
        ns: dict[str, Any],
        available: list[dict[str, Any]],
        recon_assign: dict[str, tuple[dict[str, Any], float, float]],
        hub_charge_load: dict[str, int],
    ) -> dict[str, Any]:
        did = drone["id"]
        bat = drone["battery"]
        max_bat = drone["max_battery"]
        tick = ns["tick"]
        hubs = ns["hubs"]
        hub_map = ns["hub_map"]
        order_map = ns["order_map"]
        docked_hub = self._docked_hub(drone, hubs)
        dock_r = max(0.0, self.hub_dock_radius - 1.5)
        deliv_r = max(0.0, self.delivery_radius - 1.5)

        # A. Immediate DELIVER if any carried order is in range
        if drone["cargo"]:
            cargo_orders = [order_map[oid] for oid in drone["cargo"] if oid in order_map]
            in_range = [
                o
                for o in cargo_orders
                if distance(drone["x"], drone["y"], o["x"], o["y"]) <= self.delivery_radius
            ]
            if in_range:
                deliv_drain = 0.0
                if docked_hub is None:
                    deliv_drain = 0.3 * (
                        STORM_BATTERY_MULT if in_storm(drone["x"], drone["y"], ns["storms"]) else 1.0
                    )
                    if in_nfz(drone["x"], drone["y"], ns["active_nfzs"]):
                        deliv_drain += NFZ_EXTRA_DRAIN
                if bat - 0.002 >= deliv_drain:
                    pick = max(
                        in_range,
                        key=lambda o: (
                            PRIORITY_RANK.get(o["priority"], 1),
                            -o["deadline_tick"],
                            o["base_reward"],
                            o["id"],
                        ),
                    )
                    return {
                        "type": "DELIVER",
                        "drone_id": did,
                        "order_id": pick["id"],
                        "debug_label": _label(f"T:del_{pick['id']}"),
                    }

        # B. Active charging / blackout evacuation when docked
        chg_target = self._charging_target.get(did)
        if docked_hub is not None:
            if chg_target is not None and bat < chg_target - 0.5:
                if docked_hub["power_status"] != "OUTAGE":
                    hub_charge_load[docked_hub["id"]] = hub_charge_load.get(docked_hub["id"], 0) + 1
                    return {
                        "type": "CHARGE",
                        "drone_id": did,
                        "hub_id": docked_hub["id"],
                        "debug_label": _label(f"C:{int(bat)}/{int(chg_target)}"),
                    }
                bend = docked_hub.get("blackout_end")
                rem_out = (int(bend) - tick) if bend is not None else 20
                alt_h, alt_eta, _ = self._best_return_hub(
                    drone["x"], drone["y"], drone, drone["payload_weight"], bat, ns, hub_charge_load, require_viable=True
                )
                if alt_h is not None and alt_h["id"] != docked_hub["id"] and rem_out > alt_eta + 5:
                    hub_charge_load[alt_h["id"]] = hub_charge_load.get(alt_h["id"], 0) + 1
                    return self._safe_move_action(
                        drone, alt_h["x"], alt_h["y"], ns, hub_charge_load, f"B:evac_{alt_h['id']}", stop_radius=dock_r, is_rtb=True
                    )
                return {"type": "IDLE", "drone_id": did, "debug_label": _label("B:wait_pwr")}
        else:
            if not self._endgame_hover_safe(drone["x"], drone["y"], bat, tick, ns):
                viable_h, _, _ = self._best_return_hub(
                    drone["x"], drone["y"], drone, drone["payload_weight"], bat, ns, hub_charge_load, require_viable=True
                )
                any_h = viable_h
                if any_h is None:
                    any_h, _, _ = self._best_return_hub(
                        drone["x"], drone["y"], drone, drone["payload_weight"], bat, ns, hub_charge_load, require_viable=False
                    )
                in_s_now = in_storm(drone["x"], drone["y"], ns["storms"])
                storm_rtb = in_s_now and (
                    (drone["drone_class"] == "HEAVY" and bat < 0.36 * max_bat)
                    or (drone["drone_class"] != "HEAVY" and bat < 0.30 * max_bat)
                )
                if chg_target is not None or bat < 0.24 * max_bat or storm_rtb or any_h is None:
                    self._plans.pop(did, None)
                    self._charging_target[did] = 0.85 * max_bat
                    tgt_h = viable_h or any_h or self._emergency_nearest_hub(drone["x"], drone["y"], drone, ns)
                    if tgt_h is not None:
                        hub_charge_load[tgt_h["id"]] = hub_charge_load.get(tgt_h["id"], 0) + 1
                        return self._safe_move_action(
                            drone, tgt_h["x"], tgt_h["y"], ns, hub_charge_load, f"C:rtb_{tgt_h['id']}", stop_radius=dock_r, is_rtb=True
                        )

        # C. Continue delivering loaded cargo
        if drone["cargo"]:
            cargo_orders = [order_map[oid] for oid in drone["cargo"] if oid in order_map]
            if cargo_orders:
                next_ord = self._choose_best_cargo_target(drone, cargo_orders, ns, hub_charge_load)
                ev = self._evaluate_trip(
                    drone["x"], drone["y"], tick, bat, drone, (next_ord,), ns, hub_charge_load
                )
                if ev is not None:
                    return self._safe_move_action(
                        drone,
                        next_ord["x"],
                        next_ord["y"],
                        ns,
                        hub_charge_load,
                        f"T:to_{next_ord['id']}",
                        stop_radius=deliv_r,
                        is_rtb=False,
                    )

                self._charging_target[did] = 0.90 * max_bat
                rtb_h, _, _ = self._best_return_hub(
                    drone["x"], drone["y"], drone, drone["payload_weight"], bat, ns, hub_charge_load, require_viable=True
                )
                if rtb_h is None:
                    rtb_h = self._emergency_nearest_hub(drone["x"], drone["y"], drone, ns)
                if rtb_h is not None:
                    if docked_hub is not None and docked_hub["id"] == rtb_h["id"]:
                        if rtb_h["power_status"] != "OUTAGE":
                            hub_charge_load[rtb_h["id"]] = hub_charge_load.get(rtb_h["id"], 0) + 1
                            return {
                                "type": "CHARGE",
                                "drone_id": did,
                                "hub_id": rtb_h["id"],
                                "debug_label": _label("C:cargo_chg"),
                            }
                        return {"type": "IDLE", "drone_id": did, "debug_label": _label("B:cargo_wait")}
                    hub_charge_load[rtb_h["id"]] = hub_charge_load.get(rtb_h["id"], 0) + 1
                    return self._safe_move_action(
                        drone, rtb_h["x"], rtb_h["y"], ns, hub_charge_load, f"C:c_rtb_{rtb_h['id']}", stop_radius=dock_r, is_rtb=True
                    )

        # D. Recon sweep
        if did in recon_assign:
            rz, aim_x, aim_y = recon_assign[did]
            return self._safe_move_action(
                drone, aim_x, aim_y, ns, hub_charge_load, f"S:{rz['id']}", stop_radius=0.0, is_rtb=False
            )

        # E. Execute assigned plan (LOAD at hub, CHARGE if needed, or fly to target hub)
        plan = self._plans.get(did)
        if plan is not None:
            thub = hub_map.get(plan["hub_id"])
            if thub is not None:
                if docked_hub is not None and docked_hub["id"] == thub["id"]:
                    need_bat = min(max_bat, float(plan.get("need_bat", 0.0)))
                    if bat + 1e-3 < need_bat and thub["power_status"] != "OUTAGE":
                        target_b = need_bat if self.features["partial_charge"] else 0.90 * max_bat
                        self._charging_target[did] = min(max_bat, target_b)
                        hub_charge_load[thub["id"]] = hub_charge_load.get(thub["id"], 0) + 1
                        return {
                            "type": "CHARGE",
                            "drone_id": did,
                            "hub_id": thub["id"],
                            "debug_label": _label(f"C:p_{int(bat)}/{int(target_b)}"),
                        }
                    load_ids = [
                        oid
                        for oid in plan["order_ids"]
                        if oid in order_map
                        and order_map[oid]["status"] == "AVAILABLE"
                        and order_map[oid]["hub_id"] == thub["id"]
                    ]
                    if load_ids:
                        self._plans.pop(did, None)
                        tag = f"T:ld_{len(load_ids)}_{order_map[load_ids[0]]['priority'][:3]}"
                        return {
                            "type": "LOAD",
                            "drone_id": did,
                            "hub_id": thub["id"],
                            "order_ids": load_ids,
                            "debug_label": _label(tag),
                        }
                    self._plans.pop(did, None)
                else:
                    return self._safe_move_action(
                        drone,
                        thub["x"],
                        thub["y"],
                        ns,
                        hub_charge_load,
                        f"T:hub_{thub['id']}",
                        stop_radius=dock_r,
                        is_rtb=False,
                    )

        # F. Idle behavior: top up battery, reposition to higher-demand hub, or park at hub
        if docked_hub is not None:
            if bat < max_bat - 0.5 and docked_hub["power_status"] != "OUTAGE":
                hub_charge_load[docked_hub["id"]] = hub_charge_load.get(docked_hub["id"], 0) + 1
                return {
                    "type": "CHARGE",
                    "drone_id": did,
                    "hub_id": docked_hub["id"],
                    "debug_label": _label("C:topup"),
                }
            repo_h = self._best_reposition_hub(drone, docked_hub, ns)
            if repo_h is not None:
                return self._safe_move_action(
                    drone, repo_h["x"], repo_h["y"], ns, hub_charge_load, f"T:repo_{repo_h['id']}", stop_radius=dock_r, is_rtb=False
                )
            return {"type": "IDLE", "drone_id": did, "debug_label": _label("C:dock")}

        if self._endgame_hover_safe(drone["x"], drone["y"], bat, tick, ns) and (ns["max_ticks"] - tick <= 12):
            return {"type": "IDLE", "drone_id": did, "debug_label": _label("T:end_hold")}
        park_h, _, _ = self._best_return_hub(
            drone["x"], drone["y"], drone, 0.0, bat, ns, hub_charge_load, require_viable=True
        )
        if park_h is None:
            if self._endgame_hover_safe(drone["x"], drone["y"], bat, tick, ns):
                return {"type": "IDLE", "drone_id": did, "debug_label": _label("T:end_hold")}
            park_h = self._emergency_nearest_hub(drone["x"], drone["y"], drone, ns)
        if park_h is not None:
            return self._safe_move_action(
                drone, park_h["x"], park_h["y"], ns, hub_charge_load, f"C:park_{park_h['id']}", stop_radius=dock_r, is_rtb=True
            )
        return {"type": "IDLE", "drone_id": did, "debug_label": _label("C:hover")}

    # ------------------------------------------------------------------
    # Shadow-State Output Sanitizer (Safety Shield)
    # ------------------------------------------------------------------
    def _sanitize_actions(
        self, raw_actions: list[dict[str, Any]], ns: dict[str, Any]
    ) -> list[dict[str, Any]]:
        drone_map = {d["id"]: d for d in ns["drones"] if not d["crashed"]}
        hub_map = ns["hub_map"]
        order_map = ns["order_map"]
        map_size = ns["map_size"]

        clean: list[dict[str, Any]] = []
        seen_drones: set[str] = set()
        sim_avail = {oid for oid, o in order_map.items() if o["status"] == "AVAILABLE"}
        sim_order_hub = {oid: o["hub_id"] for oid, o in order_map.items()}

        proposed: dict[str, dict[str, Any]] = {}
        for act in raw_actions:
            if not isinstance(act, dict):
                continue
            did = act.get("drone_id")
            if isinstance(did, str) and did in drone_map and did not in proposed:
                proposed[did] = act

        for drone in ns["drones"]:
            if drone["crashed"]:
                continue
            did = drone["id"]
            if did in seen_drones or did not in proposed:
                continue
            act = proposed[did]
            atype = act.get("type")
            lbl = _label(act.get("debug_label", atype or "act"))

            if atype == "MOVE":
                x = act.get("x")
                y = act.get("y")
                if _is_finite_num(x) and _is_finite_num(y):
                    fx = _clamp(float(x), 0.0, map_size)
                    fy = _clamp(float(y), 0.0, map_size)
                    clean.append(
                        {"type": "MOVE", "drone_id": did, "x": fx, "y": fy, "debug_label": lbl}
                    )
                    seen_drones.add(did)
                    continue

            elif atype == "LOAD":
                hid = act.get("hub_id")
                oids = act.get("order_ids")
                hub = hub_map.get(hid) if isinstance(hid, str) else None
                if (
                    hub is not None
                    and isinstance(oids, list)
                    and len(oids) > 0
                    and distance(drone["x"], drone["y"], hub["x"], hub["y"]) <= self.hub_dock_radius
                ):
                    valid_oids: list[str] = []
                    cur_w = drone["payload_weight"]
                    for oid in oids:
                        if (
                            isinstance(oid, str)
                            and oid in sim_avail
                            and sim_order_hub.get(oid) == hid
                            and oid not in valid_oids
                        ):
                            w = order_map[oid]["weight"]
                            if cur_w + w <= drone["max_payload"] + 1e-6:
                                valid_oids.append(oid)
                                cur_w += w
                    if valid_oids:
                        for oid in valid_oids:
                            sim_avail.discard(oid)
                        clean.append(
                            {
                                "type": "LOAD",
                                "drone_id": did,
                                "hub_id": hid,
                                "order_ids": valid_oids,
                                "debug_label": lbl,
                            }
                        )
                        seen_drones.add(did)
                        continue

            elif atype == "UNLOAD":
                hid = act.get("hub_id")
                oids = act.get("order_ids")
                hub = hub_map.get(hid) if isinstance(hid, str) else None
                if (
                    hub is not None
                    and isinstance(oids, list)
                    and len(oids) > 0
                    and distance(drone["x"], drone["y"], hub["x"], hub["y"]) <= self.hub_dock_radius
                ):
                    valid_oids = [
                        oid
                        for oid in oids
                        if isinstance(oid, str) and oid in drone["cargo"] and oid in order_map
                    ]
                    dedup_oids = list(dict.fromkeys(valid_oids))
                    if dedup_oids:
                        for oid in dedup_oids:
                            sim_avail.add(oid)
                            sim_order_hub[oid] = hid
                        clean.append(
                            {
                                "type": "UNLOAD",
                                "drone_id": did,
                                "hub_id": hid,
                                "order_ids": dedup_oids,
                                "debug_label": lbl,
                            }
                        )
                        seen_drones.add(did)
                        continue

            elif atype == "DELIVER":
                oid = act.get("order_id")
                if (
                    isinstance(oid, str)
                    and oid in drone["cargo"]
                    and oid in order_map
                    and distance(drone["x"], drone["y"], order_map[oid]["x"], order_map[oid]["y"])
                    <= self.delivery_radius
                ):
                    clean.append(
                        {"type": "DELIVER", "drone_id": did, "order_id": oid, "debug_label": lbl}
                    )
                    seen_drones.add(did)
                    continue

            elif atype == "CHARGE":
                hid = act.get("hub_id")
                hub = hub_map.get(hid) if isinstance(hid, str) else None
                if (
                    hub is not None
                    and distance(drone["x"], drone["y"], hub["x"], hub["y"]) <= self.hub_dock_radius
                ):
                    clean.append(
                        {"type": "CHARGE", "drone_id": did, "hub_id": hid, "debug_label": lbl}
                    )
                    seen_drones.add(did)
                    continue

            elif atype == "IDLE":
                clean.append({"type": "IDLE", "drone_id": did, "debug_label": lbl})
                seen_drones.add(did)
                continue

            clean.append({"type": "IDLE", "drone_id": did, "debug_label": "safe_idle"})
            seen_drones.add(did)

        return clean