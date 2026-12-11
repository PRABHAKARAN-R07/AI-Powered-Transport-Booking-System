"""Deterministic rate loading from company documents/DB and price calculation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional

from app.config import get_settings


@dataclass(frozen=True)
class VehicleRateRule:
    """Rate and capacity rule parsed from pricing.md and vehicle_capacity.md."""

    vehicle_type: str
    rate_per_km: float
    minimum_charge: float
    loading_charge: float
    unloading_charge: float
    toll_per_km: float
    max_capacity_tons: float
    body_type: str = ""


VEHICLE_ALIASES: Dict[str, str] = {
    "tata ace": "Tata Ace (Mini Truck)",
    "mini truck": "Tata Ace (Mini Truck)",
    "ace": "Tata Ace (Mini Truck)",
    "pickup": "Pickup 8ft (Bolero Pickup)",
    "pickup 8ft": "Pickup 8ft (Bolero Pickup)",
    "bolero": "Pickup 8ft (Bolero Pickup)",
    "bolero pickup": "Pickup 8ft (Bolero Pickup)",
    "eicher 14": "Eicher 14ft (Light Truck)",
    "eicher 14ft": "Eicher 14ft (Light Truck)",
    "14ft": "Eicher 14ft (Light Truck)",
    "eicher 17": "Eicher 17ft (Medium Truck)",
    "eicher 17ft": "Eicher 17ft (Medium Truck)",
    "17ft": "Eicher 17ft (Medium Truck)",
    "10 ton": "10-Ton Truck (Closed Container)",
    "10-ton": "10-Ton Truck (Closed Container)",
    "10 ton truck": "10-Ton Truck (Closed Container)",
    "10-ton truck": "10-Ton Truck (Closed Container)",
    "closed container": "10-Ton Truck (Closed Container)",
    "container": "10-Ton Truck (Closed Container)",
    "16 ton": "16-Ton Taurus (Heavy Truck)",
    "16-ton": "16-Ton Taurus (Heavy Truck)",
    "taurus": "16-Ton Taurus (Heavy Truck)",
    "16-ton taurus": "16-Ton Taurus (Heavy Truck)",
    "25 ton": "25-Ton Multi-Axle Trailer",
    "25-ton": "25-Ton Multi-Axle Trailer",
    "trailer": "25-Ton Multi-Axle Trailer",
    "multi-axle": "25-Ton Multi-Axle Trailer",
}

RESTRICTED_GOODS_KEYWORDS: Dict[str, str] = {
    "explosive": "Explosives, fireworks, and ammunition are prohibited.",
    "firework": "Explosives, fireworks, and ammunition are prohibited.",
    "cracker": "Fireworks/crackers are prohibited under hazardous goods policy.",
    "ammunition": "Ammunition and explosives are prohibited.",
    "lpg": "Flammable gases/liquids such as LPG cylinders are prohibited.",
    "petrol": "Flammable fuels (petrol/diesel) are prohibited.",
    "diesel": "Flammable fuels (petrol/diesel) are prohibited.",
    "hazardous chemical": "Hazardous chemicals and toxic substances are prohibited.",
    "toxic": "Toxic and hazardous substances are prohibited.",
    "radioactive": "Radioactive materials are prohibited.",
    "narcotic": "Narcotics and illegal contraband are prohibited.",
    "contraband": "Illegal contraband is prohibited.",
    "liquor": "Unlicensed liquor/alcohol is prohibited.",
    "alcohol": "Unlicensed liquor/alcohol is prohibited.",
    "livestock": "Live animals and livestock are prohibited.",
    "live animal": "Live animals and livestock are prohibited.",
    "cattle": "Live animals and livestock are prohibited.",
    "currency": "Currency, gold, jewellery, and bullion are prohibited.",
    "gold": "Currency, gold, jewellery, and bullion are prohibited.",
    "jewellery": "Currency, gold, jewellery, and bullion are prohibited.",
    "jewelry": "Currency, gold, jewellery, and bullion are prohibited.",
    "frozen": "Perishable frozen/cold-chain items requiring refrigerated reefers are not supported.",
    "cold-chain": "Cold-chain/refrigerated items are not supported.",
    "bio-medical": "Hazardous medical/bio-medical waste is prohibited.",
    "biomedical": "Hazardous medical/bio-medical waste is prohibited.",
}


def _parse_markdown_table(text: str) -> List[List[str]]:
    """Extract data rows from the first markdown table in text."""
    rows: List[List[str]] = []
    in_table = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(set(c) <= {"-", ":"} for c in cells if c):
                in_table = True
                continue
            if not in_table:
                in_table = True
                continue  # header row
            rows.append(cells)
        elif in_table:
            break
    return rows


def load_rate_rules_from_documents(
    documents_dir: Optional[Path] = None,
) -> Dict[str, VehicleRateRule]:
    """Parse vehicle pricing and capacity rules directly from markdown documents."""
    docs_path = documents_dir or get_settings().documents_dir
    pricing_text = (docs_path / "pricing.md").read_text(encoding="utf-8")
    capacity_text = (docs_path / "vehicle_capacity.md").read_text(encoding="utf-8")

    pricing_rows = _parse_markdown_table(pricing_text)
    capacity_rows = _parse_markdown_table(capacity_text)

    capacities: Dict[str, tuple[float, str]] = {}
    for row in capacity_rows:
        if len(row) >= 4:
            v_type = row[0]
            max_tons = float(row[1])
            body_type = row[3]
            capacities[v_type] = (max_tons, body_type)

    rules: Dict[str, VehicleRateRule] = {}
    for row in pricing_rows:
        if len(row) >= 6:
            v_type = row[0]
            max_tons, body_type = capacities.get(v_type, (0.0, ""))
            rules[v_type] = VehicleRateRule(
                vehicle_type=v_type,
                rate_per_km=float(row[1]),
                minimum_charge=float(row[2]),
                loading_charge=float(row[3]),
                unloading_charge=float(row[4]),
                toll_per_km=float(row[5]),
                max_capacity_tons=max_tons,
                body_type=body_type,
            )

    if not rules:
        raise ValueError("No vehicle rate rules could be parsed from pricing.md")
    return rules


def sync_rate_cards_to_db(
    db_path: Optional[Path] = None,
    documents_dir: Optional[Path] = None,
) -> int:
    """Sync parsed document rate rules into SQLite rate_cards table."""
    settings = get_settings()
    target_db = db_path or settings.database_path
    target_db.parent.mkdir(parents=True, exist_ok=True)
    rules = load_rate_rules_from_documents(documents_dir=documents_dir)

    with sqlite3.connect(target_db) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rate_cards (
                vehicle_type TEXT PRIMARY KEY,
                rate_per_km REAL NOT NULL,
                minimum_charge REAL NOT NULL,
                loading_charge REAL NOT NULL,
                unloading_charge REAL NOT NULL,
                toll_per_km REAL NOT NULL,
                max_capacity_tons REAL NOT NULL,
                body_type TEXT NOT NULL
            )
            """
        )
        for rule in rules.values():
            conn.execute(
                """
                INSERT INTO rate_cards (
                    vehicle_type, rate_per_km, minimum_charge,
                    loading_charge, unloading_charge, toll_per_km,
                    max_capacity_tons, body_type
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(vehicle_type) DO UPDATE SET
                    rate_per_km=excluded.rate_per_km,
                    minimum_charge=excluded.minimum_charge,
                    loading_charge=excluded.loading_charge,
                    unloading_charge=excluded.unloading_charge,
                    toll_per_km=excluded.toll_per_km,
                    max_capacity_tons=excluded.max_capacity_tons,
                    body_type=excluded.body_type
                """,
                (
                    rule.vehicle_type,
                    rule.rate_per_km,
                    rule.minimum_charge,
                    rule.loading_charge,
                    rule.unloading_charge,
                    rule.toll_per_km,
                    rule.max_capacity_tons,
                    rule.body_type,
                ),
            )
        conn.commit()
    return len(rules)


def resolve_vehicle_type(
    vehicle_type: str,
    rules: Optional[Dict[str, VehicleRateRule]] = None,
) -> VehicleRateRule:
    """Resolve user/agent vehicle name to canonical VehicleRateRule."""
    active_rules = rules or load_rate_rules_from_documents()
    raw = vehicle_type.strip().lower()
    if not raw:
        raise ValueError("Vehicle type cannot be empty.")

    for canonical, rule in active_rules.items():
        if canonical.lower() == raw:
            return rule

    for alias, canonical in VEHICLE_ALIASES.items():
        if alias == raw or alias in raw:
            if canonical in active_rules:
                return active_rules[canonical]

    for canonical, rule in active_rules.items():
        if raw in canonical.lower():
            return rule

    available = ", ".join(active_rules.keys())
    raise ValueError(f"Unknown vehicle type '{vehicle_type}'. Available: {available}")


def calculate_price(
    distance_km: float,
    vehicle_type: str,
    documents_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Deterministic freight price calculator using document/DB rate rules.

    Formula:
        max(distance_km * rate_per_km, minimum_charge) + loading + unloading + toll_estimate
    """
    if distance_km <= 0:
        raise ValueError("distance_km must be greater than 0.")

    rules = load_rate_rules_from_documents(documents_dir=documents_dir)
    rule = resolve_vehicle_type(vehicle_type, rules=rules)

    raw_freight = round(distance_km * rule.rate_per_km, 2)
    base_freight = round(max(raw_freight, rule.minimum_charge), 2)
    minimum_applied = raw_freight < rule.minimum_charge
    toll_estimate = round(distance_km * rule.toll_per_km, 2)
    total_price = round(
        base_freight + rule.loading_charge + rule.unloading_charge + toll_estimate,
        2,
    )

    return {
        "vehicle_type": rule.vehicle_type,
        "max_capacity_tons": rule.max_capacity_tons,
        "distance_km": round(float(distance_km), 1),
        "rate_per_km": rule.rate_per_km,
        "minimum_charge": rule.minimum_charge,
        "minimum_charge_applied": minimum_applied,
        "base_freight": base_freight,
        "loading_charge": rule.loading_charge,
        "unloading_charge": rule.unloading_charge,
        "toll_per_km": rule.toll_per_km,
        "toll_estimate": toll_estimate,
        "total_approximate_price": total_price,
        "currency": "INR",
        "is_approximate": True,
        "fictional_sample_rates": True,
        "disclaimer": (
            "This is an approximate estimate using sample rates only. "
            "Our operations team will confirm truck availability and final pricing."
        ),
    }


def suggest_vehicle_for_weight(
    weight_tons: float,
    goods_type: str = "",
    documents_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Deterministically select the smallest vehicle capable of carrying weight_tons."""
    if weight_tons <= 0:
        raise ValueError("weight_tons must be greater than 0.")

    rules = load_rate_rules_from_documents(documents_dir=documents_dir)
    sorted_rules = sorted(rules.values(), key=lambda r: r.max_capacity_tons)
    max_supported = sorted_rules[-1].max_capacity_tons

    if weight_tons > max_supported:
        return {
            "overweight": True,
            "requested_weight_tons": weight_tons,
            "max_supported_tons": max_supported,
            "suggested_vehicle": None,
            "message": (
                f"Requested weight ({weight_tons} tons) exceeds our largest single-vehicle "
                f"capacity ({max_supported} tons). This request must be sent to our team "
                "for a manual quotation."
            ),
        }

    for rule in sorted_rules:
        if rule.max_capacity_tons >= weight_tons:
            return {
                "overweight": False,
                "requested_weight_tons": weight_tons,
                "max_supported_tons": max_supported,
                "suggested_vehicle": rule.vehicle_type,
                "max_capacity_tons": rule.max_capacity_tons,
                "body_type": rule.body_type,
                "rate_per_km": rule.rate_per_km,
                "goods_type": goods_type,
            }

    return {"overweight": True, "requested_weight_tons": weight_tons, "suggested_vehicle": None}


def load_service_cities_from_documents(
    documents_dir: Optional[Path] = None,
) -> List[str]:
    """Parse supported service city names and aliases from service_locations.md."""
    docs_path = documents_dir or get_settings().documents_dir
    text = (docs_path / "service_locations.md").read_text(encoding="utf-8")

    cities: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("- **"):
            match = re.match(r"-\s*\*\*([^*]+)\*\*(.*)", stripped)
            if match:
                main = match.group(1).strip()
                rest = match.group(2).strip()
                # Extract main name and parenthetical aliases
                base_name = re.sub(r"\s*\([^)]*\)", "", main).strip()
                if base_name:
                    cities.append(base_name.lower())
                for paren in re.findall(r"\(([^)]+)\)", main + " " + rest):
                    for part in re.split(r"[,/]", paren):
                        cleaned = re.sub(r"\bincluding\b", "", part, flags=re.I).strip()
                        if cleaned and len(cleaned) > 2:
                            cities.append(cleaned.lower())
    # Deduplicate preserving order
    seen = set()
    unique: List[str] = []
    for city in cities:
        if city not in seen:
            seen.add(city)
            unique.append(city)
    return unique


def check_service_location(
    pickup: str,
    delivery: str,
    pickup_state: str = "",
    delivery_state: str = "",
    documents_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify whether both pickup and delivery are within our Tamil Nadu service network."""
    supported = load_service_cities_from_documents(documents_dir=documents_dir)
    allowed_states = {"tamil nadu", "puducherry", "pondicherry"}

    def _is_served(place: str, state: str) -> bool:
        p_low = place.strip().lower()
        s_low = state.strip().lower()
        if s_low:
            if s_low in allowed_states:
                return True
            return False
        return any(city == p_low or city in p_low or p_low in city for city in supported)

    pickup_ok = _is_served(pickup, pickup_state)
    delivery_ok = _is_served(delivery, delivery_state)
    served = pickup_ok and delivery_ok

    unsupported: List[str] = []
    if not pickup_ok:
        unsupported.append(pickup.strip())
    if not delivery_ok:
        unsupported.append(delivery.strip())

    message = (
        "Both pickup and delivery locations are within our Tamil Nadu service network."
        if served
        else (
            f"Sorry, we do not serve {', '.join(unsupported)} yet as we currently operate "
            "only within Tamil Nadu (and Puducherry). Would you like our team to call you back "
            "to check partner carrier options?"
        )
    )

    return {
        "served": served,
        "pickup": pickup.strip(),
        "delivery": delivery.strip(),
        "pickup_served": pickup_ok,
        "delivery_served": delivery_ok,
        "unsupported_locations": unsupported,
        "message": message,
    }


def check_restricted_goods(goods_type: str) -> Dict[str, Any]:
    """Check whether goods_type matches any restricted/prohibited goods policy."""
    lower = goods_type.strip().lower()
    for keyword, reason in RESTRICTED_GOODS_KEYWORDS.items():
        if keyword in lower:
            return {
                "restricted": True,
                "goods_type": goods_type.strip(),
                "reason": reason,
            }
    return {
        "restricted": False,
        "goods_type": goods_type.strip(),
        "reason": "",
    }
