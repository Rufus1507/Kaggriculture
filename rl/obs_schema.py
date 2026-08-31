"""
rl/obs_schema.py — Declarative Schema & Structure for Kaggriculture Observation Vector.

Single Source of Truth for the 558-dimensional observation vector used in RL.
Categorized into 8 canonical game-rule-verified groups:
  1. Time
  2. Labor (Farmer)
  3. Economy
  4. Farm (Crops & Seeds)
  5. Market (Prices, Trends, Volatilities, Shed Inventory)
  6. Land (Grid Layout, Locked/Empty Tiles, Infrastructure)
  7. Livestock (Animals on Farm, Shed Animals, Care/Feed Status)
  8. Opponent (Opponent Economy, Crops, Weeds, Animals, Infrastructure)

Game Rules Source Verification (kaggle_environments/envs/kaggriculture/kaggriculture.py):
  - Debt / Loans: Verified NO debt/loan mechanics exist in Kaggriculture. No dummy fields used.
  - Labor: Primary farmer controlled by agent (pos + inventory flags). Ephemeral hired hands
    drop inventory to shed at day end.
  - Max limits: boardSize=10, episodeSteps=720, turnsPerDay=24, N_DAYS=30, maxMoneyNorm=20000,
    shedCap=100, maxPriceNorm=800.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

# ─── Constants & Limits (from game source) ────────────────────────────────────
BOARD_SIZE: int = 10
EPISODE_STEPS: int = 720
TURNS_PER_DAY: int = 24
N_DAYS: int = EPISODE_STEPS // TURNS_PER_DAY   # 30
STARTING_MONEY: float = 3000.0
SHED_CAPACITY: int = 100
MAX_MONEY_NORM: float = 20000.0

CROP_NAMES: List[str] = ["WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON"]
ANIMAL_NAMES: List[str] = ["GOOSE", "COW", "SHEEP"]
PRODUCT_NAMES: List[str] = [
    "WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON",
    "EGG", "MILK", "WOOL", "FERTILIZER"
]

CROP_MAX_YIELD: Dict[str, int] = {
    "WHEAT": 6, "CARROT": 4, "TOMATO": 4, "STRAWBERRY": 4, "MELON": 6,
}
GLOBAL_MAX_YIELD: int = 6

MARKET_BASE_PRICES: Dict[str, float] = {
    "WHEAT": 25, "CARROT": 35, "TOMATO": 60, "STRAWBERRY": 120, "MELON": 250,
    "EGG": 50, "MILK": 160, "WOOL": 200, "FERTILIZER": 100,
}
MAX_PRICE_NORM: float = 800.0
MAX_TREND_NORM: float = 5.0
MAX_VOLATILITY_NORM: float = 0.5

# Tile type IDs
TILE_EMPTY: int = 0
TILE_LOCKED: int = 1
TILE_WEED: int = 2
TILE_COOP: int = 3
TILE_PASTURE: int = 4
TILE_PLANT: int = 5
TILE_ANIMAL: int = 6

CROP_TO_ID: Dict[str, int] = {c: i + 1 for i, c in enumerate(CROP_NAMES)}     # 1-5
ANIMAL_TO_ID: Dict[str, int] = {a: i + 6 for i, a in enumerate(ANIMAL_NAMES)} # 6-8

TOTAL_OBS_SIZE: int = 558
OBS_SIZE: int = TOTAL_OBS_SIZE


# ─── Declarative Block Schema ─────────────────────────────────────────────────

@dataclass(frozen=True)
class ObsBlock:
    """A contiguous block of features in the observation vector."""
    name: str
    group: str
    start: int
    size: int
    fields: List[str]
    normalize: str
    bounds: Tuple[float, float] = (0.0, 1.0)
    description: str = ""

    @property
    def end(self) -> int:
        return self.start + self.size

    @property
    def slice(self) -> slice:
        return slice(self.start, self.end)


# ─── Registry of All Observation Blocks (Total: 558 Dims) ─────────────────────

def _generate_tile_fields() -> List[str]:
    f = []
    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            f.extend([
                f"tile_{x}_{y}_type",
                f"tile_{x}_{y}_crop_or_animal_id",
                f"tile_{x}_{y}_age",
                f"tile_{x}_{y}_yield",
                f"tile_{x}_{y}_status",
            ])
    return f


OBS_BLOCKS: List[ObsBlock] = [
    ObsBlock(
        name="time",
        group="Time",
        start=0,
        size=2,
        fields=["step", "day"],
        normalize="step / 719.0, day / 29.0",
        description="Temporal progression of episode (0-719 steps, 0-29 days)",
    ),
    ObsBlock(
        name="labor_farmer_pos",
        group="Labor",
        start=2,
        size=2,
        fields=["farmer_x", "farmer_y"],
        normalize="farmer_x / 9.0, farmer_y / 9.0",
        description="Current grid coordinates of the primary farmer",
    ),
    ObsBlock(
        name="economy_money",
        group="Economy",
        start=4,
        size=1,
        fields=["money"],
        normalize="money / 20000.0 (clamped to [0, 1])",
        description="Current liquid cash / money balance",
    ),
    ObsBlock(
        name="farm_seeds",
        group="Farm",
        start=5,
        size=5,
        fields=[f"seed_{crop}" for crop in CROP_NAMES],
        normalize="seed_count / 20.0",
        description="Seed inventory counts for all 5 crop types",
    ),
    ObsBlock(
        name="market_shed",
        group="Market",
        start=10,
        size=9,
        fields=[f"shed_{prod}" for prod in PRODUCT_NAMES],
        normalize="shed_count / 100.0 (SHED_CAPACITY)",
        description="Harvested crops & animal products stored in farm shed",
    ),
    ObsBlock(
        name="market_prices",
        group="Market",
        start=19,
        size=9,
        fields=[f"price_{prod}" for prod in PRODUCT_NAMES],
        normalize="price / 800.0 (MAX_PRICE_NORM)",
        description="Current raw market selling prices for all 9 products",
    ),
    ObsBlock(
        name="market_trends",
        group="Market",
        start=28,
        size=9,
        fields=[f"trend_{prod}" for prod in PRODUCT_NAMES],
        normalize="(price_trend / 5.0) * 0.5 + 0.5 (0.5=flat, 1.0=rising, 0.0=falling)",
        description="Rolling price trend rate of change ($/turn) over 24 turns",
    ),
    ObsBlock(
        name="market_volatilities",
        group="Market",
        start=37,
        size=9,
        fields=[f"volatility_{prod}" for prod in PRODUCT_NAMES],
        normalize="volatility / 0.5 (std / mean)",
        description="Rolling price volatility over 24 turns",
    ),
    ObsBlock(
        name="farm_tiles",
        group="Land / Farm / Livestock",
        start=46,
        size=500,
        fields=_generate_tile_fields(),
        normalize="type / 6.0, id / 8.0, age / 30.0, yield / 6.0, status [watered=1.0 or fed=0.5+cared=0.25+fert=0.25]",
        description="10x10 farm grid (100 tiles x 5 channels: type, entity_id, age, yield, status)",
    ),
    ObsBlock(
        name="opponent_summary",
        group="Opponent",
        start=546,
        size=8,
        fields=[
            "opp_money",
            "opp_plants",
            "opp_weeds",
            "opp_geese",
            "opp_cows",
            "opp_sheep",
            "opp_coops",
            "opp_pastures",
        ],
        normalize="opp_money / 20000.0, plants / 100.0, weeds / 100.0, animals_and_buildings / 20.0",
        description="Aggregated summary of opponent's financial and farm state",
    ),
    ObsBlock(
        name="livestock_labor_signals",
        group="Livestock / Labor",
        start=554,
        size=4,
        fields=[
            "farmer_inv_has_goose",
            "farmer_inv_has_large_animal",
            "farmer_inv_wheat_feed",
            "shed_animals_total",
        ],
        normalize="has_goose (0/1), has_cow_or_sheep (0/1), wheat_count / 5.0, shed_animals / 5.0",
        description="Key livestock handling signals for farmer inventory and shed animal count",
    ),
]

# Quick lookup mappings
BLOCK_MAP: Dict[str, ObsBlock] = {b.name: b for b in OBS_BLOCKS}

CANONICAL_8_GROUPS: List[str] = [
    "Time",
    "Labor",
    "Economy",
    "Farm",
    "Market",
    "Land",
    "Livestock",
    "Opponent",
]


# ─── Helper Functions ─────────────────────────────────────────────────────────

def get_block(name: str) -> ObsBlock:
    """Retrieve block metadata by name."""
    if name not in BLOCK_MAP:
        raise KeyError(f"Unknown ObsBlock name: '{name}'. Available: {list(BLOCK_MAP.keys())}")
    return BLOCK_MAP[name]


def get_blocks_by_group(group_name: str) -> List[ObsBlock]:
    """Retrieve all blocks associated with a specific canonical group."""
    matched = []
    for b in OBS_BLOCKS:
        if group_name.lower() in b.group.lower():
            matched.append(b)
    return matched


def slice_block(vec: np.ndarray, block_name: str) -> np.ndarray:
    """Extract slice of vector corresponding to block_name."""
    block = get_block(block_name)
    return vec[block.slice]


def validate_obs_vector(vec: np.ndarray) -> Tuple[bool, List[str]]:
    """
    Validate that an observation vector conforms to schema specifications.
    Returns:
        (is_valid: bool, issues: List[str])
    """
    issues = []
    if not isinstance(vec, np.ndarray):
        issues.append(f"Expected np.ndarray, got {type(vec)}")
        return False, issues

    if vec.shape != (TOTAL_OBS_SIZE,):
        issues.append(f"Expected shape ({TOTAL_OBS_SIZE},), got {vec.shape}")

    if vec.dtype != np.float32:
        issues.append(f"Expected dtype np.float32, got {vec.dtype}")

    if np.isnan(vec).any():
        nan_indices = np.where(np.isnan(vec))[0].tolist()
        issues.append(f"NaN values detected at indices: {nan_indices[:10]}")

    if np.isinf(vec).any():
        inf_indices = np.where(np.isinf(vec))[0].tolist()
        issues.append(f"Inf values detected at indices: {inf_indices[:10]}")

    min_val = float(np.min(vec)) if len(vec) > 0 else 0.0
    max_val = float(np.max(vec)) if len(vec) > 0 else 0.0

    if min_val < -1e-5:
        issues.append(f"Values below 0.0 found: min={min_val}")
    if max_val > 1.0 + 1e-5:
        issues.append(f"Values above 1.0 found: max={max_val}")

    return len(issues) == 0, issues


def decode_obs_dict(vec: np.ndarray) -> Dict[str, Any]:
    """
    Decode an observation vector into a human-readable dictionary of named fields.
    Useful for logging, debugging, and testing schema coverage.
    """
    if len(vec) != TOTAL_OBS_SIZE:
        raise ValueError(f"Vector size {len(vec)} does not match TOTAL_OBS_SIZE {TOTAL_OBS_SIZE}")

    out: Dict[str, Any] = {}

    # Time
    time_sl = slice_block(vec, "time")
    out["step"] = int(round(time_sl[0] * (EPISODE_STEPS - 1)))
    out["day"] = int(round(time_sl[1] * (N_DAYS - 1)))

    # Labor / Farmer Pos
    labor_sl = slice_block(vec, "labor_farmer_pos")
    out["farmer_x"] = int(round(labor_sl[0] * (BOARD_SIZE - 1)))
    out["farmer_y"] = int(round(labor_sl[1] * (BOARD_SIZE - 1)))

    # Economy
    econ_sl = slice_block(vec, "economy_money")
    out["money"] = float(round(econ_sl[0] * MAX_MONEY_NORM, 2))

    # Farm Seeds
    seeds_sl = slice_block(vec, "farm_seeds")
    out["seeds"] = {c: int(round(seeds_sl[i] * 20.0)) for i, c in enumerate(CROP_NAMES)}

    # Market Shed
    shed_sl = slice_block(vec, "market_shed")
    out["shed"] = {p: int(round(shed_sl[i] * SHED_CAPACITY)) for i, p in enumerate(PRODUCT_NAMES)}

    # Market Prices
    prices_sl = slice_block(vec, "market_prices")
    out["prices"] = {p: float(round(prices_sl[i] * MAX_PRICE_NORM, 2)) for i, p in enumerate(PRODUCT_NAMES)}

    # Market Trends
    trends_sl = slice_block(vec, "market_trends")
    out["trends"] = {p: float(round((trends_sl[i] - 0.5) * 2 * MAX_TREND_NORM, 2)) for i, p in enumerate(PRODUCT_NAMES)}

    # Market Volatilities
    vol_sl = slice_block(vec, "market_volatilities")
    out["volatilities"] = {p: float(round(vol_sl[i] * MAX_VOLATILITY_NORM, 3)) for i, p in enumerate(PRODUCT_NAMES)}

    # Opponent
    opp_sl = slice_block(vec, "opponent_summary")
    out["opp_money"] = float(round(opp_sl[0] * MAX_MONEY_NORM, 2))
    out["opp_plants"] = int(round(opp_sl[1] * 100.0))
    out["opp_weeds"] = int(round(opp_sl[2] * 100.0))
    out["opp_geese"] = int(round(opp_sl[3] * 20.0))
    out["opp_cows"] = int(round(opp_sl[4] * 20.0))
    out["opp_sheep"] = int(round(opp_sl[5] * 20.0))
    out["opp_coops"] = int(round(opp_sl[6] * 20.0))
    out["opp_pastures"] = int(round(opp_sl[7] * 20.0))

    # Livestock / Farmer signals
    sig_sl = slice_block(vec, "livestock_labor_signals")
    out["farmer_has_goose"] = bool(sig_sl[0] > 0.5)
    out["farmer_has_large_animal"] = bool(sig_sl[1] > 0.5)
    out["farmer_wheat_feed"] = int(round(sig_sl[2] * 5.0))
    out["shed_animals_total"] = int(round(sig_sl[3] * 5.0))

    return out
