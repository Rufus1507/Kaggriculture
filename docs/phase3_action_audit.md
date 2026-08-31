# Phase 3 Action Space Expansion & Action Masking Audit

## 1. Canonical Action Space (27 Actions)

The discrete action space for Kaggriculture RL consists of exactly **27 discrete actions** (Action IDs `0..26`).

| ID | Action Enum | Engine Action Format | Category | Description |
|:---:|---|---|---|---|
| **0** | `Action.NORTH` | `["NORTH"]` | Movement | Move North (y - 1) |
| **1** | `Action.SOUTH` | `["SOUTH"]` | Movement | Move South (y + 1) |
| **2** | `Action.EAST` | `["EAST"]` | Movement | Move East (x + 1) |
| **3** | `Action.WEST` | `["WEST"]` | Movement | Move West (x - 1) |
| **4** | `Action.PASS` | `["PASS"]` | Control | No operation / Fallback (Always legal in non-terminal states) |
| **5** | `Action.WATER` | `["WATER"]` | Agriculture | Water unwatered plant on current tile |
| **6** | `Action.HARVEST` | `["HARVEST"]` | Agriculture | Harvest mature crop / animal product with `yield_units > 0` |
| **7** | `Action.DIG` | `["DIG"]` | Agriculture | Clear plant, weed, or empty coop/pasture tile |
| **8** | `Action.DROP` | `["DROP"]` | Shed / Inventory | Deposit carried inventory into shed when at shed |
| **9** | `Action.PLANT_WHEAT` | `["PLANT", "WHEAT"]` | Agriculture | Plant Wheat on empty, unlocked tile |
| **10** | `Action.PLANT_CARROT` | `["PLANT", "CARROT"]` | Agriculture | Plant Carrot on empty, unlocked tile |
| **11** | `Action.PLANT_TOMATO` | `["PLANT", "TOMATO"]` | Agriculture | Plant Tomato on empty, unlocked tile |
| **12** | `Action.PLANT_STRAWBERRY`| `["PLANT", "STRAWBERRY"]`| Agriculture | Plant Strawberry on empty, unlocked tile |
| **13** | `Action.PLANT_MELON` | `["PLANT", "MELON"]` | Agriculture | Plant Melon on empty, unlocked tile |
| **14** | `Action.FERTILIZE` | `["FERTILIZE"]` | Agriculture | Apply fertilizer from inventory to plant tile |
| **15** | `Action.BUILD_COOP` | `["BUILD_COOP"]` | Infrastructure | Build poultry coop on empty tile |
| **16** | `Action.BUILD_PASTURE` | `["BUILD_PASTURE"]` | Infrastructure | Build livestock pasture on empty tile |
| **17** | `Action.CARE` | `["CARE"]` | Livestock | Care for / pet animal on current tile |
| **18** | `Action.FEED` | `["FEED"]` | Livestock | Feed wheat to animal on current tile |
| **19** | `Action.COLLECT_FERTILIZER`| `["COLLECT_FERTILIZER"]`| Livestock | Collect organic fertilizer from animal |
| **20** | `Action.PICKUP_WHEAT` | `["PICKUP", "WHEAT"]` | Shed / Inventory | Retrieve wheat feed from shed into inventory |
| **21** | `Action.PICKUP_GOOSE` | `["PICKUP", "GOOSE"]` | Shed / Inventory | Retrieve goose from shed into inventory |
| **22** | `Action.PICKUP_COW` | `["PICKUP", "COW"]` | Shed / Inventory | Retrieve cow from shed into inventory |
| **23** | `Action.PICKUP_SHEEP` | `["PICKUP", "SHEEP"]` | Shed / Inventory | Retrieve sheep from shed into inventory |
| **24** | `Action.PLACE_GOOSE` | `["PLACE", "GOOSE"]` | Livestock / Shed | Place goose into coop or deposit into shed |
| **25** | `Action.PLACE_COW` | `["PLACE", "COW"]` | Livestock / Shed | Place cow into pasture or deposit into shed |
| **26** | `Action.PLACE_SHEEP` | `["PLACE", "SHEEP"]` | Livestock / Shed | Place sheep into pasture or deposit into shed |

---

## 2. Clarification on Specification & COLLECT_MILK

1. **Original Specification Groups vs. Canonical Engine Action Contract**:
   The original Phase 3 specification described logical action groups. The final implementation follows the canonical Kaggriculture engine action contract and therefore retains `PASS` at ID 4 and the exact engine-defined action ordering (`0..26`).

2. **COLLECT_MILK Resolution**:
   In the Kaggle Kaggriculture game engine (`reference/kaggle-environments/kaggle_environments/envs/kaggriculture/kaggriculture.py`), all animal product harvesting (`MILK`, `EGG`, `WOOL`) is handled through the canonical `HARVEST` action (Action ID 6) on an animal tile when `yield_units > 0`. There is no separate `COLLECT_MILK` opcode in the game engine. Therefore, `COLLECT_MILK` is represented by `HARVEST` and is not a separate discrete action.

---

## 3. Action Mask Legality Rules

The action mask strictly models game engine validity (`_apply_unit_action()`):

- **Movement (0..3)**: Legal if destination `0 <= nx < 10 and 0 <= ny < 10`.
- **PASS (4)**: Always legal in any non-terminal state.
- **WATER (5)**: Legal on `PLANT` tile that has not been watered today and is not `LOCKED`.
- **HARVEST (6)**: Legal on `PLANT` or animal tile with `yield_units > 0` and not `LOCKED`.
- **DIG (7)**: Legal on any non-empty tile that is not `LOCKED` and does not contain a placed animal.
- **DROP (8)**: Legal when standing on a shed-access tile (`(4,4), (5,4), (4,5), (5,5)`), farmer inventory is not empty, and shed capacity (100) is not exceeded.
- **PLANT (9..13)**: Legal on an empty unlocked non-shed tile when seeds for that crop are available (`seeds[crop] > 0`).
- **FERTILIZE (14)**: Legal on a `PLANT` tile when `inv["FERTILIZER"] > 0` and tile is not `LOCKED`.
- **BUILD_COOP (15), BUILD_PASTURE (16)**: Legal on an empty unlocked non-shed tile.
- **CARE (17)**: Legal on an animal tile that has not been cared for today and is not `LOCKED`.
- **FEED (18)**: Legal on an animal tile that has not been fed today, farmer has `WHEAT > 0` in inventory, and tile is not `LOCKED`.
- **COLLECT_FERTILIZER (19)**: Legal on an animal tile where `fertilizer_available == True` and tile is not `LOCKED`.
- **PICKUP_WHEAT (20)**: Legal at shed when shed has `WHEAT > 0` and farmer inventory can accept wheat.
- **PICKUP_ANIMAL (21..23)**: Legal at shed when shed has that animal and farmer inventory is completely empty.
- **PLACE_ANIMAL (24..26)**: Legal when farmer has that animal in inventory AND (standing on a matching empty structure (`COOP` for Goose, `PASTURE` for Cow/Sheep) OR standing at shed to return animal).

---

## 4. API Compatibility

- **`get_action_mask(state) -> np.ndarray(bool)`** is the **canonical** API for all policy masking and verification.
- **`action_mask(obs) -> np.ndarray(float32)`** is the **legacy compatibility adapter** returning `float32` arrays for Gym environment wrappers.
- Both APIs produce identical semantic masks.
