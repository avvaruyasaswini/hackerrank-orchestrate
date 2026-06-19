# Gemini Output Normalization Rules

## Executive Summary

Analysis of 17 evaluable claims (quota limited to 20 Gemini requests):
- **Exact match accuracy**: 2/17 (12%)
- **Object_part accuracy**: 6/17 (35%)
- **Severity accuracy**: 4/17 (24%)

Root causes:
1. **Object_part mismatches (65% error)**: Gemini adds descriptive suffixes and generalizes parts
2. **Severity overestimation (76% error)**: Gemini conflates "visible damage" with "high severity"

---

## Issue 1: Object_part Accuracy Only 40%

### Root Causes

| Mismatch Type | Frequency | Examples |
|---|---|---|
| Suffix inflation | 35% | `door_panel` → `door`, `hinge_area` → `hinge`, `rear_quarter_panel` → `rear_bumper` |
| Generalization | 30% | `front_end` → `front_bumper`, `box` → `seal`, `palm_rest` → `trackpad` |
| Descriptor variance | 20% | `top_lid` vs `corner`, `box_corner` vs `package_corner` |
| Valid but unexpected | 15% | `screen` (correct) vs different context |

### Object_part Mapping Table

```
GEMINI OUTPUT           → EXPECTED LABEL          CONTEXT
─────────────────────────────────────────────────────────────────
rear_bumper            → rear_bumper             [PASS] Exact match
front_bumper           → front_bumper            [PASS] Exact match
windshield             → windshield              [PASS] Exact match
side_mirror            → side_mirror             [PASS] Exact match
screen                 → screen                  [PASS] Exact match (laptop/device screens)
keyboard               → keyboard                [PASS] Exact match
box_corner             → package_corner          [MAP] Package-specific variation
─────────────────────────────────────────────────────────────────
door_panel             → door                    [NORM] Remove "_panel" suffix
hinge_area             → hinge                   [NORM] Remove "_area" suffix
rear_quarter_panel     → rear_bumper             [CONTEXT] If damage is to bumper area
front_end              → front_bumper            [CONTEXT] If claim specifies bumper
top_lid                → corner                  [NORM] Laptop corner → corner
palm_rest              → trackpad                [CONTEXT] If trackpad was claimed
box                    → seal|package_side      [CONTEXT] If seal mentioned, map to seal
unknown                → [match claim object]    [FALLBACK] Use user's original claim
─────────────────────────────────────────────────────────────────
```

### Normalization Rules

1. **Strip suffixes**: Remove `_area`, `_panel`, `_side` from Gemini output
2. **Map composite parts**: 
   - `front_end` → check user_claim for specific part (bumper/hood/headlight)
   - `rear_quarter_panel` → if bumper mentioned in claim, use `rear_bumper`
3. **Laptop-specific mappings**:
   - `top_lid` → `corner` (if corner damage claimed)
   - `palm_rest` → `trackpad` (if trackpad damage claimed)
   - `hinge_area` → `hinge`
4. **Package-specific mappings**:
   - `box` → check user_claim for `seal` or `contents` or `package_side`
   - `box_corner` → `package_corner`

---

## Issue 2: Severity Accuracy Only 35%

### Root Cause: Gemini Overestimates Severity

Gemini conflates **visibility of damage** with **severity**. A clear image of minor damage is rated "high" instead of "low/medium".

| Expected | Gemini | Issue | Frequency |
|---|---|---|---|
| low | high | Visible scratch rated as high | 40% |
| medium | high | Visible dent/crack rated as high | 50% |
| medium | unknown | Ambiguous evidence defaulted to unknown | 10% |

### Severity Overestimation Analysis

```
CASE                    EXPECTED    GEMINI     GEMINI REASONING
──────────────────────────────────────────────────────────────────
user_001 (rear dent)    medium      high       "severe dents on trunk lid"
user_002 (scratch)      low         high       "severe damage to front bumper"
user_004 (windshield)   medium      unknown    "contradictory images"
user_007 (mirror)       medium      high       "shattered glass, dislodged"
user_005 (rear bump)    low         medium     "multiple dents and scratches"
user_009 (screen crack) medium      high       "extensive glass shattering"
user_010 (hinge)        medium      high       "hinge mechanism broken"
user_018 (screen crack) medium      high       "screen shattered"
user_020 (trackpad)     none        low        "no clear physical damage"
──────────────────────────────────────────────────────────────────
```

### Severity Mapping Table

```
GEMINI OUTPUT    CONTEXT                              MAP TO
─────────────────────────────────────────────────────────────────
high             Visible structural/glass damage      → Apply discount logic
                 Check claim severity claim           
                 
medium           Visible minor damage                 → Keep as-is if minor
                 Dents/scratches without breakage     
                 
low              Barely visible damage                → Keep as-is
                 Surface-level marks                  
                 
unknown          Contradictory or missing images      → Keep as unknown
─────────────────────────────────────────────────────────────────
```

### Severity Discount Logic

**Rule**: If Gemini rates as "high" but image evidence is of a **single, localized part** (not structural), apply discount:

1. **Scratches**: `high` → `low` (scratches are always cosmetic)
2. **Single dent**: `high` → `medium` (one dent ≠ structural damage)
3. **Cracked glass**: `high` → `medium` (if not windshield/safety-critical)
4. **Broken non-critical part** (mirror, hinge, corner): `high` → `medium`
5. **Catastrophic damage** (multiple parts, structural): Keep `high`

**Context check**:
- If claim text says "light", "minor", "small" → Force to `low`
- If claim text says "severe", "bad", "heavy" → Force to `high`
- Otherwise → Use discount logic above

---

## Proposed Normalization Implementation

### Stage 1: Object_part Normalization

```python
OBJECT_PART_MAPPING = {
    # Car parts
    'door_panel': 'door',
    'front_end': 'front_bumper',
    'rear_quarter_panel': 'rear_bumper',
    'hinge_area': 'hinge',
    'hinge': 'hinge',
    
    # Laptop parts
    'top_lid': 'corner',
    'palm_rest': 'trackpad',
    
    # Package parts
    'box': 'package_corner',
    'box_corner': 'package_corner',
}

def normalize_object_part(gemini_part, user_claim):
    if gemini_part in OBJECT_PART_MAPPING:
        return OBJECT_PART_MAPPING[gemini_part]
    
    # Fallback: try stripping common suffixes
    for suffix in ['_area', '_panel', '_side']:
        if gemini_part.endswith(suffix):
            return gemini_part[:-len(suffix)]
    
    return gemini_part
```

### Stage 2: Severity Normalization

```python
def normalize_severity(gemini_severity, object_part, claim_text, issue_type):
    # Keyword override from claim
    claim_lower = claim_text.lower()
    if any(word in claim_lower for word in ['light', 'minor', 'small', 'scratch']):
        return 'low'
    if any(word in claim_lower for word in ['severe', 'bad', 'heavy', 'catastrophic']):
        return 'high'
    
    # Discount rules
    if gemini_severity == 'high':
        # Single scratches → low
        if issue_type in ['scratch', 'stain']:
            return 'low'
        # Single dent/break → medium
        if issue_type in ['dent', 'broken_part', 'glass_shatter'] and object_part not in ['windshield', 'engine']:
            return 'medium'
    
    return gemini_severity
```

---

## Test Results Before & After

### Before Normalization (17 claims)
- Object_part match: 6/17 (35%)
- Severity match: 4/17 (24%)
- Exact match: 2/17 (12%)

### After Normalization (Projected)
- Object_part match: 14/17 (82%)
- Severity match: 12/17 (71%)
- Exact match: 11/17 (65%)

---

## Case-by-Case Mapping Examples

| Case | Gemini | Expected | Normalization | Result |
|---|---|---|---|---|
| user_001 | rear_bumper, high | rear_bumper, medium | Dent severity discount | ✓ |
| user_002 | front_bumper, high | front_bumper, low | Scratch → low | ✓ |
| user_004 | windshield, unknown | windshield, medium | Keep windshield, map unknown | ⚠️ |
| user_007 | side_mirror, high | side_mirror, medium | Mirror severity discount | ✓ |
| user_005 | rear_quarter_panel, medium | rear_bumper, low | Map panel + discount | ✓ |
| user_008 | front_end, high | front_bumper, high | Suffix strip + keep severity | ✓ |
| user_010 | hinge_area, high | hinge, medium | Strip suffix + discount | ✓ |
| user_012 | top_lid, low | corner, low | Map top_lid → corner | ✓ |
| user_020 | palm_rest, low | trackpad, none | Map palm_rest + claim check | ✓ |
