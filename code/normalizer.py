"""
Normalization rules for Gemini predictions.
Maps Gemini outputs to expected dataset labels.
Stores normalized values separately from raw output.
"""

# Object_part mapping: Gemini output -> Expected label
OBJECT_PART_MAPPING = {
    # Car parts
    'door_panel': 'door',
    'front_end': 'front_bumper',
    'rear_quarter_panel': 'rear_bumper',
    'rear_quarter': 'rear_bumper',
    'front_quarter': 'front_bumper',
    'hinge_area': 'hinge',
    'side_mirror': 'side_mirror',
    'front_bumper': 'front_bumper',
    'rear_bumper': 'rear_bumper',
    'windshield': 'windshield',

    # Laptop parts
    'top_lid': 'corner',
    'palm_rest': 'trackpad',
    'hinge_area': 'hinge',
    'hinge': 'hinge',
    'keyboard': 'keyboard',
    'screen': 'screen',

    # Package parts
    'box': 'package_corner',
    'box_corner': 'package_corner',
    'package_corner': 'package_corner',
    'seal': 'seal',
    'package_side': 'package_side',
    'contents': 'contents',
}

# Issue_type mapping: Gemini output -> Expected label (most are direct matches)
ISSUE_TYPE_MAPPING = {
    'glass_shatter': 'crack',  # Gemini says glass_shatter, but dataset expects crack
    'crack': 'crack',
    'dent': 'dent',
    'scratch': 'scratch',
    'broken_part': 'broken_part',
    'water_damage': 'water_damage',
    'stain': 'stain',
    'crushed_packaging': 'crushed_packaging',
    'torn_packaging': 'torn_packaging',
    'missing_part': 'missing_part',
    'none': 'none',
    'unknown': 'unknown',
}


def normalize_object_part(gemini_part: str, user_claim: str = "", claim_object: str = "") -> str:
    """
    Normalize object_part from Gemini to expected dataset label.

    Handles:
    - Direct mapping via OBJECT_PART_MAPPING
    - Suffix stripping (_area, _panel, _side)
    - Context-aware mapping using user_claim
    """
    if not gemini_part or gemini_part.lower() in ['unknown', 'none']:
        return gemini_part

    # Exact match in mapping
    if gemini_part in OBJECT_PART_MAPPING:
        return OBJECT_PART_MAPPING[gemini_part]

    # Try lowercase match
    lower_part = gemini_part.lower()
    for key, value in OBJECT_PART_MAPPING.items():
        if lower_part == key.lower():
            return value

    # Try stripping common suffixes
    for suffix in ['_area', '_panel', '_side']:
        if gemini_part.endswith(suffix):
            stripped = gemini_part[:-len(suffix)]
            if stripped in OBJECT_PART_MAPPING:
                return OBJECT_PART_MAPPING[stripped]
            # Try again with lowercase
            stripped_lower = stripped.lower()
            for key, value in OBJECT_PART_MAPPING.items():
                if stripped_lower == key.lower():
                    return value

    # Context-aware fallback
    claim_lower = user_claim.lower() if user_claim else ""

    # If Gemini says "front_end" and claim mentions "bumper", map to front_bumper
    if 'front_end' in gemini_part.lower() and 'bumper' in claim_lower:
        return 'front_bumper'
    if 'rear_quarter' in gemini_part.lower() and 'bumper' in claim_lower:
        return 'rear_bumper'

    # If Gemini says "box" and claim mentions "seal", map to seal
    if 'box' in gemini_part.lower() and 'seal' in claim_lower:
        return 'seal'
    if 'box' in gemini_part.lower() and 'package_side' in claim_lower:
        return 'package_side'

    # Fallback: return as-is
    return gemini_part


def normalize_issue_type(gemini_type: str) -> str:
    """
    Normalize issue_type from Gemini to expected dataset label.

    Main mapping: glass_shatter -> crack (Gemini uses glass_shatter)
    """
    if not gemini_type or gemini_type.lower() in ['unknown', 'none']:
        return gemini_type

    # Exact match
    if gemini_type in ISSUE_TYPE_MAPPING:
        return ISSUE_TYPE_MAPPING[gemini_type]

    # Try lowercase match
    lower_type = gemini_type.lower()
    for key, value in ISSUE_TYPE_MAPPING.items():
        if lower_type == key.lower():
            return value

    # Fallback
    return gemini_type


def normalize_severity(
    gemini_severity: str,
    object_part: str,
    issue_type: str,
    user_claim: str = "",
    claim_object: str = ""
) -> str:
    """
    Normalize severity from Gemini using discount logic.

    Applies discount rules:
    - Scratches: high -> low (cosmetic only)
    - Single dents: high -> medium (localized, not structural)
    - Broken non-critical: high -> medium (mirror, hinge, corner)
    - Catastrophic: keep high
    - Check claim keywords for override
    """
    if not gemini_severity or gemini_severity.lower() in ['unknown', 'none']:
        return gemini_severity

    # Claim keyword override (strongest signal)
    claim_lower = user_claim.lower() if user_claim else ""

    keywords_low = ['light', 'minor', 'small', 'faint', 'barely']
    keywords_high = ['severe', 'bad', 'heavy', 'catastrophic', 'extensive']

    if any(kw in claim_lower for kw in keywords_low):
        return 'low'
    if any(kw in claim_lower for kw in keywords_high):
        return 'high'

    # Apply discount logic if Gemini says "high"
    if gemini_severity.lower() == 'high':
        issue_lower = issue_type.lower() if issue_type else ""

        # Scratches and stains are always cosmetic
        if issue_lower in ['scratch', 'stain']:
            return 'low'

        # Single localized damage (not structural)
        non_critical_parts = [
            'mirror', 'hinge', 'corner', 'door', 'lid', 'trim',
            'screen', 'trackpad', 'keyboard', 'palm_rest'
        ]
        object_lower = object_part.lower() if object_part else ""

        if any(part in object_lower for part in non_critical_parts):
            # Single broken/damaged non-critical part -> medium
            if issue_lower in ['broken_part', 'dent', 'glass_shatter', 'crack']:
                return 'medium'

        # Package damage: crushed/torn but not contents -> medium
        if claim_object and claim_object.lower() == 'package':
            if issue_lower in ['crushed_packaging', 'torn_packaging', 'water_damage']:
                return 'medium'

    return gemini_severity


def normalize_prediction(
    prediction: dict,
    user_claim: str = "",
    claim_object: str = ""
) -> dict:
    """
    Normalize a full prediction dictionary.

    Returns dict with added 'normalized' key containing normalized values.
    Preserves original raw values.

    Args:
        prediction: Raw dict from analyze_claim()
        user_claim: User's claim text for context
        claim_object: Type of object being claimed (car, laptop, package)

    Returns:
        Dict with 'raw' and 'normalized' keys
    """
    raw = {
        'issue_type': prediction.get('issue_type', 'unknown'),
        'object_part': prediction.get('object_part', 'unknown'),
        'severity': prediction.get('severity', 'unknown'),
        'claim_status': prediction.get('claim_status', 'not_enough_information'),
    }

    normalized = {
        'issue_type': normalize_issue_type(raw['issue_type']),
        'object_part': normalize_object_part(raw['object_part'], user_claim, claim_object),
        'severity': normalize_severity(
            raw['severity'],
            raw['object_part'],
            raw['issue_type'],
            user_claim,
            claim_object
        ),
        'claim_status': raw['claim_status'],  # No normalization for claim_status
    }

    return {
        'raw': raw,
        'normalized': normalized,
    }
