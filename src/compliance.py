from typing import Dict, Optional

SAFE, VIOLATION, UNKNOWN = "SAFE", "VIOLATION", "UNKNOWN"

# Mandatory items (team rule, 2026-11-24): helmet AND full sleeves AND gloves.
# A vest alone does not count: forearms must be covered by the uniform.


def item_states(status: Dict[str, Optional[bool]]) -> Dict[str, Optional[bool]]:
    """The 3 mandatory items: True = OK, False = missing, None = not visible (unknown)."""
    return {"helmet": status["helmet"], "sleeves": status["full_sleeves"], "gloves": status["gloves"]}


def compliance(status: Dict[str, Optional[bool]]) -> str:
    """VIOLATION if any item is missing, SAFE if all are OK, otherwise UNKNOWN."""
    states = item_states(status).values()
    if any(s is False for s in states):
        return VIOLATION
    if all(s is True for s in states):
        return SAFE
    return UNKNOWN
