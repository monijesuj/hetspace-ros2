"""VLM prompt builders for the HetSpace real-robot nav orchestrator.

Ported from HetSpace/src/SystemPrompt.py — keeps the parts that improve
perception and exploration decisions on the real robot:

  • Object placement knowledge  (where is the goal object usually found?)
  • Room classification prompt  (what kind of room is this?)
  • Context-aware builders for the three VLM calls the orchestrator makes:
      build_room_prompt()        → room type classification (once per scan)
      build_perception_prompt()  → is the target visible? (Yes/No gate)
      build_heading_prompt()     → which way to explore? (forward/left/right)

The SpaceOm HTTP API has no separate system_prompt field, so system rules
are prepended directly to user_prompt — same pattern as the sim's
form_prompt_for_PerceptionVLM().
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Common-sense placement knowledge
# ---------------------------------------------------------------------------
OBJECT_PLACEMENT_KNOWLEDGE: dict[str, str] = {
    'chair':        'on the floor near a table or desk',
    'couch':        'on the floor in a living room, often facing a TV',
    'sofa':         'on the floor in a living room, often facing a TV',
    'bed':          'on the floor in a bedroom, usually centred against a wall',
    'table':        'on the floor in various rooms',
    'desk':         'on the floor in an office or bedroom',
    'coffee table': 'on the floor in a living room in front of a sofa',
    'nightstand':   'on the floor beside a bed in a bedroom',
    'dresser':      'on the floor in a bedroom, against a wall',
    'wardrobe':     'on the floor in a bedroom, against a wall',
    'bookshelf':    'on the floor against a wall in an office or living room',
    'cabinet':      'against a wall in a kitchen, bathroom, or living room',
    'tv':           'mounted on a wall or on a TV stand in a living room',
    'tv_monitor':   'mounted on a wall or on a TV stand in a living room',
    'television':   'mounted on a wall or on a TV stand in a living room',
    'monitor':      'on a desk in an office or bedroom',
    'computer':     'on a desk in an office or bedroom',
    'laptop':       'on a desk or table',
    'plant':        'on the floor, on a table, or on a windowsill',
    'potted plant': 'on the floor, on a table, or on a windowsill',
    'refrigerator': 'freestanding on the floor in a kitchen',
    'stove':        'built into a kitchen counter or freestanding in a kitchen',
    'microwave':    'on a kitchen counter or in a cabinet',
    'sink':         'built into a counter in a kitchen or bathroom',
    'toilet':       'on the floor in a bathroom',
    'shelf':        'on a wall or freestanding against a wall',
    'door':         'in a wall opening between rooms',
    'pillow':       'on a bed, sofa, or armchair',
    'lamp':         'on a table, desk, or nightstand',
    'trash can':    'on the floor, often in a kitchen or bathroom',
    'bench':        'on the floor in a hallway or entryway',
    'rug':          'on the floor in a living room, bedroom, or hallway',
    'curtain':      'hanging over a window in a bedroom or living room',
    'mirror':       'on a wall, often in a bathroom or hallway',
}


def get_placement_hint(obj: str) -> str:
    """Return a placement sentence for obj; fuzzy-matches the knowledge dict."""
    key = obj.lower().strip()
    if key in OBJECT_PLACEMENT_KNOWLEDGE:
        return OBJECT_PLACEMENT_KNOWLEDGE[key]
    for k, v in OBJECT_PLACEMENT_KNOWLEDGE.items():
        if key in k or k in key:
            return v
    return 'location varies — use room context to narrow down'


# ---------------------------------------------------------------------------
# Room classification
# ---------------------------------------------------------------------------
ROOM_TOKENS = 'living_room,bedroom,kitchen,bathroom,dining_room,office,hallway,lab,unknown'
ROOM_TOKEN_LIST = [t.strip() for t in ROOM_TOKENS.split(',')]

ROOM_TYPE_PROMPT = (
    "Analyze this indoor scene and identify the room type.\n\n"
    "Room categories:\n"
    "  living_room, bedroom, kitchen, bathroom, dining_room,\n"
    "  office, hallway, lab, unknown\n\n"
    "Output ONLY the room type — one word or phrase from the list above. "
    "No other text."
)


# ---------------------------------------------------------------------------
# Perception gate prompt  (is the target visible? Yes / No)
# ---------------------------------------------------------------------------
_PERCEPTION_SYSTEM = """\
You are deciding whether a ground robot can currently see its navigation target.
Rules:
  • Answer Yes if the target is clearly or partially visible in the image.
  • Answer Yes if closely co-located objects (e.g. a desk beside a chair,
    a nightstand beside a bed) strongly suggest the target is just out of frame.
  • Answer No if the scene is clearly the wrong room type for the target.
  • Answer No if lighting or occlusion make it impossible to confirm.
Output ONLY one word: Yes or No.\
"""


def build_perception_prompt(goal_class: str, room_type: str = 'unknown') -> str:
    """Full user_prompt for the perception-gate VLM call.

    System rules are prepended to the user content (mirrors the sim's
    form_prompt_for_PerceptionVLM pattern).
    """
    hint = get_placement_hint(goal_class)
    room_line = (
        f"Current room type: {room_type}.\n"
        if room_type and room_type not in ('unknown', '')
        else ""
    )
    return (
        f"{_PERCEPTION_SYSTEM}\n\n"
        f"Navigation target: {goal_class}\n"
        f"Typical placement: a {goal_class} is usually found {hint}.\n"
        f"{room_line}"
        f"\nIs a {goal_class} visible in this image? Yes or No."
    )


# ---------------------------------------------------------------------------
# Heading pick prompt  (forward / left / right)
# ---------------------------------------------------------------------------
def build_heading_prompt(goal_class: str, room_type: str = 'unknown') -> str:
    """Full user_prompt for the heading-pick VLM call."""
    hint = get_placement_hint(goal_class)
    room_line = (
        f"You are currently in a {room_type}.\n"
        if room_type and room_type not in ('unknown', '')
        else ""
    )
    return (
        f"You are guiding a ground robot (camera at ~0.5 m height) that is "
        f"searching for a {goal_class}.\n"
        f"A {goal_class} is typically found: {hint}.\n"
        f"{room_line}\n"
        f"Look at this image. Which direction should the robot move to be "
        f"more likely to find the {goal_class}?\n\n"
        f"  forward — open corridor, relevant room ahead, or promising area "
        f"in that direction\n"
        f"  left    — turn to face a more promising direction on the left\n"
        f"  right   — turn to face a more promising direction on the right\n\n"
        f"Reply with ONE word only: forward, left, or right."
    )
