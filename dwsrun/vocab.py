"""Word pools and fixed texts used by the views and prompts.

Rule (checked by tests): no word in a template or instruction may equal an item or place name,
because renaming replaces whole words in the finished text.
"""
from __future__ import annotations

ALT_ITEMS = (
    "anchor", "bucket", "cushion", "hammer", "ladder", "lantern", "mug", "needle", "oar", "paddle",
    "quilt", "ribbon", "saddle", "teapot", "tripod", "vase", "wrench", "zipper", "apron", "barrel",
    "clipboard", "goggles", "harmonica", "kettle", "locket", "mask", "napkin", "ornament", "satchel", "thimble",
)
ALT_PLACES = (
    "balcony", "bakery", "barn", "bunker", "cabin", "canteen", "chapel", "corridor", "courtyard", "dock",
    "foyer", "greenhouse", "hangar", "harbor", "kiosk", "laboratory", "loft", "meadow", "nursery", "orchard",
    "parlor", "porch", "pier", "platform", "stable", "terrace", "tower", "tunnel", "warehouse", "yard",
)
NONCE = (
    "blicket", "dax", "wug", "fep", "toma", "zorp", "kiki", "mimble", "glorp", "plonk",
    "snerf", "trabu", "vorn", "quilp", "jexa", "dorbo", "yelm", "fruna", "prell", "skav",
    "tumo", "wibo", "zenk", "grelb", "hobu", "lorp", "mivo", "nabu", "pazz", "rilk",
)
ABSTRACT_ITEMS = tuple(f"object {c}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
ABSTRACT_PLACES = tuple(f"zone {i}" for i in range(1, 40))

# Neutral sentences that mention no item or place. Used only for length padding (not counted as N).
PAD_SENTENCES = (
    "The weather outside has not changed.", "A distant engine can be heard for a moment.",
    "Dust settles slowly in the afternoon light.", "Somebody coughs and the sound fades.",
    "The floor creaks once and then goes silent.", "A pipe knocks somewhere in the walls.",
    "The afternoon drags on without any news.", "A door closes far away.",
    "The hours go by at an even pace.", "Rain taps faintly on the glass.",
    "A pale light moves across the wall.", "Footsteps pass and are gone.",
    "The building settles with a low sigh.", "Nobody speaks for a while.",
    "A fly circles the ceiling and leaves.", "The evening arrives without any fuss.",
    "A radio plays quietly down the street.", "The heating clicks on and off.",
    "A shadow slides along the floor.", "The street outside is calm.",
    "A bird calls twice and stops.", "The wind rattles a loose window.",
    "Time keeps moving at its usual speed.", "A car drives past without slowing.",
    "The smell of rain drifts in.", "Everything stays peaceful for now.",
    "Someone hums a tune and then stops.", "A faint voice carries from the next room.",
    "The day is neither hot nor cold.", "Clouds drift across the sky.",
)

FRAMES = {
    "none": "",
    "log": "The following is a log of events, in order.",
    "diary": "Here is what a person wrote down while watching a room.",
    "report": "Incident report. Events are listed in the order they happened.",
}

QUESTIONS = {
    "where_now": "Where is the {asked} now?",
    "current_location": "What is the current location of the {asked}?",
    "end_state": "After all of this, where can the {asked} be found?",
    "which_place": "Which place is the {asked} in right now?",
    "locate": "Locate the {asked}.",
}

SYSTEMS = {
    "none": "",
    "assistant": "You are a helpful assistant.",
    "tracker": "You are a careful assistant that keeps exact track of where things are as events unfold.",
    "terse": "Answer as briefly as possible.",
}

INSTRUCTIONS = {
    "none": "",
    "plain": "Read the story and answer the question.",
    "track": ("Below is an account of events involving some items and some places. "
              "Keep track of where each item is as the events happen."),
    "rules": ("Below is an account of events involving some items and some places. Keep track of where each item is. "
              "Some sentences change nothing. Undoing a change restores the situation as it was before that change. "
              "Redoing restores the change that was just undone."),
    "rules_formal": ("Events: a start sentence puts an item in a place for the first time; a move sentence takes an item "
                     "from its current place to another place; an undo sentence restores the situation as it was before "
                     "the latest change that has not been undone; a redo sentence applies again the change that was "
                     "most recently undone; all other sentences change nothing. Answer using the situation after the "
                     "last event."),
}

REASONING = {
    "direct": "",
    "zero_shot_cot": "Think step by step, then give your final answer.",
    "ledger": "After each event, write down where every item is. Then give your final answer.",
    "target_trace": "Trace where the asked-about item is after each event that affects it, then give your final answer.",
    "brief": "Give a one-sentence reason, then your final answer.",
    "self_check": "Work out the answer, then re-read the story from the start to check it, then give your final answer.",
}

# (instruction when the reply is only the answer, instruction when the reply has reasoning first)
FORMATS = {
    "marker": ("Reply with a line of the form 'Answer: <place>'.", "End with a line of the form 'Answer: <place>'."),
    "bare": ("Reply with the place name only.", "Put only the place name on the last line."),
    "json": ('Reply with JSON of the form {"answer": "<place>"}.', 'End with JSON of the form {"answer": "<place>"}.'),
    "sentence": ("Reply with one complete sentence.", "End with one complete sentence stating the answer."),
    "letter": ("Reply with the label of the correct option.", "End with a line of the form 'Answer: <label>'."),
}


# supposed to be exact same as original