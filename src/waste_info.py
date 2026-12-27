"""Recyclability knowledge base shown with each prediction.

For every class: whether it can be recycled, how to dispose of it, how it can
be reused or repurposed, and what goes wrong if it is not handled properly.
"""

WASTE_INFO = {
    "battery": {
        "label": "Battery",
        "icon": "🔋",
        "recyclable": "Special handling",
        "bin": "Hazardous / e-waste collection point",
        "usage": "Must be disposed of in special recycling centres due to hazardous chemicals. "
                 "Recovered metals (lithium, nickel, cobalt, lead) are reused in new batteries.",
        "reuse": "Use rechargeable batteries; drop spent ones at e-waste or battery collection boxes.",
        "problem": "Can leak toxic chemicals like lead and mercury, harming soil and water; "
                   "lithium cells can start fires in garbage trucks.",
    },
    "biological": {
        "label": "Biological / Organic",
        "icon": "🍂",
        "recyclable": "Compostable",
        "bin": "Wet / organic waste",
        "usage": "Can be used for composting or biogas generation.",
        "reuse": "Home compost for garden manure; vermicomposting; municipal biogas plants.",
        "problem": "Improper disposal leads to disease spread, foul odour and methane emissions from landfills.",
    },
    "brown-glass": {
        "label": "Brown Glass",
        "icon": "🟤",
        "recyclable": "Yes",
        "bin": "Glass recycling (brown)",
        "usage": "Melted and reused for making new brown glass bottles and decorative items.",
        "reuse": "Storage jars, planters, candle holders; keep separate from clear and green glass.",
        "problem": "If broken and not recycled, it can cause injuries and adds permanent landfill waste.",
    },
    "cardboard": {
        "label": "Cardboard",
        "icon": "📦",
        "recyclable": "Yes",
        "bin": "Dry waste / paper recycling",
        "usage": "Used for packaging, making recycled paper, or creative DIY crafts.",
        "reuse": "Reuse boxes for storage or shipping; flatten before recycling; keep dry.",
        "problem": "If not recycled, it leads to deforestation and excess waste.",
    },
    "clothes": {
        "label": "Clothes / Textiles",
        "icon": "👕",
        "recyclable": "Yes",
        "bin": "Textile donation / recycling",
        "usage": "Can be donated, upcycled into new fabrics, or shredded for insulation and stuffing.",
        "reuse": "Donate wearable items; turn worn-out ones into cleaning rags or bags.",
        "problem": "Non-biodegradable synthetic fabrics contribute to microplastic pollution and landfill overflow.",
    },
    "green-glass": {
        "label": "Green Glass",
        "icon": "🟢",
        "recyclable": "Yes",
        "bin": "Glass recycling (green)",
        "usage": "Can be melted and used for new green glass bottles; glass is recyclable endlessly.",
        "reuse": "Refill bottles, make vases or lamps; keep separate from other glass colours.",
        "problem": "Non-recycled glass never biodegrades and accumulates in landfills.",
    },
    "metal": {
        "label": "Metal",
        "icon": "🥫",
        "recyclable": "Yes",
        "bin": "Dry waste / metal recycling",
        "usage": "Can be melted and reused for new metal products like cans and machinery.",
        "reuse": "Rinse cans before recycling; tins can become organisers or planters.",
        "problem": "Takes years to degrade in landfills and releases toxins; mining new metal costs far more energy.",
    },
    "paper": {
        "label": "Paper",
        "icon": "📄",
        "recyclable": "Yes",
        "bin": "Dry waste / paper recycling",
        "usage": "Recycled into newspapers, packaging, and notebooks.",
        "reuse": "Use both sides, reuse as wrapping or notes; keep paper clean and dry for recycling.",
        "problem": "Cutting trees for paper leads to deforestation.",
    },
    "plastic": {
        "label": "Plastic",
        "icon": "🧴",
        "recyclable": "Depends on type",
        "bin": "Dry waste / plastic recycling",
        "usage": "Some plastics (PET 1, HDPE 2, PP 5) can be recycled into new plastic products.",
        "reuse": "Check the resin code; reuse containers; avoid single-use plastic.",
        "problem": "Non-recyclable plastics pollute oceans and take hundreds of years to degrade.",
    },
    "shoes": {
        "label": "Shoes / Footwear",
        "icon": "👟",
        "recyclable": "Yes",
        "bin": "Textile & footwear donation / recycling",
        "usage": "Wearable pairs can be donated; worn-out shoes are ground into rubber for playgrounds and tracks.",
        "reuse": "Donate, resole or repair; tie pairs together before donating.",
        "problem": "Mixed rubber, foam and leather take decades to break down and release chemicals in landfills.",
    },
    "trash": {
        "label": "General Trash",
        "icon": "🗑️",
        "recyclable": "No",
        "bin": "Reject / general waste",
        "usage": "General waste, should be minimised by proper segregation.",
        "reuse": "Reduce at the source; separate recyclables out before disposal.",
        "problem": "Leads to landfill overflow, pollution, and harmful gases.",
    },
}


def get_info(category: str) -> dict:
    """Return the knowledge-base entry for ``category`` (with a safe fallback)."""
    return WASTE_INFO.get(category, {
        "label": category.title(),
        "icon": "♻️",
        "recyclable": "Unknown",
        "bin": "Check local guidelines",
        "usage": "No information available for this category.",
        "reuse": "-",
        "problem": "-",
    })
