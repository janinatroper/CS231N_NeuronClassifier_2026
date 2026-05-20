import re

def sanitize_neuron_type(name: str) -> str:
    """Make a neuron type name safe for use as a filename."""
    return re.sub(r'[^\w\-]', '_', str(name))
