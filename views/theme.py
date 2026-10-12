"""Global "Classic Luxury Business" theme (palette, fonts, components, hidden chrome)."""
from views.common import inject_css


def inject_global_css():
    inject_css("css/theme.css")
