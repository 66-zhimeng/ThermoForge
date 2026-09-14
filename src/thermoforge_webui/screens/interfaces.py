"""Dedicated website page for interfaces and tools."""
import streamlit as st
import streamlit.components.v1 as components

from thermoforge_webui.services.interfaces import render_document
from thermoforge_webui.ui import copilot_banner
from thermoforge_webui.context import RESEARCH_ROOT


def interfaces_page():
    copilot_banner("interfaces")
    components.html(render_document(research_root=RESEARCH_ROOT), height=1000, scrolling=True)
