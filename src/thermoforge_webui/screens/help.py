"""Human-readable workflow, available without an AI session."""
from pathlib import Path
import streamlit as st
from ..context import REPO_ROOT


def help_page() -> None:
    st.title('使用手册')
    st.caption('不需要先问 AI：按数据 → 目标与视图 → 研发 → 结果的顺序操作。')
    path = REPO_ROOT / 'docs' / 'web-user-manual.md'
    if not path.exists():
        st.error('使用手册文件缺失，请检查部署包是否包含 docs/web-user-manual.md。')
        return
    text = path.read_text(encoding='utf-8-sig')
    st.download_button('下载使用手册（Markdown）', text, file_name='ThermoForge-使用手册.md', mime='text/markdown')
    st.markdown(text)
