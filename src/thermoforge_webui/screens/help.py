"""Illustrated instructions, available without an AI session."""
import io
import re
import zipfile
import streamlit as st
from ..context import REPO_ROOT

IMAGE = re.compile(r'^!\[([^\]]*)\]\((assets/manual/[^)\s]+)\)$', re.MULTILINE)


def manual_bundle(text: str, docs_root) -> bytes:
    """Keep relative image links usable after extracting the download."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('web-user-manual.md', text)
        for relative in dict.fromkeys(m.group(2) for m in IMAGE.finditer(text)):
            path = (docs_root / relative).resolve()
            if not path.is_relative_to((docs_root / 'assets' / 'manual').resolve()):
                raise ValueError('手册图片路径超出允许目录')
            archive.write(path, relative)
    return buffer.getvalue()


def help_page() -> None:
    st.title('使用手册')
    st.caption('按红色编号找到按钮，图下说明告诉你点击顺序、作用和预期结果。')
    docs = REPO_ROOT / 'docs'
    path = docs / 'web-user-manual.md'
    if not path.exists():
        st.error('使用手册文件缺失，请检查部署包是否包含 docs/web-user-manual.md。')
        return
    text = path.read_text(encoding='utf-8-sig')
    try:
        bundle = manual_bundle(text, docs)
        st.download_button('下载图文手册（含截图 ZIP）', bundle, file_name='ThermoForge-图文使用手册.zip', mime='application/zip')
    except (OSError, ValueError) as exc:
        st.warning(f'图文下载暂不可用：{exc}')
    st.download_button('下载使用手册（Markdown）', text, file_name='web-user-manual.md', mime='text/markdown')
    offset = 0
    for match in IMAGE.finditer(text):
        st.markdown(text[offset:match.start()])
        image = (docs / match.group(2)).resolve()
        if image.is_relative_to((docs / 'assets' / 'manual').resolve()) and image.is_file():
            st.image(str(image), caption=match.group(1), width='stretch')
        else:
            st.warning('截图缺失：' + match.group(2))
        offset = match.end()
    st.markdown(text[offset:])
