"""Bounded traceback feedback with the exception itself first, not cut off."""


def explain_error(value, limit=1800):
    text = str(value or '')
    lines = [line for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return ''
    if text.lstrip().startswith('Traceback'):
        text = lines[-1] + '\n\n' + text
    if len(text) <= limit:
        return text
    return text[:limit-45] + '\n[详细堆栈保留在实验报告与 child_result.json]'
