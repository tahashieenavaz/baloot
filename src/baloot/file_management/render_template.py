import re
from pathlib import Path


def render_template(*, template: str, target: str, **replacements: object) -> bool:
    try:
        content = Path(template).read_text(encoding="utf-8")

        pattern = re.compile(r"%(" + "|".join(map(re.escape, replacements)) + r")%")
        content = pattern.sub(lambda m: str(replacements[m.group(1)]), content)

        Path(target).write_text(content, encoding="utf-8")
        return True
    except OSError:
        return False
