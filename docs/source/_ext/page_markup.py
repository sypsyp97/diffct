"""Markup that every HTML page needs for a stable and fast load.

- Content images get their pixel size, so the browser reserves the space before the file arrives.
  The first image of a page loads with high priority, the others load when they come near the
  viewport.
- Each page gets a ``description`` meta tag from its first paragraph.
- Speculation rules let the browser prefetch a documentation page when the pointer rests on a
  link to it.
- The color scheme is resolved in the head. The theme resolves the ``auto`` mode in a deferred
  script, and its style sheet has no colors or borders for ``data-theme="auto"``. On a first
  visit the first paint then had no borders, and every bordered element grew afterwards.
"""
import html
import json
import re
from pathlib import Path

import imagesize
from docutils import nodes

DESCRIPTION_LENGTH = 160

# Other documentation pages. Sources, static files and text exports are downloads, not pages.
SPECULATION_RULES = json.dumps({
    'prefetch': [{
        'where': {'and': [
            {'href_matches': '/*'},
            {'not': {'href_matches': '/*\\?(.+)'}},
            {'not': {'href_matches': ['/*/_sources/*', '/*/_static/*', '/*/_images/*', '/*.txt']}},
            # Search results are replaced on every keystroke. The browser must not track them.
            {'not': {'selector_matches': '.srch-item'}},
        ]},
        'eagerness': 'moderate',
    }],
})

# The same rule as the deferred theme script, which later writes the same value.
RESOLVE_AUTO_THEME = (
    "if (document.documentElement.dataset.theme === 'auto') document.documentElement.dataset.theme = "
    "matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';"
)

_IMG = re.compile(r'<img\b[^>]*?\bsrc="[^"]*_images/([^"/]+)"[^>]*>')


def _sized_images(app, body):
    sources = {name: Path(app.srcdir, path) for path, name in app.builder.images.items()}
    seen = 0

    def size(match):
        nonlocal seen
        tag, name = match.group(0), match.group(1)
        if ' width=' in tag or ' style=' in tag:
            return tag
        width, height = imagesize.get(sources[name])
        if width <= 0 or height <= 0:
            raise ValueError(f'cannot read the pixel size of {sources[name]}')
        seen += 1
        loading = 'fetchpriority="high"' if seen == 1 else 'loading="lazy"'
        return f'{tag[:4]} width="{width}" height="{height}" decoding="async" {loading}{tag[4:]}'

    return _IMG.sub(size, body)


def _description(doctree):
    for paragraph in doctree.findall(nodes.paragraph):
        # Prose of the page, not a table cell, a note or a docstring.
        if not isinstance(paragraph.parent, nodes.section):
            continue
        text = ' '.join(paragraph.astext().split())
        if len(text) > DESCRIPTION_LENGTH:
            text = text[:DESCRIPTION_LENGTH].rsplit(' ', 1)[0] + '…'
        return text
    return ''


def add_page_markup(app, pagename, templatename, context, doctree):
    if app.builder.format != 'html':
        return
    head = [f'<script type="speculationrules">{SPECULATION_RULES}</script>']
    if 'body' in context:
        context['body'] = _sized_images(app, context['body'])
    if doctree is not None:
        description = _description(doctree)
        if description:
            head.append(f'<meta name="description" content="{html.escape(description)}" />')
    context['metatags'] = context.get('metatags', '') + '\n'.join(head) + '\n'


def setup(app):
    app.connect('html-page-context', add_page_markup)
    app.add_js_file(None, body=RESOLVE_AUTO_THEME)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
