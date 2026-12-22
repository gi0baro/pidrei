"""Port of pi's OAuth result pages (packages/ai/src/utils/oauth-page.ts).

The markup is byte-identical to pi's, including the empty line the details slot
leaves behind when there are no details. `html.escape` is not used: it emits
`&#x27;` for `'` where pi emits `&#39;`, and `string.Template` carries the
interpolation because the inline CSS is full of braces.
"""

from string import Template


LOGO_SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 800" aria-hidden="true"><path fill="#F09082" d="M165.29 165.29H517.36V400H400V282.65H165.29Z"/><path fill="#4D9ABF" d="M165.29 282.65H282.65V400H400V517.36H282.65V634.72H165.29Z"/><path fill="#F1BE58" d="M517.36 400H634.72V634.72H517.36Z"/></svg>'


def _escape_html(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


# The page's one inline stylesheet (light or dark as the system is), exactly as it appears between `<style>` and
# `</style>`: a server sending a Content-Security-Policy allows it by this text's hash.
OAUTH_PAGE_STYLE = """
    :root {
      --text: #18181b;
      --text-dim: #52525b;
      --page-bg: #fafafa;
      --font-sans: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, "Noto Sans", sans-serif, "Apple Color Emoji", "Segoe UI Emoji", "Segoe UI Symbol", "Noto Color Emoji";
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --text: #fafafa;
        --text-dim: #a1a1aa;
        --page-bg: #09090b;
      }
    }
    * { box-sizing: border-box; }
    html { color-scheme: light dark; }
    body {
      margin: 0;
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
      background: var(--page-bg);
      color: var(--text);
      font-family: var(--font-sans);
      text-align: center;
    }
    main {
      width: 100%;
      max-width: 560px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
    }
    .logo {
      width: 72px;
      height: 72px;
      display: block;
      margin-bottom: 24px;
    }
    h1 {
      margin: 0 0 10px;
      font-size: 28px;
      line-height: 1.15;
      font-weight: 650;
      color: var(--text);
    }
    p {
      margin: 0;
      line-height: 1.7;
      color: var(--text-dim);
      font-size: 15px;
    }
    .details {
      margin-top: 16px;
      font-family: var(--font-mono);
      font-size: 13px;
      color: var(--text-dim);
      white-space: pre-wrap;
      word-break: break-word;
    }
  """


_PAGE = Template("""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="color-scheme" content="light dark" />
  <title>${title}</title>
  <style>${style}</style>
</head>
<body>
  <main>
    <div class="logo">${logo}</div>
    <h1>${heading}</h1>
    <p>${message}</p>
    ${details}
  </main>
</body>
</html>""")


def oauth_page_html(*, title: str, heading: str, message: str, details: str | None = None) -> str:
    """The OAuth landing page with Pi's logo and the given texts, all escaped. `details` is shown below the
    message in a monospace font."""
    escaped_details = _escape_html(details) if details else None
    return _PAGE.substitute(
        title=_escape_html(title),
        style=OAUTH_PAGE_STYLE,
        logo=LOGO_SVG,
        heading=_escape_html(heading),
        message=_escape_html(message),
        details=f'<div class="details">{escaped_details}</div>' if escaped_details else "",
    )


def oauth_success_html(message: str) -> str:
    return oauth_page_html(
        title="Authentication successful",
        heading="Authentication successful",
        message=message,
    )


def oauth_error_html(message: str, details: str | None = None) -> str:
    return oauth_page_html(
        title="Authentication failed",
        heading="Authentication failed",
        message=message,
        details=details,
    )
