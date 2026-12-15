# Tests

Run everything from the project root with the virtual environment active:

    source app/.venv/bin/activate
    python -m pytest tests app/tests -q

`tests/` covers the pipeline — the code that reads papers.
`app/tests/` covers the website and the spreadsheet layer.

Nothing here calls a language model or touches Google, so the whole suite runs
offline in well under a second and cannot corrupt real data.

Most tests exist because of a specific failure found on a real paper, and say so
in their name or docstring. Before changing behaviour, read the test that covers
it: it usually records why the current behaviour was chosen.
