# How to add a format

1. Create `<name>_format.py` in `exporters/` with a class derived from `Exporter`, and register it with `@register`.
2. Import it in `exporters/__init__.py`, in alphabetical order.
3. `extension` has no dot; what `render` returns ends with one line break, also for an empty table.
4. Add a row to the table in `README.md`, in alphabetical order.
5. Create `test_<name>.py` in `tests/`; test at least ordinary data, special characters and an empty table.

Do not change `base.py` or other formats for a new format.
