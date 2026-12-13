"""Vendored IADG model code (research only). Upstream: https://github.com/qianyuzqy/IADG"""


def load_tests(loader, tests, pattern):
    """Keep unittest discovery out of vendored model source."""
    return tests
