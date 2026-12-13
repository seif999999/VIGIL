"""Optional IADG import check."""
from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch") is not None, "IADG research models require optional Torch")
class IadgImportTests(unittest.TestCase):
    def test_public_model_exports_load(self):
        from research.iadg.models import DepthEstmator, FeatEmbedder, FeatExtractor, Framework

        self.assertTrue(all(callable(model) for model in (DepthEstmator, FeatEmbedder, FeatExtractor, Framework)))
