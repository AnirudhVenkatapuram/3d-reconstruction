"""CPU synthetic mock: real dataparser filename behavior; no actual images."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from nerfstudio.data.dataparsers.nerfstudio_dataparser import Nerfstudio

class ParserHeader(unittest.TestCase):
    def parser(self,downscale):
        p=Nerfstudio.__new__(Nerfstudio);p.downscale_factor=None;p.config=SimpleNamespace(downscale_factor=downscale);return p
    def test_auto_opens_first_path_header(self):
        parser=self.parser(None)
        with patch('nerfstudio.data.dataparsers.nerfstudio_dataparser.Image.open',return_value=SimpleNamespace(size=(32,32))) as op:
            result=parser._get_fname(Path('images/heldout.png'),Path('/fake'))
        op.assert_called_once_with(Path('/fake/images/heldout.png'))
        self.assertEqual(result,Path('/fake/images/heldout.png'))
    def test_explicit_downscale_avoids_open_in_fname(self):
        parser=self.parser(1)
        with patch('nerfstudio.data.dataparsers.nerfstudio_dataparser.Image.open',side_effect=AssertionError('opened')) as op:
            parser._get_fname(Path('images/heldout.png'),Path('/fake'))
        op.assert_not_called()

if __name__=='__main__':unittest.main()
