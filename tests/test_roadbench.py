import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
from benchmark import cases,nms
import pytest
@pytest.mark.parametrize('name,rows,expected',cases,ids=[c[0] for c in cases])
def test_nms(name,rows,expected):
    assert nms(rows,.5)==expected
