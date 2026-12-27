"""Coverage requirements for the collected full-keyboard wind bank."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'examples'))
import wind_soundfont_pack as pack
from sample_pack import check_mapping, sf2_regions


def test_all_nine_presets_cover_the_whole_keyboard_at_all_layers():
    assert len(pack.INSTRUMENTS) == 9
    assert len({i.program for i in pack.INSTRUMENTS}) == 9
    for inst in pack.INSTRUMENTS:
        inst.validate()
        assert (inst.lokey,inst.hikey) == (0,127)
        samples = [dict(midi=k,layer=l,take=1,sample=f'{k}_{l}.wav',channels=1)
                   for k in inst.roots for l in range(1,4)]
        check_mapping(inst, sf2_regions(inst,samples))


def test_collection_refuses_to_label_a_restricted_keyboard_complete(tmp_path, monkeypatch):
    manifest = {slug:dict(keys=[0,127]) for slug in pack.NAMES}
    manifest['tenor_sax']['keys'] = [60,69]
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(pack,'OUT',tmp_path)
    with pytest.raises(RuntimeError,match='full MIDI 0..127'):
        pack.collect()
