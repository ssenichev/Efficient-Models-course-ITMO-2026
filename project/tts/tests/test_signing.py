import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("signing", Path(__file__).parents[1] / "scripts/preserve_apple_signing.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_regeneration_preserves_existing_preferences_without_overwriting_override(tmp_path):
    project = tmp_path / "VoiceLab.xcodeproj/project.pbxproj"
    project.parent.mkdir()
    project.write_text('DEVELOPMENT_TEAM = ABCDE12345;\nPRODUCT_BUNDLE_IDENTIFIER = dev.user.voicelab;\n')
    config = tmp_path / "Config/Local.xcconfig"
    config.parent.mkdir()
    config.write_text('PRODUCT_BUNDLE_IDENTIFIER = dev.custom.voice\n')
    module.preserve(tmp_path)
    assert 'dev.custom.voice' in config.read_text()
    assert 'dev.user.voicelab' not in config.read_text()
    assert 'DEVELOPMENT_TEAM = ABCDE12345' in config.read_text()
    before = config.read_text()
    module.preserve(tmp_path)
    assert before == config.read_text()
