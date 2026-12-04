"""Keep existing Xcode signing settings before XcodeGen regenerates its project."""
import re
from pathlib import Path


def preserve(apple):
    apple = Path(apple)
    project = apple / "VoiceLab.xcodeproj/project.pbxproj"
    if not project.exists():
        return
    config = apple / "Config/Local.xcconfig"
    original = config.read_text() if config.exists() else ""
    content = project.read_text()
    additions = []
    patterns = {"DEVELOPMENT_TEAM": r"[A-Z0-9]{10}",
                "PRODUCT_BUNDLE_IDENTIFIER": r"[A-Za-z0-9][A-Za-z0-9.-]+"}
    for key, value_pattern in patterns.items():
        if re.search(rf"^\s*{key}\s*=", original, re.M):
            continue
        values = set(re.findall(rf'^\s*{key}\s*=\s*"?({value_pattern})"?\s*;', content, re.M))
        if len(values) == 1:
            additions.append(f"{key} = {next(iter(values))}")
    if additions:
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(original.rstrip() + "\n// Preserved from the existing Xcode project.\n" + "\n".join(additions) + "\n")
        print("Preserved existing signing settings in apple/Config/Local.xcconfig")


if __name__ == "__main__":
    preserve(Path(__file__).resolve().parents[1] / "apple")
