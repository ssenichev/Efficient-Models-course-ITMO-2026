"""Run each performance configuration in a fresh native app process. Run on Mac."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = "mlx-bf16,et-fp32,mlx-fp16,et-int8,mlx-8bit,mlx-4bit"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=["mac", "ios"])
    parser.add_argument("--device", default="seniichev")
    parser.add_argument("--presets", default=DEFAULT)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cooldown", type=int, default=10)
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--tag", default="performance-v1")
    args = parser.parse_args()
    os.chdir(ROOT)
    folder = ROOT / "artifacts" / f"{args.tag}-{args.platform}"
    folder.mkdir(parents=True, exist_ok=True)
    index_path = folder / "index.json"
    jobs = json.loads(index_path.read_text()) if index_path.exists() else []
    finished = {row["preset"] for row in jobs if row["exitCode"] == 0}
    environment = os.environ.copy()
    if args.platform == "ios":
        if not args.skip_install:
            app = ROOT / "artifacts/DerivedData/Build/Products/Release-iphoneos/VoiceLab.app"
            subprocess.run(["xcrun", "devicectl", "device", "install", "app", "--device", args.device, str(app)], check=True)
        environment["VOICELAB_SKIP_INSTALL"] = "1"
    for preset in args.presets.split(","):
        if preset in finished:
            continue
        if jobs and args.cooldown:
            print(f"Cooling down {args.cooldown} seconds before {preset}", flush=True)
            time.sleep(args.cooldown)
        log = folder / f"{preset}-{len(jobs):02d}.log"
        command = ["bash", f"scripts/native_benchmark_{'mac' if args.platform == 'mac' else 'ios'}.sh"]
        if args.platform == "ios":
            command.append(args.device)
        command += [preset, str(args.repeats), "--benchmark-performance", "--benchmark-no-wav"]
        started = datetime.now(timezone.utc).isoformat()
        print(f"START {args.platform} {preset}: 90 prompts × {args.repeats}", flush=True)
        with log.open("w") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=environment)
        output = log.read_text(errors="replace")
        saved = [line.removeprefix("Saved native benchmark: ") for line in output.splitlines() if line.startswith("Saved native benchmark: ")]
        job = {"preset": preset, "platform": args.platform, "startedAt": started,
               "finishedAt": datetime.now(timezone.utc).isoformat(), "exitCode": result.returncode,
               "log": str(log.relative_to(ROOT)), "report": str((Path(saved[0]) / "results.json").relative_to(ROOT)) if saved else None}
        jobs.append(job)
        index_path.write_text(json.dumps(jobs, indent=2) + "\n")
        print(f"END {preset}: code={result.returncode}; report={job['report']}", flush=True)
        if result.returncode:
            print("\n".join(output.splitlines()[-12:]), flush=True)
    failed = [row for row in jobs if row["exitCode"] != 0]
    succeeded = {row['preset'] for row in jobs if row['exitCode'] == 0}
    missing = set(args.presets.split(',')) - succeeded
    print(f"Matrix finished: {len(jobs)} attempts, {len(failed)} historical failures, {len(missing)} missing conditions; {index_path}", flush=True)
    if missing: raise SystemExit(1)


if __name__ == "__main__":
    main()
