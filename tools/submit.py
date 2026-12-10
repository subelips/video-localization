import argparse
from pathlib import Path

from dotenv import load_dotenv

from core.github_sync import GitHub, asset_record, job_id
from core.jobs import SUBMITTED_EVENT, Jobs


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Attach the source MP4 and queue a dubbing job")
    parser.add_argument("job_id", type=job_id)
    parser.add_argument("video", type=Path)
    parser.add_argument("--prepare-only", action="store_true", help="Upload and register without dispatch")
    parser.add_argument("--public-status", action="store_true",
                        help="Share the job ID and progress on the public status site")
    args = parser.parse_args()
    hub = GitHub()
    hub.ensure_branch()
    release = hub.release(args.job_id, create=True)
    source = hub.upload(release, args.video, name="source.mp4")
    row = Jobs(hub, args.job_id).create(asset_record(source), public_status=args.public_status)
    if not args.prepare_only:
        hub.dispatch(SUBMITTED_EVENT, args.job_id)
    print(f"{args.job_id} · {row['status']}")


if __name__ == "__main__":
    main()
