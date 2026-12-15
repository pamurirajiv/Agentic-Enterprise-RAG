import argparse

from .config import get_settings
from .models import Principal
from .security import issue_token


def main():
    parser = argparse.ArgumentParser(prog="enterprisemind")
    sub = parser.add_subparsers(dest="command", required=True)
    token = sub.add_parser("issue-token", help="Issue a local development token")
    token.add_argument("--subject", required=True)
    token.add_argument("--tenant", required=True)
    token.add_argument(
        "--role",
        required=True,
        choices=["employee", "it", "compliance", "analyst", "approver", "admin"],
    )
    token.add_argument("--hours", type=int, default=8)
    args = parser.parse_args()
    if args.command == "issue-token":
        if not 1 <= args.hours <= 24:
            parser.error("--hours must be between 1 and 24")
        print(
            issue_token(
                Principal(subject=args.subject, tenant=args.tenant, role=args.role),
                get_settings(),
                args.hours,
            )
        )


if __name__ == "__main__":
    main()
