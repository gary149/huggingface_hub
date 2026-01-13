# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Contains commands to interact with notifications on the Hugging Face Hub.

Usage:
    # list notifications
    hf notifications ls

    # list all notifications (including done)
    hf notifications ls --all

    # list only unread notifications
    hf notifications ls --unread

    # mark a notification as read
    hf notifications read <notification_id>

    # mark a notification as done
    hf notifications done <notification_id>

    # mark all notifications as read
    hf notifications read-all
"""

import dataclasses
import datetime
import json
from typing import Annotated, Optional

import typer

from huggingface_hub.utils import ANSI

from ._cli_utils import (
    LimitOpt,
    TokenOpt,
    get_hf_api,
    typer_factory,
)


notifications_cli = typer_factory(help="Manage notifications on the Hub.")


def notification_to_dict(notification) -> dict[str, object]:
    """Convert notification dataclass to json-serializable dict."""
    return {
        k: v.isoformat() if isinstance(v, datetime.datetime) else v
        for k, v in dataclasses.asdict(notification).items()
        if v is not None
    }


@notifications_cli.command("ls")
def notifications_ls(
    all: Annotated[
        bool,
        typer.Option("--all", "-a", help="Include notifications marked as done."),
    ] = False,
    read: Annotated[
        Optional[bool],
        typer.Option(
            "--read/--unread",
            help="Filter by read status. Use --read for read notifications, --unread for unread.",
        ),
    ] = None,
    participating: Annotated[
        Optional[bool],
        typer.Option(
            "--participating", "-p", help="Only show notifications from discussions you are participating in."
        ),
    ] = None,
    repo: Annotated[
        Optional[str],
        typer.Option(help="Filter by repository (e.g. 'username/repo-name')."),
    ] = None,
    repo_type: Annotated[
        Optional[str],
        typer.Option(help="Filter by repository type (model, dataset, or space)."),
    ] = None,
    limit: LimitOpt = 20,
    token: TokenOpt = None,
) -> None:
    """List your notifications."""
    api = get_hf_api(token=token)
    count = 0
    results = []
    for notification in api.list_notifications(
        all=all, read=read, participating=participating, repo=repo, repo_type=repo_type, token=token
    ):
        results.append(notification_to_dict(notification))
        count += 1
        if count >= limit:
            break
    print(json.dumps(results, indent=2))


@notifications_cli.command("read")
def notifications_read(
    notification_id: Annotated[str, typer.Argument(help="The notification ID to mark as read.")],
    token: TokenOpt = None,
) -> None:
    """Mark a notification as read."""
    api = get_hf_api(token=token)
    api.mark_notification_as_read(notification_id, token=token)
    print(f"Notification {ANSI.bold(notification_id)} marked as read.")


@notifications_cli.command("unread")
def notifications_unread(
    notification_id: Annotated[str, typer.Argument(help="The notification ID to mark as unread.")],
    token: TokenOpt = None,
) -> None:
    """Mark a notification as unread."""
    api = get_hf_api(token=token)
    api.mark_notification_as_unread(notification_id, token=token)
    print(f"Notification {ANSI.bold(notification_id)} marked as unread.")


@notifications_cli.command("done")
def notifications_done(
    notification_id: Annotated[str, typer.Argument(help="The notification ID to mark as done.")],
    token: TokenOpt = None,
) -> None:
    """Mark a notification as done (removes it from the notification center)."""
    api = get_hf_api(token=token)
    api.mark_notification_as_done(notification_id, token=token)
    print(f"Notification {ANSI.bold(notification_id)} marked as done.")


@notifications_cli.command("read-all")
def notifications_read_all(
    token: TokenOpt = None,
) -> None:
    """Mark all notifications as read."""
    api = get_hf_api(token=token)
    api.mark_all_notifications_as_read(token=token)
    print("All notifications marked as read.")
