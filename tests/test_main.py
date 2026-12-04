"""Test del CLI (main.py): solo il parsing degli argomenti."""

import pytest

from main import build_parser


@pytest.mark.parametrize("profile", ["full", "reduced"])
def test_train_profile_is_parsed(profile: str) -> None:
    args = build_parser().parse_args(["train", "--profile", profile])
    assert (args.command, args.profile) == ("train", profile)


@pytest.mark.parametrize(
    "argv", [[], ["train"], ["train", "--profile", "huge"], ["evaluate"]]
)
def test_invalid_arguments_exit(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)
