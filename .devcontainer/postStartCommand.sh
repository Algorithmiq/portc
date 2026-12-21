#!/usr/bin/env bash


# install project with all dependencies and TBLIS (no GPU extras in devcontainer)
uv sync --all-groups --extra tblis

# install the git hook shims
uv run prek install --prepare-hooks
