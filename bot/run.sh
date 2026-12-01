#!/bin/bash
# Starts the bot with the token from .env. Used by launchd (~/Library/LaunchAgents/uz.realorai.bot.plist).
cd "$(dirname "$0")/.." || exit 1
set -a
source .env
set +a
exec .venv/bin/python -u bot/bot.py
