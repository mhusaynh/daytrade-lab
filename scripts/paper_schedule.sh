#!/bin/zsh
# OPTIONAL: run the Alpaca PAPER bot automatically on weekdays (macOS launchd). Nothing is installed
# unless you run this yourself.
#   scripts/paper_schedule.sh install | uninstall | status
# The bot starts at 13:00 UK time on weekdays, waits for the US open, trades one session
# (SPY, opening-range breakout, fill audit on), and exits after the close. Paper account only.
# Keep the Mac plugged in with the lid OPEN. caffeinate -is stops idle and system sleep while a session
# runs (system sleep only on power), but nothing stops a MacBook sleeping when its lid is closed.
set -e
DIR="$(cd "$(dirname "$0")/.." && pwd)"
LABEL="com.daytradelab.paper"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
case "$1" in
  install)
    mkdir -p "$DIR/state"
    cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>WorkingDirectory</key><string>$DIR</string>
  <key>ProgramArguments</key><array>
    <string>/usr/bin/caffeinate</string><string>-is</string>
    <string>$DIR/.venv/bin/python</string><string>$DIR/scripts/paper_trade.py</string>
    <string>--strategy</string><string>orb</string><string>--symbol</string><string>SPY</string>
    <string>--params</string><string>{"or_minutes": 30, "stop": "range", "side": "both"}</string>
    <string>--broker</string><string>alpaca_paper</string><string>--until-close</string>
  </array>
  <key>StartCalendarInterval</key><array>
    <dict><key>Weekday</key><integer>1</integer><key>Hour</key><integer>13</integer><key>Minute</key><integer>0</integer></dict>
    <dict><key>Weekday</key><integer>2</integer><key>Hour</key><integer>13</integer><key>Minute</key><integer>0</integer></dict>
    <dict><key>Weekday</key><integer>3</integer><key>Hour</key><integer>13</integer><key>Minute</key><integer>0</integer></dict>
    <dict><key>Weekday</key><integer>4</integer><key>Hour</key><integer>13</integer><key>Minute</key><integer>0</integer></dict>
    <dict><key>Weekday</key><integer>5</integer><key>Hour</key><integer>13</integer><key>Minute</key><integer>0</integer></dict>
  </array>
  <key>StandardOutPath</key><string>$DIR/state/paper_bot.log</string>
  <key>StandardErrorPath</key><string>$DIR/state/paper_bot.log</string>
</dict></plist>
PL
    launchctl bootout gui/$(id -u) "$PLIST" 2>/dev/null || true
    launchctl bootstrap gui/$(id -u) "$PLIST"
    echo "installed: weekdays 13:00 UK -> $PLIST";;
  uninstall)
    launchctl bootout gui/$(id -u) "$PLIST" 2>/dev/null || true
    rm -f "$PLIST"; echo "removed";;
  status)
    launchctl print gui/$(id -u)/$LABEL 2>/dev/null | grep -E "state|last exit|runs" || echo "not installed";;
  *) echo "usage: $0 install|uninstall|status"; exit 1;;
esac
