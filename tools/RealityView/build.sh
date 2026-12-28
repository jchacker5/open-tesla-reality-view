#!/bin/bash
# Build the drag-and-drop Mac launcher. Needs Swift + the macOS SDK (Apple silicon).
# Linux CI cannot compile this; the Python CLI is the portable entry point.
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v swiftc >/dev/null 2>&1; then
  echo "swiftc not found: this launcher is macOS-only. Use \`otrv reality <name>\` instead." >&2
  exit 1
fi
repo="$(cd ../.. && pwd -P)"
stage="$(mktemp -d)/Reality View.app/Contents"
mkdir -p "$stage/MacOS"
swiftc -target "$(uname -m)-apple-macosx13" -O main.swift -o "$stage/MacOS/RealityView"
cat > "$stage/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleName</key><string>Reality View</string>
<key>CFBundleExecutable</key><string>RealityView</string>
<key>CFBundleIdentifier</key><string>local.otrv.RealityView</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>1</string>
<key>LSMinimumSystemVersion</key><string>13.0</string>
<key>RealityRepo</key><string>${repo}</string>
</dict></plist>
PLIST
app="$repo/Reality View.app"
rm -rf "$app"
mv "$(dirname "$stage")" "$app"
echo "$app"
