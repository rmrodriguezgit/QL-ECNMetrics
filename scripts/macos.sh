#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
app="${APP_PATH:-build/macOS/QL-ECNMetrics.app}"
mac="$app/Contents/MacOS"
res="$app/Contents/Resources"
mkdir -p "$mac" "$res" build/Icon.iconset
cargo build --locked --release
npm run build
swiftc -module-cache-path build/swift -target "$(uname -m)-apple-macos14" "${SWIFT_MAIN:-native/main.swift}" -o "$mac/QL-ECNMetrics"
swift -module-cache-path build/swift native/icon.swift
iconutil -c icns build/Icon.iconset -o "$res/Icon.icns"
cp "$(command -v node)" "$mac/node"
cp target/release/ecn-fit "$mac/"
cp package.json "$res/"
cp native/paginate.js "$res/"
rsync -a --delete dist/ "$res/dist/"
node_modules/.bin/esbuild server.ts --bundle --platform=node --format=esm --external:vite --banner:js="import {createRequire} from 'node:module'; const require=createRequire(import.meta.url);" --outfile="$res/server.mjs"
version=$(node -p 'require("./package.json").version')
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleName</key><string>QL-ECNMetrics</string>
<key>CFBundleExecutable</key><string>QL-ECNMetrics</string>
<key>CFBundleIdentifier</key><string>com.rmrodriguezgit.ecnmetrics${ID_SUFFIX:-}</string>
<key>CFBundleShortVersionString</key><string>$version</string>
<key>CFBundleVersion</key><string>4</string>
<key>CFBundleIconFile</key><string>Icon</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>LSMinimumSystemVersion</key><string>14.0</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
</dict></plist>
PLIST
codesign --force --sign - "$mac/node"
codesign --force --sign - "$mac/ecn-fit"
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
