#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ "$(uname -s)" == Darwin ]] || { echo "macOS with Xcode is required." >&2; exit 1; }
command -v xcodebuild >/dev/null
build="${1:-}"
[[ "$build" =~ ^[1-9][0-9]*$ ]] || { echo "Usage: bash ios/build-testflight.sh <unused-build-number>" >&2; exit 2; }
env_file="${ASC_ENV_FILE:-$HOME/.private_keys/appstoreconnect.env}"
[[ -f "$env_file" ]] || { echo "Local App Store Connect environment file missing." >&2; exit 1; }
set -a
. "$env_file"
set +a
: "${ASC_KEY_ID:?Missing ASC_KEY_ID}" "${ASC_ISSUER_ID:?Missing ASC_ISSUER_ID}" "${ASC_KEY_PATH:?Missing ASC_KEY_PATH}" "${ASC_TEAM_ID:?Missing ASC_TEAM_ID}"
: "${ASC_BUNDLE_ID:=com.chatotl.ios}"
[[ -f "$ASC_KEY_PATH" && "$ASC_KEY_PATH" = /* ]] || { echo "Private key must be an existing absolute path outside the repository." >&2; exit 1; }
repo="$(cd .. && pwd -P)"
key_dir="$(cd "$(dirname "$ASC_KEY_PATH")" && pwd -P)"
[[ "$key_dir" != "$repo" && "$key_dir" != "$repo/"* && ! -L "$ASC_KEY_PATH" ]] || { echo "Private key must remain outside the repository." >&2; exit 1; }
[[ "${ASC_EXPORT_COMPLIANCE_CONFIRMED:-}" == YES ]] || { echo "Confirm exempt-encryption classification before uploading (ASC_EXPORT_COMPLIANCE_CONFIRMED=YES)." >&2; exit 1; }
swift prepare-icon.swift ../public/chatotl-touch.png ChatOTL/Assets.xcassets/AppIcon.appiconset/AppIcon.png
mkdir -p build
out="$(mktemp -d "$PWD/build/testflight-$build-XXXXXX")"
archive="$out/ChatOTL.xcarchive"
auth=(-allowProvisioningUpdates -authenticationKeyPath "$ASC_KEY_PATH" -authenticationKeyID "$ASC_KEY_ID" -authenticationKeyIssuerID "$ASC_ISSUER_ID")
xcodebuild -project ChatOTL.xcodeproj -scheme ChatOTL -configuration Release -destination 'generic/platform=iOS' -archivePath "$archive" "${auth[@]}" "DEVELOPMENT_TEAM=$ASC_TEAM_ID" "PRODUCT_BUNDLE_IDENTIFIER=$ASC_BUNDLE_ID" "CURRENT_PROJECT_VERSION=$build" archive
info="$archive/Products/Applications/ChatOTL.app/Info.plist"
[[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$info")" == "$ASC_BUNDLE_ID" ]]
[[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "$info")" == "$build" ]]
[[ "$(/usr/libexec/PlistBuddy -c 'Print :ITSAppUsesNonExemptEncryption' "$info")" == false ]]
python3 - "$out/ExportOptions.plist" "$ASC_TEAM_ID" <<'PY'
import plistlib, sys
with open(sys.argv[1], "wb") as f:
    plistlib.dump({"method": "app-store-connect", "destination": "upload", "signingStyle": "automatic", "teamID": sys.argv[2], "testFlightInternalTestingOnly": False, "manageAppVersionAndBuildNumber": False}, f)
PY
xcodebuild -exportArchive -archivePath "$archive" -exportOptionsPlist "$out/ExportOptions.plist" -exportPath "$out/export" "${auth[@]}"
echo "Export command completed. Verify build $build in App Store Connect before distribution."
