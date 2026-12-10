# ChatOTL iOS — Kickstarter beta

Isolated SwiftUI/WebKit companion to the existing HTTPS workspace. No database, billing, AI provider or web deployment changes. iOS/iPadOS 17+, current Apple-required Xcode/SDK for upload. No dependencies.

## Local simulator
From repository root on a Mac:
```bash
swift ios/prepare-icon.swift public/chatotl-touch.png ios/ChatOTL/Assets.xcassets/AppIcon.appiconset/AppIcon.png
open ios/ChatOTL.xcodeproj
```
Select ChatOTL and an iPhone simulator; build and test before any upload. The icon is generated from the existing small branded asset (replace with original 1024px artwork before external review). The default bundle identifier com.chatotl.ios is provisional; register an identifier you control.

## TestFlight
Create the App Store Connect app record and identifier, ensure active Apple Developer membership, complete privacy/export compliance and beta review metadata. Keep credentials only in $HOME/.private_keys/appstoreconnect.env (chmod 600), not this repo:
```bash
ASC_KEY_ID=...
ASC_ISSUER_ID=...
ASC_KEY_PATH=/absolute/private/path/AuthKey_....p8
ASC_TEAM_ID=...
ASC_BUNDLE_ID=com.chatotl.ios
ASC_EXPORT_COMPLIANCE_CONFIRMED=YES
```
Only confirm compliance after checking the actual app and hosted functionality. Choose an unused positive build number; the script overrides build settings without mutating the project.
```bash
bash ios/build-testflight.sh 1
```
Use the Codex TestFlight Release plugin metadata helper set_testflight_whats_new.js with the registered bundle ID, exact build number, en-US, and What to Test text below. Verify processing state VALID before distribution. Start with internal QA; create an external group named Kickstarter Beta and submit to Beta App Review only after the following gates pass. Do not enable internal-only upload.

## QA gates (not yet verified on Apple devices)
- Confirm email/password sign-in, sign-out, relaunch and session isolation; Google OAuth and cross-browser email confirmation are unsupported.
- Send a message, stream/cancel a response, switch conversations, attach a local file, verify keyboard, safe areas, VoiceOver and iPad layout.
- Test offline/retry, WebKit termination, back navigation, background privacy cover and draft preservation. Confirm no private text appears in app switcher. The shield is not a lock.
- File export and arbitrary external links are deliberately unsupported pending native integration.
- Verify beta does not offer paid checkout, purchase links or Kickstarter payment. Native navigation blocks common billing routes, but Next.js client-side routing and hosted UI require a dedicated beta presentation mode and server-side checkout rejection before external review. Do not treat the navigation block as authorization.
- Review Apple minimum functionality, privacy/data disclosures, account deletion, content safeguards, sign-in requirements and payment policy. A hosted web workspace wrapper may not pass review; expand native features as needed. No production payment or App Review submission is authorized by this source-only change.

## What to Test
Sign in with an existing confirmed email account. Try chat, conversation switching, attachments, streaming and cancellation, keyboard behavior, reopening after backgrounding, and recovery after losing connectivity. Report issues in TestFlight without including private content. Google login, file export and paid checkout are outside this beta's scope.
