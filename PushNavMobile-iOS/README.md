# PushNav Mobile — GitHub Actions iOS build

This folder contains a native SwiftUI/Core Motion iPhone app and a GitHub Actions workflow that builds an **unsigned IPA** on a hosted macOS runner. It does not require a Mac owned by you or a paid Apple Developer membership to compile.

## Build it

1. Open the repository's **Actions** tab.
2. Select **Build PushNav Mobile iOS**.
3. Select **Run workflow** on branch `iphone-native-app` (or push a change to this folder on that branch).
4. Wait for the workflow to finish successfully.
5. Open the completed run and download artifact **PushNavMobile-unsigned-IPA**.

The workflow generates the Xcode project with XcodeGen, builds for physical iPhones without signing, and packages the app as an IPA.

## Install it from Windows

1. Download and extract the IPA artifact.
2. Connect the iPhone to the Windows PC by USB.
3. Use Sideloadly to sign/install the unsigned IPA with your free Apple Account.
4. Trust the developer profile on the iPhone if iOS requests it.

Free Apple Account signing is limited-duration (typically 7 days); the app may need to be refreshed/reinstalled. This is not App Store distribution.

## Connect to PushNav

Open PushNav Mobile and paste the complete iPhone receiver URL from the running PushNav configuration/status, including its token, for example:

`http://<Windows-PC-LAN-IP>:8765/i/<token>`

Keep the iPhone and Windows PC on the same local network. Do not put the token in this repository or in a public issue. The app stores the URL locally on the iPhone.

The app sends the existing PushNav-compatible flat `payload` array with Unix-nanosecond timestamps. It emits `orientation` (scalar-first quaternion and radian Euler values), `accelerometer`, `gyroscope`, `magnetometer`, and `gravity`. It does not modify PushNav's existing plate-solve or camera-to-phone alignment.

## iOS foreground/background limitation

This build does not claim to keep collecting or transmitting while another app (such as SkySafari) is foreground. iOS may suspend this app after it is backgrounded. First validate with PushNav Mobile foreground, then test SkySafari foreground on the actual iPhone. No unsupported background workaround is included.

## Build details

- Deployment target: iOS 16
- Bundle identifier: `com.pushnav.mobile`
- Local-network permission text is included in Info.plist.
- Plain HTTP is allowed for local-network endpoints only.
- The unsigned IPA must be signed on Windows before it can be installed on a physical iPhone.
