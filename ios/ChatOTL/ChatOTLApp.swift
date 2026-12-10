import SwiftUI
import WebKit
import UIKit

@main
struct ChatOTLApp: App {
    var body: some Scene { WindowGroup { WorkspaceView() } }
}

struct WorkspaceView: View {
    @StateObject private var browser = WorkspaceBrowser()
    @Environment(\.scenePhase) private var phase
    @State private var showInfo = false
    @State private var confirmReload = false

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 4) {
                Text("ChatOTL").font(.headline)
                Text("BETA").font(.caption2.weight(.semibold))
                    .padding(5).background(.thinMaterial, in: Capsule())
                Spacer()
                Button { browser.back() } label: {
                    Image(systemName: "chevron.left").frame(width: 44, height: 44)
                }.disabled(!browser.canGoBack).accessibilityLabel("Go back")
                Button { confirmReload = true } label: {
                    Image(systemName: "arrow.clockwise").frame(width: 44, height: 44)
                }.accessibilityLabel("Reload workspace")
                Button { showInfo = true } label: {
                    Image(systemName: "info.circle").frame(width: 44, height: 44)
                }.accessibilityLabel("Beta information")
            }.padding(.horizontal, 12)
            if browser.loading { ProgressView().progressViewStyle(.linear) }
            ZStack {
                WorkspaceWebView(browser: browser)
                if let failure = browser.failure {
                    VStack(spacing: 16) {
                        Image(systemName: "wifi.exclamationmark").font(.largeTitle)
                        Text("Workspace unavailable").font(.headline)
                        Text(failure).font(.subheadline).multilineTextAlignment(.center)
                        Button("Retry") { browser.reload() }.buttonStyle(.borderedProminent)
                    }.padding(24).frame(maxWidth: .infinity, maxHeight: .infinity)
                        .background(Color(uiColor: .systemBackground))
                }
            }
        }
        .background(Color(uiColor: .systemBackground))
        .overlay {
            if phase != .active {
                Color(uiColor: .systemBackground).ignoresSafeArea()
                    .overlay {
                        VStack(spacing: 12) {
                            Image(systemName: "lock.shield").font(.largeTitle)
                            Text("ChatOTL").font(.headline)
                        }
                    }.accessibilityHidden(true)
            }
        }
        .confirmationDialog("Reload workspace?", isPresented: $confirmReload) {
            Button("Reload", role: .destructive) { browser.reload() }
            Button("Cancel", role: .cancel) {}
        } message: { Text("Unsaved drafts and active responses may be interrupted.") }
        .alert("ChatOTL Beta", isPresented: Binding(
            get: { browser.notice != nil },
            set: { if !$0 { browser.notice = nil } }
        )) {
            Button("OK", role: .cancel) { browser.notice = nil }
        } message: { Text(browser.notice ?? "") }
        .sheet(isPresented: $showInfo) {
            NavigationStack {
                Form {
                    Section("Kickstarter preview") {
                        Text("Use an existing confirmed ChatOTL email account. Conversations and files use the online workspace.")
                        Text("Google sign-in, account confirmation in the app, and paid checkout are outside this beta's scope.")
                    }
                    Section("Privacy") {
                        Text("The workspace is covered when the app becomes inactive. This preview shield is not an authentication lock or screenshot protection.")
                    }
                    Section("Feedback") {
                        Text("Use Send Beta Feedback in TestFlight. Do not include private conversations, credentials or personal files.")
                    }
                    Section("Build") {
                        Text("\(Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "?") (\(Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "?"))")
                    }
                }.navigationTitle("About the beta")
                    .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { showInfo = false } } }
            }
        }
    }
}

struct WorkspaceWebView: UIViewRepresentable {
    let browser: WorkspaceBrowser
    func makeUIView(context: Context) -> WKWebView { browser.webView }
    func updateUIView(_ uiView: WKWebView, context: Context) {}
}

@MainActor
final class WorkspaceBrowser: NSObject, ObservableObject, WKNavigationDelegate, WKUIDelegate {
    private static let startURL = URL(string: "https://chatotl.com/chat")!
    @Published var loading = true
    @Published var canGoBack = false
    @Published var failure: String?
    @Published var notice: String?
    let webView: WKWebView

    override init() {
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .default()
        configuration.applicationNameForUserAgent = "ChatOTL-iOS-Beta"
        webView = WKWebView(frame: .zero, configuration: configuration)
        super.init()
        webView.navigationDelegate = self
        webView.uiDelegate = self
        webView.allowsBackForwardNavigationGestures = true
        webView.load(URLRequest(url: Self.startURL))
    }

    static func allowed(_ url: URL) -> Bool {
        guard url.scheme?.lowercased() == "https",
              let host = url.host?.lowercased(),
              url.user == nil, url.password == nil,
              url.port == nil || url.port == 443,
              host == "chatotl.com" || host == "www.chatotl.com" else { return false }
        let path = url.path.lowercased()
        return !["/pricing", "/billing", "/checkout", "/api/billing", "/api/stripe", "/auth/google"].contains {
            path == $0 || path.hasPrefix($0 + "/")
        }
    }

    func back() { if webView.canGoBack { webView.goBack() } }
    func reload() {
        failure = nil
        if let url = webView.url, Self.allowed(url) { webView.reload() }
        else { webView.load(URLRequest(url: Self.startURL)) }
    }
    private func update() {
        loading = webView.isLoading
        canGoBack = webView.canGoBack
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction, decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        guard let url = action.request.url, Self.allowed(url), !action.shouldPerformDownload else {
            decisionHandler(.cancel)
            if action.targetFrame?.isMainFrame != false {
                notice = "This destination or download is not supported in the iOS beta. Use a confirmed email account; external sign-in and purchasing are disabled."
            }
            return
        }
        decisionHandler(.allow)
    }

    func webView(_ webView: WKWebView, decidePolicyFor response: WKNavigationResponse, decisionHandler: @escaping (WKNavigationResponsePolicy) -> Void) {
        guard let url = response.response.url, Self.allowed(url) else { decisionHandler(.cancel); return }
        if let http = response.response as? HTTPURLResponse,
           response.isForMainFrame, http.statusCode >= 400 {
            failure = "The server returned HTTP \(http.statusCode). Please try again."
            loading = false
            decisionHandler(.cancel)
            return
        }
        let attachment = (response.response as? HTTPURLResponse)?
            .value(forHTTPHeaderField: "Content-Disposition")?
            .lowercased().hasPrefix("attachment") == true
        if !response.canShowMIMEType || attachment {
            notice = "File export is not supported in this initial beta."
            decisionHandler(.cancel)
        } else { decisionHandler(.allow) }
    }

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration, for action: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if action.targetFrame == nil, let url = action.request.url, Self.allowed(url) {
            webView.load(action.request)
        }
        return nil
    }
    func webView(_ webView: WKWebView, didStartProvisionalNavigation navigation: WKNavigation!) { failure = nil; loading = true }
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) { failure = nil; update() }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) { handleFailure(error) }
    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) { handleFailure(error) }
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        loading = false
        failure = "The workspace was interrupted. Retry to reconnect; unsaved changes may have been lost."
    }
    private func handleFailure(_ error: Error) {
        update()
        let ns = error as NSError
        if ns.domain == NSURLErrorDomain && ns.code == NSURLErrorCancelled { return }
        loading = false
        failure = "Check your connection and retry."
    }
}
