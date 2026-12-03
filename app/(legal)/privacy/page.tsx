import type { Metadata } from 'next';

export const metadata: Metadata = {
  title: 'Privacy Policy | ChatOTL',
  description: 'How ChatOTL handles account information, conversations, uploaded files, and service providers.',
  alternates: { canonical: 'https://chatotl.com/privacy' },
};

export default function PrivacyPage() {
  return (
    <>
      <header>
        <h1>Privacy Policy</h1>
        <p className="mt-3 text-sm">Effective date: October 11, 2026</p>
      </header>
      <section>
        <h2>Who operates ChatOTL</h2>
        <p>ChatOTL at chatotl.com is operated by Jonathan Thompson. For privacy questions or requests, contact <a href="mailto:bottinoaks6@gmail.com">bottinoaks6@gmail.com</a>.</p>
      </section>
      <section>
        <h2>Information we process</h2>
        <ul>
          <li>Account information, including your email address, account identifier, and profile information provided when you sign in.</li>
          <li>Conversations, prompts, AI responses, saved instructions, uploaded files and extracted text, generated images, and links between conversations and documents.</li>
          <li>Subscription status, usage counts, and payment-provider identifiers when you use paid features.</li>
          <li>Technical information needed to operate and protect the service, such as request logs, IP addresses, browser information, and authentication cookies.</li>
          <li>Information you send when contacting support.</li>
        </ul>
      </section>
      <section>
        <h2>Google sign-in</h2>
        <p>If you choose Google sign-in, Google and our authentication provider, Supabase, process the sign-in request. ChatOTL receives basic account information made available by that sign-in, such as your email address, name, profile image, and account identifier. This sign-in integration does not request access to your Gmail messages, Google Drive files, or contacts. ChatOTL does not receive your Google password.</p>
      </section>
      <section>
        <h2>How information is used</h2>
        <p>We use information to authenticate users, save and retrieve conversations and files, generate AI responses and images, combine conversation context, enforce usage limits, manage subscriptions, answer support requests, prevent abuse, and meet applicable legal obligations.</p>
        <p className="mt-3">Do not submit passwords, payment-card details, or sensitive personal information that you do not want processed by ChatOTL and its service providers.</p>
      </section>
      <section>
        <h2>Service providers and sharing</h2>
        <p>When you choose Web Search, ChatOTL sends up to 400 characters of your current message to Brave Search. The search provider does not receive the rest of your conversation or your attached files. Links and excerpts from search may be sent to the AI provider to help answer your question. Source links are saved with the reply.</p>
        <p>ChatOTL uses external services to provide its features:</p>
        <ul className="mt-3">
          <li>Supabase provides authentication, database storage, and file storage.</li>
          <li>DeepSeek processes prompts, relevant conversation context, and selected file excerpts to generate chat and Context Fusion responses.</li>
          <li>Black Forest Labs processes image prompts when image generation is used.</li>
          <li>Stripe processes payments and subscription billing when paid features are used. Card information is entered through Stripe; ChatOTL stores subscription and customer identifiers.</li>
          <li>Hosting and infrastructure providers process requests and operational data to deliver the website.</li>
        </ul>
        <p className="mt-3">These providers may process information in countries other than your own and have their own privacy and retention policies. Content sent to an AI provider is subject to that provider&apos;s applicable data-use terms; this policy does not promise that providers never retain content or use it to improve their services.</p>
        <p className="mt-3">We do not sell personal information. We may disclose information when required by law, to protect users and the service, or as part of a transfer of the service, subject to applicable protections.</p>
      </section>
      <section>
        <h2>Cookies, storage, and security</h2>
        <p>ChatOTL uses authentication cookies and related browser storage to maintain sessions. Blocking or clearing them may prevent sign-in. Access controls are used to associate chats and files with your account, but no system can guarantee complete security. “Private” does not mean that content is processed only on your device or that it is end-to-end encrypted.</p>
      </section>
      <section>
        <h2>Retention and your choices</h2>
        <p>Account information and saved content are retained to provide your workspace unless removed or no longer needed. Operational, billing, security, and backup records may remain for legal requirements, fraud prevention, dispute resolution, or backup lifecycle needs. Provider retention is governed by each provider&apos;s policies.</p>
        <p className="mt-3">Use available in-app controls to manage content. You can request access, correction, export, or deletion of your account and personal information by emailing <a href="mailto:bottinoaks6@gmail.com">bottinoaks6@gmail.com</a>. We may need to verify your identity. Requests are handled subject to applicable law and legitimate retention requirements. Depending on your location, you may also have rights to object to or restrict processing and complain to a data-protection authority.</p>
        <p className="mt-3">You can revoke Google access in your Google Account settings. Revoking access does not automatically delete information already saved in ChatOTL; contact us to request deletion.</p>
      </section>
      <section>
        <h2>Children and policy updates</h2>
        <p>ChatOTL is intended for adults aged 18 or older. If you believe a child has provided personal information, contact us. We may update this policy and will post the revised effective date here. Material changes will be communicated as required by applicable law.</p>
      </section>
    </>
  );
}
