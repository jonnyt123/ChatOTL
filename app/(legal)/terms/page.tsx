import type { Metadata } from 'next';
import Link from 'next/link';

export const metadata: Metadata = {
  title: 'Terms of Service | ChatOTL',
  description: 'Terms for using ChatOTL, including accounts, AI content, subscriptions, and acceptable use.',
  alternates: { canonical: 'https://chatotl.com/terms' },
};

export default function TermsPage() {
  return (
    <>
      <header>
        <h1>Terms of Service</h1>
        <p className="mt-3 text-sm">Effective date: October 11, 2026</p>
      </header>
      <section>
        <h2>Agreement and operator</h2>
        <p>These terms govern your use of ChatOTL at chatotl.com, operated by Jonathan Thompson. By using ChatOTL, you agree to these terms. If you do not agree, do not use the service. Questions can be sent to <a href="mailto:bottinoaks6@gmail.com">bottinoaks6@gmail.com</a>. Our <Link href="/privacy">Privacy Policy</Link> explains how information is processed.</p>
      </section>
      <section>
        <h2>Eligibility and accounts</h2>
        <p>You must be at least 18 years old and legally able to enter this agreement. Provide accurate account information, protect your sign-in credentials, and promptly report suspected unauthorized access. You are responsible for activity you authorize through your account.</p>
      </section>
      <section>
        <h2>Acceptable use</h2>
        <p>Use ChatOTL lawfully and respect other people&apos;s rights. Do not:</p>
        <ul className="mt-3">
          <li>Submit content you lack permission to use or disclose, or infringe privacy or intellectual-property rights.</li>
          <li>Use the service for fraud, harassment, exploitation, malware, or other unlawful activity.</li>
          <li>Attempt unauthorized access, bypass security or usage limits, disrupt the service, or abuse automated requests.</li>
          <li>Misrepresent AI-generated material in a way that deceives or harms others.</li>
        </ul>
      </section>
      <section>
        <h2>Your content and AI output</h2>
        <p>You retain any rights you have in content you submit. You give Jonathan Thompson permission to store, process, transmit, and display that content as needed to provide ChatOTL, including sending relevant content to service providers described in the Privacy Policy. This permission lasts as needed to operate the service and meet applicable retention obligations.</p>
        <p className="mt-3">AI output may be inaccurate, incomplete, offensive, or similar to output received by others. Review outputs before relying on or sharing them. ChatOTL does not guarantee that output is unique, copyrightable, or free of third-party rights. The service does not provide professional medical, legal, financial, or other regulated advice.</p>
      </section>
      <section>
        <h2>Subscriptions and payments</h2>
        <p>Paid features, prices, billing intervals, and usage limits are displayed on the pricing page and at checkout. Subscriptions renew automatically until canceled as described at checkout. Payments are processed by Stripe. You authorize the disclosed recurring charges when purchasing a subscription.</p>
        <p className="mt-3">Where available, use Settings to open the billing portal and cancel your subscription. Contact <a href="mailto:bottinoaks6@gmail.com">bottinoaks6@gmail.com</a> if you cannot access billing controls or need help with a charge or refund request. Cancellation and access periods follow the terms shown at checkout. Applicable consumer cancellation and refund rights remain in effect.</p>
        <p className="mt-3">An unlimited plan remains subject to fair use and technical capacity. We may restrict abusive usage. Material price or subscription changes will be communicated before taking effect as required by law.</p>
      </section>
      <section>
        <h2>Availability, suspension, and termination</h2>
        <p>Features depend on third-party providers and may change or become unavailable. We may suspend or terminate access for violations of these terms, security risks, or legal requirements. You may stop using ChatOTL at any time and request account deletion through the contact email. Stopping use or requesting deletion does not itself cancel a paid subscription; cancel billing separately or contact us for assistance.</p>
      </section>
      <section>
        <h2>Disclaimers and liability</h2>
        <p>To the extent permitted by applicable law, ChatOTL is provided “as is” and “as available,” without warranties of uninterrupted operation, accuracy, or suitability for a particular purpose. Keep your own copies of important information.</p>
        <p className="mt-3">To the extent permitted by law, Jonathan Thompson is not liable for indirect or consequential losses arising from use of the service. Nothing in these terms excludes liability that cannot legally be excluded or limits mandatory consumer rights.</p>
      </section>
      <section>
        <h2>Changes and contact</h2>
        <p>We may revise these terms and will update the effective date on this page. Material changes will be communicated as required by law. Continued use after changes take effect constitutes acceptance to the extent permitted by law. For questions, complaints, or account assistance, email <a href="mailto:bottinoaks6@gmail.com">bottinoaks6@gmail.com</a>.</p>
      </section>
    </>
  );
}
